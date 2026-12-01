"""Durable, content-addressed input cache with atomic publication and read leases."""
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import shutil
import threading
import time
import uuid

from . import db
from .artifacts import is_digest, read_asset_manifest
from .cache_validation import CacheValidationError, MAX_MANIFEST, check_limits, check_running, confined, verify_tree
from .errors import ClusterError


DISK_RESERVE = 256 << 20
LOCK_DELAYS = (0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 4.0)
CACHE_SCHEMA = """
CREATE TABLE cache_entries (
    asset_id TEXT PRIMARY KEY, kind TEXT, schema TEXT, bytes INTEGER, files INTEGER,
    dependencies TEXT, verified_at INTEGER, state TEXT NOT NULL, origin TEXT, restriction TEXT);
CREATE TABLE cache_signatures (
    asset_id TEXT NOT NULL REFERENCES cache_entries ON DELETE CASCADE, path TEXT NOT NULL,
    bytes INTEGER NOT NULL, mtime_ns INTEGER NOT NULL, PRIMARY KEY(asset_id,path));
CREATE TABLE cache_leases (
    lease_id TEXT, asset_id TEXT NOT NULL REFERENCES cache_entries ON DELETE CASCADE,
    PRIMARY KEY(asset_id,lease_id));
"""

PROTECTED_INPUTS = """
WITH RECURSIVE protected(id) AS (
                    SELECT asset_id FROM cache_leases UNION SELECT asset_id FROM job_inputs
                    UNION SELECT asset_id FROM cluster_imports WHERE kind='collection'
                    UNION SELECT m.asset_id FROM transfer_members m JOIN transfer_requests r USING(request_id) WHERE r.state='preparing'
                    UNION SELECT input.value FROM execution_inbox i, json_each(i.spec,'$.inputs') input
                    WHERE i.state NOT IN ('succeeded','failed','cancelled','stale')
                    UNION SELECT child.value FROM protected p JOIN cache_entries e ON e.asset_id=p.id,
                    json_each(e.dependencies) child)
"""


IMPORTED = """
WITH RECURSIVE imported(id) AS (
                    SELECT asset_id FROM cluster_imports WHERE kind='collection' AND local_id IS NOT NULL
                    UNION SELECT child.value FROM imported p JOIN cache_entries e ON e.asset_id=p.id,
                    json_each(e.dependencies) child)
"""


def _rename(source, target):
    for delay in (*LOCK_DELAYS, None):
        check_running()
        try:
            source.rename(target)
            return
        except OSError as exc:
            if getattr(exc, "winerror", 0) not in (5, 32, 33) or target.exists():
                raise
            if delay is None:
                raise ClusterError("cache_busy", 409) from None
            time.sleep(delay)


def _root_path(store, key_dir, override):
    from srcs.configs.paths import PROJECT_ROOT, RUNTIME_DIR, STATE_ROOT

    default = store.folder / "cluster" / "cache"
    configured = Path(override) if override is not None else default
    protected = [Path(key_dir), STATE_ROOT / "data", STATE_ROOT / "runs", PROJECT_ROOT / "data",
                 PROJECT_ROOT / "runs", PROJECT_ROOT / "stage2_web/runtime"]
    if configured != default:
        protected.extend((store.folder, RUNTIME_DIR))
    if (not configured.is_absolute() or configured != configured.resolve() or any(
            configured.is_relative_to(path.resolve()) or path.resolve().is_relative_to(configured)
            for path in protected)):
        raise ClusterError("invalid_cache_dir")
    return configured


def _clean(path):
    # shutil.rmtree on Windows does not descend into junction contents. Handle a root
    # reparse point explicitly as well. Never use its resolved path as a deletion target.
    if path.is_junction():
        path.rmdir()
    elif path.is_symlink() or path.is_file():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path)


class VerifiedCache:
    def __init__(self, store, agent, inventory, key_dir, *, root=None):
        self.store = store
        self.agent = agent
        self.inventory = inventory
        self.db_path = agent.store.path
        self.root = _root_path(store, key_dir, root or os.environ.get("ORBIT_STUDIO_CLUSTER_CACHE_DIR"))
        self.lock = threading.RLock()

    def _folder(self, name):
        if self.root.resolve() != self.root:
            raise CacheValidationError("unsupported_path")
        return confined(self.root, name)

    def start(self):
        self.root.mkdir(parents=True, exist_ok=True)
        for name in ("partial", "objects", "manifests", "quarantine"):
            self._folder(name).mkdir(exist_ok=True)
        with db.transaction(self.db_path) as conn:
            conn.execute("DELETE FROM cache_leases")
            active = {r[0] for r in conn.execute("SELECT asset_id FROM transfer_assets")}
            verified = {r[0] for r in conn.execute("SELECT asset_id FROM cache_entries WHERE state='verified'")}
        objects = {p.name: p for p in self._folder("objects").iterdir()}
        missing = verified - objects.keys()
        if missing:
            with db.transaction(self.db_path) as conn:
                conn.executemany("UPDATE cache_entries SET state='missing' WHERE asset_id=?", [(k,) for k in missing])
        for part in self._folder("partial").iterdir():
            if part.name not in active:
                _clean(part)
        pending = []
        for key in objects.keys() - verified:
            try:
                data = self._read_manifest(key)
                manifest = read_asset_manifest(data, expected_asset_id=key)
                check_limits(manifest)
                pending.append((manifest["kind"] == "collection", key, manifest))
            except (OSError, ValueError, TypeError, ClusterError):
                self._quarantine(objects[key], "invalid_manifest")
        for _, key, manifest in sorted(pending):
            try:
                self._register_existing(key, manifest, self._stored_origin(key))
            except (ValueError, KeyError, OSError, ClusterError) as exc:
                self._quarantine(objects[key], getattr(exc, "reason", "invalid_asset"))

    def close(self):
        pass

    def _quarantine(self, source, reason):
        prefix = source.name if is_digest(source.name) else "unknown"
        target = self._folder("quarantine") / (prefix + "-" + uuid.uuid4().hex)
        _rename(source, target)
        if is_digest(source.name):
            sidecar = self._folder("manifests") / (source.name + ".json")
            if sidecar.exists() or sidecar.is_symlink():
                _rename(sidecar, target.with_suffix(".json"))
            with db.transaction(self.db_path) as conn:
                conn.execute("""INSERT INTO cache_entries(asset_id,state,restriction) VALUES (?,'quarantined',?)
                    ON CONFLICT(asset_id) DO UPDATE SET state='quarantined',restriction=excluded.restriction""",
                             (source.name, reason))

    def _read_manifest(self, key):
        if not is_digest(key):
            raise FileNotFoundError
        path = self._folder(f"manifests/{key}.json")
        with path.open("rb") as stream:
            size = os.fstat(stream.fileno()).st_size
            if size > MAX_MANIFEST:
                raise CacheValidationError("limit_exceeded")
            data = stream.read(size + 1)
        if len(data) != size:
            raise CacheValidationError("invalid_manifest")
        return data

    def _stored_origin(self, key):
        with db.transaction(self.db_path, write=False) as conn:
            row = conn.execute("SELECT origin FROM cache_entries WHERE asset_id=?", (key,)).fetchone()
        return json.loads(row[0]) if row and row[0] else {}

    def file_path(self, asset_id, index):
        if not is_digest(asset_id) or type(index) is not int or not 0 <= index:
            raise CacheValidationError("unsupported_path")
        path = self._folder(f"partial/{asset_id}/files/{index}.part")
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _sidecar(self, key, data):
        target = self._folder("manifests") / (key + ".json")
        if target.exists() or target.is_symlink():
            try:
                if self._read_manifest(key) == data:
                    return
            except CacheValidationError:
                pass
            # E.g. a damaged sidecar survived a crash before the objects/ rename.
            _rename(target, self._folder("quarantine") / (key + "-" + uuid.uuid4().hex + ".json"))
        staged = target.with_name(uuid.uuid4().hex + ".tmp")
        try:
            with staged.open("xb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            _rename(staged, target)
        finally:
            staged.unlink(missing_ok=True)

    def _register(self, key, manifest, origin, signatures, restriction):
        with db.transaction(self.db_path) as conn:
            conn.execute("""INSERT INTO cache_entries VALUES (?,?,?,?,?,?,?,'verified',?,?)
                ON CONFLICT(asset_id) DO UPDATE SET kind=excluded.kind,schema=excluded.schema,bytes=excluded.bytes,
                files=excluded.files,dependencies=excluded.dependencies,verified_at=excluded.verified_at,
                state='verified',origin=excluded.origin,restriction=excluded.restriction""",
                         (key, manifest["kind"], manifest["schema"], sum(f["bytes"] for f in manifest["files"]),
                          len(signatures), json.dumps(manifest["dependencies"]), int(time.time()),
                          json.dumps(origin, ensure_ascii=False), restriction))
            conn.execute("DELETE FROM cache_signatures WHERE asset_id=?", (key,))
            conn.executemany("INSERT INTO cache_signatures VALUES (?,?,?,?)", ((key, *s) for s in signatures))

    def _register_existing(self, key, manifest, origin, manifest_bytes=None):
        root = self._folder(f"objects/{key}")
        if manifest["kind"] == "training_result":
            from .cache_validation import model_origin
            origin = model_origin(manifest, origin)
        with self.lock:
            signatures, restriction = verify_tree(root, manifest, self.lease)
            if manifest_bytes is not None:
                self._sidecar(key, manifest_bytes)
            self._register(key, manifest, origin, signatures, restriction)

    def publish(self, asset_id, manifest_bytes, origin):
        if len(manifest_bytes) > MAX_MANIFEST:
            raise CacheValidationError("limit_exceeded")
        manifest = read_asset_manifest(manifest_bytes, expected_asset_id=asset_id)
        check_limits(manifest)
        if manifest["kind"] == "training_result":
            from .cache_validation import model_origin
            origin = model_origin(manifest, origin)
        if not is_digest(asset_id):
            raise CacheValidationError("protocol_error")
        target = self._folder(f"objects/{asset_id}")
        partial = self._folder(f"partial/{asset_id}")
        if target.exists():
            try:
                self._register_existing(asset_id, manifest, origin, manifest_bytes)
            except CacheValidationError as exc:
                # Repair an invalid object only after ensuring no earlier reader still uses it.
                with self.lock, db.transaction(self.db_path, write=False) as conn:
                    if conn.execute("SELECT 1 FROM cache_leases WHERE asset_id=?", (asset_id,)).fetchone():
                        raise ClusterError("cache_busy", 409) from None
                    self._quarantine(target, exc.reason)
            else:
                _clean(partial)
                return
        tree = self._folder(f"partial/{asset_id}/tree")
        tree.mkdir(parents=True, exist_ok=True)
        for index, entry in enumerate(manifest["files"]):
            dest = confined(tree, entry["path"])
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                _rename(self.file_path(asset_id, index), dest)
        # Keep collection dependencies pinned across the rename and DB registration.
        with ExitStack() as stack:
            for key in set(manifest["dependencies"].values()):
                stack.enter_context(self.lease(key, "dataset"))
            signatures, restriction = verify_tree(tree, manifest, self.lease)
            self._sidecar(asset_id, manifest_bytes)
            with db.transaction(self.db_path) as conn:
                conn.execute("""INSERT INTO cache_entries(asset_id,state,origin) VALUES (?,'publishing',?)
                                ON CONFLICT(asset_id) DO UPDATE SET state='publishing',origin=excluded.origin""",
                             (asset_id, json.dumps(origin, ensure_ascii=False)))
            _rename(tree, target)
            with self.lock:
                self._register(asset_id, manifest, origin, signatures, restriction)
        _clean(partial)

    def _origin(self, key):
        if self.inventory is None:
            return None
        from .provider import verified_origin
        return verified_origin(self.inventory, key)

    @contextmanager
    def lease(self, asset_id, kind=None, *, members=True):
        """members=False leases only a collection's own files; its members stay unleased."""
        if not is_digest(asset_id):
            raise FileNotFoundError
        with ExitStack() as stack:
            with self.lock:
                result = self._acquire(asset_id, kind, stack)
                root, info, dependencies = result
                if dependencies and info.get("kind") != "generation_result":
                    if info.get("kind") != "collection":
                        raise FileNotFoundError
                    for dep in set(dependencies.values()) if members else ():
                        stack.enter_context(self.lease(dep, "dataset"))
            yield result

    def verified(self, asset_ids):
        """Which of these assets are verified here, in one query instead of a lease each."""
        with db.transaction(self.db_path, write=False) as conn:
            return {r[0] for r in conn.execute(
                "SELECT asset_id FROM cache_entries WHERE state='verified' AND asset_id IN (SELECT value FROM json_each(?))",
                (json.dumps(sorted(set(asset_ids))),))}

    def _acquire(self, key, kind, stack):
        with db.transaction(self.db_path, write=False) as conn:
            row = conn.execute("SELECT * FROM cache_entries WHERE asset_id=? AND state='verified'", (key,)).fetchone()
            signatures = (conn.execute("SELECT path,bytes,mtime_ns FROM cache_signatures WHERE asset_id=?", (key,))
                          .fetchall() if row else [])
        if row:
            if kind is not None and kind != row["kind"]:
                raise FileNotFoundError
            try:
                root = self._folder(f"objects/{key}")
                if len(signatures) != row["files"]:
                    raise FileNotFoundError
                for name, size, mtime in signatures:
                    st = confined(root, name).stat()
                    if (st.st_size, st.st_mtime_ns) != (size, mtime):
                        raise FileNotFoundError
            except (OSError, ValueError):
                with db.transaction(self.db_path) as conn:
                    conn.execute("UPDATE cache_entries SET state='invalid' WHERE asset_id=?", (key,))
            else:
                token = uuid.uuid4().hex
                with db.transaction(self.db_path) as conn:
                    conn.execute("INSERT INTO cache_leases VALUES (?,?)", (token, key))
                    conn.execute("INSERT OR REPLACE INTO cache_usage VALUES(?,?)", (key,time.time()))
                stack.callback(self._release, token)
                origin = json.loads(row["origin"])
                info = dict(id="asset:" + key, asset_id=key, label=origin.get("display_name") or key,
                            kind=row["kind"], source="cluster_cache",
                            origin={k: origin.get(k) for k in ("node_id", "local_id")})
                if row["kind"] == "training_result":
                    info["origin"] = origin
                return root, info, json.loads(row["dependencies"])
        origin = self._origin(key)
        if not origin:
            raise FileNotFoundError
        root, item = origin
        if kind is not None and kind != item["kind"]:
            raise FileNotFoundError
        info = dict(id=item["local_id"], label=item["display_name"], source="cluster_origin",
                    asset_id=key, kind=item["kind"])
        if item["kind"] == "training_result":
            info["origin"] = item["origin"]
        if item["kind"] in ("dataset", "generation_result") and root.is_relative_to(self.store.jobs):
            try:
                stack.enter_context(self.store.read_record(item["local_id"]))
            except KeyError:
                raise FileNotFoundError from None
            if self._origin(key) is None:
                raise FileNotFoundError
        return root, info, item["dependencies"]

    def _release(self, token):
        with self.lock, db.transaction(self.db_path) as conn:
            conn.execute("DELETE FROM cache_leases WHERE lease_id=?", (token,))

    def is_local(self, asset_id):
        try:
            with self.lease(asset_id):
                return True
        except FileNotFoundError:
            return False

    def candidate_ids(self):
        """Return possible local IDs without touching asset files. Consumers must verify with is_local."""
        with db.transaction(self.db_path, write=False) as conn:
            return [r[0] for r in conn.execute("""SELECT asset_id FROM cache_entries WHERE state='verified'
                UNION SELECT last_asset_id FROM inventory_items WHERE last_asset_id IS NOT NULL
                AND kind IN ('dataset','collection','trajectory','training')""")]

    def local_ids(self):
        return [key for key in self.candidate_ids() if self.is_local(key)]

    def remove(self, asset_id, *, reason=None):
        if not is_digest(asset_id):
            raise ClusterError("invalid_request")
        with self.lock, db.transaction(self.db_path) as conn:
            row = conn.execute("SELECT state FROM cache_entries WHERE asset_id=?", (asset_id,)).fetchone()
            if not row or row[0] == "publishing":
                raise ClusterError("unknown_asset", 404)
            if reason and conn.execute(PROTECTED_INPUTS + "SELECT 1 FROM protected WHERE id=?", (asset_id,)).fetchone():
                return
            if conn.execute("SELECT 1 FROM cache_leases WHERE asset_id=?", (asset_id,)).fetchone():
                raise ClusterError("asset_in_use", 409)
            if conn.execute(IMPORTED + "SELECT 1 FROM imported WHERE id=?", (asset_id,)).fetchone():
                # A local collection or model added by an import reads these files.
                raise ClusterError("asset_imported", 409)
            root = self._folder(f"objects/{asset_id}")
            if root.exists():
                trash = self._folder("quarantine") / uuid.uuid4().hex
                _rename(root, trash)
                _clean(trash)
            self._folder(f"manifests/{asset_id}.json").unlink(missing_ok=True)
            for retired in self._folder("quarantine").glob(asset_id + "-*"):
                _clean(retired)
            conn.execute("DELETE FROM cache_entries WHERE asset_id=?", (asset_id,))
            if reason:
                conn.execute("INSERT INTO cache_evictions VALUES(?,?,?)", (asset_id,reason,time.time()))
                conn.execute("DELETE FROM cache_evictions WHERE rowid <= (SELECT MAX(rowid)-200 FROM cache_evictions)")
        return {"asset_id": asset_id, "state": "removed"}

    def settings(self, cache_max_bytes, auto_cleanup=None):
        if cache_max_bytes is not None and (type(cache_max_bytes) is not int or not 0 <= cache_max_bytes < 2**63):
            raise ClusterError("invalid_request")
        if auto_cleanup is not None and type(auto_cleanup) is not bool:
            raise ClusterError("invalid_request")
        self.agent.store.update(cache_max_bytes=cache_max_bytes, **({} if auto_cleanup is None else {"auto_cleanup":auto_cleanup}))
        self.trim()
        return {"cache_max_bytes":cache_max_bytes, "auto_cleanup":self.agent.store.read().get("auto_cleanup",True)}

    def _available(self):
        available = shutil.disk_usage(self.root).free - DISK_RESERVE
        limit = self.agent.store.read().get("cache_max_bytes")
        if limit is not None:
            with db.transaction(self.db_path, write=False) as conn:
                used, = conn.execute("SELECT COALESCE(SUM(bytes),0) FROM cache_entries WHERE state='verified'").fetchone()
            available = min(available, limit - used)
        return available

    def available(self):
        return max(0, self._available())

    def trim(self, required=0):
        settings = self.agent.store.read()
        if not settings.get("auto_cleanup", True) or (not required and settings.get("cache_max_bytes") is None):
            return
        with self.lock:
            if self._available() >= required:
                return
            with db.transaction(self.db_path, write=False) as conn:
                candidates = [r[0] for r in conn.execute(PROTECTED_INPUTS + """SELECT e.asset_id FROM cache_entries e LEFT JOIN cache_usage u USING(asset_id)
                    WHERE state='verified' AND NOT EXISTS (SELECT 1 FROM protected p WHERE p.id=e.asset_id)
                    ORDER BY COALESCE(u.last_used,e.verified_at),e.asset_id""")]
            reason = "transfer_space" if required else "cache_limit"
            for key in candidates:
                self.remove(key, reason=reason)
                if self._available() >= required:
                    break

    def status(self):
        with db.transaction(self.db_path, write=False) as conn:
            evictions = [dict(r) for r in conn.execute("SELECT * FROM cache_evictions ORDER BY rowid DESC")]
            rows = conn.execute("""SELECT e.*, (SELECT count(*) FROM cache_leases l WHERE l.asset_id=e.asset_id)
                AS leases FROM cache_entries e WHERE e.state != 'publishing' ORDER BY e.verified_at DESC""").fetchall()
        items = [dict(dict(r), origin=json.loads(r["origin"] or "{}"), dependencies=json.loads(r["dependencies"] or "{}"))
                 for r in rows]
        return dict(available_bytes=self.available(), items=items, evictions=evictions,
                    auto_cleanup=self.agent.store.read().get("auto_cleanup",True),
                    cache_max_bytes=self.agent.store.read().get("cache_max_bytes"))
