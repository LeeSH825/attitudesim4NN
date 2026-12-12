"""Durable, content-addressed input cache with atomic publication and read leases."""
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import shutil
import threading
import time
import uuid
from tempfile import TemporaryDirectory

from . import db
from .artifacts import (EVALUATION_DEPENDENCY, EVALUATION_RESULTS, ORIGINAL_COLLECTION, TEST_RESULT,
                        is_digest, read_asset_manifest)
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

HOME_COPY_PINS = """SELECT asset_id FROM home_copies WHERE state='transferring' AND asset_id IS NOT NULL
                    UNION SELECT dep.value FROM home_copies h,json_each(h.metadata,'$.dependencies') dep
                    WHERE h.state='transferring'"""

PROTECTED_INPUTS = f"""
WITH RECURSIVE protected(id) AS (
                    SELECT asset_id FROM cache_leases UNION SELECT asset_id FROM job_inputs
                    UNION {HOME_COPY_PINS}
                    UNION SELECT asset_id FROM cluster_imports WHERE kind IN ('dataset','collection')
                    UNION SELECT m.asset_id FROM transfer_members m JOIN transfer_requests r USING(request_id) WHERE r.state='preparing'
                    UNION SELECT input.value FROM execution_inbox i, json_each(i.spec,'$.inputs') input
                    WHERE i.state NOT IN ('succeeded','failed','cancelled','stale')
                    UNION SELECT child.value FROM protected p JOIN cache_entries e ON e.asset_id=p.id,
                    json_each(e.dependencies) child)
"""


IMPORTED = """
WITH RECURSIVE imported(id) AS (
                    SELECT asset_id FROM cluster_imports WHERE kind IN ('dataset','collection') AND local_id IS NOT NULL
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


def _root_path(store, layout, key_dir, configured, override):
    from srcs.configs.paths import PROJECT_ROOT, RUNTIME_DIR, STATE_ROOT

    default = store.folder / "cluster" / "cache"
    protected = [Path(key_dir)]
    if override is not None:
        protected.extend(p for p in (layout.generation, layout.training, layout.analysis) if p is not None)
        if configured != default:
            protected.extend((STATE_ROOT / "data", STATE_ROOT / "runs", PROJECT_ROOT / "data",
                              PROJECT_ROOT / "runs", PROJECT_ROOT / "stage2_web/runtime", store.folder, RUNTIME_DIR))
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
        from srcs.configs.paths import layout_for
        layout = layout_for(store)
        override = root or layout.cache_override
        self._roots = {}
        for kind in ("dataset", "training_result"):
            configured = Path(override) if override is not None else layout.cache(kind)
            self._roots[kind] = _root_path(store, layout, key_dir, configured, override)
        self.root = self.root_for("dataset")
        self.lock = threading.RLock()
        self._test_copy_ready = threading.Condition(self.lock)
        self._test_copies = set()
        self.transfer_reservations = {}
        self._copy_reservations = {}
        self.cleanup_marker = Path(self.db_path).with_name("cache-cleanup.pending")
        self.cleaning = False

    def root_for(self, kind):
        return self._roots["training_result" if kind in ("training_result", *EVALUATION_RESULTS) else "dataset"]

    def _folder(self, name, root=None):
        root = root or self.root
        if root.resolve() != root:
            raise CacheValidationError("unsupported_path")
        return confined(root, name)

    def start(self):
        with db.transaction(self.db_path) as conn:
            conn.execute("DELETE FROM cache_leases")
            conn.execute("""UPDATE cache_entries SET state='invalid' WHERE kind='test_evaluation_result'
                            AND state='verified' AND schema IS NOT ?""", (TEST_RESULT,))
            active = {r[0]: self.root_for(r[1]) for r in conn.execute("SELECT asset_id,kind FROM transfer_assets")}
            for row in conn.execute("""SELECT job_id FROM home_copies WHERE asset_id IS NOT NULL
                    AND state IN ('pending','transferring','failed')"""):
                active["home-" + row[0]] = self.root_for("original_copy")
            verified = {r[0]: self.root_for(r[1]) for r in conn.execute(
                "SELECT asset_id,kind FROM cache_entries WHERE state='verified'")}
        pending = []
        missing = set(verified)
        for root in set(self._roots.values()):
            root.mkdir(parents=True, exist_ok=True)
            for name in ("partial", "objects", "manifests", "quarantine"):
                self._folder(name, root).mkdir(exist_ok=True)
            for part in self._folder("partial", root).iterdir():
                if active.get(part.name) != root:
                    _clean(part)
            for obj in self._folder("objects", root).iterdir():
                key = obj.name
                if verified.get(key) == root:
                    missing.discard(key)
                    continue
                try:
                    manifest = read_asset_manifest(self._read_manifest(key, root), expected_asset_id=key)
                    check_limits(manifest)
                    if self.root_for(manifest["kind"]) != root:
                        raise ValueError("unsupported_path")
                    depth = (2 if manifest["kind"] == "test_evaluation_arrays"
                             else int(manifest["kind"] in ("collection", *EVALUATION_RESULTS)
                                      or manifest["schema"] == ORIGINAL_COLLECTION))
                    pending.append((depth, key, obj, manifest))
                except (OSError, ValueError, TypeError, ClusterError):
                    self._quarantine(obj, "invalid_manifest", register=key not in verified)
        if missing:
            with db.transaction(self.db_path) as conn:
                conn.executemany("UPDATE cache_entries SET state='missing' WHERE asset_id=?", [(k,) for k in missing])
        for _, key, obj, manifest in sorted(pending):
            try:
                self._register_existing(key, manifest, self._stored_origin(key))
            except (ValueError, KeyError, OSError, ClusterError) as exc:
                self._quarantine(obj, getattr(exc, "reason", "invalid_asset"))
        self.cleanup_marker.unlink(missing_ok=True)

    def close(self):
        pass

    def _quarantine(self, source, reason, *, register=True):
        root = source.parent.parent
        prefix = source.name if is_digest(source.name) else "unknown"
        target = self._folder("quarantine", root) / (prefix + "-" + uuid.uuid4().hex)
        _rename(source, target)
        if is_digest(source.name):
            sidecar = self._folder("manifests", root) / (source.name + ".json")
            if sidecar.exists() or sidecar.is_symlink():
                _rename(sidecar, target.with_suffix(".json"))
            if not register:
                return
            kind = "training_result" if root != self.root else None
            with db.transaction(self.db_path) as conn:
                conn.execute("""INSERT INTO cache_entries(asset_id,state,restriction,kind) VALUES (?,'quarantined',?,?)
                    ON CONFLICT(asset_id) DO UPDATE SET state='quarantined',restriction=excluded.restriction""",
                             (source.name, reason, kind))

    def _read_manifest(self, key, root=None):
        if not is_digest(key):
            raise FileNotFoundError
        path = self._folder(f"manifests/{key}.json", root)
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

    def file_path(self, asset_id, index, kind=None):
        if not is_digest(asset_id) or type(index) is not int or not 0 <= index:
            raise CacheValidationError("unsupported_path")
        path = self._folder(f"partial/{asset_id}/files/{index}.part", self.root_for(kind))
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _sidecar(self, key, data, root):
        target = self._folder("manifests", root) / (key + ".json")
        if target.exists() or target.is_symlink():
            try:
                if self._read_manifest(key, root) == data:
                    return
            except CacheValidationError:
                pass
            # E.g. a damaged sidecar survived a crash before the objects/ rename.
            _rename(target, self._folder("quarantine", root) / (key + "-" + uuid.uuid4().hex + ".json"))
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
        cache_root = self.root_for(manifest["kind"])
        root = self._folder(f"objects/{key}", cache_root)
        if manifest["kind"] == "training_result":
            from .cache_validation import model_origin
            origin = model_origin(manifest, origin)
        with self.lock:
            signatures, restriction = verify_tree(root, manifest, self.lease)
            if manifest_bytes is not None:
                self._sidecar(key, manifest_bytes, cache_root)
            self._register(key, manifest, origin, signatures, restriction)

    @contextmanager
    def lease_test_windows(self, asset_id):
        """Lease the verified tree, assembling it from a local provider only on a cache miss."""
        if not is_digest(asset_id):
            raise FileNotFoundError
        with ExitStack() as pins:
            with self._test_copy_ready:
                self._test_copy_ready.wait_for(lambda: asset_id not in self._test_copies)
                result = pins.enter_context(self.lease(asset_id, "test_windows"))
                copy = result[1]["source"] == "cluster_origin"
                if copy:
                    self._test_copies.add(asset_id)
            if copy:
                try:
                    with pins.pop_all():
                        result = self._copy_test_windows(asset_id, result[1]["id"], pins)
                finally:
                    with self._test_copy_ready:
                        self._test_copies.remove(asset_id)
                        self._test_copy_ready.notify_all()
            yield result

    def _copy_test_windows(self, asset_id, local_id, pins):
        from . import provider

        item = provider._item(self.inventory, asset_id)
        if item["local_id"] != local_id:
            raise FileNotFoundError
        directory, wire, doc = provider._source(self.inventory, item, asset_id)
        check_limits(doc)
        required = sum(row["bytes"] for row in doc["files"])
        with ExitStack() as copying:
            with self.lock:
                # A download may have published this exact tree since we leased its origin.
                cached = self._acquire_cached(asset_id, "test_windows", pins)
                if cached is not None:
                    return cached
                self.reserve_space(asset_id, required, "test_windows", local_copy=True)
                copying.callback(self.release_space, asset_id, local_copy=True)
            cache_root = self.root_for("test_windows")
            scratch = copying.enter_context(TemporaryDirectory(dir=self._folder("partial", cache_root)))
            tree = Path(scratch) / "tree"
            tree.mkdir()
            for row in doc["files"]:
                path = provider._file_path(self.inventory, directory, item, row)
                dest = confined(tree, row["path"])
                dest.parent.mkdir(exist_ok=True, parents=True)
                with provider._pinned(path) as stream, dest.open("xb") as out:
                    provider._plain(self.inventory, path)
                    shutil.copyfileobj(stream, out, 1 << 20)
            origin = dict(node_id=self.agent.store.read()["node_id"], local_id=item["local_id"],
                          display_name=item["display_name"])
            return self.publish(asset_id, wire, origin, staged=tree, pins=pins)

    def _use_existing(self, target, asset_id, manifest, origin, manifest_bytes):
        if not target.exists():
            return False
        try:
            self._register_existing(asset_id, manifest, origin, manifest_bytes)
        except CacheValidationError as exc:
            with db.transaction(self.db_path, write=False) as conn:
                if conn.execute("SELECT 1 FROM cache_leases WHERE asset_id=?", (asset_id,)).fetchone():
                    raise ClusterError("cache_busy", 409) from None
            self._quarantine(target, exc.reason)
            return False
        return True

    def publish(self, asset_id, manifest_bytes, origin, *, staged=None, pins=None):
        if len(manifest_bytes) > MAX_MANIFEST:
            raise CacheValidationError("limit_exceeded")
        manifest = read_asset_manifest(manifest_bytes, expected_asset_id=asset_id)
        check_limits(manifest)
        if manifest["kind"] == "training_result":
            from .cache_validation import model_origin
            origin = model_origin(manifest, origin)
        if not is_digest(asset_id):
            raise CacheValidationError("protocol_error")
        cache_root = self.root_for(manifest["kind"])
        target = self._folder(f"objects/{asset_id}", cache_root)
        partial = self._folder(f"partial/{asset_id}", cache_root)
        with self.lock:
            if self._use_existing(target, asset_id, manifest, origin, manifest_bytes):
                if staged is None:
                    _clean(partial)
                return pins.enter_context(self.lease(asset_id, manifest["kind"])) if pins is not None else None
        tree = staged
        if tree is None:
            tree = self._folder(f"partial/{asset_id}/tree", cache_root)
            tree.mkdir(parents=True, exist_ok=True)
            for index, entry in enumerate(manifest["files"]):
                dest = confined(tree, entry["path"])
                if not dest.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    _rename(self.file_path(asset_id, index, manifest["kind"]), dest)
        # Keep collection dependencies pinned across the rename and DB registration.
        with ExitStack() as stack:
            for key in set(manifest["dependencies"].values()):
                dep_kind = ("original_copy" if manifest["kind"] == "original_copy"
                            else EVALUATION_DEPENDENCY.get(manifest["kind"], "dataset"))
                stack.enter_context(self.lease(key, dep_kind))
            signatures, restriction = verify_tree(tree, manifest, self.lease)
            with self.lock:
                if not self._use_existing(target, asset_id, manifest, origin, manifest_bytes):
                    self._sidecar(asset_id, manifest_bytes, cache_root)
                    with db.transaction(self.db_path) as conn:
                        conn.execute("""INSERT INTO cache_entries(asset_id,state,origin,kind) VALUES (?,'publishing',?,?)
                                        ON CONFLICT(asset_id) DO UPDATE SET state='publishing',origin=excluded.origin,kind=excluded.kind""",
                                     (asset_id, json.dumps(origin, ensure_ascii=False), manifest["kind"]))
                    _rename(tree, target)
                    self._register(asset_id, manifest, origin, signatures, restriction)
                result = pins.enter_context(self.lease(asset_id, manifest["kind"])) if pins is not None else None
        if staged is None:
            _clean(partial)
        return result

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
                    if info.get("kind") not in ("collection", "original_copy", *EVALUATION_RESULTS):
                        raise FileNotFoundError
                    dep_kind = ("original_copy" if info["kind"] == "original_copy"
                                else EVALUATION_DEPENDENCY.get(info["kind"], "dataset"))
                    if info["kind"] in EVALUATION_RESULTS and set(dependencies) != {dep_kind}:
                        raise FileNotFoundError
                    for dep in set(dependencies.values()) if members else ():
                        stack.enter_context(self.lease(dep, dep_kind))
            yield result

    def verified(self, asset_ids):
        """Which of these assets are verified here, in one query instead of a lease each."""
        with db.transaction(self.db_path, write=False) as conn:
            return {r[0] for r in conn.execute(
                "SELECT asset_id FROM cache_entries WHERE state='verified' AND asset_id IN (SELECT value FROM json_each(?))",
                (json.dumps(sorted(set(asset_ids))),))}

    def _acquire_cached(self, key, kind, stack):
        with db.transaction(self.db_path, write=False) as conn:
            row = conn.execute("SELECT * FROM cache_entries WHERE asset_id=? AND state='verified'", (key,)).fetchone()
            signatures = (conn.execute("SELECT path,bytes,mtime_ns FROM cache_signatures WHERE asset_id=?", (key,))
                          .fetchall() if row else [])
        if row:
            if kind is not None and kind != row["kind"]:
                raise FileNotFoundError
            try:
                root = self._folder(f"objects/{key}", self.root_for(row["kind"]))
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
        return None

    def _acquire(self, key, kind, stack):
        cached = self._acquire_cached(key, kind, stack)
        if cached is not None:
            return cached
        from ..collections import CollectionConflictError
        from .provider import verified_origin
        try:
            origin = verified_origin(self.inventory, key, leases=stack) if self.inventory is not None else None
        except CollectionConflictError:
            origin = None
        if not origin:
            raise FileNotFoundError
        root, item = origin
        if kind is not None and kind != item["kind"]:
            raise FileNotFoundError
        info = dict(id=item["local_id"], label=item["display_name"], source="cluster_origin",
                    asset_id=key, kind=item["kind"])
        if item["kind"] == "training_result":
            info["origin"] = item["origin"]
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
                AND kind IN ('dataset','collection','trajectory','training','test_windows','test_evaluation','test_arrays','original_copy')""")]

    def local_ids(self):
        return [key for key in self.candidate_ids() if self.is_local(key)]

    def remove(self, asset_id, *, reason=None):
        if not is_digest(asset_id):
            raise ClusterError("invalid_request")
        with self.lock, self._cleanup():
            return self._remove(asset_id, reason)

    @contextmanager
    def _cleanup(self):
        if self.cleaning:
            yield
            return
        self.cleanup_marker.touch()
        self.cleaning = True
        try:
            yield
        finally:
            self.cleaning = False
            self.cleanup_marker.unlink(missing_ok=True)

    def _remove(self, asset_id, reason):
        with db.transaction(self.db_path) as conn:
            row = conn.execute("SELECT state,kind FROM cache_entries WHERE asset_id=?", (asset_id,)).fetchone()
            if not row or row[0] == "publishing":
                raise ClusterError("unknown_asset", 404)
            if reason and conn.execute(PROTECTED_INPUTS + "SELECT 1 FROM protected WHERE id=?", (asset_id,)).fetchone():
                return
            if conn.execute(f"SELECT 1 WHERE ? IN ({HOME_COPY_PINS})", (asset_id,)).fetchone():
                raise ClusterError("asset_in_use", 409)
            if conn.execute("SELECT 1 FROM cache_leases WHERE asset_id=?", (asset_id,)).fetchone():
                raise ClusterError("asset_in_use", 409)
            if conn.execute(IMPORTED + "SELECT 1 FROM imported WHERE id=?", (asset_id,)).fetchone():
                # A local collection or model added by an import reads these files.
                raise ClusterError("asset_imported", 409)
            cache_root = self.root_for(row["kind"])
            root = self._folder(f"objects/{asset_id}", cache_root)
            if root.exists():
                trash = self._folder("quarantine", cache_root) / uuid.uuid4().hex
                _rename(root, trash)
                _clean(trash)
            self._folder(f"manifests/{asset_id}.json", cache_root).unlink(missing_ok=True)
            for retired in self._folder("quarantine", cache_root).glob(asset_id + "-*"):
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

    def _available(self, root, root_reserved=0, disk_reserved=0):
        free = shutil.disk_usage(root).free - DISK_RESERVE - disk_reserved
        limit = self.agent.store.read().get("cache_max_bytes")
        if limit is None:
            return free
        with db.transaction(self.db_path, write=False) as conn:
            groups = conn.execute("""SELECT kind,SUM(bytes) FROM cache_entries
                                    WHERE state='verified' GROUP BY kind""")
            used = sum(n for kind, n in groups if self.root_for(kind) == root)
        return min(free, limit - used - root_reserved)

    def _reserved(self, root, exclude_transfer=None):
        entries = list(self._copy_reservations.values())
        entries.extend(entry for key, entry in self.transfer_reservations.items() if key != exclude_transfer)
        volume = root.stat().st_dev
        return (sum(size for path, size in entries if path == root),
                sum(size for path, size in entries if path.stat().st_dev == volume))

    def transfer_available(self, kind=None, *, exclude=None):
        roots = set(self._roots.values()) if kind is None else (self.root_for(kind),)
        with self.lock:
            return max(0, min(self._available(root, *self._reserved(root, exclude)) for root in roots))

    def reserve_space(self, asset, required, kind, *, local_copy=False):
        root = self.root_for(kind)
        reservations = self._copy_reservations if local_copy else self.transfer_reservations
        with self.lock:
            reservations.pop(asset, None)
            on_root, on_disk = self._reserved(root)
            available = max(0, self._available(root, on_root, on_disk))
            if required > available:
                self.trim(required + on_root, kind)
                available = max(0, self._available(root, on_root, on_disk))
            if required > available:
                raise ClusterError("insufficient_space", 409, required_bytes=required, available_bytes=available)
            reservations[asset] = (root, required)

    def release_space(self, asset, *, local_copy=False):
        with self.lock:
            reservations = self._copy_reservations if local_copy else self.transfer_reservations
            reservations.pop(asset, None)

    def available(self, kind=None):
        roots = set(self._roots.values()) if kind is None else (self.root_for(kind),)
        return max(0, min(self._available(root) for root in roots))

    def trim(self, required=0, kind=None):
        settings = self.agent.store.read()
        if not settings.get("auto_cleanup", True) or (not required and settings.get("cache_max_bytes") is None):
            return
        roots = set(self._roots.values()) if kind is None else (self.root_for(kind),)
        with self.lock:
            for root in roots:
                if self._available(root) >= required:
                    continue
                with db.transaction(self.db_path, write=False) as conn:
                    rows = conn.execute(PROTECTED_INPUTS + """SELECT e.asset_id,e.kind FROM cache_entries e
                        LEFT JOIN cache_usage u USING(asset_id)
                        WHERE state='verified' AND NOT EXISTS (SELECT 1 FROM protected p WHERE p.id=e.asset_id)
                        ORDER BY COALESCE(u.last_used,e.verified_at),e.asset_id""")
                    candidates = [key for key, asset_kind in rows if self.root_for(asset_kind) == root]
                with self._cleanup():
                    for key in candidates:
                        self.remove(key, reason="transfer_space" if required else "cache_limit")
                        if self._available(root) >= required:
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
