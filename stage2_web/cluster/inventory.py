"""선택한 로컬 자료의 파일 검증, 별칭 원장, 조정자 목록 동기화."""

from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import stat
import threading
import time
import uuid

from . import db
from .artifacts import ChangedDuringScan, validate_model_id
from .errors import ClusterError


SHARE_SCOPES = ("generation", "project_dataset", "sample_dataset", "collection", "training", "stage9_model")
SCOPES = (*SHARE_SCOPES, "job_input")
MAX_BODY = 1024 * 1024
# A collection item lists every member (about 260 bytes each), so a large batch needs far more
# room. Such an item is sent in a request of its own (_pages), within transport.MAX_INVENTORY_BODY.
MAX_COLLECTION_ITEM = 16 * 1024 * 1024
PATH_PREVIEW = 50
CHUNK = 1024 * 1024
JOB_ID = re.compile(r"[a-f0-9]{32}")
MIGRATION = """
CREATE TABLE inventory_state (
    id INTEGER PRIMARY KEY CHECK(id=1), epoch TEXT NOT NULL, seq INTEGER NOT NULL,
    acked_seq INTEGER NOT NULL, last_scan INTEGER, last_snapshot INTEGER);
INSERT INTO inventory_state VALUES (1, lower(hex(randomblob(16))), 0, 0, NULL, NULL);
CREATE TABLE inventory_shares (
    scope TEXT NOT NULL, local_id TEXT NOT NULL, enabled INTEGER NOT NULL,
    PRIMARY KEY(scope,local_id));
CREATE TABLE inventory_scopes (scope TEXT PRIMARY KEY, status TEXT NOT NULL, error TEXT);
CREATE TABLE inventory_observations (
    scope TEXT NOT NULL, owner TEXT NOT NULL, kind TEXT NOT NULL, local_id TEXT NOT NULL,
    item TEXT NOT NULL, PRIMARY KEY(scope,owner,kind,local_id));
CREATE INDEX inventory_sources ON inventory_observations(kind,local_id);
CREATE TABLE inventory_items (
    kind TEXT NOT NULL, local_id TEXT NOT NULL, revision INTEGER NOT NULL,
    last_asset_id TEXT, item TEXT, PRIMARY KEY(kind,local_id));
CREATE TABLE inventory_events (seq INTEGER PRIMARY KEY, body TEXT NOT NULL);
CREATE TABLE inventory_hashes (
    path TEXT PRIMARY KEY, bytes INTEGER, mtime_ns INTEGER, ino TEXT, digest TEXT);
CREATE TABLE inventory_models (identifier TEXT PRIMARY KEY, signature TEXT, result TEXT);
"""


class ScanStopped(RuntimeError):
    """The runtime closed before the scan completed."""


def _dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _bounded_item(item):
    item = dict(item)
    for key in ("files", "unverified_files"):
        if key in item:
            item.setdefault(key + "_total", len(item[key]))
            item[key] = item[key][:PATH_PREVIEW]
    # Leave room for revision, timestamps and either protocol envelope. Use the
    # same projection for the observation, a snapshot and a replayed old event.
    limit = MAX_COLLECTION_ITEM if item.get("kind") in ("collection", "original_copy") else MAX_BODY
    if (len(item["display_name"]) <= 512 and len(item["status"]) <= 512
            and len(_dump(item).encode()) <= limit - 1024):
        return item
    minimal = {k: item[k] for k in ("kind", "local_id", "scope", "revision", "last_success_at") if k in item}
    return dict(minimal, display_name=item["local_id"], status=item["status"][:512],
                availability="confirmed", reason="metadata_too_large", asset=None,
                verified_at=None, error=None, usable_for_training=False)


def _public_metadata(value):
    from .catalog import ABSOLUTE, PRIVATE_KEY

    if isinstance(value, dict):
        return {k: _public_metadata(v) for k, v in value.items()
                if isinstance(k, str) and not ABSOLUTE.search(k) and not PRIVATE_KEY.search(k)}
    if isinstance(value, list):
        return [_public_metadata(v) for v in value]
    if isinstance(value, str):
        if ABSOLUTE.search(value) or "PRIVATE KEY-----" in value or "\x00" in value:
            return "비공개"
    return value


def _signature(st):
    return (st.st_size, st.st_mtime_ns, str(st.st_ino))


def _is_dir(path):
    try:
        return stat.S_ISDIR(path.stat().st_mode)
    except FileNotFoundError:
        return False


def _is_file(path):
    try:
        return stat.S_ISREG(path.stat().st_mode)
    except FileNotFoundError:
        return False


def _rescan_interval():
    try:
        seconds = float(os.environ.get("ORBIT_STUDIO_CLUSTER_RESCAN_S", "600"))
    except ValueError:
        return 600
    if not math.isfinite(seconds):
        return 600
    return min(max(1, seconds), threading.TIMEOUT_MAX / 2)


def _id_ok(scope, key):
    if not isinstance(key, str) or not 1 <= len(key) <= 512:
        return False
    if scope in {"generation", "collection", "training", "job_input"}:
        return JOB_ID.fullmatch(key) is not None
    if scope in {"project_dataset", "sample_dataset"}:
        return key in {scope.split("_")[0] + "-" + n + "s" for n in ("600", "3600")}
    try:
        validate_model_id(key)
    except ValueError:
        return False
    return True


def _directories(root):
    try:
        names = list(root.iterdir())
    except FileNotFoundError:
        # An optional tree may never have been created. Prove its absence by
        # successfully enumerating the nearest existing parent.
        if root.parent == root:
            raise
        if root in _directories(root.parent):
            raise ChangedDuringScan
        return []
    return names


def _batch_assets(conn, runs, versions):
    """Match the catalog's retained digest even if an alias has been unshared."""
    assets = {}
    shared = 0
    rows = conn.execute("SELECT kind,local_id,last_asset_id,item IS NOT NULL FROM inventory_items "
                        "WHERE kind IN ('dataset','generation','collection')")
    for kind, key, digest, published in rows:
        if key in (versions if kind == "collection" else runs):
            shared += published
            if digest:
                assets[digest] = (kind, key)
    return assets, shared


def _inventory_path(store):
    inventory = getattr(store, "inventory", None)
    if inventory is not None:
        return Path(inventory.path)
    runtime = getattr(store, "cluster_runtime", None)
    if runtime is not None:
        from .membership import in_network
        if runtime.in_network() or in_network(store.folder):
            return runtime.folder / "agent.sqlite3"
    return None


def batch_references(store, run_ids, version_ids):
    from contextlib import closing
    import sqlite3

    path = _inventory_path(store)
    if path is None:
        return 0, []
    blockers = []
    runs, versions = set(run_ids), set(version_ids)
    # A running agent uses WAL locks. Before its services open, a checkpointed ledger
    # can be inspected without leaving SQLite sidecars beside the database.
    live = bool(getattr(getattr(store, "inventory", None), "threads", None))
    checkpointed = not live and all(not path.with_name(path.name + suffix).exists()
                                    for suffix in ("-wal", "-journal"))
    try:
        connection = db.read_only(path, backup=checkpointed)
    except ValueError:
        # A background connection opened the WAL after the existence check.
        connection = db.read_only(path)
    with closing(connection) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("BEGIN")
        assets, shared = _batch_assets(conn, runs, versions)
        for row in conn.execute("SELECT request_id, job_id, spec FROM submissions "
                                "WHERE kind IN ('train_single','train_group','evaluate_model')"):
            spec = json.loads(row["spec"])
            if assets.keys().isdisjoint(spec["inputs"].values()):
                continue
            job = row["job_id"]
            key = job or row["request_id"]
            blockers.append(dict(kind="training", id=key, name=spec["params"].get("name") or key,
                                 link="#cluster/jobs/" + job if job else "#cluster/jobs"))
    training = store.training
    with training.lock:
        for group, records in ((True, training.groups), (False, training.records)):
            for key, record in records.items():
                if record.get("group_id"):
                    continue
                source = (record.get("source") or {}).get("id", "")
                if not source.startswith("asset:") or source[6:] not in assets:
                    continue
                kind, local = assets[source[6:]]
                link = "#filters/group/" + key if group else (
                    "#filter/collection/" if kind == "collection" else "#filter/") + local
                blockers.append(dict(kind="training", id=key, name=record.get("name") or key, link=link))
    return shared, blockers


def check_submission_inputs(store, inputs):
    """An outgoing catalog request may use a local alias without opening its files."""
    path = _inventory_path(store)
    if path is None:
        return
    with store._lock:
        runs, versions = set(store.deleting_runs), set(store.deleting_versions)
    if runs or versions:
        with db.transaction(path, write=False) as conn:
            assets, _ = _batch_assets(conn, runs, versions)
        if not assets.keys().isdisjoint(inputs.values()):
            from ..collections import CollectionConflictError
            raise CollectionConflictError("삭제 중인 묶음입니다")


class Inventory:
    def __init__(self, agent, store, training, *, clock=time.time, state_root=None):
        from dataclasses import replace
        from srcs.configs.paths import layout_for

        self.agent = agent
        self.store = store
        self.training = training
        self.path = Path(agent.store.path)
        self.exports = Path(store.folder) / "cluster" / "exports"
        self.layout = layout_for(store)
        if state_root is not None:
            self.layout = replace(self.layout, state=Path(state_root).resolve())
        self.state_root = self.layout.state
        self.clock = clock
        self.interval = _rescan_interval()
        self.stop = threading.Event()
        self.cond = threading.Condition()
        self.scan_lock = threading.RLock()
        self.full = 1
        self.completed = 0
        self.want_snapshot = 1
        self.snapshot_version = 0
        self.dirty = set()
        self.active = None
        self.hash_alias = None
        self.hashing = None
        self.scan_pending = 0
        self.file_hashes = 0
        self.model_validations = 0
        self.remote = None
        self.can_serve = False
        self.network_version = 0
        self.ack_version = 0
        self.reset_for = None
        self.sync_error = None
        self.threads = []

    def start(self):
        self._withdraw_unsupported_evaluations()
        self.agent.inventory = self
        for name, target in (("cluster-inventory", self._worker), ("cluster-inventory-sync", self._sender)):
            thread = threading.Thread(name=name, target=target, daemon=True)
            thread.start()
            self.threads.append(thread)

    def close(self):
        self.stop.set()
        with self.cond:
            self.cond.notify_all()
        for thread in self.threads:
            thread.join()
        self.agent.inventory = None

    def enqueue(self, scope, local_id):
        self.enqueue_many(((scope, local_id),))

    def enqueue_many(self, items):
        changes = {(scope, key) for scope, key in items if scope in SCOPES and isinstance(key, str)}
        if changes:
            with self.cond:
                self.dirty.update(changes)
                self.cond.notify_all()

    def withdraw_many(self, items):
        # A new version with the same name can reuse the local ID of a deleted version.
        # Discard the old explicit selection and publish withdrawals in one transaction.
        items = set(items)
        touched = set()
        with db.transaction(self.path) as conn:
            for scope in ("generation", "collection"):
                ids = [key for selected, key in items if selected == scope]
                if not ids:
                    continue
                params = (scope, json.dumps(ids))
                ids_query = "(SELECT value FROM json_each(?))"
                owned = " WHERE scope=? AND owner IN " + ids_query
                touched.update(tuple(row) for row in conn.execute(
                    "SELECT kind,local_id FROM inventory_observations" + owned, params))
                conn.execute("DELETE FROM inventory_observations" + owned, params)
                conn.execute("DELETE FROM inventory_shares WHERE scope=? AND local_id IN " + ids_query, params)
                conn.execute("DELETE FROM original_copy_sources WHERE scope=? AND local_id IN " + ids_query, params)
            self._materialize(conn, touched)
        self.enqueue_many(items)

    def evaluation_supported(self):
        version = self.agent.store.read().get("evaluation_version")
        return type(version) is int and version == 1

    def _withdraw_unsupported_evaluations(self):
        # A failed or interrupted filesystem scan must not leave an old alias in a snapshot.
        with db.transaction(self.path) as conn:
            version = self.agent.store._read(conn).get("evaluation_version")
            if type(version) is int and version == 1:
                return
            keys = {(r[0], r[1]) for r in conn.execute(
                "SELECT kind,local_id FROM inventory_items WHERE kind='evaluation' AND item IS NOT NULL")}
            conn.execute("DELETE FROM inventory_observations WHERE kind='evaluation'")
            self._materialize(conn, keys)

    def evaluation_version_changed(self):
        self._withdraw_unsupported_evaluations()
        self.rescan()

    def rescan(self):
        with self.cond:
            self.full += 1
            self.want_snapshot = self.full
            self.cond.notify_all()
        return {"scheduled": True}

    def cursor_version(self):
        with self.cond:
            return self.ack_version

    def observe_cursor(self, cursor, permissions, version=None):
        with self.cond:
            self.can_serve = "serve" in permissions
            if version is None or version == self.ack_version:
                self.remote = cursor
            self.network_version += 1
            self.cond.notify_all()

    def _named_root(self, path):
        # Reject junctions, symlinks and escapes before touching any content.
        path = Path(path)
        if path.resolve() != path:
            raise ValueError("unsupported_path")
        roots = [(label, root) for label, root in self.layout.named_roots() if path.is_relative_to(root)]
        if not roots:
            raise ValueError("unsupported_path")
        # When both destinations are identical, the managed child identifies training records.
        def priority(entry):
            label, root = entry
            training_file = path.is_relative_to(self.layout.runs) or path.is_relative_to(self.layout.training_jobs)
            return len(root.parts), label == ("training" if training_file else "generation")
        return max(roots, key=priority)

    def _key(self, path):
        label, root = self._named_root(path)
        return label + "/" + Path(path).relative_to(root).as_posix()

    def track_hash(self, kind, local_id):
        self.hash_alias = (kind, local_id)

    def confirm_export(self, path, expected, digest):
        """Attach the bytes already hashed by the exporter to their actual file identity."""
        key = self._key(path)
        with path.open("rb") as stream:
            signature = _signature(os.fstat(stream.fileno()))
            if (stream.read(len(expected) + 1) != expected or _signature(os.fstat(stream.fileno())) != signature
                    or _signature(path.stat()) != signature):
                raise ChangedDuringScan
        with db.transaction(self.path) as conn:
            conn.execute("""INSERT INTO inventory_hashes VALUES (?,?,?,?,?)
                ON CONFLICT(path) DO UPDATE SET bytes=excluded.bytes,mtime_ns=excluded.mtime_ns,
                ino=excluded.ino,digest=excluded.digest WHERE inventory_hashes.mtime_ns!=excluded.mtime_ns
                OR inventory_hashes.ino!=excluded.ino OR inventory_hashes.digest!=excluded.digest""",
                         (key, *signature, digest))

    def hash_file(self, path):
        path = Path(path)
        key = self._key(path)
        before = _signature(path.stat())
        with db.transaction(self.path, write=False) as conn:
            row = conn.execute("SELECT bytes,mtime_ns,ino,digest FROM inventory_hashes WHERE path=?",
                               (key,)).fetchone()
        # Open even on a cache hit: an unreadable replica cannot be confirmed.
        with path.open("rb") as source:
            if _signature(os.fstat(source.fileno())) != before:
                raise ChangedDuringScan
            hit = row is not None and tuple(row)[:3] == before
            if hit:
                digest = row["digest"]
            else:
                with self.cond:
                    self.hashing = self.hash_alias
                try:
                    digest = self._hash_stream(source)
                finally:
                    with self.cond:
                        self.hashing = None
            if _signature(os.fstat(source.fileno())) != before:
                raise ChangedDuringScan
        try:
            after = _signature(path.stat())
        except FileNotFoundError:
            raise ChangedDuringScan from None
        if after != before:
            raise ChangedDuringScan
        if not hit:
            with db.transaction(self.path) as conn:
                conn.execute("INSERT OR REPLACE INTO inventory_hashes VALUES (?,?,?,?,?)",
                             (key, *before, digest))
        return digest

    def _hash_stream(self, source):
        value = sha256()
        self.file_hashes += 1
        while not self.stop.is_set():
            data = source.read(CHUNK)
            if not data:
                return value.hexdigest()
            value.update(data)
        raise ScanStopped

    def validate_model(self, identifier):
        from ..stage9_checkpoints import get_stage9_run

        if not _id_ok("stage9_model", identifier):
            raise ValueError("unsupported_path")
        folder = self.layout.runs / identifier

        def signatures():
            values = []
            for name in ("config.json", "best.pt", "pretrain_selected.pt", "web_result.json"):
                path = folder / name
                self._key(path)
                try:
                    values.append(_signature(path.stat()))
                except FileNotFoundError:
                    values.append(None)
            return _dump(values)

        signature = signatures()
        with db.transaction(self.path, write=False) as conn:
            row = conn.execute("SELECT result FROM inventory_models WHERE identifier=? AND signature=?",
                               (identifier, signature)).fetchone()
        if row is not None:
            result = json.loads(row[0])
        else:
            self.model_validations += 1
            try:
                result = _public_metadata(get_stage9_run(identifier, recover_width=False).public())
            except ValueError as exc:
                if isinstance(exc.__cause__, OSError):
                    raise exc.__cause__
                result = None
            if signatures() != signature:
                raise ChangedDuringScan
            with db.transaction(self.path) as conn:
                conn.execute("INSERT OR REPLACE INTO inventory_models VALUES (?,?,?)",
                             (identifier, signature, _dump(result)))
        if result is None:
            raise ValueError("invalid_model")
        return result

    def lookup_item(self, kind, local_id):
        with db.transaction(self.path, write=False) as conn:
            row = conn.execute("SELECT item FROM inventory_items WHERE kind=? AND local_id=?",
                               (kind, local_id)).fetchone()
        return json.loads(row[0]) if row and row[0] else None

    def lookup_asset(self, kind, local_id):
        item = self.lookup_item(kind, local_id) or {}
        return (item.get("asset") or {}).get("asset_id")

    def model_asset_for_run(self, run_id):
        if run_id.startswith("cluster/"):
            with db.transaction(self.path, write=False) as conn:
                row = conn.execute("""SELECT asset_id FROM cluster_imports
                    WHERE kind='training_result' AND local_id=?""", (run_id,)).fetchone()
            if row:
                return row["asset_id"]
        key = run_id.removeprefix("web_stage9/")
        return self.lookup_asset("training", key)

    def lookup_source_asset(self, info):
        evidence = {k: info[k] for k in ("fingerprint", "manifest_sha256", "split_sha256") if info.get(k)}
        if not evidence:
            return None
        matches = set()
        with db.transaction(self.path, write=False) as conn:
            rows = conn.execute("SELECT item FROM inventory_items WHERE item IS NOT NULL "
                                "AND kind IN ('collection','dataset')")
            for row in rows:
                item = json.loads(row[0])
                if info.get("kind") and info["kind"] != item["kind"]:
                    continue
                if item.get("asset") and all(item.get("summary", {}).get(k) == v for k, v in evidence.items()):
                    matches.add(item["asset"]["asset_id"])
        return next(iter(matches)) if len(matches) == 1 else None

    def _selection(self):
        with db.transaction(self.path, write=False) as conn:
            return {(r["scope"], r["local_id"]): bool(r["enabled"])
                    for r in conn.execute("SELECT * FROM inventory_shares ORDER BY scope,local_id")}

    def shared_child(self, scope, local_id):
        return self._selection().get((scope, local_id), True)

    @staticmethod
    def _enabled(selection, scope, key):
        if scope == "job_input":
            return True
        return selection.get((scope, key), selection.get((scope, ""), False))

    def _roots(self, scope):
        if scope == "generation":
            return [self.store.jobs]
        if scope == "collection":
            return [self.layout.collections]
        if scope == "training":
            return [self.training.folder, self.training.group_folder]
        if scope == "stage9_model":
            return [self.layout.runs]
        return [self.state_root / "data"]

    def _anchors(self, scope, key, training):
        if scope == "job_input":
            return [self.store.uploads / (key + ".npy")]
        if scope == "project_dataset":
            return [self.state_root / "data" / ("sensor_" + key.split("-")[1]) / "manifest.json"]
        if scope == "sample_dataset":
            return [self.state_root / "data" / "stage3_sample" / ("window_" + key.split("-")[1]) / "manifest.json"]
        if scope == "collection":
            return [self.layout.collections / key / "manifest.json"]
        if scope == "generation":
            return [self.store.jobs / key / "job.json"]
        if scope == "training":
            group = training.get(key, {}).get("group_id") or key
            return [self.training.folder / key / "job.json", self.training.group_folder / (group + ".json")]
        return [self.layout.runs / key / "config.json"]

    def _discover(self, scope, keys=None):
        """Success enumerating a parent never masks an I/O failure on a child."""
        if scope == "job_input":
            with db.transaction(self.path, write=False) as conn:
                candidates = {row[0]: {} for row in conn.execute("SELECT DISTINCT local_id FROM job_inputs")}
            return candidates if keys is None else {key: candidates[key] for key in keys if key in candidates}
        labels = {}
        roots = self._roots(scope)
        for root in roots:
            self._key(root)
        if scope == "stage9_model":
            return self._model_candidates(roots[0], keys)
        entries = [_directories(root) for root in roots]
        if scope == "generation":
            labels = {r["id"]: r for r in self.store.inventory_candidates()}
        if scope == "training":
            labels = {r["id"]: r for r in (*self.training.list(), *self.training.list_groups())}
        if keys is not None:
            names = set(keys)
        elif scope in ("generation", "collection"):
            names = {path.name for path in entries[0]}
        elif scope == "training":
            names = ({path.name for path in entries[0]} |
                     {path.stem for path in entries[1] if path.suffix == ".json"} | set(labels))
        else:
            names = {scope.split("_")[0] + "-" + width + "s" for width in ("600", "3600")}
        return {name: labels.get(name, {}) for name in names if _id_ok(scope, name)}

    def _model_candidates(self, root, keys):
        known_jobs = {job["id"] for job in self.training.list()}
        failed = set()

        def visit_error(error):
            # An unreadable parent covers its former children, but siblings can
            # still be reconciled when the runs root itself is readable.
            if not error.filename or Path(error.filename) == root:
                raise error
            failed.add(Path(error.filename).relative_to(root).as_posix())

        names = set()
        if keys is None:
            if _is_dir(root):
                for directory, dirs, files in os.walk(root, onerror=visit_error):
                    folder = Path(directory)
                    allowed = []
                    for name in dirs:
                        child = folder / name
                        try:
                            if child.resolve() == child:
                                allowed.append(name)
                        except OSError:
                            failed.add(child.relative_to(root).as_posix())
                    dirs[:] = sorted(allowed)
                    if "config.json" in files and {"best.pt", "pretrain_selected.pt"}.intersection(files):
                        names.add(folder.relative_to(root).as_posix())
        else:
            _directories(root)
            names.update(keys)
        if failed:
            with db.transaction(self.path, write=False) as conn:
                known = [r[0] for r in conn.execute(
                    "SELECT DISTINCT owner FROM inventory_observations WHERE scope='stage9_model'")]
            names.update(key for key in known if any(key == p or key.startswith(p + "/") for p in failed))
        candidates = {}
        for key in names:
            if not _id_ok("stage9_model", key):
                continue
            if key.startswith("web_stage9/") and key.removeprefix("web_stage9/") in known_jobs:
                candidates[key] = {"excluded": True}
            elif any(key == prefix or key.startswith(prefix + "/") for prefix in failed):
                candidates[key] = {"status": "read_failed"}
            else:
                candidates[key] = {}
        return candidates

    def _scan_reader(self, scope, key):
        from contextlib import nullcontext
        from ..collections import collection_lease

        if scope == "collection":
            return collection_lease(self.store, key)
        if scope == "generation" and hasattr(self.store, "_records"):
            with self.store._lock:
                indexed = key in self.store._records
            if indexed:
                return self.store.read_record(key)
        return nullcontext()

    def original_copies(self, scope, key):
        from . import original_assets

        with db.transaction(self.path, write=False) as conn:
            original = conn.execute("SELECT batch_id FROM original_copy_sources WHERE scope=? AND local_id=?",
                                    (scope, key)).fetchone()
        if not original:
            return []
        try:
            return ([original_assets.scan_run(self, key)] if scope == "generation"
                    else original_assets.scan_collection(self, key, original["batch_id"]))
        except (OSError, KeyError, TypeError, ValueError):
            return [dict(kind="original_copy", local_id=key, display_name=key, status="READY",
                         reason="source_mismatch", asset=None, usable_for_training=False)]

    def _present(self, scope, key, labels):
        if scope in {"generation", "collection"} and hasattr(self.store, "deleting_runs"):
            with self.store._lock:
                excluded = self.store.deleting_runs if scope == "generation" else self.store.deleting_versions
                if key in excluded:
                    return False
        if scope == "job_input" and key not in labels:
            return False
        metadata = labels.get(key, {})
        if metadata.get("excluded"):
            return False
        if metadata.get("status") == "read_failed":
            raise PermissionError
        if scope == "stage9_model":
            folder = self.layout.runs / key
            self._key(folder)
            if key.startswith("web_stage9/") and not _is_file(folder / "web_result.json"):
                return False
            if not any(_is_file(folder / n) for n in ("best.pt", "pretrain_selected.pt")):
                return False
        anchors = self._anchors(scope, key, labels)
        for path in anchors:
            self._key(path)
            try:
                mode = path.stat().st_mode
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(mode):
                raise ValueError("invalid_record")
            return True
        return False

    def shares(self):
        selection = self._selection()
        with db.transaction(self.path, write=False) as conn:
            current = {(r[0], r[1]): json.loads(r[2])
                       for r in conn.execute("SELECT scope,owner,item FROM inventory_observations "
                                             "WHERE owner=local_id")}
        rows = []
        for scope in SHARE_SCOPES:
            try:
                candidates = self._discover(scope)
            except (OSError, ValueError):
                continue
            for key, metadata in sorted(candidates.items()):
                try:
                    if not self._present(scope, key, candidates):
                        continue
                except (OSError, ValueError):
                    metadata = {"status": "read_failed"}
                saved = current.get((scope, key), {})
                rows.append(_public_metadata({"scope": scope, "local_id": key,
                             "display_name": saved.get("display_name") or metadata.get("name") or key,
                             "status": metadata.get("status") or saved.get("status") or "available"}))
        return {"selected": [{"scope": s, "local_id": key or None, "enabled": value}
                             for (s, key), value in selection.items()], "candidates": rows}

    def set_shares(self, body):
        if not isinstance(body, dict) or set(body) != {"selected"} or not isinstance(body["selected"], list):
            raise ClusterError("invalid_request")
        values = {}
        for row in body["selected"]:
            if not isinstance(row, dict) or not {"scope"} <= row.keys() <= {"scope", "local_id", "enabled"}:
                raise ClusterError("invalid_request")
            scope, key, enabled = row.get("scope"), row.get("local_id"), row.get("enabled", True)
            if (scope not in SHARE_SCOPES or type(enabled) is not bool
                    or key is not None and not _id_ok(scope, key) or (scope, key or "") in values):
                raise ClusterError("invalid_request")
            values[(scope, key or "")] = enabled
        with db.transaction(self.path) as conn:
            conn.execute("DELETE FROM inventory_shares")
            conn.executemany("INSERT INTO inventory_shares VALUES (?,?,?)",
                             [(s, key, int(v)) for (s, key), v in values.items()])
            # Withdraw immediately, even if hashing is blocked on another item.
            touched = set()
            for row in conn.execute("SELECT scope,owner,kind,local_id FROM inventory_observations").fetchall():
                scope, owner, kind, key = tuple(row)
                if (not self._enabled(values, scope, owner)
                        or (scope == "training" and not values.get((scope, key), True))):
                    touched.add((kind, key))
                    conn.execute("DELETE FROM inventory_observations WHERE scope=? AND owner=? AND kind=? AND local_id=?",
                                 tuple(row))
            self._materialize(conn, touched)
        self.rescan()
        return {"saved": True}

    def status(self):
        with db.transaction(self.path, write=False) as conn:
            row = dict(conn.execute("SELECT * FROM inventory_state").fetchone())
            scopes = [dict(r) for r in conn.execute("SELECT * FROM inventory_scopes ORDER BY scope")]
        row.pop("id")
        with self.cond:
            pending = len(self.dirty) + self.scan_pending + int(self.full > self.completed and self.active is None)
            hashing = []
            if self.hashing is not None and self.active is not None:
                kind, key = self.hashing
                hashing.append({"scope": self.active[0], "kind": kind, "local_id": key,
                                "status": "hashing", "asset_id": None})
            return {**row, "scopes": scopes, "hash_pending": pending, "hash_active": len(hashing),
                    "hashing": hashing,
                    "file_hashes": self.file_hashes, "model_validations": self.model_validations,
                    "sync_error": self.sync_error}

    def _materialize(self, conn, keys, scanned=None):
        now = int(self.clock())
        for kind, key in sorted(keys):
            old = conn.execute("SELECT * FROM inventory_items WHERE kind=? AND local_id=?", (kind, key)).fetchone()
            previous = json.loads(old["item"]) if old and old["item"] else None
            candidates = conn.execute("SELECT item FROM inventory_observations WHERE kind=? AND local_id=? "
                                      "ORDER BY (owner=local_id) DESC,scope,owner", (kind, key)).fetchall()
            if candidates:
                observations = [json.loads(r[0]) for r in candidates]
                # Every owner points at the same local alias. Retain its latest actual
                # scan across share changes; owner order defines only scope and via.
                primary = observations[0]
                latest = (scanned or {}).get((kind, key))
                item = dict(latest or previous or primary)
                agnostic = {"revision", "verified_at", "last_success_at"}
                if item["availability"] == "read_failed" and previous:
                    item = {**previous, "availability": "read_failed", "error": item["error"]}
                item["scope"] = primary["scope"]
                item.pop("via", None)
                if "via" in primary:
                    item["via"] = primary["via"]
                item["scopes"] = sorted({r["scope"] for r in observations})
                if previous and {k: v for k, v in previous.items() if k not in agnostic} == {
                        k: v for k, v in item.items() if k not in agnostic}:
                    continue
                asset_id = (item.get("asset") or {}).get("asset_id")
                revision = old["revision"] if old else 1
                if old and asset_id != old["last_asset_id"]:
                    revision += 1
                retained_bundle = kind == "collection" and asset_id and any(
                    m["status"] == "read_failed" for m in item.get("members", ()))
                verified = item["availability"] == "confirmed" and not retained_bundle
                item.update(revision=revision,
                            verified_at=(now if asset_id else None) if verified else (previous or {}).get("verified_at"),
                            last_success_at=now if verified else (previous or {}).get("last_success_at"))
                conn.execute("INSERT OR REPLACE INTO inventory_items VALUES(?,?,?,?,?)",
                             (kind, key, revision, asset_id, _dump(item)))
                event = {"op": "upsert", "item": item}
            else:
                if previous is None:
                    continue
                conn.execute("UPDATE inventory_items SET item=NULL WHERE kind=? AND local_id=?", (kind, key))
                event = {"op": "delete", "kind": kind, "local_id": key}
            seq = conn.execute("UPDATE inventory_state SET seq=seq+1 RETURNING seq").fetchone()[0]
            conn.execute("INSERT INTO inventory_events VALUES(?,?)", (seq, _dump({"seq": seq, **event})))

    def _replace_owner(self, scope, owner, rows, *, failed=False):
        with db.transaction(self.path) as conn:
            # Sharing may have been changed while files were open.
            selection = {(r["scope"], r["local_id"]): bool(r["enabled"])
                         for r in conn.execute("SELECT * FROM inventory_shares")}
            if not self._enabled(selection, scope, owner):
                return
            old = conn.execute("SELECT kind,local_id,item FROM inventory_observations WHERE scope=? AND owner=?",
                               (scope, owner)).fetchall()
            prior = {(r["kind"], r["local_id"]): json.loads(r["item"]) for r in old}
            if failed:
                rows = [{**r, "availability": "read_failed", "error": "read_failed"} for r in prior.values()]
                if not rows:
                    kind = {"job_input": "trajectory", "project_dataset": "dataset", "sample_dataset": "dataset", "stage9_model": "training"}.get(scope, scope)
                    rows = [{"kind": kind, "local_id": owner, "availability": "read_failed"}]
            touched = set(prior)
            scanned = {}
            conn.execute("DELETE FROM inventory_observations WHERE scope=? AND owner=?", (scope, owner))
            # A capability change may have arrived while this owner was being read.
            if any(item["kind"] == "evaluation" for item in rows):
                state = self.agent.store._read(conn)
                if type(state.get("evaluation_version")) is not int or state["evaluation_version"] != 1:
                    rows = [item for item in rows if item["kind"] != "evaluation"]
            for item in rows:
                kind, key = item["kind"], item["local_id"]
                touched.add((kind, key))
                if item.get("availability") == "absent" or (scope == "training" and not selection.get((scope, key), True)):
                    continue
                record = {"display_name": key, "status": "unknown", "reason": None, "asset": None,
                          "usable_for_training": False, "restrictions": [], "error": None,
                          "availability": "confirmed", **_public_metadata(item), "scope": scope}
                if record["availability"] == "read_failed":
                    record = {**record, **prior.get((kind, key), {}), "availability": "read_failed", "error": "read_failed"}
                record = _bounded_item(record)
                conn.execute("INSERT OR REPLACE INTO inventory_observations VALUES(?,?,?,?,?)",
                             (scope, owner, kind, key, _dump(record)))
                scanned[(kind, key)] = record
            self._materialize(conn, touched, scanned)

    def scan(self, changes=None):
        from ..collections import CollectionConflictError
        from .artifacts import scan_item

        with self.scan_lock:
            selection = self._selection()
            for scope in SCOPES:
                selected = {key for (s, key), v in selection.items() if s == scope and v}
                if scope == "job_input":
                    selected = {""}
                if not selected:
                    with db.transaction(self.path) as conn:
                        conn.execute("DELETE FROM inventory_scopes WHERE scope=?", (scope,))
                    continue
                keys = None if "" in selected else selected
                if changes is not None:
                    keys = {key for s, key in changes if s == scope and self._enabled(selection, scope, key)}
                    if not keys:
                        continue
                try:
                    candidates = self._discover(scope, keys)
                except (OSError, ValueError):
                    self._scope_result(scope, "read_failed")
                    continue
                with db.transaction(self.path, write=False) as conn:
                    previous = {r[0] for r in conn.execute("SELECT DISTINCT owner FROM inventory_observations WHERE scope=?",
                                                            (scope,))}
                requested = set(candidates) | (previous if keys is None else previous & keys)
                owners = sorted(owner for owner in requested if self._enabled(selection, scope, owner))
                for index, owner in enumerate(owners):
                    if self.stop.is_set():
                        raise ScanStopped
                    with self.cond:
                        self.active = (scope, owner)
                        self.hash_alias = None
                        self.scan_pending = len(owners) - index - 1
                    try:
                        if not self._present(scope, owner, candidates):
                            self._replace_owner(scope, owner, [])
                        else:
                            with self._scan_reader(scope, owner):
                                rows = list(scan_item(self, scope, owner))
                                if scope == "job_input":
                                    with db.transaction(self.path, write=False) as conn:
                                        pinned = conn.execute("SELECT 1 FROM job_inputs WHERE local_id=? AND asset_id=?",
                                                              (owner, rows[0]["asset"]["asset_id"])).fetchone()
                                    if not pinned:
                                        raise ValueError("input_changed")
                                self._replace_owner(scope, owner, rows)
                    except ChangedDuringScan:
                        self.enqueue(scope, owner)
                    except (FileNotFoundError, KeyError, CollectionConflictError):
                        # A missing required file inside an existing record is never a record deletion.
                        try:
                            present = self._present(scope, owner, candidates)
                        except (OSError, ValueError):
                            present = True
                        self._replace_owner(scope, owner, [], failed=present)
                    except (OSError, ValueError, IndexError, TypeError, AttributeError):
                        self._replace_owner(scope, owner, [], failed=True)
                    finally:
                        with self.cond:
                            self.active = None
                            self.hash_alias = None
                if changes is None:
                    self._scope_result(scope, "confirmed")
            if changes is None:
                with db.transaction(self.path) as conn:
                    conn.execute("UPDATE inventory_state SET last_scan=?", (int(self.clock()),))

    def _scope_result(self, scope, status):
        with db.transaction(self.path) as conn:
            conn.execute("INSERT OR REPLACE INTO inventory_scopes VALUES(?,?,?)",
                         (scope, status, "read_failed" if status == "read_failed" else None))

    def _worker(self):
        due = time.monotonic()
        while not self.stop.is_set():
            with self.cond:
                if not self.dirty and self.full == self.completed:
                    remaining = due - time.monotonic()
                    if remaining > 0:
                        self.cond.wait(remaining)
                        continue
                full = self.full
                whole = self.completed < full or time.monotonic() >= due
                changes = self.dirty
                self.dirty = set()
            try:
                self.scan(None if whole else changes)
            except ScanStopped:
                return
            except Exception:
                # One malformed historical record must not kill the periodic scanner.
                with self.cond:
                    self.sync_error = "scan_failed"
                    self.cond.wait(1)
                continue
            with self.cond:
                if whole:
                    self.completed = full
                    due = time.monotonic() + self.interval
                self.cond.notify_all()

    def snapshot(self):
        with db.transaction(self.path, write=False) as conn:
            state = conn.execute("SELECT epoch,seq FROM inventory_state").fetchone()
            rows = [json.loads(r[0]) for r in conn.execute(
                "SELECT item FROM inventory_items WHERE item IS NOT NULL ORDER BY kind,local_id")]
            scopes = [dict(r) for r in conn.execute("SELECT * FROM inventory_scopes ORDER BY scope")]
            return dict(state), rows, scopes

    @staticmethod
    def _pages(envelope, field, values):
        # Match transport.request's compact UTF-8 wire size.
        # Use the largest page index in the envelope before splitting.
        base = len(_dump({**envelope, field: []}).encode())
        size, batch = base, []
        for item in values:
            if field == "items":
                item = _bounded_item(item)
            elif item["op"] == "upsert":
                item = {**item, "item": _bounded_item(item["item"])}
            needed = len(_dump(item).encode())
            if batch and size + needed + 1 > MAX_BODY:
                yield batch
                size, batch = base, []
            size += needed + int(bool(batch))
            batch.append(item)
        if batch:
            yield batch

    def _ack(self, cursor, epoch):
        if (not isinstance(cursor, dict) or cursor.get("epoch") != epoch or
                type(cursor.get("seq")) is not int or cursor["seq"] < 0):
            raise ClusterError("invalid_response", 502)
        with db.transaction(self.path) as conn:
            row = conn.execute("UPDATE inventory_state SET acked_seq=? WHERE epoch=? AND seq>=?",
                               (cursor["seq"], epoch, cursor["seq"]))
            if row.rowcount != 1:
                raise ClusterError("inventory_resync", 409)
        return cursor

    def _post_snapshot(self, post):
        state, items, scopes = self.snapshot()
        envelope = {"protocol_version": 1, "epoch": state["epoch"], "snapshot_id": uuid.uuid4().hex,
                    "start_seq": state["seq"]}
        start = {**envelope, "mode": "snapshot"}
        pages = 0
        for i, batch in enumerate(self._pages({**start, "page": len(items)}, "items", items)):
            if self.stop.is_set():
                raise ScanStopped
            post({**start, "page": i, "items": batch})
            pages += 1
        result = post({**envelope, "mode": "snapshot_end", "count": len(items), "pages": pages, "scopes": scopes})
        cursor = self._ack(result.get("cursor"), state["epoch"])
        with db.transaction(self.path) as conn:
            conn.execute("UPDATE inventory_state SET last_snapshot=?", (int(self.clock()),))
        return cursor

    def _post_deltas(self, post, cursor):
        start = {"protocol_version": 1, "epoch": cursor["epoch"], "mode": "delta"}
        # Bound the live read; changes committed after it are sent on the next heartbeat.
        with db.transaction(self.path, write=False) as conn:
            events = [json.loads(r[0]) for r in conn.execute(
                "SELECT body FROM inventory_events WHERE seq>? ORDER BY seq", (cursor["seq"],))]
        for batch in self._pages(start, "events", events):
            if self.stop.is_set():
                raise ScanStopped
            reply = post({**start, "events": batch})
            cursor = self._ack(reply.get("cursor"), cursor["epoch"])
            if cursor["seq"] < batch[-1]["seq"]:
                raise ClusterError("invalid_response", 502)
        return cursor

    def synchronize(self, cursor, post):
        """Called by a single sender; HTTP runs outside all inventory and scan locks."""
        with db.transaction(self.path, write=False) as conn:
            state = conn.execute("SELECT epoch,seq FROM inventory_state").fetchone()
        mismatch = (cursor is None or cursor["epoch"] != state["epoch"] or cursor["seq"] > state["seq"])
        with self.cond:
            version = self.want_snapshot
            redo = self.snapshot_version < version
        if mismatch and self.reset_for is None:
            # Rotate once for this recovery, including retries after transport failure.
            with db.transaction(self.path) as conn:
                conn.execute("UPDATE inventory_state SET epoch=?,acked_seq=0", (uuid.uuid4().hex,))
            self.reset_for = True
            self.rescan()
            return None
        with self.cond:
            if self.completed < version:
                return None
        if mismatch or redo:
            cursor = self._post_snapshot(post)
            self.reset_for = None
            with self.cond:
                self.snapshot_version = version
        return self._post_deltas(post, cursor)

    def _sender(self):
        seen = -1
        while not self.stop.is_set():
            with self.cond:
                self.cond.wait_for(lambda: self.stop.is_set() or (self.can_serve and (
                    self.network_version != seen or self.snapshot_version < self.want_snapshot <= self.completed)))
                if self.stop.is_set():
                    return
                cursor = self.remote
                seen = self.network_version
            try:
                self.synchronize(cursor, self._send_body)
                with self.cond:
                    self.sync_error = None
            except ScanStopped:
                return
            except Exception as exc:
                reason = exc.reason if isinstance(exc, ClusterError) else "inventory_sync_failed"
                if reason == "inventory_resync":
                    self.rescan()
                with self.cond:
                    self.sync_error = reason
                    # Bound retries on permissions, a malformed page or a disconnected peer.
                    self.cond.wait_for(lambda: self.stop.is_set() or self.network_version != seen, 1)

    def _send_body(self, body):
        reply = self.agent.relay("/v1/inventory", body)
        if body["mode"] != "snapshot" and reply.get("cursor") is not None:
            with self.cond:
                # A heartbeat already on the wire can still report the previous cursor.
                self.ack_version += 1
                self.remote = reply["cursor"]
        return reply
