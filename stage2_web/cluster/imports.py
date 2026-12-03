"""Bring a shared collection or trained model from another node into this PC's own lists.

An experiment runs on this PC and reads local collections and training runs. Importing fetches
the verified files into the cache and adds a local entry for them:

- a collection becomes a local collection version whose members are the cached datasets, and
  it stays pinned in the cache so trimming keeps its files;
- a trained model is copied into runs/cluster/<asset>, where the model lists find it.
"""
import shutil
import time
from uuid import NAMESPACE_URL, uuid4, uuid5

from . import artifacts, db
from .errors import ClusterError


SCHEMA = """
CREATE TABLE cluster_imports(asset_id TEXT PRIMARY KEY, kind TEXT NOT NULL, request_id TEXT,
    local_id TEXT, created_at REAL NOT NULL);
"""
KINDS = ("collection", "training_result")
_SUFFIX = " · 가져옴"


def local_collection_id(asset_id):
    return uuid5(NAMESPACE_URL, "orbit-studio-import:" + asset_id).hex


def local_run_id(asset_id):
    return "cluster/" + asset_id[:32]


def _row(runtime, asset_id):
    with db.transaction(runtime.agent.store.path, write=False) as conn:
        row = conn.execute("SELECT * FROM cluster_imports WHERE asset_id=?", (asset_id,)).fetchone()
    return dict(row) if row else None


def _save(runtime, asset_id, kind, **fields):
    with db.transaction(runtime.agent.store.path) as conn:
        conn.execute("INSERT OR IGNORE INTO cluster_imports(asset_id,kind,created_at) VALUES(?,?,?)",
                     (asset_id, kind, time.time()))
        for key, value in fields.items():
            conn.execute(f"UPDATE cluster_imports SET {key}=? WHERE asset_id=?", (value, asset_id))


def _collection(runtime, asset_id, root, info, dependencies):
    from srcs.configs.paths import layout_for
    from srcs.datasets.collection_store import read_version
    from ..runs import write_json
    from .cache_validation import collection_document

    origin = info.get("origin", {}).get("local_id")
    doc = collection_document(root, origin)
    local = local_collection_id(asset_id)
    try:
        return read_version(layout_for(runtime.store), local)["id"]
    except (FileNotFoundError, ValueError):
        pass
    # The list pages sort and show these fields for every collection; check them before writing.
    if not (isinstance(doc.get("name"), str) and 0 < len(doc["name"]) <= 100 and type(doc.get("version")) is int
            and isinstance(doc.get("created_at"), str) and len(doc["created_at"]) <= 64
            and isinstance(doc.get("counts"), dict) and isinstance(doc.get("members"), list)
            and isinstance(doc.get("groups"), list) and isinstance(doc.get("assignments"), dict)
            and all(isinstance(m, dict) and m.get("id") in dependencies for m in doc["members"])):
        raise ValueError("공유된 묶음 기록의 형식을 확인할 수 없습니다.")
    # Members point at the cached datasets, as a remote collection does for training.
    ids = {m["id"]: "asset:" + dependencies[m["id"]] for m in doc["members"]}
    imported = {**doc, "id": local, "name": doc["name"][:100 - len(_SUFFIX)] + _SUFFIX,
                "members": [dict(m, id=ids[m["id"]]) for m in doc["members"]],
                "groups": [dict(g, dataset_ids=[ids[k] for k in g["dataset_ids"]]) for g in doc["groups"]],
                "assignments": {ids[k]: split for k, split in doc["assignments"].items()},
                "source_asset_id": asset_id}
    folder = layout_for(runtime.store).collections / local
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "manifest.json", imported)
    from ..runs import inventory_changed
    inventory_changed(runtime.store, "collection", local)
    return local


def _model(asset_id, root, info):
    from ..jobs import _publish_output
    from ..stage9_checkpoints import get_stage9_run, inspect_checkpoint, runs_root

    origin = info["origin"]
    identifier = local_run_id(asset_id)
    target = runs_root() / identifier
    if not target.is_dir():
        inspect_checkpoint(root, identifier=origin["run_id"], web=origin["web"], expected_sha256=origin["sha256"])
        target.parent.mkdir(parents=True, exist_ok=True)
        staged = target.with_name(f".{target.name}-{uuid4().hex}")
        try:
            shutil.copytree(root, staged)
            try:
                _publish_output(staged, target)
            except FileExistsError:
                pass  # A concurrent import of the same model finished first; it is checked below.
        finally:
            shutil.rmtree(staged, ignore_errors=True)
    # The copy must read back as the same model.
    get_stage9_run(identifier, origin["sha256"], recover_width=False)
    return identifier


def bring(runtime, body):
    """Import an asset, asking for its transfer first when this PC does not have it yet.

    A failed transfer is reported, and asked for again only with retry=true.
    """
    if (not isinstance(body, dict) or not {"asset_id", "kind"} <= set(body) <= {"asset_id", "kind", "retry"}
            or body["kind"] not in KINDS or type(body.get("retry", False)) is not bool):
        raise ClusterError("invalid_request")
    asset_id, kind = body["asset_id"], body["kind"]
    if not artifacts.is_digest(asset_id):
        raise ClusterError("invalid_request")
    if runtime.cache is None or runtime.transfers is None:
        raise ClusterError("cluster_unavailable", 503)
    row = _row(runtime, asset_id)
    if row and row["kind"] != kind:
        raise ClusterError("invalid_request")
    retry = body.get("retry", False)
    for _ in range(2):
        try:
            # Members are checked in one query: leasing each one takes tens of milliseconds.
            with runtime.cache.lease(asset_id, kind, members=False) as (root, info, dependencies):
                if info["source"] == "cluster_origin":
                    # This PC published it; its own entry is already in the lists.
                    return {"state": "local", "kind": kind, "local_id": info["id"]}
                if kind == "collection" and runtime.cache.verified(dependencies.values()) != set(dependencies.values()):
                    raise FileNotFoundError
                # Recorded first, so the files stay pinned from here on.
                _save(runtime, asset_id, kind)
                local = (_collection(runtime, asset_id, root, info, dependencies) if kind == "collection"
                         else _model(asset_id, root, info))
        except FileNotFoundError:
            pass
        except (ValueError, OSError, KeyError) as exc:
            from .artifact_scanners import _public_error
            error = ClusterError("import_failed", 409)
            message = _public_error(str(exc))
            if message and message != "local_error":
                error.args = (message,)
            raise error from None
        else:
            _save(runtime, asset_id, kind, local_id=local)
            return {"state": "imported", "kind": kind, "local_id": local}
        transfer = None
        if row and row["request_id"]:
            try:
                transfer = runtime.transfers.get_request(row["request_id"])
            except ClusterError:
                transfer = None
        if transfer is not None and transfer["state"] == "failed" and not retry:
            return {"state": "failed", "kind": kind, "reason": transfer.get("reason")}
        # A finished transfer whose files are gone (removed or found invalid) is fetched again.
        if transfer is None or transfer["state"] in ("failed", "verified", "local"):
            request = runtime.transfers.request(asset_id)
            _save(runtime, asset_id, kind, request_id=request)
            row = _row(runtime, asset_id)
            transfer = runtime.transfers.get_request(request)
            retry = False
        if transfer["state"] not in ("verified", "local"):
            with db.transaction(runtime.agent.store.path, write=False) as conn:
                received, total = conn.execute(
                    """SELECT COALESCE(SUM(a.received_bytes),0),COALESCE(SUM(a.total_bytes),0) FROM transfer_assets a
                       WHERE a.asset_id IN (SELECT asset_id FROM transfer_members WHERE request_id=?)""",
                    (row["request_id"],)).fetchone()
            return {"state": "transferring", "kind": kind, "reason": transfer.get("reason"),
                    "transfer_state": transfer["state"], "received_bytes": received, "total_bytes": total}
    raise ClusterError("import_pending", 409)


def listing(runtime):
    with db.transaction(runtime.agent.store.path, write=False) as conn:
        return {"imports": [dict(r) for r in conn.execute(
            "SELECT asset_id,kind,local_id,created_at FROM cluster_imports ORDER BY created_at DESC")]}


def remove(runtime, body):
    """Take an imported collection off this PC's list and let cache trimming reclaim its files.

    A copied model stays in runs/cluster; only its import record goes.
    """
    if not isinstance(body, dict) or set(body) != {"asset_id"} or not artifacts.is_digest(body["asset_id"]):
        raise ClusterError("invalid_request")
    row = _row(runtime, body["asset_id"])
    if row is None:
        raise ClusterError("unknown_asset", 404)
    if row["kind"] == "collection" and row["local_id"]:
        from srcs.configs.paths import layout_for
        folder = layout_for(runtime.store).collections / row["local_id"]
        if folder.parent.name == "collections" and (folder / "manifest.json").is_file():
            shutil.rmtree(folder)
            from ..runs import inventory_changed
            inventory_changed(runtime.store, "collection", row["local_id"])
    with db.transaction(runtime.agent.store.path) as conn:
        conn.execute("DELETE FROM cluster_imports WHERE asset_id=?", (body["asset_id"],))
    return {"asset_id": body["asset_id"], "state": "removed"}
