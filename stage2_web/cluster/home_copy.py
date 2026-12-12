"""Register a verified node dataset in the generation store under its original identifier."""
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import threading
from urllib.parse import urlencode

from . import artifacts, db
from .cache_validation import MAX_MANIFEST, check_limits, collection_document, confined, file_digest, tree_files, verify_tree
from .errors import ClusterError, MESSAGES


SCHEMA = """
CREATE TABLE original_copy_sources(scope TEXT NOT NULL,local_id TEXT NOT NULL,batch_id TEXT,
    PRIMARY KEY(scope,local_id));
CREATE TABLE home_copy_choices(request_id TEXT PRIMARY KEY REFERENCES submissions, requested INTEGER NOT NULL);
CREATE TABLE home_copies(job_id TEXT PRIMARY KEY, state TEXT NOT NULL, asset_id TEXT, transfer_id TEXT,
    metadata TEXT, detail TEXT, received_bytes INTEGER NOT NULL DEFAULT 0, total_bytes INTEGER NOT NULL DEFAULT 0);
"""
COLLISION = "같은 이름의 다른 묶음이 이 PC에 있습니다"
RUN_COLLISION = "같은 ID의 다른 실행이 이 PC에 있습니다."
MISMATCH = "원본 노드에 기록된 데이터 지문과 받은 파일이 다릅니다."


def eligible(job):
    params = (job.get("spec") or job).get("params")
    return job.get("kind") in ("generate", "generate_batch") or (
        job.get("kind") == "collection" and isinstance(params, dict) and params.get("action") == "create")


def _asset(job):
    result = job.get("result") or {}
    key = (result.get("assets") or {}).get("original_copy")
    return key if eligible(job) and job["status"] == "succeeded" and artifacts.is_digest(key) else None


def _status(runtime, job_id):
    with db.transaction(runtime.agent.store.path, write=False) as conn:
        chosen = conn.execute("""SELECT requested FROM home_copy_choices JOIN submissions USING(request_id)
            WHERE job_id=?""", (job_id,)).fetchone()
        row = conn.execute("SELECT * FROM home_copies WHERE job_id=?", (job_id,)).fetchone()
        result = dict(requested=bool(chosen and chosen[0]), state="idle", received_bytes=0, total_bytes=0)
        if row:
            result.update({k: row[k] for k in ("state", "received_bytes", "total_bytes", "detail")})
            if row["transfer_id"] and row["state"] == "transferring":
                progress = conn.execute("""SELECT SUM(a.received_bytes),SUM(a.total_bytes) FROM transfer_assets a
                    JOIN transfer_members m USING(asset_id) WHERE m.request_id=?""", (row["transfer_id"],)).fetchone()
                result.update(received_bytes=progress[0] or 0, total_bytes=progress[1] or 0)
            elif row["state"] == "transferring" and row["metadata"]:
                progress = conn.execute("""SELECT SUM(a.received_bytes),SUM(a.total_bytes) FROM transfer_assets a
                    WHERE a.asset_id IN (SELECT key FROM json_each(?,'$.member_requests'))""",
                    (row["metadata"],)).fetchone()
                result["received_bytes"] += progress[0] or 0
                result["total_bytes"] += progress[1] or 0
        return result


def annotate(runtime, job):
    if eligible(job):
        job["home_copy"] = _status(runtime, job["job_id"])
    return job


def start(runtime, job_id):
    job = runtime.agent.relay("/v1/jobs/" + job_id)
    if not _asset(job):
        raise ClusterError("result_unavailable", 409)
    with db.transaction(runtime.agent.store.path) as conn:
        # A completed request may be repeated after deleting the imported data. Recheck local files.
        conn.execute("""INSERT INTO home_copies(job_id,state) VALUES(?,'pending')
            ON CONFLICT(job_id) DO UPDATE SET state='pending',transfer_id=NULL,detail=NULL,
            metadata=json_remove(metadata,'$.member_requests'),received_bytes=0,total_bytes=0 WHERE state IN ('failed','complete')""", (job_id,))
    runtime.wake.set()
    return _status(runtime, job_id)


def _update(runtime, job_id, **fields):
    with db.transaction(runtime.agent.store.path) as conn:
        conn.execute("UPDATE home_copies SET " + ",".join(k + "=?" for k in fields) + " WHERE job_id=?",
                     (*fields.values(), job_id))


def _metadata(runtime, job, asset_id):
    node = job["target_node_id"]
    query = urlencode(dict(kind="original_copy", origin=node, asset=asset_id, limit=1))
    match = next((a for a in runtime.agent.relay("/v1/catalog?" + query)["assets"]
                  if a["asset_id"] == asset_id and a["kind"] == "original_copy"), None)
    if not match:
        return None
    batch = job["kind"] == "generate_batch"
    result = job["result"]
    local_id = result.get("collection_id") if job["kind"] == "collection" else result.get("local_id")
    for alias in match["aliases"]:
        summary = alias.get("summary") or {}
        if alias["origin_node_id"] != node or alias["availability"] != "confirmed":
            continue
        if (summary.get("batch_id") if batch else alias["local_id"]) != local_id:
            continue
        if not artifacts.is_digest(summary.get("manifest_sha256")):
            continue
        if job["kind"] == "generate" and not artifacts.is_digest(summary.get("split_sha256")):
            continue
        return dict(local_id=alias["local_id"], name=alias["display_name"], node=node, schema=match["schema"],
                    dependencies=match["dependencies"], summary=summary)
    raise ClusterError("source_mismatch", 409)


def _target(base, key):
    from ..runs import IDENTIFIER
    if not isinstance(key, str) or not IDENTIFIER.fullmatch(key):
        raise ValueError("원본 식별자를 확인하세요.")
    path = base / key
    if path.resolve() != path:
        raise ValueError("저장 폴더 경로를 확인하세요.")
    return path


def _run_hashes(folder, expected):
    data = confined(folder, "data/stage3")
    return all(file_digest(confined(data, path)) == expected.get(field)
               for field, path in (("manifest_sha256", "manifest.json"), ("split_sha256", "split_lock.json")))


def _run_exists(store, key, expected):
    folder = _target(store.jobs, key)
    if not folder.exists():
        return False
    try:
        with store.read_record(key) as record:
            if record["status"] == "done" and _run_hashes(folder, expected):
                return True
    except (KeyError, FileNotFoundError):
        pass
    raise ValueError(RUN_COLLISION)


def _collection_exists(store, meta):
    folder = _target(store.layout.collections, meta["local_id"])
    if not folder.exists():
        return False
    path = confined(folder, "manifest.json")
    if not path.is_file() or file_digest(path) != meta["summary"]["manifest_sha256"]:
        raise ValueError(COLLISION)
    doc = collection_document(folder, meta["local_id"])
    if set(meta["dependencies"]) != {m["id"] for m in doc["members"]}:
        raise ValueError(MISMATCH)
    if not all(_run_exists(store, m["id"], m) for m in doc["members"]):
        return False
    batch = meta["summary"].get("batch_id")
    if batch:
        with store.batches.lock:
            record = store.batches.records.get(batch)
            return bool(record and record["collection_id"] == meta["local_id"])
    return True


def _copy_run(runtime, asset_id, source, target):
    """Copy only manifest entries; re-hash the staged bytes before publishing the job."""
    wire = runtime.cache._read_manifest(asset_id, runtime.cache.root_for("original_copy"))
    manifest = artifacts.read_asset_manifest(wire, expected_asset_id=asset_id)
    if manifest["schema"] != artifacts.ORIGINAL_RUN or tree_files(source) != {r["path"] for r in manifest["files"]}:
        raise ValueError(MISMATCH)
    target.mkdir()
    for row in manifest["files"]:
        dest = target / row["path"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(confined(source, row["path"]), dest)
        if file_digest(dest) != row["sha256"]:
            raise ValueError(MISMATCH)


def _batch_info(root, doc, metadata):
    from ..batches import _job_id
    from ..runs import read_json
    path = root / "batch.json"
    batch_id = metadata["summary"].get("batch_id")
    if not batch_id and not path.exists():
        return None
    batch = read_json(confined(root, "batch.json"))
    size = len(doc["members"])
    datetime.fromisoformat(batch["created_at"])
    if (batch.keys() & {"cluster", "deleting", "children"} or batch.get("publishing") or batch.get("error")
            or not isinstance(batch.get("name"), str) or "estimated_split_groups" not in batch["plan"]
            or type(batch["plan"].get("sensor_seed")) is not int
            or batch.get("id") != batch_id or batch_id != doc.get("source_batch_id")
            or batch.get("collection_id") != doc["id"] or batch["status"] != "done" or batch["active"] is not None
            or batch["failed"] or batch["redo"] or batch["next"] != size or batch["plan"]["total_runs"] != size
            or not 0 < batch["plan"]["replicas"] <= size or {m["id"] for m in doc["members"]} != {
                _job_id(batch, index) for index in range(size)}):
        raise ValueError("원본 배치 기록과 묶음이 다릅니다.")
    return batch


def _stage_run(runtime, staging, local_id, asset_id, member, node, batch_id):
    from ..runs import _scenario_metadata, read_json, write_json
    store = runtime.store
    if _run_exists(store, local_id, member):
        with store.read_record(local_id) as record:
            if batch_id and record.get("batch_id") not in (None, batch_id):
                raise ValueError(RUN_COLLISION)
            if batch_id and not record.get("batch_id"):
                return local_id, None, dict(record, batch_id=batch_id)
        return None
    with runtime.cache.lease(asset_id, "original_copy", members=False) as (root, _, deps):
        if deps:
            raise ValueError(MISMATCH)
        staged = staging / local_id
        _copy_run(runtime, asset_id, root, staged)
    if not _run_hashes(staged, member):
        raise ValueError(MISMATCH)
    cfg = read_json(staged / "configuration.json")
    req = read_json(staged / "request.json")
    record = dict(id=local_id, name=member.get("label") or req.get("name") or local_id,
                  created_at=datetime.now(timezone.utc).isoformat(), status="done", stage="done",
                  progress=100, imported_from=node, duration_s=cfg["duration_s"],
                  attitude_model=cfg["attitude"]["model"], orbit_source=req.get("orbit_source", cfg["orbit_source"]),
                  **_scenario_metadata(cfg))
    if batch_id:
        record["batch_id"] = batch_id
    write_json(staged / "job.json", record)
    return local_id, staged, record


def _runs(runtime, members, node, batch_id):
    from ..jobs import _publish_output
    from ..runs import inventory_changed, write_json
    store = runtime.store
    with TemporaryDirectory(prefix=".bringing-", dir=store.jobs) as temporary:
        checked = []
        for member, asset_id in members:
            result = _stage_run(runtime, Path(temporary), member["id"], asset_id, member, node, batch_id)
            if result:
                checked.append(result)
        with store._lock:
            for key, staged, record in checked:
                destination = store.jobs / key
                if staged is not None:
                    _publish_output(staged, destination)
                else:
                    write_json(destination / "job.json", record)
                store._records[key] = record
    for key, _, _ in checked:
        inventory_changed(store, "generation", key)


def _publish_manifest(folder, source, expected):
    from ..jobs import _publish_output
    folder.parent.mkdir(parents=True, exist_ok=True)
    # Local collection publication also reserves its version with an exclusive mkdir.
    try:
        folder.mkdir()
    except FileExistsError:
        if (not confined(folder, "manifest.json").is_file()
                or confined(folder, "manifest.json").read_bytes() != source.read_bytes()):
            raise ValueError(COLLISION) from None
        return
    try:
        with TemporaryDirectory(prefix=".bringing-", dir=folder.parent) as tmp:
            staged = Path(tmp) / "manifest.json"
            shutil.copyfile(source, staged)
            if file_digest(staged) != expected:
                raise ValueError(MISMATCH)
            _publish_output(staged, folder / "manifest.json")
    except BaseException:
        folder.rmdir()
        raise


def _register(runtime, meta, asset_id, *, documents=None):
    from ..jobs import _publish_output
    from ..runs import inventory_changed, write_json
    store = runtime.store
    source = nullcontext(documents) if documents else runtime.cache.lease(asset_id, "original_copy", members=False)
    with store.registration(), source as (root, _, deps):
        if deps != meta["dependencies"]:
            raise ValueError(MISMATCH)
        if meta["schema"] == artifacts.ORIGINAL_RUN:
            member = {**meta["summary"], "id": meta["local_id"], "label": meta["name"]}
            _runs(runtime, [(member, asset_id)], meta["node"], None)
            return
        if meta["schema"] != artifacts.ORIGINAL_COLLECTION:
            raise ValueError(MISMATCH)
        path = confined(root, "manifest.json")
        doc = collection_document(root, meta["local_id"])
        if file_digest(path) != meta["summary"]["manifest_sha256"] or {m["id"] for m in doc["members"]} != set(deps):
            raise ValueError(MISMATCH)
        if (not isinstance(doc.get("name"), str) or not doc["name"] or type(doc.get("version")) is not int
                or not isinstance(doc.get("counts"), dict) or not isinstance(doc.get("groups"), list)
                or not isinstance(doc.get("assignments"), dict) or not isinstance(doc.get("created_at"), str)):
            raise ValueError("원본 묶음 기록의 형식을 확인할 수 없습니다.")
        batch = _batch_info(root, doc, meta)
        folder = _target(store.layout.collections, doc["id"])
        batch_folder = _target(store.batches.folder, batch["id"]) if batch else None
        if folder.exists() and (not (folder / "manifest.json").is_file()
                                or confined(folder, "manifest.json").read_bytes() != path.read_bytes()):
            raise ValueError(COLLISION)
        if batch_folder and batch_folder.exists():
            with store.batches.lock:
                saved = store.batches.records.get(batch["id"])
            if not saved or {k: v for k, v in saved.items() if k != "cluster"} != batch:
                raise ValueError("같은 ID의 다른 배치가 이 PC에 있습니다.")
        _runs(runtime, ((m, deps[m["id"]]) for m in doc["members"]), meta["node"], batch and batch["id"])
        _publish_manifest(folder, path, meta["summary"]["manifest_sha256"])
        if batch and not batch_folder.exists():
            batch_folder.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".bringing-", dir=batch_folder.parent) as tmp:
                staged = Path(tmp) / batch["id"]
                staged.mkdir()
                write_json(staged / "batch.json", batch)
                with store.batches.lock:
                    _publish_output(staged, batch_folder)
                    store.batches.records[batch["id"]] = batch
        inventory_changed(store, "collection", doc["id"])
        store.jobs_changed.set()


def _document_plan(runtime, asset_id, meta):
    plan = runtime.transfers._plan(asset_id, [], [])
    root = plan[-1]
    runs = {p["asset_id"] for p in plan[:-1] if p.get("kind") == "original_copy"
            and p.get("schema") == artifacts.ORIGINAL_RUN and not p["dependencies"]}
    if (root.get("schema") != artifacts.ORIGINAL_COLLECTION or root["dependencies"] != meta["dependencies"]
            or runs != set(meta["dependencies"].values())):
        raise ClusterError("missing_dependency", 409)
    if root["state"] != "granted":
        raise ClusterError(root.get("reason") or "no_provider", 409)
    return root


def _document_folder(cache, job_id):
    from ..runs import IDENTIFIER
    if not IDENTIFIER.fullmatch(job_id):
        raise ClusterError("invalid_request")
    return cache._folder("partial/home-" + job_id, cache.root_for("original_copy"))


@contextmanager
def _documents(runtime, job_id, asset_id, meta):
    """Receive only the signed collection's own files, kept resumable in the configured cache."""
    from .transfer import record_bytes
    cache = runtime.cache
    stage = _document_folder(cache, job_id)
    if asset_id in cache.verified([asset_id]):
        with cache.lease(asset_id, "original_copy", members=False) as (root, _, _):
            wire = cache._read_manifest(asset_id, cache.root_for("original_copy"))
            yield root, artifacts.read_asset_manifest(wire, asset_id), stage if stage.is_dir() else None
        return
    stage.mkdir(exist_ok=True)
    root = confined(stage, "files")
    root.mkdir(exist_ok=True)
    item = None
    sidecar = confined(stage, "asset.json")
    if sidecar.is_file():
        if sidecar.stat().st_size > MAX_MANIFEST:
            raise ClusterError("limit_exceeded")
        wire = sidecar.read_bytes()
        manifest = artifacts.read_asset_manifest(wire, asset_id)
    else:
        item = _document_plan(runtime, asset_id, meta)
        wire, manifest = runtime.transfers._manifest(item)
    check_limits(manifest)
    if manifest["schema"] != artifacts.ORIGINAL_COLLECTION or manifest["dependencies"] != meta["dependencies"]:
        raise ValueError(MISMATCH)
    total = sum(row["bytes"] for row in manifest["files"])
    cache.reserve_space(stage.name, total + len(wire), "original_copy", local_copy=True)
    try:
        if not sidecar.is_file():
            temp = confined(stage, "asset.tmp")
            temp.write_bytes(wire)
            temp.replace(sidecar)
        done = 0
        _update(runtime, job_id, received_bytes=0, total_bytes=total)
        for index, spec in enumerate(manifest["files"]):
            path = confined(root, spec["path"])
            offset = path.stat().st_size if path.is_file() else 0
            if offset != spec["bytes"] or not path.is_file() or file_digest(path) != spec["sha256"]:
                if item is None:
                    item = _document_plan(runtime, asset_id, meta)
                if offset >= spec["bytes"]:
                    offset = 0
                def report(position, received):
                    record_bytes(runtime.agent.store.path, "received", "payload", item["provider"]["node_id"], asset_id, received)
                    _update(runtime, job_id, received_bytes=done + position)
                runtime.transfers._file(item, index, spec, path, offset, checkpoint=report)
            done += spec["bytes"]
        _update(runtime, job_id, received_bytes=done)
        yield root, manifest, stage
    except BaseException:
        cache.release_space(stage.name, local_copy=True)
        raise


def _confirm_reused(runtime, meta, members):
    """Bind local replacements to the producer's aliases for these immutable dependency IDs."""
    remaining = {m["id"]: m for m in members}
    if not remaining:
        return
    query = dict(kind="original_copy", origin=meta["node"], limit=200)
    if len(remaining) == 1:
        query["asset"] = meta["dependencies"][next(iter(remaining))]
    while remaining:
        page = runtime.agent.relay("/v1/catalog?" + urlencode(query))
        for asset in page["assets"]:
            if asset["schema"] != artifacts.ORIGINAL_RUN or asset["dependencies"]:
                continue
            for alias in asset["aliases"]:
                key = alias["local_id"]
                if (key in remaining and alias["origin_node_id"] == meta["node"] and alias["availability"] == "confirmed"
                        and asset["asset_id"] == meta["dependencies"][key] and all(artifacts.is_digest(remaining[key].get(k))
                        and alias["summary"].get(k) == remaining[key][k] for k in ("manifest_sha256", "split_sha256"))):
                    remaining.pop(key)
        if not page.get("next_cursor"):
            break
        query["cursor"] = page["next_cursor"]
    if remaining:
        raise ValueError("원본 노드의 멤버 사본과 manifest·분할 지문을 확인할 수 없습니다.")


def _mixed_collection(runtime, row, meta, asset_id):
    """Reuse existing run IDs by their dataset identities. Fetch other runs as ordinary verified assets."""
    job_id = row["job_id"]
    meta.setdefault("member_requests", {})
    _update(runtime, job_id, state="transferring", metadata=json.dumps(meta), detail=None)
    with runtime.store.registration(), _documents(runtime, job_id, asset_id, meta) as (root, manifest, stage):
        deps = meta["dependencies"]
        doc = collection_document(root, meta["local_id"])
        if (file_digest(confined(root, "manifest.json")) != meta["summary"]["manifest_sha256"]
                or manifest["dependencies"] != deps or len(doc["members"]) != len(deps)
                or {m["id"] for m in doc["members"]} != set(deps)):
            raise ValueError(MISMATCH)
        local, missing, unchecked = {}, set(), []
        for member in doc["members"]:
            key = member["id"]
            if _run_exists(runtime.store, key, member):
                local[deps[key]] = key
                if key not in meta.get("confirmed_members", ()):
                    unchecked.append(member)
            else:
                missing.add(deps[key])
        if unchecked:
            _confirm_reused(runtime, meta, unchecked)
            meta["confirmed_members"] = sorted(set(meta.get("confirmed_members", ())) | {m["id"] for m in unchecked})
            _update(runtime, job_id, metadata=json.dumps(meta))
        # No member requests are issued until all collisions and root identities have been checked.
        for aid in sorted(missing - runtime.cache.verified(missing)):
            request = meta["member_requests"].get(aid)
            if not request:
                request = runtime.transfers.request(aid)
                meta["member_requests"][aid] = request
                _update(runtime, job_id, metadata=json.dumps(meta))
            status = runtime.transfers.get_request(request)
            if status["state"] == "failed":
                raise ClusterError(status.get("reason") or "transfer_failed", 409)
            if status["state"] in ("verified", "local") and aid not in runtime.cache.verified([aid]):
                raise ClusterError("missing_dependency", 409)
        if missing - runtime.cache.verified(missing):
            return
        @contextmanager
        def member_files(aid, kind):
            if aid in local:
                key = local[aid]
                with runtime.store.read_record(key):
                    yield _target(runtime.store.jobs, key), {}, {}
            else:
                with runtime.cache.lease(aid, kind, members=False) as leased:
                    yield leased
        # Bind each member's actual manifest/protocol/split to the verified collection bytes.
        # Only ordinary, byte-complete run downloads enter the verified cache.
        verify_tree(root, manifest, member_files)
        _register(runtime, meta, asset_id, documents=(root, {}, deps))
        status = _status(runtime, job_id)
        _update(runtime, job_id, state="complete", received_bytes=status["received_bytes"], total_bytes=status["total_bytes"])
    if stage is not None:
        _clear_documents(runtime.cache, stage)


def _clear_documents(cache, stage):
    try:
        if stage.is_dir():
            shutil.rmtree(stage)
    finally:
        cache.release_space(stage.name, local_copy=True)


def _step(runtime, row):
    job_id = row["job_id"]
    if row["metadata"]:
        meta = json.loads(row["metadata"])
        asset_id = row["asset_id"]
    else:
        job = runtime.agent.relay("/v1/jobs/" + job_id)
        asset_id = _asset(job)
        if not asset_id:
            if job["status"] in ("succeeded", "failed", "cancelled"):
                reason = (job.get("result") or {}).get("original_copy_reason")
                _update(runtime, job_id, state="failed", detail=MESSAGES.get(reason, "가져올 원본 사본이 없습니다."))
            return
        meta = _metadata(runtime, job, asset_id)
        if meta is None:
            # The completion event can reach the coordinator before its inventory update.
            _update(runtime, job_id, detail="노드의 원본 사본 공유를 확인하는 중입니다.")
            return
        _update(runtime, job_id, asset_id=asset_id, metadata=json.dumps(meta), state="transferring", detail=None)
    if not row["transfer_id"]:
        with runtime.store.registration():
            present = (_run_exists(runtime.store, meta["local_id"], meta["summary"])
                       if meta["schema"] == artifacts.ORIGINAL_RUN else _collection_exists(runtime.store, meta))
        if present:
            if meta["schema"] == artifacts.ORIGINAL_COLLECTION:
                _clear_documents(runtime.cache, _document_folder(runtime.cache, job_id))
            _update(runtime, job_id, state="complete", received_bytes=0, total_bytes=0)
            return
        _update(runtime, job_id, state="transferring")
        if meta["schema"] == artifacts.ORIGINAL_COLLECTION and ("member_requests" in meta or
                any(_target(runtime.store.jobs, key).is_dir() for key in meta["dependencies"])):
            _mixed_collection(runtime, row, meta, asset_id)
            return
        transfer = runtime.transfers.request(asset_id)
        _update(runtime, job_id, transfer_id=transfer)
    else:
        transfer = row["transfer_id"]
    progress = runtime.transfers.get_request(transfer)
    if progress["state"] == "failed":
        raise ClusterError(progress.get("reason") or "transfer_failed", 409)
    if progress["state"] in ("verified", "local"):
        _register(runtime, meta, asset_id)
        status = _status(runtime, job_id)
        _update(runtime, job_id, state="complete", received_bytes=status["received_bytes"], total_bytes=status["total_bytes"])


def _work(runtime, rows):
    from .artifact_scanners import _public_error
    for row in rows:
        if runtime.stop.is_set():
            return
        try:
            _step(runtime, row)
        except Exception as exc:
            # Coordinator reconnects and interrupted HTTP bodies keep their durable transfer journal.
            if isinstance(exc, ClusterError) and exc.reason in ("coordinator_unreachable", "coordinator_reconnecting"):
                continue
            error = MESSAGES.get(getattr(exc, "reason", None)) or _public_error(str(exc))
            status = _status(runtime, row["job_id"])
            _update(runtime, row["job_id"], state="failed", detail=error if error and error != "local_error"
                    else "원본 사본을 등록할 수 없습니다.", received_bytes=status["received_bytes"],
                    total_bytes=status["total_bytes"])


def schedule(runtime):
    """One worker per app; disk registration must never delay the heartbeat or claim loop."""
    if runtime.copy_thread is not None and runtime.copy_thread.is_alive():
        return
    with db.transaction(runtime.agent.store.path, write=False) as conn:
        rows = conn.execute("SELECT * FROM home_copies WHERE state IN ('pending','transferring')").fetchall()
    if rows:
        runtime.copy_thread = threading.Thread(target=_work, args=(runtime, rows), name="original-copies", daemon=True)
        runtime.copy_thread.start()
