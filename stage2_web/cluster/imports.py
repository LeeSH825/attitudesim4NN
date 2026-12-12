"""Bring shared datasets, collections and trained models into this PC.

An experiment runs on this PC and reads local collections and training runs. Importing fetches
the verified files into the cache and adds a local entry for them:

- a standalone dataset stays pinned in the cache and opens by its asset ID.
- a collection becomes a local collection version whose members are the cached datasets, and
  it stays pinned in the cache so trimming keeps its files;
- a trained model is copied into runs/cluster/<asset>, where the model lists find it.
"""
from contextlib import nullcontext
import hashlib
import json
import shutil
import threading
import time
from uuid import NAMESPACE_URL, uuid4, uuid5
from urllib.parse import urlencode

from . import artifacts, db
from .errors import ClusterError
from .training_curve import GATE_BUNDLES, gate_artifacts


SCHEMA = """
CREATE TABLE cluster_imports(asset_id TEXT PRIMARY KEY, kind TEXT NOT NULL, request_id TEXT,
    local_id TEXT, created_at REAL NOT NULL);
"""
KINDS = ("collection", "training_result", "evaluation_result", "test_evaluation_result", "test_evaluation_arrays", "dataset")
_SUFFIX = " · 가져옴"
_evaluation_lock = threading.RLock()
_COORDINATOR_OFFLINE = ("coordinator_unreachable", "coordinator_unavailable", "coordinator_reconnecting")
_CATALOG_UNAVAILABLE = (*_COORDINATOR_OFFLINE, "permission_denied")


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
            and all(isinstance(m, dict) and (m.get("split") == "TEST" or m.get("id") in dependencies)
                    for m in doc["members"])):
        raise ValueError("공유된 묶음 기록의 형식을 확인할 수 없습니다.")
    # Members point at the cached datasets, as a remote collection does for training.
    ids = {m["id"]: ("asset:" + dependencies[m["id"]] if m["id"] in dependencies
                     else "heldout-" + m["manifest_sha256"]) for m in doc["members"]}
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


def _model(asset_id, root, info, store=None):
    from srcs.configs.paths import layout_for
    from ..jobs import _publish_output
    from ..stage9_checkpoints import get_stage9_run, inspect_checkpoint, runs_root

    origin = info["origin"]
    identifier = local_run_id(asset_id)
    runs = layout_for(store).runs if store is not None else runs_root()
    target = runs / identifier
    if target.resolve() != target:
        raise ValueError("모델을 가져올 실행 폴더를 확인하세요.")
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
    from .cache_validation import file_digest
    names = ("config.json", "web_result.json") if origin["web"] else ("config.json",)
    for bundle in GATE_BUNDLES:
        if (root / bundle[0]).is_file():
            names += bundle
    if (root / "validation.jsonl").is_file():
        names += ("validation.jsonl",)
    for name in names:
        if file_digest(root / name) != file_digest(target / name):
            raise ValueError("가져온 모델의 설정 또는 학습 결과 해시가 다릅니다.")
    # The copy must read back as the same model.
    if runs == runs_root():
        get_stage9_run(identifier, origin["sha256"], recover_width=False)
    else:
        inspect_checkpoint(target, identifier=identifier, web=origin["web"], expected_sha256=origin["sha256"])
    return identifier


def _previous_evaluation(runtime, directory, deps):
    from .cache_validation import file_digest, plain, verify_tree
    files = []
    for path in directory.iterdir():
        if path.name not in {"result.json", "attitude.npz", "sensor.npz"}:
            raise ValueError("기존 평가 결과의 파일 목록이 다릅니다.")
        files.append(dict(path=path.name, bytes=plain(path).st_size, sha256=file_digest(path)))
    wire = artifacts.asset_manifest("evaluation_result", "orbit-studio-evaluation/1", files, deps)
    previous = hashlib.sha256(wire).hexdigest()
    # Only replace bytes that still match a known, verified evaluation of the same model.
    with runtime.cache.lease(previous, "evaluation_result") as (_, _, previous_deps):
        if previous_deps != deps:
            raise ValueError("기존 평가 결과의 모델이 다릅니다.")
        verify_tree(directory, artifacts.read_asset_manifest(wire, expected_asset_id=previous), runtime.cache.lease)


def _evaluation(runtime, asset_id, root, info, deps):
    from srcs.configs.paths import layout_for
    from ..jobs import _publish_output
    from .cache_validation import CacheValidationError, verify_tree

    model = deps["training_result"]
    with runtime.cache.lease(model, "training_result") as (model_root, model_info, _):
        if model_info["source"] == "cluster_origin":
            local = model_info["origin"]["run_id"]
        else:
            local = _model(model, model_root, model_info, runtime.store)
            _save(runtime, model, "training_result", local_id=local)
        target = layout_for(runtime.store).runs / local / "evaluation"
        if target.resolve() != target:
            raise ValueError("평가 결과를 가져올 실행 폴더를 확인하세요.")
        if info["source"] == "cluster_origin":
            from .provider import _item, _source
            inventory = runtime.cache.inventory
            _, _, manifest = _source(inventory, _item(inventory, asset_id), asset_id)
        else:
            wire = runtime.cache._read_manifest(asset_id, runtime.cache.root_for("evaluation_result"))
            manifest = artifacts.read_asset_manifest(wire, expected_asset_id=asset_id)
        manager = getattr(runtime, "training", None)
        with _evaluation_lock, (manager.lock if manager is not None else nullcontext()):
            if target.is_dir():
                try:
                    verify_tree(target, manifest, runtime.cache.lease)
                    return local
                except CacheValidationError:
                    try:
                        _previous_evaluation(runtime, target, deps)
                    except FileNotFoundError:
                        raise ValueError("기존 평가 결과의 해시가 확인된 자산과 다릅니다.") from None
            staged = target.with_name(".evaluation-" + uuid4().hex)
            try:
                shutil.copytree(root, staged)
                verify_tree(staged, manifest, runtime.cache.lease)
                if manager is not None and local.startswith("web_stage9/"):
                    from ..model_evaluation import preserve_training_evaluation
                    preserve_training_evaluation(manager, local, json.loads((staged / "result.json").read_bytes()))
                if target.is_dir():
                    backup = target.with_name(".previous-evaluation-" + uuid4().hex)
                    target.rename(backup)
                    try:
                        _publish_output(staged, target)
                    except BaseException:
                        backup.rename(target)
                        raise
                    shutil.rmtree(backup)
                else:
                    _publish_output(staged, target)
            finally:
                shutil.rmtree(staged, ignore_errors=True)
    return local


def _latest_evaluation(runtime, model, kind="evaluation_result"):
    dependency = "test_evaluation_result" if kind == "test_evaluation_arrays" else "training_result"
    query = {dependency: model, "kind": kind, "limit": 200}
    choice, rank = None, None
    while True:
        page = runtime.action("catalog", {"query": urlencode(query)})
        for asset in page["assets"]:
            observed = max((a["observed_at"] for a in asset["aliases"] if a["availability"] == "confirmed"), default=0)
            order = (int(asset["downloadable"]), observed, asset["asset_id"])
            if rank is None or order > rank:
                choice, rank = asset["asset_id"], order
        if not page.get("next_cursor"):
            return choice
        query["cursor"] = page["next_cursor"]


def _training_job(runtime, model, origin):
    prefix = "web_stage9/"
    if not origin["run_id"].startswith(prefix):
        return None
    local_id = origin["run_id"][len(prefix):]
    query = dict(target=origin["node_id"], limit=20)
    while True:
        try:
            page = runtime.action("list_jobs", {"query": urlencode(query)})
        except ClusterError as exc:
            if exc.reason in _CATALOG_UNAVAILABLE:
                return None
            raise
        for job in page["jobs"]:
            result = job.get("result") or {}
            if job["kind"] not in ("train_single", "train_group") or result.get("node_id") != origin["node_id"]:
                continue
            runs = result.get("children", [result.get("run") or {}])
            if any(run.get("local_id", result.get("local_id")) == local_id and run.get("result_asset_id") == model
                   for run in runs):
                return job
        if not page.get("next_cursor"):
            return None
        query["cursor"] = page["next_cursor"]


def _trained_without_test(job):
    # The coordinator verifies terminal result.assets equals the submitted spec.inputs.
    if job is None:
        return False
    inputs = job["result"].get("assets") or {}
    return artifacts.is_digest(inputs.get("source")) and "test_windows" not in inputs


def _job_test_spec(runtime, job):
    if job is None:
        return None
    try:
        return runtime.action("jobs/" + job["job_id"], {})["spec"]
    except ClusterError as exc:
        if exc.reason in (*_CATALOG_UNAVAILABLE, "unknown_job"):
            return None
        raise


def _missing_test(runtime, model, origin):
    page = runtime.action("catalog", {"query": urlencode(dict(kind="training_result", asset=model, limit=1))})
    for asset in page["assets"]:
        for alias in asset["aliases"]:
            if (alias["kind"] == "training" and alias["origin_node_id"] == origin["node_id"]
                    and artifacts.model_run_id(alias) == origin["run_id"]):
                state = (alias.get("summary") or {}).get("test_evaluation")
                if state == "failed":
                    return dict(reason="node_failed", detail="노드 TEST 실패")
                if state == "skipped":
                    return dict(reason="node_cancelled", detail="노드 TEST 취소")
    return dict(reason="no_result", detail="노드 TEST 결과 없음")


def _accept_test(runtime, aid, model, run_id, training_job):
    from ..heldout_evaluation import accept_node_result

    with runtime.cache.lease(aid, "test_evaluation_result") as (root, info, deps):
        if deps != {"training_result": model}:
            raise ValueError("노드 TEST 결과의 모델 자산이 다릅니다.")
        if info["source"] == "cluster_origin":
            from .provider import _item, _source
            inventory = runtime.cache.inventory
            _, _, manifest = _source(inventory, _item(inventory, aid), aid)
        else:
            wire = runtime.cache._read_manifest(aid, runtime.cache.root_for("test_evaluation_result"))
            manifest = artifacts.read_asset_manifest(wire, expected_asset_id=aid)
        kwargs = dict(summary_asset_id=aid, training_spec=lambda: _job_test_spec(runtime, training_job))
        if info["source"] == "cluster_origin":
            # A provider serves both manifests from the same output directory.
            from pathlib import Path
            from tempfile import TemporaryDirectory
            from .cache_validation import confined
            with TemporaryDirectory(dir=runtime.cache.root_for("test_evaluation_result")) as tmp:
                staged = Path(tmp)
                for row in manifest["files"]:
                    path = staged / row["path"]
                    path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(confined(root, row["path"]), path)
                return accept_node_result(runtime.training, run_id, staged, manifest, **kwargs)
        return accept_node_result(runtime.training, run_id, root, manifest, **kwargs)


def _receive_test(runtime, body, model):
    from ..heldout_evaluation import NodeResultMismatch, returned_model

    aid = body["asset_id"]
    with runtime.cache.lease(aid, "training_result") as (_, info, _):
        origin = info["origin"]
    job = _training_job(runtime, aid, origin)
    if _trained_without_test(job):
        returned_model(runtime, model["local_id"], fallback=None)
        return
    fallback = None
    try:
        test = _latest_evaluation(runtime, aid, "test_evaluation_result")
        if not test:
            fallback = _missing_test(runtime, aid, origin)
    except ClusterError as exc:
        if exc.reason not in _CATALOG_UNAVAILABLE:
            raise
        test = None
        fallback = dict(reason="no_result", detail="노드 TEST 결과를 조회할 수 없습니다.")
    if test:
        other = _bring(runtime, {**body, "kind": "test_evaluation_result", "asset_id": test})
        if other["state"] not in ("local", "imported"):
            invalid = {"source_mismatch", "split_mismatch", "unsupported_path", "protocol_error", "hash_mismatch",
                       "limit_exceeded"}
            if (other.get("reason") in invalid and
                    (other["state"] == "failed" or other.get("transfer_state") == "failed")):
                from .errors import MESSAGES
                detail = MESSAGES.get(other["reason"], "노드 TEST 요약 자산의 파일 또는 기록이 다릅니다.")
                returned_model(runtime, model["local_id"], fallback=dict(reason="rejected", detail=detail))
                return
            return {**other, "kind": body["kind"]}
        try:
            _accept_test(runtime, test, aid, model["local_id"], job)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            detail = str(exc) if isinstance(exc, NodeResultMismatch) else "노드 TEST 결과의 파일과 기록을 확인할 수 없습니다."
            fallback = dict(reason="rejected", detail=detail)
    returned_model(runtime, model["local_id"], fallback=fallback)


def _curve_id(runtime, model):
    # Two training jobs can publish identical model files but different training histories.
    # Prefer the exact origin bound to the imported checkpoint by the verified cache.
    origin = {}
    try:
        with runtime.cache.lease(model, "training_result") as (_, info, _):
            origin = info["origin"]
    except FileNotFoundError:
        pass
    query = dict(kind="training", asset=model, limit=200)
    curves = set()
    while True:
        page = runtime.action("catalog", {"query": urlencode(query)})
        for history in page["histories"]:
            if history.get("result_asset_id") != model:
                continue
            aid = history.get("curve_asset_id")
            if (history["origin_node_id"] == origin.get("node_id")
                    and "web_stage9/" + history["local_run_id"] == origin.get("run_id")):
                return aid
            if aid:
                curves.add(aid)
        if not page.get("next_cursor"):
            break
        query["cursor"] = page["next_cursor"]
    if len(curves) > 1:
        raise ClusterError("source_mismatch", 409)
    return next(iter(curves), None)


def _curve_digest(data, extras=None):
    files = {"curve.json": data, **(extras or {})}
    rows = [dict(path=name, bytes=len(content), sha256=hashlib.sha256(content).hexdigest())
            for name, content in files.items()]
    manifest = artifacts.asset_manifest("training_curve", "orbit-studio-training-curve/1", rows)
    return hashlib.sha256(manifest).hexdigest()


def _import_curve(runtime, model):
    from srcs.configs.paths import layout_for
    from ..training_curves import parse_curve_asset
    from .result_views import curve_file

    path = layout_for(runtime.store).runs / local_run_id(model) / "curve.json"
    if path.resolve() != path or not path.parent.is_dir():
        raise ClusterError("import_failed", 409)
    aid = _curve_id(runtime, model)
    if not aid:
        return False
    config = path.parent / "config.json"
    try:
        gates = gate_artifacts(json.loads(config.read_bytes())) if config.is_file() else {}
    except ValueError:
        raise ClusterError("hash_mismatch", 409) from None
    names = [name for bundle in gates for name in bundle]

    def verified(files):
        return all(bundle[0] in files and hashlib.sha256(files[bundle[0]]).hexdigest() == digest
                   for bundle, digest in gates.items())

    for name in names:
        if (path.parent / name).resolve() != path.parent / name:
            raise ClusterError("import_failed", 409)
    if path.is_file() and all((path.parent / name).is_file() for name in names):
        existing = {name: (path.parent / name).read_bytes() for name in names}
        if (_curve_digest(path.read_bytes(), existing) == aid
                and verified(existing)):
            return True
    if gates:
        files = curve_file(runtime, aid, with_gate=True)
        if set(files) != {"curve.json", *names} or not verified(files):
            raise ClusterError("hash_mismatch", 409)
        data = files.pop("curve.json")
    else:
        data, files = curve_file(runtime, aid), {}
    if _curve_digest(data, files) != aid:
        raise ClusterError("hash_mismatch", 409)
    try:
        parse_curve_asset(data)
    except ValueError:
        raise ClusterError("protocol_error", 409) from None
    # Publish curve.json last, after verifying the whole bundle against its manifest.
    for name, content in {**files, "curve.json": data}.items():
        staging = path.with_name(".curve-" + uuid4().hex)
        try:
            staging.write_bytes(content)
            staging.replace(path.with_name(name))
        finally:
            staging.unlink(missing_ok=True)
    return True


def bring(runtime, body):
    if isinstance(body, dict) and body.get("kind") == "test_evaluation_arrays":
        raise ClusterError("invalid_request")
    if isinstance(body, dict) and "curve_only" in body:
        if (set(body) != {"asset_id", "kind", "curve_only"} or body["curve_only"] is not True
                or body["kind"] != "training_result" or not artifacts.is_digest(body["asset_id"])):
            raise ClusterError("invalid_request")
        model = body["asset_id"]
        row = _row(runtime, model)
        if not row or row["kind"] != "training_result" or row["local_id"] != local_run_id(model):
            raise ClusterError("unknown_asset", 404)
        return dict(state="imported", kind="training_result", local_id=row["local_id"],
                    curve_available=_import_curve(runtime, model))
    result = _bring(runtime, body)
    if body["kind"] == "training_result" and result["state"] in ("local", "imported"):
        if result["state"] == "imported" and getattr(runtime, "training", None) is not None:
            pending = _receive_test(runtime, body, result)
            if pending:
                return pending
        # Cached files can still be imported when this node has no grant to read remote results.
        state = runtime.agent.store.read()
        try:
            evaluation = (_latest_evaluation(runtime, body["asset_id"])
                          if state.get("evaluation_version") == 1 else None)
        except ClusterError as exc:
            if exc.reason not in _COORDINATOR_OFFLINE:
                raise
            return result
        if evaluation:
            other = _bring(runtime, {**body, "asset_id": evaluation, "kind": "evaluation_result"})
            if other["state"] not in ("local", "imported"):
                return {**other, "kind": body["kind"]}
        if result["state"] == "imported" and "read" in state.get("permissions", ()):
            try:
                _import_curve(runtime, body["asset_id"])
            except ClusterError as exc:
                if exc.reason not in _COORDINATOR_OFFLINE:
                    raise
    return result


def _bring(runtime, body):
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
                    local = (_evaluation(runtime, asset_id, root, info, dependencies)
                             if kind == "evaluation_result" else info["id"])
                    return {"state": "local", "kind": kind, "local_id": local}
                if kind == "collection" and runtime.cache.verified(dependencies.values()) != set(dependencies.values()):
                    raise FileNotFoundError
                # Recorded first, so the files stay pinned from here on.
                _save(runtime, asset_id, kind)
                if kind == "evaluation_result":
                    local = _evaluation(runtime, asset_id, root, info, dependencies)
                elif kind in ("test_evaluation_result", "test_evaluation_arrays"):
                    local = info["origin"]["local_id"]
                elif kind == "dataset":
                    local = "asset:" + asset_id
                elif kind == "collection":
                    local = _collection(runtime, asset_id, root, info, dependencies)
                else:
                    local = _model(asset_id, root, info, runtime.store)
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
