"""Preparation and publication adapter for the existing local generation manager."""
import hashlib
import json
import shutil
import time
from tempfile import NamedTemporaryFile

from . import db, jobs
from .artifacts import asset_manifest
from .errors import ClusterError
from . import submitter, tle_history


def for_kind(runtime, kind):
    """Return the local record owner and its preparation and publication functions."""
    if kind == "generate":
        return runtime.store, prepare, publish
    if kind == "generate_batch":
        return runtime.store.batches, prepare_batch, publish_batch
    if kind == "evaluate_model":
        from . import evaluate_model, training_exec
        return runtime.training, evaluate_model.prepare, training_exec.publish
    if kind in ("train_single", "train_group"):
        from . import training_exec
        return runtime.training, training_exec.prepare, training_exec.publish
    raise ClusterError("unsupported_spec")


def link_trajectory(source, destination, expected_asset, duration):
    from pathlib import Path
    import numpy as np
    from ..jobs import _publish_output
    from .cache_validation import check_trajectory, file_digest

    def verify(path):
        check_trajectory(path)
        digest = file_digest(path)
        files = [{"bytes": path.stat().st_size, "path": "trajectory.npy", "sha256": digest}]
        manifest = asset_manifest("trajectory", "orbit-studio-trajectory-npy/1", files, {})
        if hashlib.sha256(manifest).hexdigest() != expected_asset:
            raise ClusterError("hash_mismatch")
        array = np.load(path, allow_pickle=False, mmap_mode="r")
        try:
            if len(array) - 1 != duration:
                raise ClusterError("config_mismatch", changed_keys=["duration_s"])
            for first in range(0, len(array), 65536):
                chunk = array[first:first + 65536]
                if not np.isfinite(chunk).all() or (chunk[:, :3] == 0).all(axis=1).any():
                    raise ClusterError("invalid_trajectory")
        finally:
            # A failed validation keeps its frame (and the last sliced view) in
            # the exception traceback. Release the mapped file before unlinking.
            array._mmap.close()

    if destination.resolve() != destination:
        raise ClusterError("unsupported_path")
    if destination.exists():
        verify(destination)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix=".trajectory-", dir=destination.parent, delete=False) as stream:
        staged = Path(stream.name)
    try:
        shutil.copyfile(source, staged)
        verify(staged)
        _publish_output(staged, destination)
    finally:
        staged.unlink(missing_ok=True)


def _trajectory(runtime, attempt, asset_id, document):
    from .cache_validation import CacheValidationError

    path = runtime.agent.store.path
    request_id = attempt.get("transfer_request_id")
    if not request_id:
        try:
            request_id = runtime.transfers.request(asset_id)
        except ClusterError as err:
            if err.status >= 500:
                return dict(phase="input_transfer", stage="waiting", reason=err.reason, summary={"asset_id": asset_id})
            raise
        with db.transaction(path) as conn:
            conn.execute("UPDATE execution_inbox SET transfer_request_id=? WHERE attempt_id=?",
                         (request_id, attempt["attempt_id"]))
        attempt["transfer_request_id"] = request_id
    transfer = runtime.transfers.get_request(request_id)
    if transfer["state"] == "failed":
        raise ClusterError(transfer["reason"] or "transfer_failed", asset_id=asset_id)
    if transfer["state"] not in ("verified", "local"):
        with db.transaction(path, write=False) as conn:
            row = conn.execute("SELECT received_bytes,total_bytes FROM transfer_assets WHERE asset_id=?",
                               (asset_id,)).fetchone()
        reason = transfer["reason"]
        if reason == "unknown_asset":
            reason = "no_provider"
        return dict(phase="input_transfer", stage=transfer["state"], reason=reason,
                    summary=dict(asset_id=asset_id, received_bytes=(row[0] or 0) if row else 0,
                                 total_bytes=(row[1] or 0) if row else 0))
    upload_id = attempt["upload_id"]
    try:
        with runtime.cache.lease(asset_id, "trajectory") as (root, info, _):
            source = (root / (info["id"] + ".npy") if info["source"] == "cluster_origin" else root / "trajectory.npy")
            link_trajectory(source, runtime.store.uploads / (upload_id + ".npy"), asset_id, document["duration_s"])
    except FileNotFoundError:
        # An operator may evict a completed transfer before the worker obtains its lease.
        with db.transaction(path) as conn:
            conn.execute("UPDATE execution_inbox SET transfer_request_id=NULL WHERE attempt_id=?", (attempt["attempt_id"],))
        return dict(phase="input_transfer", stage="waiting", reason="missing_input", summary={"asset_id": asset_id})
    except CacheValidationError as err:
        raise ClusterError(err.reason) from None
    document["upload_id"] = upload_id
    return None


def _checked_spec(runtime, attempt):
    """Validate the delivered spec and the release files and TLE history it was frozen against."""
    from .capabilities import _reference_data

    spec = attempt["spec"]
    try:
        jobs.validate_spec(spec)
        if jobs.request_digest(spec) != attempt["request_sha256"]:
            raise ValueError
    except (ValueError, ClusterError):
        raise ClusterError("unsupported_spec") from None
    reference_state = _reference_data()
    if reference_state["state"] != "ready":
        raise ClusterError("reference_data_missing", missing=[reference_state["reason"]])
    params = spec["params"]
    document = params["document"] if spec["kind"] == "generate" else params["request"]["base_config"]
    try:
        actual_refs = submitter.references(document)
    except (ValueError, KeyError):
        raise ClusterError("reference_mismatch", files=["tle_histories.json"]) from None
    expected_refs = params["references"]
    differences = sorted(key for key in actual_refs.keys() | expected_refs.keys()
                         if actual_refs.get(key) != expected_refs.get(key))
    if differences:
        raise ClusterError("reference_mismatch", files=differences)
    history = None
    if tle_history.uses_history(document):
        if "tle_history" not in params:
            raise ClusterError("reference_mismatch", files=["tle_history"])
        history = tle_history.materialize(tle_history.checked(params["tle_history"], document),
                                          tle_history.folder(runtime.store))
    elif "tle_history" in params:
        raise ClusterError("unsupported_spec")
    return spec, params, history


def prepare(runtime, attempt):
    from ..submissions import submit_generation

    spec, params, history = _checked_spec(runtime, attempt)
    document = {**params["document"], "name": params["name"]}
    expected_keys = document.pop(submitter.KEY_HASHES, None)
    asset = spec["inputs"].get("trajectory")
    if asset:
        waiting = _trajectory(runtime, attempt, asset, document)
        if waiting:
            return waiting

    def validate(cfg):
        cfg = submitter.json_config(cfg)
        actual_keys = submitter.key_hashes(cfg)
        changed = []
        if isinstance(expected_keys, dict):
            changed = sorted(key for key in expected_keys.keys() | actual_keys.keys()
                             if expected_keys.get(key) != actual_keys.get(key))
        if changed or jobs.request_digest(cfg) != params["config_sha256"]:
            raise ClusterError("config_mismatch", changed_keys=changed)

    cluster = {key: attempt[key] for key in ("attempt_id", "job_id", "request_sha256", "issuer_node_id")}
    try:
        with tle_history.pinned(history):
            submit_generation(runtime.store, document, *submitter.catalog_paths(runtime), job_id=attempt["local_id"],
                              cluster=cluster, validate_config=validate)
    except ValueError:
        raise ClusterError("config_mismatch", changed_keys=[]) from None
    return None


def _share_original(inventory, scope, key, batch_id=None):
    with db.transaction(inventory.path) as conn:
        selected = conn.execute("INSERT OR IGNORE INTO inventory_shares VALUES(?,?,1)", (scope, key)).rowcount
        original = conn.execute("INSERT OR IGNORE INTO original_copy_sources VALUES(?,?,?)",
                                (scope, key, batch_id)).rowcount
    if selected or original:
        inventory.enqueue(scope, key)


def _attach_original(inventory, key, result, expired):
    item = inventory.lookup_item("original_copy", key) or {}
    if item.get("availability") == "confirmed":
        if item.get("asset"):
            result["assets"]["original_copy"] = item["asset"]["asset_id"]
        else:
            result["original_copy_reason"] = item.get("reason") or "missing_input"
    elif expired:
        result["original_copy_reason"] = "inventory_pending"
    else:
        return False
    return True


def publish(runtime, attempt):
    local_id = attempt["local_id"]
    inventory = runtime.inventory
    _share_original(inventory, "generation", local_id)
    item = inventory.lookup_item("generation", local_id) or {}
    result = dict(node_id=runtime.agent.store.read()["node_id"], local_id=local_id, assets={})
    expired = time.time() - attempt["updated_at"] >= 600
    if item.get("availability") == "confirmed" and item.get("asset"):
        asset = item["asset"]
        result["assets"] = {"generation_result": asset["asset_id"], **asset["dependencies"]}
    elif item.get("availability") != "confirmed" and not expired:
        return None
    dataset = inventory.lookup_item("dataset", local_id) or {}
    if dataset.get("availability") == "confirmed" and dataset.get("asset"):
        result["assets"]["dataset"] = dataset["asset"]["asset_id"]
    if not _attach_original(inventory, local_id, result, expired):
        return None
    if not result["assets"]:
        result.update(assets=None, assets_reason="inventory_pending")
    summary = json.loads((runtime.store.jobs / local_id / "summary.json").read_bytes())
    return dict(result=result, summary={k: summary[k] for k in
                ("duration_s", "environment_samples", "attitude_samples", "archive_bytes")
                if type(summary.get(k)) is int and 0 <= summary[k] < 2**63})


def batch_counts(record):
    return {k: record["counts"][k] for k in ("total", "done", "failed")}


def prepare_batch(runtime, attempt):
    """Build the batch on this node from the request, and check it reaches the submitter's plan."""
    from copy import deepcopy
    from ..collections import CollectionConflictError

    spec, params, history = _checked_spec(runtime, attempt)
    request = deepcopy(params["request"])
    base = request["base_config"]
    asset = spec["inputs"].get("trajectory")
    if asset:
        holder = {"duration_s": request.get("duration_s", base.get("duration_s"))}
        waiting = _trajectory(runtime, attempt, asset, holder)
        if waiting:
            return waiting
        base["upload_id"] = holder["upload_id"]
    cluster = {key: attempt[key] for key in ("attempt_id", "job_id", "request_sha256", "issuer_node_id")}
    payload = {**request, "name": params["name"], "preview_token": params["plan_token"],
               "request_id": attempt["local_id"]}
    catalog, stations = submitter.catalog_paths(runtime)
    try:
        with tle_history.pinned(history):
            runtime.store.batches.create(payload, cluster=cluster, catalog_path=catalog,
                                         ground_station_catalog_path=stations)
    except CollectionConflictError:
        # Every scenario was built here, and together they differ from the submitter's plan.
        raise ClusterError("config_mismatch", changed_keys=[]) from None
    except ValueError as exc:
        raise submitter.InvalidGeneration(str(exc)) from None
    return None


def publish_batch(runtime, attempt):
    """Share the batch's collection and report it once the inventory has confirmed it."""
    local_id = attempt["local_id"]
    record = runtime.store.batches.find_cluster(local_id)
    collection = record["collection_id"]
    result = publish_collection(runtime, attempt, collection, batch=record)
    if result is None:
        return None
    result["local_id"] = local_id
    return dict(result=result, summary={"batch": batch_counts(record)})


def publish_collection(runtime, attempt, collection, *, batch=None):
    inventory = runtime.inventory
    _share_original(inventory, "collection", collection, batch["id"] if batch else None)
    item = inventory.lookup_item("collection", collection) or {}
    result = dict(node_id=runtime.agent.store.read()["node_id"], local_id=collection, assets={})
    expired = time.time() - attempt["updated_at"] >= 600 + (batch["plan"]["total_runs"] if batch else 0)
    if item.get("availability") == "confirmed" and item.get("asset"):
        result["assets"]["collection"] = item["asset"]["asset_id"]
    elif batch is None and item.get("availability") == "confirmed" and item.get("reason"):
        raise ClusterError("collection_invalid", error="만든 묶음 자산을 공유할 수 없습니다.",
                           cause=item["reason"])
    elif not expired:
        return None
    if not _attach_original(inventory, collection, result, expired):
        return None
    if not result["assets"]:
        result.update(assets=None, assets_reason="inventory_pending")
    return result
