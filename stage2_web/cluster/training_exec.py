"""Prepare pinned training inputs and publish local training results."""
from contextlib import ExitStack, nullcontext
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from srcs.training.options import RECORDED_STARTS, SCALE_FIELDS, scale_values, initial_state_record, option_fields, resolve_options

from ..training_readiness import node_readiness
from . import db, jobs
from .errors import ClusterError


def _save_transfers(runtime, attempt, ids):
    value = json.dumps(ids, separators=(",", ":"))
    with db.transaction(runtime.agent.store.path) as conn:
        conn.execute("UPDATE execution_inbox SET transfer_request_id=? WHERE attempt_id=?",
                     (value, attempt["attempt_id"]))
    attempt["transfer_request_id"] = value


def _transfer(runtime, attempt, name, asset, ids):
    request_id = ids.get(name)
    summary = dict(asset_id=asset, received_bytes=0, total_bytes=0)
    if request_id is None:
        try:
            request_id = runtime.transfers.request(asset)
        except ClusterError as err:
            if err.status < 500:
                raise
            return dict(phase="input_transfer", stage="waiting", reason=err.reason, summary=summary)
        ids[name] = request_id
        _save_transfers(runtime, attempt, ids)
    transfer = runtime.transfers.get_request(request_id)
    if transfer["state"] == "failed":
        raise ClusterError(transfer["reason"] or "transfer_failed", asset_id=asset)
    if transfer["state"] in ("local", "verified"):
        return None
    with db.transaction(runtime.agent.store.path, write=False) as conn:
        row = conn.execute("SELECT received_bytes,total_bytes FROM transfer_assets WHERE asset_id=?", (asset,)).fetchone()
        if row:
            summary.update(received_bytes=row[0] or 0, total_bytes=row[1] or 0)
    reason = transfer.get("reason")
    return dict(phase="input_transfer", stage=transfer["state"],
                reason="no_provider" if reason == "unknown_asset" else reason, summary=summary)


def _validate_data(source, root, roots, profile):
    from srcs.training import TrainingData
    from ..filter_data import saved_file
    from ..runs import read_json

    data = TrainingData(root, profile, cache_mib=0, member_roots=roots or None)
    if source["kind"] == "dataset":
        expected = source["manifest_sha256"], source["split_sha256"]
    else:
        from srcs.datasets.metadata import sha256_file
        expected = sha256_file(root / "manifest.json"), sha256_file(root / "split_lock.json")
    if (data.manifest_sha256, data.split_sha256) != expected:
        raise ClusterError("source_mismatch")
    if (data.gyro_nominal_hz != source.get("gyro_nominal_hz", 10)
            or data.mag_rate_hz != source.get("mag_rate_hz", 1)):
        raise ClusterError("source_mismatch")
    train = data.ids("TRAIN")
    if not train or not data.validation_ids:
        raise ValueError("학습에는 TRAIN 창과 선택된 VALID 창이 각각 하나 이상 필요합니다.")
    for directory in roots.values() if roots else [root]:
        directory = Path(directory)
        path = saved_file(directory / "protocol.json")
        if not path.is_file():
            continue
        protocol = read_json(path)
        rates = {"mag_rate_hz": data.mag_rate_hz, "gyro_rate_hz": data.gyro_nominal_hz}
        for name, hz in rates.items():
            value = protocol.get(name)
            if value is not None and (type(value) not in (int, float) or value != hz):
                raise ValueError("센서 프로토콜의 측정 주파수가 자료의 공칭 주파수와 다릅니다.")
    data.window(train[0])
    return data


def _check_model(run, source, data, profile, training):
    recorded = run.training_source or {}
    if run.kind != "sensor" or run.profile != profile:
        raise ClusterError("pretrained_mismatch")
    selected = resolve_options(run.options)
    requested = resolve_options(option_fields(training))
    if (run.gyro_nominal_hz != data.gyro_nominal_hz or any(selected.get(key) != requested.get(key)
            for key in ("gyro_nn", "mag_nn", "gyro_dt_input"))):
        raise ClusterError("pretrained_mismatch")
    if (requested.get("gyro_nn") != "affine" and
            scale_values(selected)["gyro_cnn_scale_deg_s"] != scale_values(requested)["gyro_cnn_scale_deg_s"]):
        raise ClusterError("pretrained_mismatch")
    if recorded.get("asset_id") is not None:
        matches = source["asset_id"] == recorded["asset_id"]
    else:
        matches = (run.manifest_sha256, run.split_sha256) == (data.manifest_sha256, data.split_sha256)
        if source["kind"] == "collection":
            matches = matches and recorded.get("fingerprint") == source["fingerprint"]
    matches = matches and run.validation_window_count == source["validation_windows"]
    if not matches:
        raise ClusterError("pretrained_mismatch")


def prepare(runtime, attempt):
    readiness = node_readiness(runtime.store, runtime.training)
    if readiness["state"] == "unavailable":
        raise ClusterError("training_unavailable", cause=readiness["cause"])
    if readiness["state"] in ("unchecked", "checking"):
        return dict(phase="input_check", stage="waiting", reason="training_check")

    from ..stage9_checkpoints import stage9_asset
    from ..stage9_jobs import _settings, _group_plan
    from ..stage9_sources import training_source
    from .artifact_scanners import _public_error

    spec = attempt["spec"]
    try:
        jobs.validate_spec(spec)
        if jobs.request_digest(spec) != attempt["request_sha256"]:
            raise ValueError
    except (ValueError, ClusterError):
        raise ClusterError("unsupported_spec") from None
    params, inputs = spec["params"], spec["inputs"]
    pinned = params["source"]
    group = spec["kind"] == "train_group"
    ids = json.loads(attempt.get("transfer_request_id") or "{}")
    model = inputs.get("pretrained")
    payload = dict(params["training"], name=params["name"], source_kind=pinned["kind"],
                   source_id="asset:" + inputs["source"])
    if group:
        payload.update(methods=params["methods"], profile=params["profile"], request_id=attempt["local_id"])
    if model:
        payload.update(pretrained="asset:" + model, pretrained_sha256=params["pretrained"]["sha256"])
    cluster = {k: attempt[k] for k in ("attempt_id", "job_id", "request_sha256", "issuer_node_id")}
    cluster["origin"] = dict(node_id=pinned["origin_node_id"], local_id=pinned["origin_local_id"])
    if "test_windows" in inputs:
        cluster["test_windows"] = inputs["test_windows"]
    kinds = {"source": pinned["kind"], "pretrained": "training_result", "test_windows": "test_windows"}
    resolver = runtime.store.asset_resolver
    with ExitStack() as pins, ExitStack() as leases:
        for name in kinds:
            if name not in inputs:
                continue
            pending = _transfer(runtime, attempt, name, inputs[name], ids)
            if pending:
                return pending
        for name, asset in inputs.items():
            try:
                if name == "test_windows":
                    pins.enter_context(resolver.lease_test_windows(asset))
                else:
                    pins.enter_context(resolver.lease(asset, kinds[name]))
            except FileNotFoundError:
                ids.pop(name)
                _save_transfers(runtime, attempt, ids)
                return dict(phase="input_transfer", stage="waiting", reason="missing_input",
                            summary=dict(asset_id=asset, received_bytes=0, total_bytes=0))
        stage = leases.enter_context(TemporaryDirectory(dir=runtime.training.folder, prefix=".checking-"))
        try:
            source, root, roots = leases.enter_context(training_source(
                runtime.store, pinned["kind"], payload["source_id"], stage=Path(stage)))
            if (any(source.get(k) != pinned[k] for k in ("fingerprint", "manifest_sha256", "split_sha256"))
                    or source.get("gyro_nominal_hz", 10) != pinned.get("gyro_nominal_hz", 10)
                    or source.get("mag_rate_hz", 1) != pinned.get("mag_rate_hz", 1)
                    or bool(source.get("gracefo") or source.get("gracefo_measured")) != pinned.get("gracefo", False)):
                raise ClusterError("source_mismatch")
            if group:
                _group_plan(payload, source)
            else:
                settings = _settings(payload, source, pretrained_asset=model)
                actual = {k: v for k, v in settings.items()
                          if k not in ("name", "source_kind", "source_id", "pretrained", "pretrained_sha256")}
                changed = sorted(k for k in actual.keys() | params["training"].keys() if
                                 k not in actual or k not in params["training"] or actual[k] != params["training"][k])
                if changed:
                    raise ClusterError("training_mismatch", changed_keys=changed)
            data = _validate_data(source, root, roots, payload["profile"])
            if model:
                try:
                    leased = leases.enter_context(stage9_asset(runtime.store, model, payload["pretrained_sha256"]))
                except (ValueError, KeyError) as err:
                    cause = err.__cause__
                    if isinstance(cause, PermissionError) and getattr(cause, "winerror", None) in (5, 32, 33):
                        raise cause
                    raise ClusterError("pretrained_mismatch") from None
                _check_model(leased.run, source, data, payload["profile"], params["training"])
            with getattr(runtime.store, "registration", nullcontext)(), runtime.training.lock:
                if group:
                    runtime.training.create_group(payload, cluster=cluster)
                else:
                    runtime.training.submit(payload, job_id=attempt["local_id"], cluster=cluster, pretrained_asset=model)
                runtime.training.retain_inputs(attempt["local_id"], pins)
        except (ValueError, TypeError, KeyError, FileNotFoundError) as err:
            message = _public_error(str(err))
            if message == "local_error":
                message = type(err).__name__
            raise ClusterError("invalid_training", error=message) from None
    return None


def _numbers(record):
    progress = record.get("progress", {})
    values = dict(pretrain_step=progress.get("pretrain_step"), round=progress.get("round"),
                  val_rms_deg=progress.get("val_rms"))
    evaluation = record.get("evaluation") or {}
    if record.get("request", {}).get("evaluate_valid") and evaluation.get("state") == "running":
        values.update(evaluation_done=evaluation["done"], evaluation_total=evaluation["total"])
    test = record.get("test_evaluation") or {}
    if record.get("cluster", {}).get("test_windows") and test.get("state") in ("queued", "running"):
        values.update(test_done=test["done"], test_total=test["total"])
    return {k: n for k, n in values.items() if type(n) in (int, float) and math.isfinite(n)}


def _child(record):
    return dict(local_id=record["id"], method=record["method"], dependency_only=record["dependency_only"],
                depends_on=record["depends_on"], status=record["status"])


def progress(record):
    if "jobs" in record:
        return {"children": [dict(_child(child), **_numbers(child)) for child in record["jobs"]]}
    return {"training": _numbers(record)}


def _result_error(value, evaluating):
    from .artifact_scanners import _public_error
    message = _public_error(value)
    # Leave room for both public diagnostics in each child of a maximum-size group.
    if evaluating and message and len(jobs.canonical_bytes(message)) > 512:
        return message[:80] + "…"
    return message


def _fit_group_errors(result):
    overflow = len(jobs.canonical_bytes(result)) - jobs.MAX_TRAINING_RESULT_BYTES
    if overflow <= 0:
        return
    diagnostics = [part for row in result["children"] for part in (row, row.get("evaluation"), row.get("test"))
                   if part and part.get("error")]
    if not diagnostics:
        return
    previous = sum(len(jobs.canonical_bytes(part["error"])) for part in diagnostics)
    budget = (previous - overflow) // len(diagnostics)
    for part in diagnostics:
        message = part["error"]
        if len(jobs.canonical_bytes(message)) > budget:
            # A JSON escape consumes at most six bytes per character. Keep valid Unicode boundaries.
            count = max(0, (budget - len(jobs.canonical_bytes("…"))) // 6)
            part["error"] = message[:count] + "…"


def publish(runtime, attempt):
    record = runtime.training.find_cluster(attempt["local_id"])
    children = record.get("jobs", [record])
    keys = {record["id"], *(child["id"] for child in children)}
    inventory = runtime.inventory
    added = []
    with db.transaction(inventory.path) as conn:
        for key in sorted(keys):
            row = conn.execute("""INSERT INTO inventory_shares VALUES('training',?,1)
                ON CONFLICT(scope,local_id) DO UPDATE SET enabled=1 WHERE enabled=0""", (key,))
            if row.rowcount:
                added.append(key)
    for key in added:
        inventory.enqueue("training", key)
    standalone = attempt["spec"]["kind"] == "evaluate_model"
    items = {} if standalone else {key: inventory.lookup_item("training", key) or {} for key in keys}
    final = {entry["id"]: entry["status"] for entry in [record, *children]}
    pending = any(item.get("availability") != "confirmed" or item.get("status") != final[key]
                  for key, item in items.items())
    evaluate = jobs._evaluation_requested(attempt["spec"])
    test_ids = set()
    runs = []
    for child in children:
        if standalone:
            asset = attempt["spec"]["inputs"]["model"]
            outcome = {"checkpoint_sha256": attempt["spec"]["params"]["model_sha256"]}
        else:
            item = items[child["id"]]
            asset = (item.get("asset") or {}).get("asset_id") if item.get("availability") == "confirmed" else None
            outcome = child.get("result", {})
        if child["status"] == "done" and not asset:
            pending = True
        runs.append(dict(method=child.get("method"), status=child["status"], selected_step=outcome.get("selected_step"),
                         selected_round=outcome.get("best_round"), best_rms_deg=outcome.get("best_rms_deg"),
                         rounds=outcome.get("rounds"), checkpoint_sha256=outcome.get("checkpoint_sha256"),
                         result_asset_id=asset, error=_result_error(child.get("error"), evaluate or
                             "test_windows" in attempt["spec"]["inputs"])))
        if evaluate:
            evaluation = child.get("evaluation") or {"state": "skipped"}
            evaluation_asset = None
            if evaluation["state"] == "complete":
                shared = inventory.lookup_item("evaluation", child["id"]) or {}
                descriptor = shared.get("asset") or {}
                if shared.get("availability") == "confirmed" and descriptor.get("dependencies") == {"training_result": asset}:
                    evaluation_asset = descriptor.get("asset_id")
                if not evaluation_asset:
                    pending = True
            runs[-1]["evaluation"] = dict(state=evaluation["state"], asset_id=evaluation_asset,
                                          error=_result_error(evaluation.get("error"), True), windows=evaluation.get("windows"),
                                          split_rms_deg=evaluation.get("split_rms_deg"), mekf_rms_deg=evaluation.get("mekf_rms_deg"))
            if "fallback_windows" in evaluation:
                runs[-1]["evaluation"]["fallback_windows"] = evaluation["fallback_windows"]
        test = child.get("test_evaluation") or {}
        if child.get("cluster", {}).get("test_windows") and test:
            test_asset = None
            if test["state"] == "complete":
                test_ids.add(test["id"])
                shared = inventory.lookup_item("test_evaluation", test["id"]) or {}
                descriptor = shared.get("asset") or {}
                if shared.get("availability") == "confirmed" and descriptor.get("dependencies") == {"training_result": asset}:
                    test_asset = descriptor.get("asset_id")
                if not test_asset:
                    pending = True
            runs[-1]["test"] = {k: test.get(k) for k in ("state", "windows", "rms_deg", "split_rms_deg", "mekf_rms_deg")}
            runs[-1]["test"].update(node_id=test.get("node_id") or attempt["spec"]["target_node_id"],
                                    asset_id=test_asset, error=_result_error(test.get("error"), True))
        for key in ("gyro_cnn_scale_deg_s", "attitude_scale_deg", "scale_usage", "gyro_dt_input", "gyro_nominal_hz", "mag_rate_hz", "initial_state", "initial_state_usage", "attitude_source"):
            if key in outcome:
                runs[-1][key] = outcome[key]
        request = child["request"]
        if standalone:
            runs[-1].update({k: request[k] for k in (*SCALE_FIELDS, "scale_usage") if k in request})
        if "start" in request:
            runs[-1].update(start=request["start"], gyro_nn=request.get("gyro_nn", "legacy"))
        if request.get("start") in RECORDED_STARTS:
            recorded = dict(start=request["start"], **initial_state_record(
                request["start"], request["initial_state"], uses_covariance=request["mode"] == "sensor"))
            if not standalone and child["status"] == "done":
                changed = [key for key, value in recorded.items() if outcome.get(key) != value]
                if changed:
                    raise ClusterError("training_mismatch", changed_keys=changed)
            runs[-1].update(recorded)
    if not pending:
        ids = keys | test_ids
        placeholders = ",".join("?" for _ in ids)
        with db.transaction(inventory.path, write=False) as conn:
            pending = conn.execute(f"""
                SELECT 1 FROM inventory_events AS e
                WHERE e.seq > (SELECT acked_seq FROM inventory_state)
                  AND coalesce(json_extract(e.body, '$.item.kind'), json_extract(e.body, '$.kind')) IN ('training',?,'test_evaluation')
                  AND coalesce(json_extract(e.body, '$.item.local_id'), json_extract(e.body, '$.local_id'))
                      IN ({placeholders}) LIMIT 1""", ("evaluation" if evaluate else "training", *ids)).fetchone() is not None
    if pending and time.time() - attempt["updated_at"] < 600:
        return None
    result = dict(node_id=runtime.agent.store.read()["node_id"], local_id=record["id"],
                  assets=dict(attempt["spec"]["inputs"]))
    if "jobs" in record:
        result["children"] = [dict(_child(child), **run) for child, run in zip(children, runs)]
        if record["status"] == "done" and any(c["status"] == "cancelled" for c in children):
            if record.get("cancelled_during_test_evaluation"):
                result["cancelled_during_test_evaluation"] = True
            elif evaluate:
                result["cancelled_during_evaluation"] = True
    else:
        result["run"] = runs[0]
    if pending:
        result["assets_reason"] = "inventory_pending"
    if "children" in result and "test_windows" in result["assets"]:
        _fit_group_errors(result)
    return {"result": result}
