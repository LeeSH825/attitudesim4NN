"""Catalog snapshot and wire validation for versioned training inputs."""
import math
import re
from urllib.parse import urlencode

from srcs.training.options import (FIELDS, SCALE_FIELDS, recorded_scales, scale_usage, scale_values, MAG_GATE_FIELDS, RECORDED_STARTS, WEB_RECORDED, GyroTimeInputError,
                                   TrustedStartRollError, nondefault_options, validate_feature_options, validate_initial_state)
from ..mag_gate_options import web_mag_gate

from . import grants
from .artifacts import is_gracefo_profile
from .errors import ClusterError

BUDGET = ("batch", "threads", "cache_mib", "pretrain_updates", "passes", "rounds", "warmup", "validate_every")
SCHEDULE = ("passes", "rounds", "warmup", "validate_every")
METHODS = ("c2", "c3", "c4", "c5", "c6", "c7")
INPUT = "학습할 데이터셋 또는 묶음 버전을 선택하세요."
COLLECTION_ONLY = "이 데이터는 데이터셋 관리에서 TRAIN·VALID로 분할한 묶음 버전을 선택하세요."


def _identifier(value):
    return isinstance(value, str) and re.fullmatch(r"[\w.-]{1,128}", value) and value not in (".", "..")


def validate(kind, inputs, params):
    from .jobs import _fields, _require, _uint
    from ..stage9_jobs import SENSOR_FIELDS, _group_gate, group_filter_variants, validate_group_options, validate_mode_options

    single = kind == "train_single"
    _fields(inputs, ("source",), ("test_windows", "pretrained") if single else ("test_windows",))
    _require(all(grants.is_digest(v) for v in inputs.values()))
    _fields(params, ("source", "name", "training") if single else ("source", "name", "training", "profile", "methods"),
            ("pretrained",) if single else ())
    _require(isinstance(params["name"], str) and len(params["name"]) <= 100)
    src = params["source"]
    _fields(src, ("kind", "origin_node_id", "origin_local_id", "fingerprint", "manifest_sha256", "split_sha256"),
            ("gyro_nominal_hz", "mag_rate_hz", "gracefo"))
    if "gracefo" in src:
        _require(src["gracefo"] is True)
    if "gyro_nominal_hz" in src:
        hz = src["gyro_nominal_hz"]
        _require(type(hz) in (int, float) and math.isfinite(hz) and hz > 0)
    if "mag_rate_hz" in src:
        mag = src["mag_rate_hz"]
        _require(type(mag) is int and mag > 0 and "gyro_nominal_hz" in src)
        _require(mag == 1 or src["gyro_nominal_hz"] % mag == 0)
    _require(src["kind"] in ("dataset", "collection") and grants.node_id(src["origin_node_id"])
             and _identifier(src["origin_local_id"]) and grants.is_digest(src["fingerprint"]))
    for key in ("manifest_sha256", "split_sha256"):
        _require(grants.is_digest(src[key]) if src["kind"] == "dataset" else src[key] is None)
    cfg = params["training"]
    mode = None
    if single:
        _require(isinstance(cfg, dict))
        mode = cfg.get("mode")
        _require(mode in ("raw", "sensor", "frozen", "joint"))
        keys = ("mode", "profile", "features", "batch", "threads", "cache_mib", "pretrain_updates")
        _fields(cfg, keys if mode == "sensor" else (*keys, *SCHEDULE), (*FIELDS, *MAG_GATE_FIELDS, "evaluate_valid"))
        _require((_identifier(cfg["profile"]) or is_gracefo_profile(cfg["profile"])) and type(cfg["features"]) is bool
                 and (not cfg["features"] or mode in ("joint", "frozen")))
        _require(("pretrained" in inputs) == ("pretrained" in params))
        if "pretrained" in inputs:
            _fields(params["pretrained"], ("sha256",))
            _require(mode in ("frozen", "joint") and grants.is_digest(params["pretrained"]["sha256"]))
    else:
        methods = params["methods"]
        _require(isinstance(methods, list) and methods and methods == [m for m in METHODS if m in methods])
        _require(_identifier(params["profile"]) or is_gracefo_profile(params["profile"]))
        required = {"batch", "threads", "cache_mib"}
        if any(m != "c3" for m in methods):
            required.add("pretrain_updates")
        if any(m != "c2" for m in methods):
            required.update(("passes", "validate_every"))
        _fields(cfg, required, (*BUDGET, *SENSOR_FIELDS, *MAG_GATE_FIELDS, "filter_variants", "evaluate_valid"))
    if "evaluate_valid" in cfg:
        _require(cfg["evaluate_valid"] is True)
    options = {key: cfg[key] for key in FIELDS if key in cfg}
    try:
        scale_values(options, required=src.get("gracefo") is True)
        if single:
            validate_mode_options(options, mode=mode, features=cfg["features"])
            variants = [options]
            gate = web_mag_gate(cfg, frozen=mode == "frozen", sigmoid=cfg.get("injection") == "gain_sigmoid")
        else:
            validate_group_options(options, methods)
            variants = group_filter_variants(cfg, methods)
            gate = _group_gate(cfg, methods, variants)
            if "filter_variants" in cfg:
                _require(variants != [{}] and cfg["filter_variants"] == variants)
            if any(m in ("c5", "c7") for m in methods):
                for variant in variants:
                    validate_feature_options({**options, **variant}, features=True)
        keep = WEB_RECORDED if "start" in options else ()
        _require(gate == {k: cfg[k] for k in MAG_GATE_FIELDS if k in cfg})
        _require(nondefault_options(options, features=cfg["features"] if single else False, keep=keep) == options)
    except GyroTimeInputError as exc:
        raise ClusterError(exc.reason) from exc
    except TrustedStartRollError as exc:
        raise ClusterError("trusted_start_batch_roll") from exc
    except ValueError as exc:
        raise ClusterError("invalid_request") from exc
    for key in BUDGET:
        if key not in cfg:
            continue
        if key == "pretrain_updates" and (mode == "raw" or "pretrained" in inputs):
            _require(cfg[key] is None)
        else:
            minimum = int(key not in ("warmup", "cache_mib", "pretrain_updates")
                          or key == "pretrain_updates" and (mode == "sensor" or not single and "pretrain_updates" in required))
            _require(_uint(cfg[key]) and cfg[key] >= minimum)
    if single and mode != "sensor":
        _require(cfg["warmup"] < cfg["rounds"] and (mode == "joint" or cfg["warmup"] == 0))
    if any(variant.get("feature_control") == "batch_roll" for variant in variants):
        _require(cfg["batch"] >= 2)


def _validate_children(rows):
    from .jobs import _require
    from ..stage9_jobs import GROUP_METHODS, MAX_FILTER_JOBS

    methods = [row["method"] for row in rows]
    expected = []
    for method in GROUP_METHODS:
        tag = method["id"]
        count = methods.count(tag)
        _require(method["features"] or count <= 1)
        expected.extend([tag] * count)
    _require(methods == expected and len(methods) - methods.count("c2") <= MAX_FILTER_JOBS)
    ids = {row["local_id"] for row in rows}
    _require(len(ids) == len(rows))
    for row in rows:
        _require(row["depends_on"] is None or row["depends_on"] in ids)


def validate_progress(kind, summary, *, evaluate_valid=False, evaluate_test=False):
    from .jobs import _fields, _id, _require, _uint

    evaluate_valid = evaluate_valid or kind == "evaluate_model"
    group = kind == "train_group"
    _fields(summary, ("children",) if group else ("training",))
    rows = summary["children"] if group else [summary["training"]]
    _require(isinstance(rows, list) and rows)
    for row in rows:
        fields = ("local_id", "method", "dependency_only", "depends_on", "status") if group else ()
        counters = ("evaluation_done", "evaluation_total") if evaluate_valid else ()
        test = ("test_done", "test_total") if evaluate_test else ()
        _fields(row, fields, ("round", "pretrain_step", "val_rms_deg", *counters, *test))
        if any(key in row for key in test):
            _require(all(_uint(row.get(key)) for key in test) and row["test_done"] <= row["test_total"])
        if any(key in row for key in counters):
            _require(all(_uint(row.get(key)) for key in counters) and row["evaluation_done"] <= row["evaluation_total"])
        if group:
            _require(_id(row["local_id"]) and type(row["dependency_only"]) is bool and
                     (row["depends_on"] is None or _id(row["depends_on"])) and
                     row["status"] in ("queued", "running", "done", "failed", "cancelled"))
        for key in ("round", "pretrain_step"):
            if key in row:
                _require(_uint(row[key]))
        if "val_rms_deg" in row:
            _require(type(row["val_rms_deg"]) in (int, float) and row["val_rms_deg"] >= 0)
    if group:
        _validate_children(rows)


def validate_result(kind, result, state, *, evaluate_valid=False, training=None, gyro_nominal_hz=10, mag_rate_hz=1):
    from .jobs import _fields, _id, _require, _uint

    evaluate_valid = evaluate_valid or kind == "evaluate_model"
    group = kind == "train_group"
    section = "children" if group else "run"
    _require(isinstance(result, dict) and isinstance(result.get("assets"), dict))
    evaluate_test = kind != "evaluate_model" and "test_windows" in result["assets"]
    optional = ["assets_reason"]
    if group and evaluate_valid:
        optional.append("cancelled_during_evaluation")
    if group and evaluate_test:
        optional.append("cancelled_during_test_evaluation")
    _fields(result, ("node_id", "local_id", "assets", section), optional)
    if kind == "evaluate_model":
        _fields(result["assets"], ("source", "model"))
        _require(grants.is_digest(result["assets"]["model"]))
    else:
        _fields(result["assets"], ("source",), ("test_windows",) if group else ("test_windows", "pretrained"))
    _require(all(grants.is_digest(v) for v in result["assets"].values()))
    if "assets_reason" in result:
        _require(result["assets_reason"] == "inventory_pending")
    entries = result[section] if group else [result[section]]
    _require(isinstance(entries, list) and entries)
    for record in entries:
        keys = ("method", "status", "selected_step", "selected_round", "best_rms_deg", "rounds",
                "checkpoint_sha256", "result_asset_id", "error")
        _fields(record, (*keys, "local_id", "dependency_only", "depends_on") if group else keys,
                (*WEB_RECORDED, *SCALE_FIELDS, "scale_usage", "initial_state", "initial_state_usage", "attitude_source", "gyro_nominal_hz", "mag_rate_hz", *(("evaluation",) if evaluate_valid else ()), *(("test",) if evaluate_test else ())))
        if evaluate_test and record["status"] == "done":
            _require("test" in record)
        if "test" in record:
            test = record["test"]
            metrics = ("rms_deg", "split_rms_deg", "mekf_rms_deg")
            _fields(test, ("state", "asset_id", "error", "windows", *metrics, "node_id"))
            complete = test["state"] == "complete"
            _require(complete or test["state"] in ("skipped", "failed"))
            _require(test["asset_id"] is None or complete and grants.is_digest(test["asset_id"]))
            _require(test["node_id"] == result["node_id"] or not complete and test["node_id"] is None)
            _require(test["error"] is None or isinstance(test["error"], str))
            _require(_uint(test["windows"]) or not complete and test["windows"] is None)
            for key in metrics:
                _require(test[key] is None or type(test[key]) in (int, float) and math.isfinite(test[key]) and test[key] >= 0)
        hz = record.get("gyro_nominal_hz", 10)
        _require(type(hz) in (int, float) and math.isfinite(hz) and hz > 0)
        mag = record.get("mag_rate_hz", 1)
        _require(type(mag) is int and mag > 0 and (mag == 1 or hz % mag == 0))
        if kind == "evaluate_model":
            _require("evaluation" in record and record["result_asset_id"] == result["assets"]["model"])
        if "evaluation" in record:
            evaluation = record["evaluation"]
            _fields(evaluation, ("state", "asset_id", "error", "windows", "split_rms_deg", "mekf_rms_deg"), ("fallback_windows",))
            if "fallback_windows" in evaluation:
                _require(_uint(evaluation["fallback_windows"]) and _uint(evaluation["windows"])
                         and evaluation["fallback_windows"] <= evaluation["windows"])
            _require(evaluation["state"] in ("complete", "failed", "skipped"))
            _require(evaluation["asset_id"] is None or (evaluation["state"] == "complete" and
                                                       grants.is_digest(evaluation["asset_id"])))
            _require(evaluation["error"] is None or isinstance(evaluation["error"], str))
            _require(evaluation["windows"] is None or _uint(evaluation["windows"]))
            for key in ("split_rms_deg", "mekf_rms_deg"):
                _require(evaluation[key] is None or type(evaluation[key]) in (int, float) and evaluation[key] >= 0)
        present = set(SCALE_FIELDS).intersection(record)
        for key in present:
            _require(FIELDS[key][1](record[key]))
        if present and record["status"] == "done":
            _require("scale_usage" in record)
        if "scale_usage" in record:
            usage = record["scale_usage"]
            _require(present and isinstance(usage, dict) and set(usage) == present
                     and all(v in ("사용", "이 모델에는 쓰이지 않음") for v in usage.values()))
            if training is not None:
                method = record["method"] or training.get("mode")
                _require(usage == scale_usage(
                    uses_cnn=method not in ("raw", "c3") and training.get("gyro_nn") != "affine",
                    uses_gain=method not in ("sensor", "c2"), fields=record))
        if training is not None and record["status"] == "done":
            if recorded_scales(record) != recorded_scales(training):
                raise ClusterError("training_mismatch", changed_keys=list(SCALE_FIELDS))
            if hz != gyro_nominal_hz:
                raise ClusterError("training_mismatch", changed_keys=["gyro_nominal_hz"])
            if mag != mag_rate_hz:
                raise ClusterError("training_mismatch", changed_keys=["mag_rate_hz"])
            expected = None if record["method"] == "c3" else training.get("gyro_dt_input")
            if record.get("gyro_dt_input") != expected:
                raise ClusterError("training_mismatch", changed_keys=["gyro_dt_input"])
            if training.get("start") in RECORDED_STARTS or record.get("start") in RECORDED_STARTS:
                for key in ("start", "initial_state"):
                    if record.get(key) != training.get(key):
                        raise ClusterError("training_mismatch", changed_keys=[key])
        if "initial_state" in record or record.get("start") in RECORDED_STARTS:
            try:
                values = validate_initial_state(record.get("start"), record.get("initial_state"))
            except ValueError as exc:
                raise ClusterError("invalid_request") from exc
            _require(values is not None)
        for key in ("attitude_source", "initial_state_usage"):
            if key in record:
                _require("initial_state" in record and isinstance(record[key], str))
        for key in WEB_RECORDED:
            if key in record:
                _require(FIELDS[key][1](record[key]))
        if group:
            _require(_id(record["local_id"]) and type(record["dependency_only"]) is bool
                     and (record["depends_on"] is None or _id(record["depends_on"])))
        else:
            _require(record["method"] is None)
        _require(record["status"] in ("done", "failed", "cancelled"))
        for key in ("selected_step", "selected_round", "rounds"):
            _require(record[key] is None or _uint(record[key]))
        for key in ("result_asset_id", "checkpoint_sha256"):
            _require(record[key] is None or grants.is_digest(record[key]))
        _require(record["best_rms_deg"] is None or type(record["best_rms_deg"]) in (int, float))
        _require(record["error"] is None or isinstance(record["error"], str))
    if group:
        _validate_children(entries)
    statuses = {row["status"] for row in entries}
    expected = "failed" if "failed" in statuses else "cancelled" if "cancelled" in statuses else "succeeded"
    if "cancelled_during_evaluation" in result:
        _require(result["cancelled_during_evaluation"] is True and statuses == {"done", "cancelled"}
                 and any(row["status"] == "done" and (row.get("evaluation") or {}).get("state") == "skipped"
                         for row in entries))
        expected = "succeeded"
    if "cancelled_during_test_evaluation" in result:
        _require(result["cancelled_during_test_evaluation"] is True and statuses == {"done", "cancelled"}
                 and any(row["status"] == "done" and (row.get("test") or {}).get("state") == "skipped"
                         for row in entries))
        expected = "succeeded"
    _require(state == expected)


def _asset(runtime, kind, aid):
    if not grants.is_digest(aid):
        raise ValueError(INPUT)
    query = {"kind": kind, "limit": 200}
    while True:
        page = runtime.agent.relay("/v1/catalog?" + urlencode(query))
        for asset in page["assets"]:
            if asset["asset_id"] == aid and asset["kind"] == kind:
                return asset
        if not page["next_cursor"]:
            raise ValueError(INPUT)
        query["cursor"] = page["next_cursor"]


def catalog_training_source(runtime, ref):
    from . import jobs

    jobs._fields(ref, ("kind", "asset_id"))
    if ref["kind"] not in ("dataset", "collection"):
        raise ValueError(INPUT)
    asset = _asset(runtime, ref["kind"], ref["asset_id"])
    alias = next((a for a in asset["aliases"] if a["usable_for_training"] and a["kind"] == ref["kind"]), None)
    if not asset["usable_for_training"] or not alias:
        if any(a.get("reason") == "missing_test_windows" for a in asset["aliases"]):
            raise ValueError("이 데이터에는 TEST 창이 없어 최종 평가를 할 수 없습니다.")
        if any(a.get("reason") == "filter_noise_pending" for a in asset["aliases"]):
            raise ValueError("이 실측 묶음의 필터 잡음(Q·R)이 아직 정해지지 않았습니다.")
        if any(a.get("reason") == "collection_only" for a in asset["aliases"]):
            raise ValueError(COLLECTION_ONLY)
        raise ValueError(INPUT)
    info = alias["summary"]
    if any(k not in info for k in ("profiles", "window_s", "train_windows", "validation_windows")):
        raise ValueError(INPUT)
    source = dict(info, kind=ref["kind"], id="asset:" + asset["asset_id"], label=alias["display_name"])
    return source, alias


def _test_windows(runtime, source_id, origin):
    query = {"kind": "test_windows", "origin": origin["origin_node_id"], "limit": 200}
    while True:
        page = runtime.agent.relay("/v1/catalog?" + urlencode(query))
        for asset in page["assets"]:
            if asset["kind"] == "test_windows" and any(
                    a["kind"] == "test_windows" and a["origin_node_id"] == origin["origin_node_id"]
                    and a["local_id"] == origin["local_id"] and a["summary"].get("source_asset_id") == source_id
                    for a in asset["aliases"]):
                return asset["asset_id"]
        if not page["next_cursor"]:
            raise ValueError("TEST 창 공유가 아직 준비되지 않았습니다. 잠시 후 다시 시도하세요.")
        query["cursor"] = page["next_cursor"]


def snapshot(runtime, body):
    from ..stage9_jobs import _group_plan, _settings, require_web_start, with_new_request_gyro
    from . import jobs

    kind, params = body["kind"], body["params"]
    single = kind == "train_single"
    optional = ("mode", "features", "pretrained") if single else ("methods", "pretrained", "filter_variants")
    jobs._fields(params, ("source",), ("name", "profile", *BUDGET, *optional, *FIELDS, *MAG_GATE_FIELDS, "evaluate_valid"))
    require_web_start(params)
    params = with_new_request_gyro(params)
    ref = params["source"]
    source, alias = catalog_training_source(runtime, ref)
    inputs = {"source": ref["asset_id"], "test_windows": _test_windows(runtime, ref["asset_id"], alias)}
    frozen = dict(name=params.get("name", ""), source=dict(kind=source["kind"], origin_node_id=alias["origin_node_id"],
                  origin_local_id=alias["local_id"], fingerprint=source["fingerprint"],
                  manifest_sha256=source.get("manifest_sha256"), split_sha256=source.get("split_sha256")))
    if source.get("gracefo") or source.get("gracefo_measured"):
        frozen["source"]["gracefo"] = True
    frozen["source"].update(gyro_nominal_hz=source.get("gyro_nominal_hz", 10), mag_rate_hz=source.get("mag_rate_hz", 1))
    if single:
        payload = dict(params)
        model = params.get("pretrained")
        kwargs = {}
        if model is not None:
            jobs._fields(model, ("asset_id", "sha256"))
            asset = _asset(runtime, "training_result", model["asset_id"])
            # The alias carries the input observed in the training history. A
            # missing ID denotes a legacy record. The target decides scientific
            # correspondence from the pinned config and the actual dataset.
            sources = [a.get("summary") or {} for a in asset["aliases"] if a["usable_for_training"]]
            if asset["schema"] != "stage9-sensor/1" or not any(
                    s.get("profile") == params.get("profile") and s.get("sha256") == model["sha256"]
                    and "input_asset_id" in s and (s["input_asset_id"] is None or grants.is_digest(s["input_asset_id"]))
                    for s in sources):
                raise ValueError("같은 프로파일의 사전학습 센서를 선택하세요.")
            inputs["pretrained"] = model["asset_id"]
            payload.update(pretrained="asset:" + model["asset_id"], pretrained_sha256=model["sha256"])
            kwargs["pretrained_asset"] = model["asset_id"]
            frozen["pretrained"] = {"sha256": model["sha256"]}
        settings = _settings(payload, source, **kwargs)
        frozen["training"] = {k: settings[k] for k in ("mode", "features", "profile", *BUDGET, *FIELDS, *MAG_GATE_FIELDS, "evaluate_valid")
                              if k in settings}
    else:
        plan = _group_plan(params, source)
        training = {k: params[k] for k in BUDGET if params.get(k) is not None}
        training.update(plan.get("options", {}))
        if params.get("evaluate_valid") is True:
            training["evaluate_valid"] = True
        if "filter_variants" in plan:
            training["filter_variants"] = plan["filter_variants"]
        frozen.update(methods=plan["methods"], profile=plan["profile"],
                      training=training)
    return jobs.validate_spec(dict(format=jobs.FORMAT, kind=kind, target_node_id=body["target_node_id"],
                                   inputs=inputs, params=frozen))
