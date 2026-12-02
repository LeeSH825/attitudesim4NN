"""Catalog snapshot and wire validation for versioned training inputs."""
import re
from urllib.parse import urlencode

from srcs.training.options import FIELDS, nondefault_options, option_fields

from . import grants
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
    from ..stage9_jobs import validate_group_options, validate_mode_options

    single = kind == "train_single"
    _fields(inputs, ("source",), ("pretrained",) if single else ())
    _require(all(grants.is_digest(v) for v in inputs.values()))
    _fields(params, ("source", "name", "training") if single else ("source", "name", "training", "profile", "methods"),
            ("pretrained",) if single else ())
    _require(isinstance(params["name"], str) and len(params["name"]) <= 100)
    src = params["source"]
    _fields(src, ("kind", "origin_node_id", "origin_local_id", "fingerprint", "manifest_sha256", "split_sha256"))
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
        _fields(cfg, keys if mode == "sensor" else (*keys, *SCHEDULE), FIELDS)
        _require(_identifier(cfg["profile"]) and type(cfg["features"]) is bool
                 and (not cfg["features"] or mode in ("joint", "frozen")))
        _require(("pretrained" in inputs) == ("pretrained" in params))
        if "pretrained" in inputs:
            _fields(params["pretrained"], ("sha256",))
            _require(mode in ("frozen", "joint") and grants.is_digest(params["pretrained"]["sha256"]))
    else:
        methods = params["methods"]
        _require(isinstance(methods, list) and methods and methods == [m for m in METHODS if m in methods])
        _require(_identifier(params["profile"]))
        required = {"batch", "threads", "cache_mib"}
        if any(m != "c3" for m in methods):
            required.add("pretrain_updates")
        if any(m != "c2" for m in methods):
            required.update(("passes", "validate_every"))
        _fields(cfg, required, (*BUDGET, *FIELDS))
    options = option_fields(cfg)
    try:
        _require(nondefault_options(options) == options)
        if single:
            validate_mode_options(options, mode=mode, features=cfg["features"])
        else:
            validate_group_options(options, methods)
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


def validate_progress(kind, summary):
    from .jobs import _fields, _id, _require, _uint

    group = kind == "train_group"
    _fields(summary, ("children",) if group else ("training",))
    rows = summary["children"] if group else [summary["training"]]
    _require(isinstance(rows, list) and 0 < len(rows) <= len(METHODS))
    methods = []
    for row in rows:
        fields = ("local_id", "method", "dependency_only", "depends_on", "status") if group else ()
        _fields(row, fields, ("round", "pretrain_step", "val_rms_deg"))
        if group:
            methods.append(row["method"])
            _require(_id(row["local_id"]) and type(row["dependency_only"]) is bool and
                     (row["depends_on"] is None or _id(row["depends_on"])) and
                     row["status"] in ("queued", "running", "done", "failed", "cancelled"))
        for key in ("round", "pretrain_step"):
            if key in row:
                _require(_uint(row[key]))
        if "val_rms_deg" in row:
            _require(type(row["val_rms_deg"]) in (int, float) and row["val_rms_deg"] >= 0)
    _require(methods == [m for m in METHODS if m in methods])


def validate_result(kind, result, state):
    from .jobs import _fields, _id, _require, _uint

    group = kind == "train_group"
    section = "children" if group else "run"
    _fields(result, ("node_id", "local_id", "assets", section), ("assets_reason",))
    _fields(result["assets"], ("source",), () if group else ("pretrained",))
    _require(all(grants.is_digest(v) for v in result["assets"].values()))
    if "assets_reason" in result:
        _require(result["assets_reason"] == "inventory_pending")
    entries = result[section] if group else [result[section]]
    _require(isinstance(entries, list) and 1 <= len(entries) <= len(METHODS))
    methods = []
    for record in entries:
        keys = ("method", "status", "selected_step", "selected_round", "best_rms_deg", "rounds",
                "checkpoint_sha256", "result_asset_id", "error")
        _fields(record, (*keys, "local_id", "dependency_only", "depends_on") if group else keys)
        if group:
            methods.append(record["method"])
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
    _require(methods == [m for m in METHODS if m in methods])
    statuses = {row["status"] for row in entries}
    expected = "failed" if "failed" in statuses else "cancelled" if "cancelled" in statuses else "succeeded"
    _require(state == expected)
    if group:
        ids = {row["local_id"] for row in entries}
        _require(len(ids) == len(entries) and all(row["depends_on"] is None or row["depends_on"] in ids
                                                   for row in entries))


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


def snapshot(runtime, body):
    from ..stage9_jobs import _group_plan, _settings
    from . import jobs

    kind, params = body["kind"], body["params"]
    single = kind == "train_single"
    optional = ("mode", "features", "pretrained") if single else ("methods", "pretrained")
    jobs._fields(params, ("source",), ("name", "profile", *BUDGET, *optional, *FIELDS))
    options = nondefault_options(option_fields(params))
    ref = params["source"]
    jobs._fields(ref, ("kind", "asset_id"))
    if ref["kind"] not in ("dataset", "collection"):
        raise ValueError(INPUT)
    asset = _asset(runtime, ref["kind"], ref["asset_id"])
    alias = next((a for a in asset["aliases"] if a["usable_for_training"] and a["kind"] == ref["kind"]), None)
    if not asset["usable_for_training"] or not alias:
        if any(a.get("reason") == "collection_only" for a in asset["aliases"]):
            raise ValueError(COLLECTION_ONLY)
        raise ValueError(INPUT)
    info = alias["summary"]
    if any(k not in info for k in ("profiles", "window_s", "train_windows", "validation_windows")):
        raise ValueError(INPUT)
    source = dict(info, kind=ref["kind"], id="asset:" + asset["asset_id"], label=alias["display_name"])
    inputs = {"source": asset["asset_id"]}
    frozen = dict(name=params.get("name", ""), source=dict(kind=source["kind"], origin_node_id=alias["origin_node_id"],
                  origin_local_id=alias["local_id"], fingerprint=info["fingerprint"],
                  manifest_sha256=info.get("manifest_sha256"), split_sha256=info.get("split_sha256")))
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
        frozen["training"] = {k: settings[k] for k in ("mode", "features", "profile", *BUDGET, *FIELDS)
                              if k in settings}
    else:
        plan = _group_plan(params, source)
        frozen.update(methods=plan["methods"], profile=plan["profile"],
                      training={**{k: params[k] for k in BUDGET if params.get(k) is not None}, **options})
    return jobs.validate_spec(dict(format=jobs.FORMAT, kind=kind, target_node_id=body["target_node_id"],
                                   inputs=inputs, params=frozen))
