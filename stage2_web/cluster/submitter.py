"""Freeze locally validated generation settings and retain a durable submission receipt."""
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
import re
import secrets
import threading
import time

from . import db, jobs, tle_history
from .artifact_scanners import _public_error, trajectory_item
from .errors import ClusterError


_submission_lock = threading.Lock()
KEY_HASHES = "_config_key_sha256"


class InvalidGeneration(ClusterError):
    """Only the local generation validator can supply a public validation message."""
    def __init__(self, message):
        super().__init__("invalid_generation")
        public = _public_error(message)
        if public and public != "local_error":
            self.args = (public,)


def catalog_paths(runtime):
    from srcs.configs.ground_stations import GROUND_STATION_CATALOG_PATH
    from srcs.configs.spacecraft import SPACECRAFT_CATALOG_PATH

    return (getattr(runtime, "catalog_path", SPACECRAFT_CATALOG_PATH),
            getattr(runtime, "ground_station_catalog_path", GROUND_STATION_CATALOG_PATH))


def json_config(cfg):
    from ..runs import _json_value

    cfg = json.loads(json.dumps(cfg, default=_json_value, allow_nan=False))
    if "tle" in cfg:
        cfg["tle"].pop("path", None)
    return cfg


def key_hashes(cfg):
    return {key: jobs.request_digest(value) for key, value in cfg.items()}


def references(document):
    """Release files a generation reads. TLE histories differ per PC and travel with the job instead."""
    from srcs.configs.orbit import BEE1012_TLE_PATH
    from srcs.configs.reaction_wheels import REACTION_WHEEL_CATALOG_PATH
    from srcs.configs.stage3 import RECEIPTS_PATH, SENSOR_MODEL_PATH
    from srcs.sensors.profiles import GRACEFO_SENSOR_MODEL_PATH
    from ..configuration import _selects_gracefo

    paths = {BEE1012_TLE_PATH, RECEIPTS_PATH, SENSOR_MODEL_PATH}
    if _selects_gracefo(document.get("stage3", {})):
        paths.add(GRACEFO_SENSOR_MODEL_PATH)
    if "actuator" in document:
        paths.add(REACTION_WHEEL_CATALOG_PATH)
    result = {}
    for path in sorted(paths):
        try:
            with path.open("rb") as stream:
                result[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
        except OSError:
            raise ClusterError("reference_data_missing", 400, missing=[path.name]) from None
    return result


def _shipped_history(runtime, document, resolve):
    """The TLE history copy sent with a job, checked by resolving again from exactly that copy."""
    from srcs.scenario.tle_catalog import get_tle_history

    shipped = tle_history.payload(get_tle_history(document["tle"]["history_id"]), document)
    # A sync between the two reads, or a copy that leaves out something generation needs,
    # stops here instead of on the node.
    copy = tle_history.materialize(tle_history.checked(shipped, document), tle_history.folder(runtime.store))
    before = resolve()
    with tle_history.pinned(copy):
        if resolve() != before:
            raise ValueError("TLE 이력이 제출하는 동안 갱신되었습니다. 다시 제출하세요.")
    return shipped


def _batch_snapshot(runtime, body):
    """Freeze a batch request. The node builds every scenario again and must reach the same plan."""
    from srcs.configs.ground_stations import (ground_station_settings, load_ground_station_catalog,
                                             select_ground_station_profile)
    from ..batch_plan import batch_sensor_output, build_batch_plan
    from ..configuration import build_config

    params = body["params"]
    if (not isinstance(params, dict) or set(params) != {"name", "request"} or not isinstance(params["request"], dict)
            or not isinstance(params["request"].get("base_config"), dict) or not isinstance(params["name"], str)):
        raise ClusterError("invalid_request")
    request = {k: deepcopy(v) for k, v in params["request"].items() if k not in ("request_id", "preview_token", "name")}
    catalogs = dict(zip(("catalog_path", "ground_station_catalog_path"), catalog_paths(runtime)))
    base = request["base_config"]
    first = build_batch_plan(runtime.store, {**request, "name": params["name"]}, edges_only=True, **catalogs)
    scenario = {k: v for k, v in base.items() if k not in ("name", "upload_id")}
    scenario["duration_s"] = request.get("duration_s", base.get("duration_s", 600))

    def resolved(document, epoch):
        effective = {**document, "stage3": batch_sensor_output(document.get("stage3", {}), request,
                                                               scenario["duration_s"])}
        if epoch is not None:
            effective["epoch_utc_iso"] = epoch
        return json_config(build_config(effective, memory_capacity=2**62, **catalogs))

    # A spacecraft or ground-station profile may exist only on this PC. Send the resolved values,
    # as a single remote generation does, so the node does not look the tags up in its catalogs.
    start = request.get("start_utc", base.get("epoch_utc_iso"))
    cfg = resolved(scenario, start)
    shipped_base = {k: v for k, v in base.items()
                    if k not in ("upload_id", "name", "spacecraft_profile", "ground_station_profile")}
    shipped_base["spacecraft"] = cfg["spacecraft"]
    attitude = dict(base.get("attitude", {}))
    if "ground_stations" in cfg["attitude"]:
        attitude["ground_stations"] = cfg["attitude"]["ground_stations"]
    else:
        catalog = load_ground_station_catalog(catalogs["ground_station_catalog_path"])
        station = select_ground_station_profile(catalog, base.get("ground_station_profile"))
        attitude["ground_stations"] = {station["station_id"]: ground_station_settings(station)}
    shipped_base["attitude"] = attitude
    unchanged = shipped_base == {k: v for k, v in base.items() if k not in ("upload_id", "name")}
    # The plan must be the one the node reaches from shipped_base. A kept browser preview of the
    # same request is reused when nothing had to be resolved.
    plan = unchanged and runtime.store.batches.staged_plan({**params["request"], "name": params["name"]}, **catalogs)
    if not plan:
        local = {**shipped_base, **({"upload_id": base["upload_id"]} if "upload_id" in base else {})}
        plan = build_batch_plan(runtime.store, {**request, "base_config": local, "name": params["name"]}, **catalogs)
        if first["edge_digests"] != plan["edge_digests"]:
            raise ValueError("우주선·지상국 설정을 이 PC의 값으로 확정하는 중에 시나리오가 달라졌습니다. 다시 제출하세요.")
    if not plan["name"]:
        raise ValueError("저장할 데이터셋 묶음의 이름을 입력하세요.")
    if not plan["can_split"]:
        raise ValueError(" ".join(plan["warnings"]))
    inputs = {}
    if base.get("orbit_source") == "external":
        inputs["trajectory"] = trajectory_item(runtime.inventory, base["upload_id"])["asset"]["asset_id"]
    extra = {}
    if tle_history.uses_history(base):
        # Compare the first and last scenarios: a copy that misses either end of the span shows there.
        shipped_scenario = {**shipped_base, "duration_s": scenario["duration_s"]}

        def ends():
            return [jobs.request_digest(resolved(shipped_scenario, epoch))
                    for epoch in (plan["first_utc"], plan["last_utc"])]
        extra["tle_history"] = _shipped_history(runtime, base, ends)
    spec = dict(format=jobs.FORMAT, target_node_id=body["target_node_id"], kind=body["kind"], inputs=inputs,
                params=dict(name=params["name"], request={**request, "base_config": shipped_base},
                            plan_token=plan["preview_token"], total_runs=plan["total_runs"],
                            references=references(shipped_base), **extra))
    jobs.validate_spec(spec)
    return spec


def _snapshot(runtime, body):
    if body["kind"] == "collection":
        return jobs.validate_spec(dict(format=jobs.FORMAT, kind="collection", inputs={},
                                       target_node_id=body["target_node_id"], params=body["params"]))
    if body["kind"] == "evaluate_model":
        from .evaluate_model import snapshot
        return snapshot(runtime, body)
    if body["kind"] in ("train_single", "train_group"):
        from .training_spec import snapshot
        return snapshot(runtime, body)
    if body["kind"] == "generate_batch":
        return _batch_snapshot(runtime, body)

    from srcs.configs.ground_stations import (ground_station_settings, load_ground_station_catalog,
                                             select_ground_station_profile)
    from ..submissions import generation_configuration

    params = body["params"]
    if not isinstance(params, dict) or set(params) != {"name", "document"} or not isinstance(params["document"], dict):
        raise ClusterError("invalid_request")
    source = params["document"]
    if "name" in source and source["name"] != params["name"]:
        raise ClusterError("invalid_request")
    catalogs = catalog_paths(runtime)
    _, cfg = generation_configuration(runtime.store, {**source, "name": params["name"]}, *catalogs)
    cfg = json_config(cfg)
    doc = {k: deepcopy(v) for k, v in source.items()
           if k not in ("name", "upload_id", "spacecraft_profile", "ground_station_profile")}
    for key in ("epoch_utc_iso", "duration_s", "orbit_source", "orbit", "cartesian", "spacecraft",
                "dynamics", "magnetic_field", "sampling", "ephemeris", "truth", "stage3"):
        if key in cfg:
            doc[key] = cfg[key]
    if "actuator" in cfg:
        doc["actuator"] = {k: value for k, value in cfg["actuator"].items() if k != "wheel_product"}
    if cfg["orbit_source"] == "tle":
        doc["tle"] = {**doc.get("tle", {}), "selection": cfg["tle"]["selection"]}
        if "history_id" in cfg["tle"]:
            doc["tle"]["history_id"] = cfg["tle"]["history_id"]
    # The local validator omits unused stations for sun pointing. Preserve the user's
    # selected station even in that case so the saved request explains the selection.
    attitude = {**doc.get("attitude", {}), **cfg["attitude"]}
    if "ground_stations" not in cfg["attitude"]:
        catalog = load_ground_station_catalog(catalogs[1])
        station = select_ground_station_profile(catalog, source.get("ground_station_profile"))
        if "ground_stations" not in attitude:
            attitude["ground_stations"] = {station["station_id"]: ground_station_settings(station)}
    doc["attitude"] = attitude
    doc[KEY_HASHES] = key_hashes(cfg)
    doc = json.loads(json.dumps(doc, allow_nan=False))
    inputs = {}
    if cfg["orbit_source"] == "external":
        item = trajectory_item(runtime.inventory, source["upload_id"])
        inputs["trajectory"] = item["asset"]["asset_id"]
    extra = {}
    if tle_history.uses_history(doc):
        def resolved():
            _, again = generation_configuration(runtime.store, {**source, "name": params["name"]}, *catalogs)
            return jobs.request_digest(json_config(again))
        if resolved() != jobs.request_digest(cfg):
            raise ValueError("TLE 이력이 제출하는 동안 갱신되었습니다. 다시 제출하세요.")
        extra["tle_history"] = _shipped_history(runtime, doc, resolved)
    spec = dict(format=jobs.FORMAT, target_node_id=body["target_node_id"], kind=body["kind"], inputs=inputs,
                params=dict(name=params["name"], document=doc, config_sha256=jobs.request_digest(cfg),
                            references=references(doc), **extra))
    jobs.validate_spec(spec)
    return spec


def submit(runtime, body):
    if not isinstance(body, dict):
        raise ClusterError("invalid_request")
    key = body.get("request_id", secrets.token_hex(16))
    if not isinstance(key, str) or not re.fullmatch("[a-f0-9]{32}", key):
        raise ClusterError("invalid_request")
    digest = jobs.request_digest({**body, "request_id": key})
    path = runtime.agent.store.path
    registering = body.get("kind") in ("train_single", "train_group", "evaluate_model")
    store = getattr(runtime, "store", None)
    guard = getattr(store, "registration", nullcontext)() if registering else nullcontext()
    with guard, _submission_lock:
        with db.transaction(path, write=False) as conn:
            row = conn.execute("SELECT body_sha256 FROM submissions WHERE request_id=?", (key,)).fetchone()
        if row:
            if digest != row[0]:
                raise ClusterError("request_conflict", 409, request_id=key)
        else:
            if body.keys() - {"request_id", "home_copy"} != {"kind", "params", "target_node_id"}:
                raise ClusterError("invalid_request")
            from .home_copy import eligible
            if "home_copy" in body and (type(body["home_copy"]) is not bool or not eligible(body)):
                raise ClusterError("invalid_request")
            if body["kind"] not in jobs.KINDS:
                raise ClusterError("invalid_request")
            try:
                spec = _snapshot(runtime, body)
            except ValueError as exc:
                if body["kind"] in jobs.GENERATION:
                    raise InvalidGeneration(str(exc)) from None
                err = ClusterError("invalid_training")
                message = _public_error(str(exc))
                if message and message != "local_error":
                    err.args = (message,)
                raise err from None
            except (OSError, KeyError, TypeError, OverflowError, RecursionError):
                raise ClusterError("invalid_request", 400) from None
            if registering:
                from .inventory import check_submission_inputs
                check_submission_inputs(store, spec["inputs"])
            stamp = time.time()
            # A batch carries its scenario, external trajectory included, as the request's base_config.
            scenario = (body["params"]["document"] if spec["kind"] == "generate"
                        else body["params"].get("request", {}).get("base_config", {}))
            with db.transaction(path) as conn:
                conn.execute("""INSERT INTO submissions(request_id,body_sha256,spec,request_sha256,target_node_id,
                    kind,job_id,state,created_at,updated_at) VALUES(?,?,?,?,?,?,NULL,'pending',?,?)""",
                             (key, digest, jobs.canonical_bytes(spec).decode(), jobs.request_digest(spec),
                              spec["target_node_id"], spec["kind"], stamp, stamp))
                if eligible(body):
                    conn.execute("INSERT INTO home_copy_choices VALUES (?,?)", (key, bool(body.get("home_copy"))))
                if "trajectory" in spec["inputs"]:
                    conn.execute("INSERT INTO job_inputs(job_id,asset_id,kind,local_id) VALUES(?,?,'trajectory',?)",
                                 ("request:" + key, spec["inputs"]["trajectory"], scenario["upload_id"]))
            if "trajectory" in spec["inputs"]:
                runtime.inventory.enqueue("job_input", scenario["upload_id"])
    return resend(runtime, key)


def resend(runtime, request_id):
    path = runtime.agent.store.path
    with db.transaction(path, write=False) as conn:
        saved = conn.execute("SELECT spec,request_sha256,job_id,state FROM submissions WHERE request_id=?", (request_id,)).fetchone()
        if conn.execute("SELECT 1 FROM agent_state,json_each(document,'$.retired_submissions') WHERE value=?",
                        (request_id,)).fetchone():
            raise ClusterError("unreconciled", 409)
    if saved is None:
        raise ClusterError("not_found", 404)
    spec = json.loads(saved["spec"])
    if saved["state"] == "following":
        return dict(state="evaluating", job_id=saved["job_id"], model_asset_id=spec["inputs"]["model"],
                    created=False, request_id=request_id, request_sha256=saved["request_sha256"])
    payload = {k: spec[k] for k in ("target_node_id", "inputs", "params", "kind")}
    try:
        reply = runtime.agent.relay("/v1/jobs", dict(payload, protocol_version=1, request_id=request_id))
        if (spec["kind"] == "evaluate_model" and reply.get("state") == "complete" and not spec["params"].get("force")
                and reply.get("model_asset_id") == spec["inputs"]["model"]
                and reply.get("request_sha256") == saved["request_sha256"] and reply.get("request_id") == request_id
                and re.fullmatch("[0-9a-f]{64}", str(reply.get("evaluation_asset_id")))):
            with db.transaction(path) as conn:
                conn.execute("UPDATE submissions SET state='evaluated',updated_at=? WHERE request_id=?", (time.time(), request_id))
            return reply
        if (reply.get("request_sha256") != saved["request_sha256"] or reply.get("request_id") != request_id
                or not re.fullmatch("[0-9a-f]{32}", str(reply.get("job_id"))) or type(reply.get("created")) is not bool):
            raise ClusterError("invalid_response", 502)
    except (ClusterError, OSError) as err:
        if isinstance(err, ClusterError) and err.status < 500:
            raise
        with db.transaction(path) as conn:
            conn.execute("UPDATE submissions SET state='unconfirmed',updated_at=? WHERE request_id=? AND job_id IS NULL",
                         (time.time(), request_id))
        raise ClusterError("submission_unconfirmed", 503, request_id=request_id) from None
    if reply.get("state") == "evaluating":
        if (spec["kind"] != "evaluate_model" or spec["params"].get("force") or reply["created"]
                or reply.get("model_asset_id") != spec["inputs"]["model"]):
            raise ClusterError("invalid_response", 502)
        with db.transaction(path) as conn:
            conn.execute("UPDATE submissions SET job_id=?,state='following',updated_at=? WHERE request_id=?",
                         (reply["job_id"], time.time(), request_id))
        return reply
    with db.transaction(path) as conn:
        conn.execute("UPDATE submissions SET job_id=?,state='confirmed',updated_at=? WHERE request_id=?",
                     (reply["job_id"], time.time(), request_id))
        conn.execute("UPDATE job_inputs SET job_id=? WHERE job_id=?", (reply["job_id"], "request:" + request_id))
        conn.execute("""INSERT OR IGNORE INTO home_copies(job_id,state)
            SELECT ?, 'pending' FROM home_copy_choices WHERE request_id=? AND requested=1""",
                     (reply["job_id"], request_id))
    return {k: reply[k] for k in ("job_id", "request_id", "request_sha256", "created")}
