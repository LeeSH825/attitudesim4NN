"""Freeze locally validated generation settings and retain a durable submission receipt."""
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

    paths = {BEE1012_TLE_PATH, RECEIPTS_PATH, SENSOR_MODEL_PATH}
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


def _snapshot(runtime, body):
    if body["kind"] in ("train_single", "train_group"):
        from .training_spec import snapshot
        return snapshot(runtime, body)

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
        from srcs.scenario.tle_catalog import get_tle_history

        shipped = tle_history.payload(get_tle_history(doc["tle"]["history_id"]), doc)
        # Resolve again from exactly what is sent. A sync between the two reads, or a copy that
        # leaves out something generation needs, stops here instead of on the node.
        copy = tle_history.materialize(tle_history.checked(shipped, doc), tle_history.folder(runtime.store))
        with tle_history.pinned(copy):
            _, again = generation_configuration(runtime.store, {**source, "name": params["name"]}, *catalogs)
        if jobs.request_digest(json_config(again)) != jobs.request_digest(cfg):
            raise ValueError("TLE 이력이 제출하는 동안 갱신되었습니다. 다시 제출하세요.")
        extra["tle_history"] = shipped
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
    with _submission_lock:
        with db.transaction(path, write=False) as conn:
            row = conn.execute("SELECT body_sha256 FROM submissions WHERE request_id=?", (key,)).fetchone()
        if row:
            if digest != row[0]:
                raise ClusterError("request_conflict", 409, request_id=key)
        else:
            if body.keys() - {"request_id"} != {"kind", "params", "target_node_id"}:
                raise ClusterError("invalid_request")
            if body["kind"] not in ("generate", "train_single", "train_group"):
                raise ClusterError("invalid_request")
            try:
                spec = _snapshot(runtime, body)
            except ValueError as exc:
                if body["kind"] == "generate":
                    raise InvalidGeneration(str(exc)) from None
                err = ClusterError("invalid_training")
                message = _public_error(str(exc))
                if message and message != "local_error":
                    err.args = (message,)
                raise err from None
            except (OSError, KeyError, TypeError, OverflowError, RecursionError):
                raise ClusterError("invalid_request", 400) from None
            stamp = time.time()
            with db.transaction(path) as conn:
                conn.execute("""INSERT INTO submissions(request_id,body_sha256,spec,request_sha256,target_node_id,
                    kind,job_id,state,created_at,updated_at) VALUES(?,?,?,?,?,?,NULL,'pending',?,?)""",
                             (key, digest, jobs.canonical_bytes(spec).decode(), jobs.request_digest(spec),
                              spec["target_node_id"], spec["kind"], stamp, stamp))
                if "trajectory" in spec["inputs"]:
                    conn.execute("INSERT INTO job_inputs(job_id,asset_id,kind,local_id) VALUES(?,?,'trajectory',?)",
                                 ("request:" + key, spec["inputs"]["trajectory"], body["params"]["document"]["upload_id"]))
            if "trajectory" in spec["inputs"]:
                runtime.inventory.enqueue("job_input", body["params"]["document"]["upload_id"])
    return resend(runtime, key)


def resend(runtime, request_id):
    path = runtime.agent.store.path
    with db.transaction(path, write=False) as conn:
        saved = conn.execute("SELECT spec,request_sha256 FROM submissions WHERE request_id=?", (request_id,)).fetchone()
        if conn.execute("SELECT 1 FROM agent_state,json_each(document,'$.retired_submissions') WHERE value=?",
                        (request_id,)).fetchone():
            raise ClusterError("unreconciled", 409)
    if saved is None:
        raise ClusterError("not_found", 404)
    spec = json.loads(saved["spec"])
    payload = {k: spec[k] for k in ("target_node_id", "inputs", "params", "kind")}
    try:
        reply = runtime.agent.relay("/v1/jobs", dict(payload, protocol_version=1, request_id=request_id))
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
    with db.transaction(path) as conn:
        conn.execute("UPDATE submissions SET job_id=?,state='confirmed',updated_at=? WHERE request_id=?",
                     (reply["job_id"], time.time(), request_id))
        conn.execute("UPDATE job_inputs SET job_id=? WHERE job_id=?", (reply["job_id"], "request:" + request_id))
    return {k: reply[k] for k in ("job_id", "request_id", "request_sha256", "created")}
