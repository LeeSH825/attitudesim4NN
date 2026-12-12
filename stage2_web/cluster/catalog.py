"""Inventory protocol v1. The caller owns authentication and the SQLite transaction."""
import base64
import binascii
import hashlib
import json
import math
import re
from urllib.parse import parse_qsl
from uuid import UUID

from srcs.training.options import FIELDS, RECORDED_STARTS, SCALE_FIELDS, WEB_RECORDED, validate_initial_state

from .artifacts import (EVALUATION_DEPENDENCY, EVALUATION_RESULTS, ORIGINAL_COLLECTION, ORIGINAL_RUN,
                        SCHEMAS, TEST_COLLECTION, TEST_DATASET)
from .errors import ClusterError


MIGRATION = """
CREATE TABLE assets(
    asset_id TEXT PRIMARY KEY, kind TEXT NOT NULL, schema TEXT NOT NULL, bytes INTEGER NOT NULL,
    file_count INTEGER NOT NULL, dependencies TEXT NOT NULL);
CREATE TABLE aliases(
    origin_node_id TEXT NOT NULL REFERENCES nodes(node_id), kind TEXT NOT NULL, local_id TEXT NOT NULL,
    revision INTEGER NOT NULL, asset_id TEXT REFERENCES assets, scope TEXT NOT NULL, item TEXT NOT NULL,
    observed_at REAL NOT NULL, PRIMARY KEY(origin_node_id,kind,local_id));
CREATE INDEX aliases_by_asset ON aliases(asset_id,origin_node_id);
CREATE TABLE replicas(
    asset_id TEXT NOT NULL REFERENCES assets, node_id TEXT NOT NULL REFERENCES nodes(node_id),
    availability TEXT NOT NULL, verified_at REAL, last_success_at REAL, error TEXT,
    PRIMARY KEY(asset_id,node_id));
CREATE TABLE histories(
    origin_node_id TEXT NOT NULL, kind TEXT NOT NULL, local_run_id TEXT NOT NULL, record TEXT NOT NULL,
    PRIMARY KEY(origin_node_id,kind,local_run_id),
    FOREIGN KEY(origin_node_id,kind,local_run_id) REFERENCES aliases(origin_node_id,kind,local_id)
    ON DELETE CASCADE);
CREATE TABLE inventory_cursors(
    node_id TEXT PRIMARY KEY REFERENCES nodes(node_id), epoch TEXT NOT NULL, seq INTEGER NOT NULL);
CREATE TABLE inventory_snapshots(
    node_id TEXT NOT NULL REFERENCES nodes(node_id), snapshot_id TEXT NOT NULL,
    epoch TEXT NOT NULL, start_seq INTEGER NOT NULL, end_digest TEXT,
    PRIMARY KEY(node_id,snapshot_id));
CREATE TABLE inventory_pages(
    node_id TEXT NOT NULL, snapshot_id TEXT NOT NULL, page INTEGER NOT NULL, items TEXT NOT NULL,
    PRIMARY KEY(node_id,snapshot_id,page),
    FOREIGN KEY(node_id,snapshot_id) REFERENCES inventory_snapshots ON DELETE CASCADE);
"""
SCOPES = {"job_input", "generation", "project_dataset", "sample_dataset", "collection", "training", "stage9_model"}
ALIAS_KINDS = {"dataset", "collection", "training", "generation", "trajectory", "training_curve", "evaluation",
               "test_windows", "test_evaluation", "test_arrays", "original_copy"}
HISTORY_KEYS = set("""local_run_id group_id method mode features sensor_nn joint status input split profile
    selected_round selected_step metrics error result_asset_id created_at last_record pretrained children start gyro_nn gyro_dt_input initial_state
    methods stage3_published include_in_zip curve_asset_id""".split())
ITEM_REQUIRED = set("""kind local_id display_name status asset revision scope availability verified_at
    last_success_at error usable_for_training""".split())
ITEM_OPTIONAL = set("""reason history restrictions source_verification legacy_format unverified_files files via
    members summary downloadable scopes files_total unverified_files_total""".split())
# Metadata is displayed on other computers. Never persist private key fields or absolute paths.
ABSOLUTE = re.compile(r"(?:[A-Za-z]:[\\/]|\\\\|(?:^|[\s\"'(=])/)")
PRIVATE_KEY = re.compile(r"(?:^|_)(?:private_key|invite_code|login_code|session_cookie|csrf|challenge)(?:_|$)", re.I)
HEX64 = re.compile("[0-9a-f]{64}")
HEX32 = re.compile("[0-9a-f]{32}")
# A 20,000-member collection's entry (about 270 bytes per member) fits; see transport.RESPONSE_LIMITS.
MAX_RESPONSE = 12 * 1024 * 1024
# A collection and its member datasets in one transfer plan. The coordinator signs every grant
# while it holds its write lock (about 2 s for 20,000), and the receiver leases each member.
MAX_GRAPH_ASSETS = 20_001
MAX_INT = 2**63 - 1


def _require(test):
    if not test:
        raise ClusterError("invalid_request", 400)


def _resync(detail):
    raise ClusterError("inventory_resync", 409, detail=detail)


def _keys(value, required, optional=()):
    _require(isinstance(value, dict) and set(required) <= value.keys() <= set(required) | set(optional))


def _text(value, maximum=512):
    _require(isinstance(value, str) and 0 < len(value) <= maximum and "\x00" not in value)


def _integer(value):
    _require(type(value) is int and 0 <= value <= MAX_INT)


def _hash(value, regex=HEX64):
    _require(isinstance(value, str) and regex.fullmatch(value))


def _enum(value, allowed):
    _require(isinstance(value, str) and value in allowed)


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _public(value, depth=0):
    _require(depth <= 12)
    if isinstance(value, dict):
        for k, v in value.items():
            _text(k)
            _require(not PRIVATE_KEY.search(k) and not ABSOLUTE.search(k))
            _public(v, depth + 1)
    elif isinstance(value, list):
        for v in value:
            _public(v, depth + 1)
    elif isinstance(value, str):
        _require(len(value) <= 16384 and "\x00" not in value and not ABSOLUTE.search(value)
                 and "PRIVATE KEY-----" not in value)
        try:
            value.encode("utf-8")
        except UnicodeError:
            raise ClusterError("invalid_request") from None
    elif type(value) is float:
        _require(math.isfinite(value))
    else:
        _require(value is None or type(value) in (int, bool))


def _asset(value, alias_kind):
    _keys(value, ("kind", "schema", "bytes", "asset_id", "file_count", "dependencies"))
    _hash(value["asset_id"])
    kind = {"generation": "generation_result", "training": "training_result", "evaluation": "evaluation_result",
            "test_evaluation": "test_evaluation_result", "test_arrays": "test_evaluation_arrays"}.get(alias_kind, alias_kind)
    _require(value["kind"] == kind)
    _enum(value["schema"], SCHEMAS[kind])
    _integer(value["bytes"])
    _integer(value["file_count"])
    _require(value["file_count"] > 0 and isinstance(value["dependencies"], dict))
    for key, dependency in value["dependencies"].items():
        _text(key)
        _hash(dependency)
    if kind == "generation_result":
        _require(set(value["dependencies"]) <= {"trajectory"})
    elif kind in EVALUATION_RESULTS:
        _require(set(value["dependencies"]) == {EVALUATION_DEPENDENCY[kind]})
    elif value["schema"] == ORIGINAL_COLLECTION:
        _require(value["dependencies"] and all(HEX32.fullmatch(k) for k in value["dependencies"]))
    elif kind != "collection":
        _require(not value["dependencies"])


def _identity(kind, local_id):
    _enum(kind, ALIAS_KINDS)
    _text(local_id)
    if kind in ("evaluation", "test_evaluation", "test_arrays", "original_copy"):
        _require(HEX32.fullmatch(local_id))
    _require(not ABSOLUTE.search(local_id) and "\\" not in local_id
             and all(p not in ("", ".", "..") for p in local_id.split("/")))


def _numbers(value):
    _require(isinstance(value, dict))
    for key, number in value.items():
        _require(re.fullmatch("[A-Za-z][A-Za-z0-9_]{0,63}", key))
        if isinstance(number, dict):
            _numbers(number)
        else:
            _require(type(number) in (float, int))


def _sample_rates(record):
    if "gyro_nominal_hz" in record:
        hz = record["gyro_nominal_hz"]
        _require(type(hz) in (int, float) and math.isfinite(hz) and hz > 0)
    if "mag_rate_hz" in record:
        mag = record["mag_rate_hz"]
        _require(type(mag) is int and mag > 0 and "gyro_nominal_hz" in record)
        _require(mag == 1 or record["gyro_nominal_hz"] % mag == 0)


def _history(record, kind, local_id):
    allowed = HISTORY_KEYS.union(SCALE_FIELDS, {"scale_usage", "gyro_nominal_hz", "mag_rate_hz"}) if kind == "training" else HISTORY_KEYS
    _keys(record, (), allowed)
    _require(kind in ("training", "generation") and record.get("local_run_id", local_id) == local_id)
    for key in ("features", "sensor_nn", "joint", "stage3_published", "include_in_zip"):
        if record.get(key) is not None:
            _require(type(record[key]) is bool)
    _sample_rates(record)
    if "scale_usage" in record:
        usage = record["scale_usage"]
        present = set(SCALE_FIELDS).intersection(record)
        _require(present and isinstance(usage, dict) and set(usage) == present
                 and all(v in ("사용", "이 모델에는 쓰이지 않음") for v in usage.values()))
    for key in (*WEB_RECORDED, *SCALE_FIELDS):
        if key in record:
            _require(kind == "training" and FIELDS[key][1](record[key]))
    if "initial_state" in record or record.get("start") in RECORDED_STARTS:
        try:
            valid = validate_initial_state(record.get("start"), record.get("initial_state"))
        except ValueError:
            valid = None
        _require(kind == "training" and valid is not None)
    for key in ("group_id", "method", "mode", "status", "profile", "error"):
        if record.get(key) is not None:
            _text(record[key], 16384)
    created = record.get("created_at")
    if created is not None:
        _require(type(created) in (str, int, float))
    for key in ("selected_round", "selected_step"):
        if record.get(key) is not None:
            _integer(record[key])
    for key in ("methods", "children"):
        if record.get(key) is not None:
            _require(isinstance(record[key], list))
            for ident in record[key]:
                _text(ident)
    for key in ("result_asset_id", "curve_asset_id"):
        if record.get(key) is not None:
            _hash(record[key])
    for key in ("metrics", "last_record"):
        if record.get(key) is not None:
            _numbers(record[key])
    if record.get("input") is not None:
        source = record["input"]
        _keys(source, (), ("kind", "id", "label", "fingerprint", "manifest_sha256", "split_sha256", "asset_id"))
        for key, content in source.items():
            if content is not None:
                _text(content)
                if key in ("manifest_sha256", "split_sha256", "asset_id"):
                    _hash(content)
    if record.get("split") is not None:
        _keys(record["split"], (), ("train_windows", "validation_windows"))
        for count in record["split"].values():
            if count is not None:
                _integer(count)
    if record.get("pretrained") is not None:
        p = record["pretrained"]
        _keys(p, ("id",), ("sha256",))
        _text(p["id"])
        if p.get("sha256") is not None:
            _hash(p["sha256"])


def _item(value):
    _keys(value, ITEM_REQUIRED, ITEM_OPTIONAL)
    _public(value)
    kind = value["kind"]
    _identity(kind, value["local_id"])
    _enum(value["scope"], SCOPES)
    _enum(value["availability"], ("confirmed", "hashing", "read_failed"))
    _integer(value["revision"])
    _text(value["display_name"])
    _text(value["status"])
    for key in ("verified_at", "last_success_at"):
        stamp = value[key]
        _require(stamp is None or type(stamp) in (int, float) and 0 <= stamp <= MAX_INT)
    if value["error"] is not None:
        _text(value["error"])
    if value.get("reason") is not None:
        _text(value["reason"])
    if value.get("via") is not None:
        _enum(value["via"], ("collection",))
    for key in ("usable_for_training", "legacy_format", "downloadable"):
        if key in value:
            _require(type(value[key]) is bool)
    if value["asset"] is not None:
        _asset(value["asset"], kind)
        _require(value["availability"] != "hashing")
    for key in ("restrictions", "files", "unverified_files", "scopes"):
        if key in value:
            _require(isinstance(value[key], list))
            for entry in value[key]:
                _text(entry)
                if key == "scopes":
                    _enum(entry, SCOPES)
    if value.get("source_verification") is not None:
        _enum(value["source_verification"], ("verified", "partial"))
    for key in ("files", "unverified_files"):
        if key + "_total" in value:
            total = value[key + "_total"]
            _integer(total)
            _require(key in value and len(value[key]) <= total)
    if value.get("history") is not None:
        _history(value["history"], kind, value["local_id"])
    if "members" in value:
        _require(isinstance(value["members"], list))
        for member in value["members"]:
            _keys(member, ("local_id", "status", "reason", "asset_id"), ("last_success_at",))
            stamp = member.get("last_success_at")
            _require(stamp is None or type(stamp) in (int, float) and 0 <= stamp <= MAX_INT)
            _identity("dataset", member["local_id"])
            _text(member["status"])
            if member["reason"] is not None:
                _text(member["reason"])
            if member["asset_id"] is not None:
                _hash(member["asset_id"])
    if value.get("summary") is not None:
        summary = value["summary"]
        if kind == "training":
            _keys(summary, (), ("profile", "sha256", "input_asset_id", "gracefo", "test_evaluation"))
            if "test_evaluation" in summary:
                _enum(summary["test_evaluation"], ("complete", "failed", "skipped"))
            if "gracefo" in summary:
                _require(isinstance(summary["gracefo"], dict))
                _public(summary["gracefo"])
            for key in ("sha256", "input_asset_id"):
                if summary.get(key) is not None:
                    _hash(summary[key])
            if summary.get("profile") is not None:
                _text(summary["profile"])
        elif kind == "original_copy":
            _require(value["asset"] and not value["usable_for_training"])
            if value["asset"]["schema"] == ORIGINAL_RUN:
                _keys(summary, ("manifest_sha256", "split_sha256"))
                _hash(summary["split_sha256"])
            else:
                _keys(summary, ("manifest_sha256",), ("batch_id",))
                if "batch_id" in summary:
                    _hash(summary["batch_id"], HEX32)
            _hash(summary["manifest_sha256"])
        elif kind == "test_windows":
            source = summary.get("source_kind")
            _enum(source, ("dataset", "collection"))
            fields = ("manifest_sha256", "split_sha256") if source == "dataset" else ("collection_sha256",)
            _keys(summary, ("source_kind", "source_asset_id", "test_windows", *fields))
            _integer(summary["test_windows"])
            _require(summary["test_windows"] > 0 and not value["usable_for_training"] and value["asset"]
                     and value["asset"]["schema"] == (TEST_DATASET if source == "dataset" else TEST_COLLECTION))
            for key in ("source_asset_id", *fields):
                _hash(summary[key])
        elif kind == "test_arrays":
            _keys(summary, ("test_evaluation_result",))
            _hash(summary["test_evaluation_result"])
            _require(value["asset"] and not value["usable_for_training"] and summary == value["asset"]["dependencies"])
        elif kind in ("evaluation", "test_evaluation"):
            base = ("training_result", "windows", "split_rms_deg", "mekf_rms_deg")
            if kind == "evaluation":
                _keys(summary, base,
                      ("checkpoint_sha256", "fingerprint", "manifest_sha256", "split_sha256", "node_id", "fallback_windows"))
            else:
                _keys(summary, (*base, "rms_deg", "checkpoint_sha256", "manifest_sha256", "node_id"))
                _require(summary["node_id"] is not None and not value["usable_for_training"])
            for field in ("checkpoint_sha256", "fingerprint", "manifest_sha256", "split_sha256"):
                if field in summary:
                    _hash(summary[field])
            if summary.get("node_id") is not None:
                from .grants import node_id
                _require(node_id(summary["node_id"]))
            _hash(summary["training_result"])
            _require(value.get("asset") and summary["training_result"] == value["asset"]["dependencies"]["training_result"])
            _integer(summary["windows"])
            if "fallback_windows" in summary:
                _integer(summary["fallback_windows"])
                _require(summary["fallback_windows"] <= summary["windows"])
            for key in ("split_rms_deg", "mekf_rms_deg", "rms_deg"):
                if key not in summary:
                    continue
                _require(summary[key] is None or type(summary[key]) in (int, float) and summary[key] >= 0)
        else:
            _keys(summary, (), ("manifest_sha256", "protocol_sha256", "split_sha256", "fingerprint",
                                "recorded_starts", "gracefo_measured", "gracefo", "window_s", "gyro_nominal_hz", "mag_rate_hz",
                                "train_windows", "validation_windows", "test_windows", "previous_selection_fingerprint",
                                "archived_selection_fingerprint", "profiles", "mag_gate_no_disturbance_profiles",
                                "mag_gate_no_clean_profiles"))
            for key in ("previous_selection_fingerprint", "archived_selection_fingerprint"):
                if key in summary:
                    _hash(summary[key])
            for key in ("train_windows", "validation_windows", "test_windows"):
                if key in summary:
                    _integer(summary[key])
            if "gracefo" in summary:
                _require(isinstance(summary["gracefo"], dict))
                _public(summary["gracefo"])
            if "recorded_starts" in summary or "gracefo_measured" in summary:
                _require(summary.get("recorded_starts") == list(RECORDED_STARTS) and type(summary.get("gracefo_measured")) is bool)
            _sample_rates(summary)
            if summary.get("window_s") is not None:
                _require(type(summary["window_s"]) in (int, float))
            if "profiles" in summary:
                _require(isinstance(summary["profiles"], list))
                for profile in summary["profiles"]:
                    _text(profile)
            for key in ("mag_gate_no_disturbance_profiles", "mag_gate_no_clean_profiles"):
                if key in summary:
                    unavailable = summary[key]
                    _require(isinstance(unavailable, list) and all(p in summary.get("profiles", ()) for p in unavailable))
    return value


def cursor(conn, node):
    row = conn.execute("SELECT epoch,seq FROM inventory_cursors WHERE node_id=?", (node,)).fetchone()
    return dict(row) if row else None


def _advance(conn, node, epoch, seq):
    conn.execute("""INSERT INTO inventory_cursors VALUES(?,?,?) ON CONFLICT(node_id) DO UPDATE SET
                    epoch=excluded.epoch,seq=excluded.seq""", (node, epoch, seq))
    return {"epoch": epoch, "seq": seq}


def _store_asset(conn, a, *, validate_only=False):
    aid = a["asset_id"]
    fields = (a["kind"], a["schema"], a["bytes"], a["file_count"], _json(a["dependencies"]))
    row = conn.execute("SELECT kind,schema,bytes,file_count,dependencies FROM assets WHERE asset_id=?",
                       (aid,)).fetchone()
    if row is None and not validate_only:
        conn.execute("INSERT INTO assets VALUES(?,?,?,?,?,?)", (aid, *fields))
    elif row is not None and tuple(row) != fields:
        raise ClusterError("asset_conflict", 400)
    return aid


def _modify(conn, node, kind, local_id, value, now, touched):
    key = (node, kind, local_id)
    old = conn.execute("SELECT item,asset_id FROM aliases WHERE origin_node_id=? AND kind=? AND local_id=?",
                       key).fetchone()
    if old and old["asset_id"]:
        touched.add(old["asset_id"])
    if value is None:
        conn.execute("DELETE FROM aliases WHERE origin_node_id=? AND kind=? AND local_id=?", key)
        return
    if old and value["availability"] == "read_failed":
        previous = json.loads(old["item"])
        if previous["last_success_at"] is not None:
            if value["asset"]:
                _store_asset(conn, value["asset"], validate_only=True)
            value = {**previous, "availability": "read_failed", "error": value["error"],
                     "scope": value["scope"], "scopes": value.get("scopes", [value["scope"]])}
    asset_id = _store_asset(conn, value["asset"]) if value["asset"] else None
    if asset_id:
        touched.add(asset_id)
    conn.execute("""INSERT INTO aliases VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(origin_node_id,kind,local_id)
                    DO UPDATE SET revision=excluded.revision,asset_id=excluded.asset_id,scope=excluded.scope,
                    item=excluded.item,observed_at=excluded.observed_at""",
                 (*key, value["revision"], asset_id, value["scope"], _json(value), now))
    if kind in ("training", "generation"):
        history = {**(value.get("history") or {}), "origin_node_id": node, "local_run_id": local_id,
                   "status": value["status"], "result_asset_id": asset_id}
        conn.execute("""INSERT INTO histories VALUES(?,?,?,?) ON CONFLICT(origin_node_id,kind,local_run_id)
                        DO UPDATE SET record=excluded.record""", (*key, _json(history)))
        if kind == "training" and history.get("curve_asset_id") and asset_id:
            from .result_views import attach_late_curves
            attach_late_curves(conn, history)


def _replicas(conn, node, touched):
    for aid in touched:
        aliases = [json.loads(r[0]) for r in conn.execute(
            "SELECT item FROM aliases WHERE origin_node_id=? AND asset_id=?", (node, aid))]
        if not aliases:
            conn.execute("DELETE FROM replicas WHERE node_id=? AND asset_id=?", (node, aid))
            continue
        # Any verified local alias suffices, including when another alias became unreadable.
        best = max(aliases, key=lambda a: (a["availability"] == "confirmed", a["last_success_at"] or 0))
        conn.execute("""INSERT INTO replicas VALUES(?,?,?,?,?,?) ON CONFLICT(asset_id,node_id) DO UPDATE SET
                        availability=excluded.availability,verified_at=excluded.verified_at,
                        last_success_at=excluded.last_success_at,error=excluded.error""",
                     (aid, node, best["availability"], best["verified_at"], best["last_success_at"], best["error"]))


def _snapshot(conn, node, body, current, now):
    page_mode = body["mode"] == "snapshot"
    common = ("protocol_version", "mode", "epoch", "snapshot_id", "start_seq")
    _keys(body, (*common, *(("page", "items") if page_mode else ("pages", "count", "scopes"))))
    epoch, sid, start = body["epoch"], body["snapshot_id"], body["start_seq"]
    _hash(sid, HEX32)
    _integer(start)
    key = node, sid
    saved = conn.execute("SELECT * FROM inventory_snapshots WHERE node_id=? AND snapshot_id=?", key).fetchone()
    if saved and saved["end_digest"] == "superseded":
        _resync("stale_snapshot")
    if saved and (saved["epoch"] != epoch or saved["start_seq"] != start):
        _resync("snapshot_conflict")
    if page_mode:
        _integer(body["page"])
        _require(isinstance(body["items"], list) and body["items"])
        for item in body["items"]:
            _item(item)
            if item["asset"]:
                _store_asset(conn, item["asset"], validate_only=True)
    else:
        _integer(body["pages"])
        _integer(body["count"])
        _require(isinstance(body["scopes"], list))
        scopes = {}
        for s in body["scopes"]:
            _keys(s, ("scope", "status", "error"))
            _enum(s["scope"], SCOPES)
            _enum(s["status"], ("confirmed", "read_failed", "absent"))
            _require(s["error"] is None or isinstance(s["error"], str))
            _public(s)
            _require(s["scope"] not in scopes)
            scopes[s["scope"]] = s["status"]
        end_digest = hashlib.sha256(_json(body).encode()).hexdigest()
    if saved and saved["end_digest"] is not None:
        if not page_mode and end_digest != saved["end_digest"]:
            _resync("snapshot_conflict")
        return {"epoch": epoch, "seq": start}
    if current:
        if current["epoch"] == epoch and start < current["seq"]:
            _resync("stale_snapshot")
        if current["epoch"] != epoch and conn.execute("""SELECT 1 FROM inventory_snapshots
                WHERE node_id=? AND epoch=? AND end_digest IS NOT NULL LIMIT 1""", (node, epoch)).fetchone():
            _resync("stale_epoch")
    if not saved:
        conn.execute("INSERT INTO inventory_snapshots VALUES(?,?,?,?,NULL)", (*key, epoch, start))
    if page_mode:
        page_key = (*key, body["page"])
        wire = _json(body["items"])
        old = conn.execute("SELECT items FROM inventory_pages WHERE node_id=? AND snapshot_id=? AND page=?",
                           page_key).fetchone()
        if old is None:
            conn.execute("INSERT INTO inventory_pages VALUES(?,?,?,?)", (*page_key, wire))
        elif old[0] != wire:
            _resync("page_conflict")
        return current

    seen, touched = set(), set()
    pages = 0
    for row in conn.execute("SELECT page,items FROM inventory_pages WHERE node_id=? AND snapshot_id=? ORDER BY page", key):
        if row["page"] != pages:
            _resync("missing_page")
        pages += 1
        for item in json.loads(row["items"]):
            identity = item["kind"], item["local_id"]
            if identity in seen:
                _resync("duplicate_item")
            seen.add(identity)
            _modify(conn, node, *identity, item, now, touched)
    if pages != body["pages"] or len(seen) != body["count"]:
        _resync("incomplete_snapshot")
    old = conn.execute("SELECT kind,local_id,scope,item FROM aliases WHERE origin_node_id=?", (node,)).fetchall()
    for row in old:
        identity = row["kind"], row["local_id"]
        if identity not in seen:
            owners = json.loads(row["item"]).get("scopes", [row["scope"]])
            if not any(scopes.get(s) == "read_failed" for s in owners):
                _modify(conn, node, *identity, None, now, touched)
    _replicas(conn, node, touched)
    conn.execute("DELETE FROM inventory_pages WHERE node_id=?", (node,))
    conn.execute("UPDATE inventory_snapshots SET end_digest=? WHERE node_id=? AND snapshot_id=?", (end_digest, *key))
    conn.execute("UPDATE inventory_snapshots SET end_digest='superseded' WHERE node_id=? AND end_digest IS NULL", (node,))
    return _advance(conn, node, epoch, start)


def receive(conn, node, body, now):
    _require(isinstance(body, dict))
    if type(body.get("protocol_version")) is not int or body["protocol_version"] != 1:
        raise ClusterError("unsupported_protocol", 400)
    mode, epoch = body.get("mode"), body.get("epoch")
    _enum(mode, ("snapshot", "snapshot_end", "delta"))
    _hash(epoch, HEX32)
    current = cursor(conn, node)
    if mode != "delta":
        return {"cursor": _snapshot(conn, node, body, current, now)}
    _keys(body, ("mode", "epoch", "events", "protocol_version"))
    _require(isinstance(body["events"], list))
    if not current or current["epoch"] != epoch:
        _resync("unknown_epoch")
    last = current["seq"]
    touched = set()
    for event in body["events"]:
        _require(isinstance(event, dict))
        op = event.get("op")
        _enum(op, ("upsert", "delete"))
        _keys(event, ("op", "seq", "item") if op == "upsert" else ("op", "seq", "kind", "local_id"))
        seq = event["seq"]
        _integer(seq)
        if op == "upsert":
            item = _item(event["item"])
            kind, local_id = item["kind"], item["local_id"]
        else:
            item = None
            kind, local_id = event["kind"], event["local_id"]
            _identity(kind, local_id)
        if seq <= current["seq"]:
            continue
        if seq != last + 1:
            _resync("sequence_gap")
        _modify(conn, node, kind, local_id, item, now, touched)
        last = seq
    if last != current["seq"]:
        _replicas(conn, node, touched)
        current = _advance(conn, node, epoch, last)
    return {"cursor": current}


def transfer_assets(conn, root, *, include_members=True):
    """Postorder traversal also bounds and detects malformed catalog dependency graphs."""
    stack = [(root, False)]
    opened = {}
    done = set()
    while stack:
        aid, leaving = stack.pop()
        if aid in done:
            continue
        if leaving:
            done.add(aid)
            yield opened.pop(aid)
            continue
        if aid in opened:
            raise ClusterError("invalid_request")
        if len(opened) + len(done) >= MAX_GRAPH_ASSETS:
            raise ClusterError("limit_exceeded")
        row = conn.execute("SELECT * FROM assets WHERE asset_id=?", (aid,)).fetchone()
        asset = {"asset_id": aid, "kind": None, "schema": None, "bytes": 0, "files": 0, "dependencies": {}}
        if row:
            asset.update(kind=row["kind"], schema=row["schema"], bytes=row["bytes"],
                         files=row["file_count"], dependencies=json.loads(row["dependencies"]))
        opened[aid] = asset
        stack.append((aid, True))
        if include_members and asset["kind"] in ("collection", "original_copy", *EVALUATION_RESULTS):
            if asset["kind"] in EVALUATION_RESULTS:
                dep_kind = EVALUATION_DEPENDENCY[asset["kind"]]
                dep = asset["dependencies"][dep_kind]
                target = conn.execute("SELECT kind FROM assets WHERE asset_id=?", (dep,)).fetchone()
                _require(target is None or target["kind"] == dep_kind)
            children = set(asset["dependencies"].values())
            if asset["schema"] == ORIGINAL_COLLECTION:
                wrong = conn.execute("""SELECT 1 FROM assets WHERE asset_id IN
                    (SELECT value FROM json_each(?)) AND schema != ? LIMIT 1""",
                                     (_json(sorted(children)), ORIGINAL_RUN)).fetchone()
                _require(wrong is None)
            if len(children) >= MAX_GRAPH_ASSETS:
                # A final reason: the receiver stops instead of asking for this plan again.
                raise ClusterError("limit_exceeded")
            stack.extend((child, False) for child in sorted(children, reverse=True))


def transfer_provider(conn, aid, recipient, exclude, online_since):
    rows = conn.execute("""SELECT n.node_id,n.provider_endpoint,n.permissions
                           FROM replicas r JOIN nodes n USING(node_id) WHERE r.asset_id=?
                           AND r.availability='confirmed' AND n.revoked=0 AND n.last_seen>=?
                           AND n.provider_endpoint IS NOT NULL AND n.node_id!=?
                           ORDER BY r.verified_at DESC,n.display_no""", (aid, online_since, recipient))
    for row in rows:
        nid = row["node_id"]
        if (aid, nid) not in exclude and "serve" in json.loads(row["permissions"]):
            certs = [r[0] for r in conn.execute("SELECT fingerprint FROM certificates WHERE node_id=? "
                                                 "AND state IN ('active','next') ORDER BY state", (nid,))]
            if certs:
                return {"node_id": nid, "endpoint": row["provider_endpoint"], "certificate_sha256": certs}
    return None


def transfer_origin(conn, aid, nid):
    row = conn.execute("SELECT local_id,item FROM aliases WHERE asset_id=? AND origin_node_id=? "
                       "AND json_extract(item,'$.availability')='confirmed' ORDER BY local_id LIMIT 1",
                       (aid, nid)).fetchone()
    if row:
        item = json.loads(row["item"])
        origin = {"node_id": nid, "local_id": row["local_id"], "display_name": item["display_name"]}
        if item.get("kind") == "training":
            from .artifacts import model_run_id
            origin["run_id"] = model_run_id(item)
        return origin
    return None


def _cursor_token(after, filters):
    wire = _json([1, after, filters]).encode()
    return base64.urlsafe_b64encode(wire).decode().rstrip("=")


def _parse_query(query):
    try:
        _require(isinstance(query, str) and len(query) <= 8192 and "#" not in query)
        pairs = parse_qsl(query, keep_blank_values=True, strict_parsing=True, errors="strict", max_num_fields=5)
        args = dict(pairs)
        _require(len(pairs) == len(args) and args.keys() <= {"kind", "origin", "node", "cursor", "limit", "asset",
                                                             "training_result", "test_evaluation_result"})
        limit = args.pop("limit", "50")
        _require(re.fullmatch("[1-9][0-9]{0,2}", limit) and int(limit) <= 200)
        if "kind" in args:
            _enum(args["kind"], SCHEMAS.keys() | ALIAS_KINDS)
        for key in ("asset", "training_result", "test_evaluation_result"):
            if key in args:
                _hash(args[key])
        for key in ("training_result", "test_evaluation_result"):
            if key in args:
                _require(EVALUATION_DEPENDENCY.get(args.get("kind")) == key)
        for key in ("node", "origin"):
            if key in args:
                _require(str(UUID(args[key])) == args[key])
        token = args.pop("cursor", None)
        after = ""
        if token is not None:
            _require(re.fullmatch("[A-Za-z0-9_-]+", token))
            decoded = json.loads(base64.b64decode(token + "=" * (-len(token) % 4), altchars=b"-_", validate=True))
            _require(isinstance(decoded, list) and len(decoded) == 3 and decoded[0] == 1 and decoded[2] == args)
            after = decoded[1]
            _text(after, 1024)
            _require(_cursor_token(after, args) == token and after[:2] in ("a/", "h/", "i/"))
        return args, after, int(limit)
    except (ValueError, TypeError, binascii.Error, UnicodeError, RecursionError):
        raise ClusterError("invalid_request") from None


def _keys_page(conn, args, after, limit):
    # Use stable, disjoint key spaces. SQL limits the number of metadata records hydrated per request.
    return conn.execute("""
        WITH candidates AS (
            SELECT 'a/' || a.asset_id AS k,'assets' AS section,a.asset_id,NULL AS node,NULL AS kind,
                   NULL AS local_id FROM assets a
            WHERE (:kind IS NULL OR a.kind=:kind) AND (:asset IS NULL OR a.asset_id=:asset)
              AND (:model IS NULL OR json_extract(a.dependencies, '$.training_result')=:model)
              AND (:test IS NULL OR json_extract(a.dependencies, '$.test_evaluation_result')=:test)
              AND EXISTS(SELECT 1 FROM replicas r WHERE r.asset_id=a.asset_id AND (:node IS NULL OR r.node_id=:node))
              AND (:origin IS NULL OR EXISTS(SELECT 1 FROM aliases x
                          WHERE x.asset_id=a.asset_id AND x.origin_node_id=:origin))
            UNION ALL
            SELECT (CASE WHEN kind IN ('training','generation') THEN 'h/' ELSE 'i/' END)
                   || origin_node_id || '/' || kind || '/' || local_id,
                   CASE WHEN kind IN ('training','generation') THEN 'histories' ELSE 'items' END,
                   asset_id,origin_node_id,kind,local_id FROM aliases x
            WHERE (kind IN ('training','generation') OR asset_id IS NULL)
              AND (:kind IS NULL OR kind=:kind) AND (:origin IS NULL OR origin_node_id=:origin)
              AND (:asset IS NULL OR asset_id=:asset)
              AND (:node IS NULL OR (x.asset_id IS NULL AND origin_node_id=:node)
                   OR EXISTS(SELECT 1 FROM replicas r WHERE r.asset_id=x.asset_id AND r.node_id=:node))
        ) SELECT * FROM candidates WHERE k>:after ORDER BY k LIMIT :limit
    """, {"kind": args.get("kind"), "origin": args.get("origin"), "node": args.get("node"),
          "asset": args.get("asset"), "model": args.get("training_result"), "test": args.get("test_evaluation_result"),
          "after": after, "limit": limit + 1})


def _alias_view(row):
    item = json.loads(row["item"])
    view = {k: v for k, v in item.items() if k not in ("asset", "history", "scopes")}
    return {**view, "origin_node_id": row["origin_node_id"], "observed_at": row["observed_at"]}


def _asset_view(conn, aid, nodes):
    a = dict(conn.execute("SELECT * FROM assets WHERE asset_id=?", (aid,)).fetchone())
    a["dependencies"] = json.loads(a["dependencies"])
    aliases = [_alias_view(row) for row in conn.execute(
        "SELECT * FROM aliases WHERE asset_id=? ORDER BY origin_node_id,kind,local_id", (aid,))]
    replicas = []
    for row in conn.execute("SELECT * FROM replicas WHERE asset_id=? ORDER BY node_id", (aid,)):
        node = nodes[row["node_id"]]
        replicas.append({**dict(row), "node_state": node["state"], "last_seen": node["last_seen"]})
    verified = {alias.get("source_verification") for alias in aliases}
    downloadable = any(r["availability"] == "confirmed" and r["node_state"] != "revoked" for r in replicas)
    if downloadable and a["dependencies"]:
        providers = conn.execute("""SELECT r.asset_id,r.node_id FROM replicas r
            WHERE r.availability='confirmed' AND r.asset_id IN (
                SELECT d.value FROM assets a,json_each(a.dependencies) d WHERE a.asset_id=?)""", (aid,))
        available = {r["asset_id"] for r in providers if nodes[r["node_id"]]["state"] != "revoked"}
        downloadable = available.issuperset(a["dependencies"].values())
    return {**a, "aliases": aliases, "replicas": replicas,
            "usable_for_training": any(x["usable_for_training"] for x in aliases),
            "downloadable": downloadable,
            "restrictions": sorted({r for x in aliases for r in x.get("restrictions", [])}),
            "source_verification": "verified" if "verified" in verified else "partial" if "partial" in verified else None}


def _view(conn, row, nodes):
    if row["section"] == "assets":
        return _asset_view(conn, row["asset_id"], nodes)
    key = row["node"], row["kind"], row["local_id"]
    alias = conn.execute("SELECT * FROM aliases WHERE origin_node_id=? AND kind=? AND local_id=?", key).fetchone()
    view = _alias_view(alias)
    if row["section"] == "histories":
        record = conn.execute("SELECT record FROM histories WHERE origin_node_id=? AND kind=? AND local_run_id=?",
                              key).fetchone()
        view = {**view, **json.loads(record["record"])}
    return view


def _wire_size(value):
    return len(json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"))


def query_catalog(conn, query, nodes):
    """Read one keyset page inside the caller's SQLite read transaction; no filesystem scanning."""
    filters, after, limit = _parse_query(query)
    nodes = {n["node_id"]: {**{k: n[k] for k in ("node_id", "display_no", "state", "last_seen")},
                            "label": "비공개" if ABSOLUTE.search(n["label"]) else n["label"]}
             for n in nodes}
    page = {"assets": [], "histories": [], "items": [], "nodes": list(nodes.values()), "next_cursor": None}
    base_size = _wire_size(page)
    if base_size > MAX_RESPONSE:
        raise ClusterError("catalog_entry_too_large", 413)
    previous_token = None
    for index, row in enumerate(_keys_page(conn, filters, after, limit)):
        if index == limit:
            page["next_cursor"] = previous_token
            break
        entry = _view(conn, row, nodes)
        token = _cursor_token(row["k"], filters)
        section = page[row["section"]]
        size = _wire_size(entry) + (2 if section else 0)
        if base_size + size + len(token) + 2 > MAX_RESPONSE:
            if previous_token is None:
                raise ClusterError("catalog_entry_too_large", 413)
            page["next_cursor"] = previous_token
            break
        section.append(entry)
        base_size += size
        previous_token = token
    return page
