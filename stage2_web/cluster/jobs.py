"""Durable job specifications, deliveries and fenced coordinator events."""
import hashlib
import json
import math
import re
import secrets
from urllib.parse import parse_qsl

from . import grants
from .errors import ClusterError


FORMAT = "orbit-studio-job/1"
MAX_SPEC = 1024 * 1024
MAX_TRAINING_RESULT_BYTES = 65536
MAX_COLLECTION_RESULT_BYTES = 256 * 1024
TERMINAL = ("succeeded", "failed", "cancelled")
ACTIVE = ("preparing", "running", "publishing")
GENERATION = ("generate", "generate_batch")
TRAINING = ("train_single", "train_group", "evaluate_model")
SLOTLESS = ("collection",)
KINDS = (*GENERATION, *TRAINING, *SLOTLESS)
STATES = ("queued", *ACTIVE, *TERMINAL, "unknown", "unreconciled")
PHASES = ("delivered", "input_check", "input_transfer", "local_queue")
MIGRATION = """
ALTER TABLE nodes ADD COLUMN session_id TEXT;
ALTER TABLE nodes ADD COLUMN session_seen REAL;
ALTER TABLE nodes ADD COLUMN last_session_conflict_at REAL;
ALTER TABLE nodes ADD COLUMN free_generate INTEGER;
CREATE TABLE jobs(
    job_id TEXT PRIMARY KEY, issuer_node_id TEXT NOT NULL REFERENCES nodes(node_id),
    request_id TEXT NOT NULL, request_sha256 TEXT NOT NULL,
    target_node_id TEXT NOT NULL REFERENCES nodes(node_id), kind TEXT NOT NULL, spec TEXT NOT NULL,
    status TEXT NOT NULL, wait_reason TEXT, cancel_requested INTEGER NOT NULL DEFAULT 0,
    current_attempt INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL, updated_at REAL NOT NULL,
    result TEXT, UNIQUE(issuer_node_id,request_id));
CREATE INDEX jobs_queue ON jobs(target_node_id,status,created_at);
CREATE TABLE attempts(
    attempt_id TEXT PRIMARY KEY, job_id TEXT NOT NULL REFERENCES jobs(job_id), number INTEGER NOT NULL,
    node_id TEXT NOT NULL, fence INTEGER NOT NULL UNIQUE, state TEXT NOT NULL, phase TEXT,
    lease_until REAL NOT NULL, local_id TEXT, delivery_seq INTEGER NOT NULL UNIQUE,
    created_at REAL NOT NULL, acked_at REAL, last_event_seq INTEGER NOT NULL DEFAULT 0,
    progress REAL, reason TEXT, result TEXT, UNIQUE(job_id,number));
CREATE INDEX attempt_delivery ON attempts(node_id,delivery_seq);
CREATE TABLE attempt_events(
    attempt_id TEXT NOT NULL REFERENCES attempts(attempt_id), event_seq INTEGER NOT NULL,
    fence INTEGER NOT NULL, state TEXT NOT NULL, payload TEXT NOT NULL, received_at REAL NOT NULL,
    PRIMARY KEY(attempt_id,event_seq));
CREATE TABLE attempt_audit(
    attempt_id TEXT NOT NULL REFERENCES attempts(attempt_id), fence INTEGER NOT NULL,
    reason TEXT NOT NULL, local_id TEXT NOT NULL, events TEXT NOT NULL, received_at REAL NOT NULL);
CREATE INDEX audit_by_attempt ON attempt_audit(attempt_id);
CREATE TABLE job_retries(job_id TEXT NOT NULL REFERENCES jobs(job_id), retry_key TEXT NOT NULL,
    expected_attempt INTEGER NOT NULL, attempt_number INTEGER NOT NULL, PRIMARY KEY(job_id,retry_key));
CREATE TABLE job_counters(singleton INTEGER PRIMARY KEY CHECK(singleton=1),
    fence INTEGER NOT NULL, delivery_seq INTEGER NOT NULL);
INSERT INTO job_counters VALUES(1,0,0);
"""


class RecordedRejection(ClusterError):
    """The transaction contains only a validated conflict warning or an audit record."""


def _require(condition):
    if not condition:
        raise ClusterError("invalid_request")


def _fields(obj, required, optional=()):
    _require(isinstance(obj, dict) and set(required) <= obj.keys() <= set(required) | set(optional))


def _id(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{32}", value) is not None


def _uint(value):
    return type(value) is int and 0 <= value <= 2**63 - 1


def _json_tree(value):
    if type(value) is dict:
        return all(type(k) is str and _json_tree(v) for k, v in value.items())
    if type(value) is list:
        return all(_json_tree(v) for v in value)
    if type(value) is float:
        return math.isfinite(value) and (value != 0 or math.copysign(1, value) > 0)
    return value is None or type(value) in (bool, int, str)


def canonical_bytes(value):
    try:
        _require(_json_tree(value))
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                          allow_nan=False).encode("utf-8")
    except (RecursionError, ValueError, UnicodeError):
        raise ClusterError("invalid_request") from None


def request_digest(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


_PRIVATE = {"upload_id", "private_key", "invite_code", "login_code", "operator_code", "csrf",
            "csrf_token", "session_cookie", "cookie", "challenge", "grant", "signature",
            "x-orbit-csrf", "x-orbit-grant", "x-orbit-grant-signature", "authorization"}
_PRIVATE_TEXT = re.compile(r"-----BEGIN .*PRIVATE KEY|[a-zA-Z]:[\\/]|\\\\|file://|(?:^|[\s'\"(=])/[\w.]")


def _public(value):
    if isinstance(value, dict):
        return all(k.lower() not in _PRIVATE and _public(k) and _public(v) for k, v in value.items())
    if isinstance(value, list):
        return all(_public(v) for v in value)
    return not isinstance(value, str) or not _PRIVATE_TEXT.search(value)


def validate_spec(spec):
    _fields(spec, ("format", "target_node_id", "kind", "inputs", "params"))
    _require(spec["format"] == FORMAT and grants.node_id(spec["target_node_id"]))
    inputs, params = spec["inputs"], spec["params"]
    if spec["kind"] == "collection":
        from .collection_exec import validate
        validate(spec)
    elif spec["kind"] == "evaluate_model":
        from .evaluate_model import validate
        validate(inputs, params)
    elif spec["kind"] in TRAINING:
        from .training_spec import validate
        validate(spec["kind"], inputs, params)
    else:
        _require(spec["kind"] in GENERATION)
        _fields(inputs, (), ("trajectory",))
        if "trajectory" in inputs:
            _require(grants.is_digest(inputs["trajectory"]))
        if spec["kind"] == "generate":
            _fields(params, ("name", "document", "config_sha256", "references"), ("tle_history",))
            doc = params["document"]
            _require(grants.is_digest(params["config_sha256"]))
        else:
            # A batch is sent as its request; the node builds every scenario and must reach plan_token.
            _fields(params, ("name", "request", "plan_token", "total_runs", "references"), ("tle_history",))
            request = params["request"]
            _require(isinstance(request, dict) and grants.is_digest(params["plan_token"])
                     and type(params["total_runs"]) is int and params["total_runs"] > 0)
            doc = request.get("base_config")
        _require(isinstance(params["name"], str) and len(params["name"]) <= 128)
        _require(isinstance(params.get("tle_history", {}), dict))
        refs = params["references"]
        _require(isinstance(doc, dict) and (doc.get("orbit_source") == "external") == ("trajectory" in inputs))
        _require(isinstance(refs, dict) and all(isinstance(k, str) and k and grants.is_digest(v) for k, v in refs.items()))
    if len(canonical_bytes(spec)) > MAX_SPEC:
        raise ClusterError("invalid_request", 413)
    _require(_public(spec))
    return spec


def _protocol(body, fields, optional=()):
    _fields(body, ("protocol_version", *fields), optional)
    if type(body["protocol_version"]) is not int or body["protocol_version"] != 1:
        raise ClusterError("unsupported_protocol")


def check_session(conn, node, session, now, interval):
    _require(_id(session))
    if (node["session_id"] and node["session_id"] != session
            and now - node["session_seen"] <= 3 * interval):
        conn.execute("UPDATE nodes SET last_session_conflict_at=? WHERE node_id=?", (now, node["node_id"]))
        raise RecordedRejection("session_conflict", 409)
    clash = node["last_session_conflict_at"]
    confirmed = node["confirmed_session_conflict_at"]
    if session != node["session_id"]:
        # The old process never responded to this contention, or its warning is already latched.
        clash = None
    elif clash is not None and now - clash <= 3 * interval:
        # Another authenticated observation from the incumbent proves overlap, even at equal clock ticks.
        confirmed = clash
    conn.execute("""UPDATE nodes SET session_id=?, session_seen=?, last_session_conflict_at=?,
                    confirmed_session_conflict_at=? WHERE node_id=?""",
                 (session, now, clash, confirmed, node["node_id"]))


def _busy(conn, target, slot="generate"):
    return conn.execute("""SELECT count(*) FROM attempts a JOIN jobs j USING(job_id)
                        WHERE a.node_id=? AND (CASE WHEN j.kind IN ('generate','generate_batch') THEN 'generate'
                        WHEN j.kind!='collection' THEN 'train' END)=?
                        AND (a.state='running' OR (a.state='preparing' AND
                        (a.acked_at IS NULL OR a.phase='local_queue')))""", (target, slot)).fetchone()[0]


def _evaluation_requested(spec):
    return spec["kind"] == "evaluate_model" or (spec["kind"] in TRAINING and
            spec["params"]["training"].get("evaluate_valid") is True)


def _supports_evaluation(target, kind=None):
    return ("evaluate_model" if kind == "evaluate_model" else "evaluate_valid") in json.loads(target["capabilities"] or "{}").get("job_kinds", ())


def _wait(conn, target, kind, now, interval, evaluate_valid=False, evaluate_test=False):
    permissions = json.loads(target["permissions"])
    if target["revoked"] or "execute" not in permissions or (kind == "collection" and "serve" not in permissions):
        return "target_not_permitted"
    caps = json.loads(target["capabilities"] or "{}")
    if kind == "collection" and kind not in caps.get("job_kinds", ()):
        return "target_no_collection"
    # A node that cannot load PyTorch also drops its evaluation kinds; report that cause below instead.
    unavailable = kind in TRAINING and caps.get("training", {}).get("state") == "unavailable"
    if evaluate_test and "evaluate_test" not in caps.get("job_kinds", ()):
        return "target_no_test_evaluation"
    if (evaluate_valid or kind == "evaluate_model") and not unavailable and not _supports_evaluation(target, kind):
        return "target_no_evaluation"
    if target["local_drain"] or target["admin_drain"]:
        return "target_draining"
    if target["last_seen"] is None or now - target["last_seen"] > 3 * interval:
        return "target_offline"
    clash = target["last_session_conflict_at"]
    if clash is not None and now - clash <= 3 * interval:
        return "target_session_conflict"
    if unavailable:
        return "target_training_unavailable"
    if caps.get("protocol_version") != 1 or kind not in caps.get("job_kinds", ()):
        return "target_incompatible"
    if kind in SLOTLESS:
        return "waiting_claim"
    slot_name = "generate" if kind in GENERATION else "train"
    slot = caps["slots"][slot_name]
    if slot["used"] >= slot["total"] or _busy(conn, target["node_id"], slot_name) >= slot["total"]:
        return "target_busy"
    if slot_name == "train" and caps.get("resources"):
        from .resources import TRAINING_OVERHEAD_MIB
        r = caps["resources"]
        if (r["cpu_reserved"] >= r["cpu_total"] or r["waiting"]
                or r["memory_total_mib"] - r["memory_reserved_mib"] < TRAINING_OVERHEAD_MIB):
            return "target_resources"
    if target["free_" + slot_name] == 0:
        return "target_busy"
    return "waiting_claim"


def _reject_over_budget(conn, target, now, interval):
    """Reject a known impossible reservation even when this node cannot claim a minimal training job."""
    caps = json.loads(target["capabilities"] or "{}")
    resources = caps.get("resources")
    if (not resources or caps.get("training", {}).get("state") == "unavailable" or
            caps.get("protocol_version") != 1 or target["revoked"] or
            "execute" not in json.loads(target["permissions"]) or target["last_seen"] is None or
            now - target["last_seen"] > 3 * interval):
        return
    from .resources import TRAINING_OVERHEAD_MIB
    if "evaluate_model" in caps["job_kinds"]:
        conn.execute("""UPDATE jobs SET status='failed',wait_reason='resource_exceeds_budget',updated_at=?
                        WHERE target_node_id=? AND status='queued' AND kind='evaluate_model' AND
                        (json_extract(spec,'$.params.threads') > ? OR ? < 128)""",
                     (now, target["node_id"], resources["cpu_total"], resources["memory_total_mib"] - TRAINING_OVERHEAD_MIB))
    for kind in ("train_single", "train_group"):
        if kind in caps["job_kinds"]:
            conn.execute("""UPDATE jobs SET status='failed',wait_reason='resource_exceeds_budget',updated_at=?
                            WHERE target_node_id=? AND status='queued' AND kind=? AND
                            (? OR json_extract(spec,'$.params.training.evaluate_valid') IS NULL) AND
                            (? OR json_extract(spec,'$.inputs.test_windows') IS NULL) AND
                             (json_extract(spec,'$.params.training.threads') > ? OR
                             json_extract(spec,'$.params.training.cache_mib') > ?)""",
                         (now, target["node_id"], kind, "evaluate_valid" in caps["job_kinds"],
                          "evaluate_test" in caps["job_kinds"], resources["cpu_total"],
                          resources["memory_total_mib"] - TRAINING_OVERHEAD_MIB))


def _job(conn, jid):
    row = conn.execute("SELECT * FROM jobs WHERE job_id=?", (jid,)).fetchone()
    if row is None:
        raise ClusterError("unknown_job", 404)
    return row


def _attempt(conn, job):
    return conn.execute("SELECT * FROM attempts WHERE job_id=? AND number=?",
                        (job["job_id"], job["current_attempt"])).fetchone()


def _status(job, attempt, now):
    if job["status"] in ACTIVE and attempt and now > attempt["lease_until"]:
        return "unknown"
    return job["status"]


def submit(conn, node, body, now, interval):
    _protocol(body, ("request_id", "target_node_id", "kind", "inputs", "params"))
    rid = body["request_id"]
    _require(_id(rid))
    spec = validate_spec({"format": FORMAT, **{k: body[k] for k in ("target_node_id", "kind", "inputs", "params")}})
    encoded = canonical_bytes(spec)
    digest = hashlib.sha256(encoded).hexdigest()
    from .recovery import guard_submission
    guard_submission(conn, node["node_id"], spec["target_node_id"], rid, digest)
    existing = conn.execute("SELECT * FROM jobs WHERE issuer_node_id=? AND request_id=?",
                            (node["node_id"], rid)).fetchone()
    if existing:
        if existing["request_sha256"] != digest:
            raise ClusterError("request_conflict", 409)
        jid, status = existing["job_id"], _status(existing, _attempt(conn, existing), now)
    else:
        target = conn.execute("SELECT * FROM nodes WHERE node_id=?", (spec["target_node_id"],)).fetchone()
        if target is None:
            raise ClusterError("unknown_target")
        if target["revoked"]:
            raise ClusterError("target_revoked", 409)
        caps = json.loads(target["capabilities"] or "{}")
        if spec["kind"] == "collection":
            if "collection" not in caps.get("job_kinds", ()):
                raise ClusterError("target_no_collection", 409)
            if not {"execute", "serve"}.issubset(json.loads(target["permissions"])):
                raise ClusterError("target_not_permitted", 409)
        # Without PyTorch the node also drops its evaluation kinds; queue it like other training instead.
        unavailable = caps.get("training", {}).get("state") == "unavailable"
        if "test_windows" in spec["inputs"] and "evaluate_test" not in caps.get("job_kinds", ()):
            raise ClusterError("target_no_test_evaluation", 409)
        if _evaluation_requested(spec) and not unavailable and not _supports_evaluation(target, spec["kind"]):
            raise ClusterError("target_no_evaluation", 409)
        if spec["kind"] == "evaluate_model" and not spec["params"].get("force"):
            from .evaluate_model import active_job, matching_asset
            match = matching_asset(conn, spec)
            if match:
                return dict(state="complete", model_asset_id=spec["inputs"]["model"], evaluation_asset_id=match,
                            request_id=rid, request_sha256=digest)
            active = active_job(conn, spec)
            if active:
                return dict(state="evaluating", job_id=active["job_id"], target_node_id=active["target_node_id"],
                            model_asset_id=spec["inputs"]["model"], created=False, request_id=rid, request_sha256=digest)
        jid, status = secrets.token_hex(16), "queued"
        conn.execute("""INSERT INTO jobs(job_id,issuer_node_id,request_id,request_sha256,target_node_id,
                        kind,spec,status,wait_reason,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                     (jid, node["node_id"], rid, digest, target["node_id"], spec["kind"], encoded.decode(),
                      status, _wait(conn, target, spec["kind"], now, interval, _evaluation_requested(spec),
                                    "test_windows" in spec["inputs"]), now, now))
        if spec["kind"] in TRAINING:
            _reject_over_budget(conn, target, now, interval)
            status = _job(conn, jid)["status"]
    return {"job_id": jid, "request_id": rid, "request_sha256": digest, "created": existing is None, "status": status}


def _summary(conn, row, now, interval, *, spec=False):
    doc = dict(row)
    if spec:
        doc["spec"] = json.loads(doc["spec"])
    else:
        del doc["spec"]
    doc["cancel_requested"] = bool(doc["cancel_requested"])
    doc["result"] = json.loads(doc["result"]) if doc["result"] else None
    if row["kind"] == "collection":
        doc["collection_action"] = json.loads(row["spec"])["params"]["action"]
        if not spec and doc["result"]:
            for key in ("sources", "preview"):
                doc["result"].pop(key, None)
    attempt = _attempt(conn, row)
    doc["status"] = _status(row, attempt, now)
    if row["kind"] != "generate" and attempt:
        latest = conn.execute("""SELECT json_extract(payload,'$.summary') FROM attempt_events
                               WHERE attempt_id=? AND json_type(payload,'$.summary')='object'
                               ORDER BY event_seq DESC LIMIT 1""", (attempt["attempt_id"],)).fetchone()
        doc["summary"] = json.loads(latest[0]) if latest else None
    if doc["status"] == "failed" and doc["wait_reason"] == "resource_exceeds_budget":
        doc["reason"] = doc["wait_reason"]
    if doc["status"] == "queued":
        node = conn.execute("SELECT * FROM nodes WHERE node_id=?", (row["target_node_id"],)).fetchone()
        queued = json.loads(row["spec"])
        doc["wait_reason"] = _wait(conn, node, row["kind"], now, interval, _evaluation_requested(queued),
                                   "test_windows" in queued["inputs"])
    return doc


def list_jobs(conn, query, now, interval):
    try:
        pairs = parse_qsl(query, keep_blank_values=True, strict_parsing=True, max_num_fields=5)
    except ValueError:
        raise ClusterError("invalid_request") from None
    filters = dict(pairs)
    _require(len(filters) == len(pairs) and filters.keys() <= {"target", "issuer", "status", "cursor", "limit"})
    values = []
    conditions = []
    for key, column in (("target", "target_node_id"), ("issuer", "issuer_node_id")):
        if filters.get(key):
            _require(grants.node_id(filters[key]))
            conditions.append(column + "=?")
            values.append(filters[key])
    for key, default in (("limit", "50"), ("cursor", "0")):
        value = filters.get(key) or default
        _require(re.fullmatch("[0-9]{1,18}", value))
        filters[key] = int(value)
    limit = filters["limit"]
    _require(1 <= limit <= 200)
    if filters["cursor"]:
        conditions.append("j.rowid<?")
        values.append(filters["cursor"])
    if filters.get("status"):
        _require(filters["status"] in STATES)
        conditions.append("""CASE WHEN j.status IN ('preparing','running','publishing') AND a.lease_until<?
                           THEN 'unknown' ELSE j.status END=?""")
        values.extend((now, filters["status"]))
    where = " WHERE " + " AND ".join(conditions) if conditions else ""
    rows = conn.execute("""SELECT j.rowid AS position,j.* FROM jobs j LEFT JOIN attempts a
                          ON j.job_id=a.job_id AND j.current_attempt=a.number""" + where +
                        " ORDER BY j.rowid DESC LIMIT ?", (*values, limit + 1)).fetchall()
    docs = [_summary(conn, row, now, interval) for row in rows[:limit]]
    for doc in docs:
        del doc["position"]
    return {"jobs": docs, "next_cursor": str(rows[limit-1]["position"]) if len(rows) > limit else None}


def detail(conn, jid, now, interval):
    row = _job(conn, jid)
    result = _summary(conn, row, now, interval, spec=True)
    attempts = [dict(a) for a in conn.execute("""
        SELECT a.*, (SELECT json_extract(e.payload, '$.stage') FROM attempt_events e
                     WHERE e.attempt_id=a.attempt_id AND json_type(e.payload, '$.stage')='text'
                     ORDER BY e.event_seq DESC LIMIT 1) AS stage,
               json_extract(failure.payload, '$.summary.cause') AS cause
        FROM attempts a LEFT JOIN attempt_events failure ON a.state='failed'
            AND failure.attempt_id=a.attempt_id AND failure.event_seq=a.last_event_seq
        WHERE a.job_id=? ORDER BY a.number""", (jid,))]
    events = []
    for attempt in attempts:
        if attempt["cause"] is None:
            del attempt["cause"]
        if attempt["result"]:
            attempt["result"] = json.loads(attempt["result"])
    if attempts:
        current = attempts[-1]
        if result["status"] == "unknown":
            current["state"] = "unknown"
        events = conn.execute("""SELECT payload,received_at FROM attempt_events WHERE attempt_id=?
                               ORDER BY event_seq DESC LIMIT 50""", (current["attempt_id"],)).fetchall()
    audit_from = " FROM attempt_audit u JOIN attempts a USING(attempt_id) WHERE a.job_id=?"
    audits = conn.execute("SELECT u.*" + audit_from + " ORDER BY u.rowid DESC LIMIT 5", (jid,))
    return {**result, "attempts": attempts, "events": [dict(json.loads(e[0]), received_at=e[1]) for e in reversed(events)],
            "audit_count": conn.execute("SELECT COUNT(*)" + audit_from, (jid,)).fetchone()[0],
            "audit": [{**dict(a), "events": json.loads(a["events"])} for a in audits]}


def _active_list(entries):
    _require(isinstance(entries, list))
    seen = set()
    for entry in entries:
        _fields(entry, ("attempt_id", "fence"))
        aid = entry["attempt_id"]
        _require(_id(aid) and aid not in seen and _uint(entry["fence"]) and entry["fence"] > 0)
        seen.add(aid)
    return entries


def renew_leases(conn, nid, entries, now, interval):
    result = []
    for entry in _active_list(entries):
        aid = entry["attempt_id"]
        row = conn.execute("""SELECT a.*,j.current_attempt,j.cancel_requested,j.status FROM attempts a
                           JOIN jobs j USING(job_id) WHERE a.attempt_id=? AND a.node_id=?""", (aid, nid)).fetchone()
        if row is None:
            from .recovery import pending_attempt
            state = "unreconciled" if pending_attempt(conn, nid, aid) else "unknown_attempt"
        elif (row["number"] != row["current_attempt"] or row["fence"] != entry["fence"]
              or row["status"] == "queued" or row["state"] == "abandoned"):
            state = "stale"
        elif row["status"] == "unreconciled":
            state = "unreconciled"
        elif row["state"] in ACTIVE:
            state = "cancel_requested" if row["cancel_requested"] else "ok"
            conn.execute("UPDATE attempts SET lease_until=? WHERE attempt_id=?", (now + 6 * interval, aid))
        else:
            state = "ok"  # A terminal event may be awaiting its lost acknowledgment.
        result.append({"attempt_id": aid, "state": state})
    return result


def claim(conn, node, body, now, interval):
    _protocol(body, ("session_id", "cursor", "active", "free"))
    _fields(body["free"], ("generate",), ("train",))
    free, cursor = body["free"], body["cursor"]
    _require(all(_uint(v) for v in free.values()) and _uint(cursor))
    active = _active_list(body["active"])
    nid = node["node_id"]
    check_session(conn, node, body["session_id"], now, interval)
    notices = renew_leases(conn, nid, active, now, interval)
    conn.execute("UPDATE nodes SET free_generate=?, free_train=? WHERE node_id=?",
                 (free["generate"], free.get("train", 0), nid))
    node = conn.execute("SELECT * FROM nodes WHERE node_id=?", (nid,)).fetchone()
    _reject_over_budget(conn, node, now, interval)
    for slot_name, kinds in (("generate", GENERATION), ("train", TRAINING), (None, SLOTLESS)):
        # Deliver a metadata request even when the generation and training workers are occupied.
        limit = 1
        if slot_name:
            slot = json.loads(node["capabilities"] or "{}").get("slots", {}).get(slot_name, {})
            limit = min(free.get(slot_name, 0), slot.get("total", 0) - max(slot.get("used", 0), _busy(conn, nid, slot_name)))
            if limit <= 0:
                continue
        allowed = [kind for kind in kinds if _wait(conn, node, kind, now, interval) == "waiting_claim"]
        if not allowed:
            continue
        placeholders = ",".join("?" for _ in allowed)
        queue = conn.execute(f"""SELECT job_id,current_attempt FROM jobs WHERE target_node_id=?
                             AND status='queued' AND kind IN ({placeholders})
                             AND (? OR json_extract(spec,'$.params.training.evaluate_valid') IS NULL)
                             AND (? OR json_extract(spec,'$.inputs.test_windows') IS NULL)
                             ORDER BY created_at,rowid LIMIT ?""",
                             (nid, *allowed, _supports_evaluation(node),
                              "evaluate_test" in json.loads(node["capabilities"])["job_kinds"], limit)).fetchall()
        for job in queue:
            aid = secrets.token_hex(16)
            fence, sequence = conn.execute("""UPDATE job_counters SET fence=fence+1,delivery_seq=delivery_seq+1
                                            RETURNING fence,delivery_seq""").fetchone()
            number = job["current_attempt"] + 1
            conn.execute("""INSERT INTO attempts(attempt_id,job_id,number,node_id,fence,state,phase,lease_until,
                            delivery_seq,created_at) VALUES(?,?,?,?,?,'preparing','delivered',?,?,?)""",
                         (aid, job["job_id"], number, nid, fence, now + 6 * interval, sequence, now))
            conn.execute("""UPDATE jobs SET current_attempt=?,status='preparing',wait_reason=NULL,updated_at=?
                            WHERE job_id=?""", (number, now, job["job_id"]))
    deliveries = []
    rows = conn.execute("""SELECT a.attempt_id,a.job_id,a.number,a.fence,a.delivery_seq,j.kind,j.spec,
                        j.request_sha256,j.cancel_requested,j.issuer_node_id FROM attempts a JOIN jobs j USING(job_id)
                        WHERE a.node_id=? AND a.number=j.current_attempt AND a.state IN (?,?,?)
                        AND j.status IN ('preparing','running','publishing')
                        AND (a.acked_at IS NULL OR a.delivery_seq>?) ORDER BY a.delivery_seq""",
                        (nid, *ACTIVE, cursor)).fetchall()
    for row in rows:
        expiry = now + 6 * interval
        conn.execute("UPDATE attempts SET lease_until=? WHERE attempt_id=?", (expiry, row["attempt_id"]))
        deliveries.append({**dict(row), "spec": json.loads(row["spec"]), "lease_until": expiry,
                           "cancel_requested": bool(row["cancel_requested"])})
        cursor = max(cursor, row["delivery_seq"])
    return {"attempts": deliveries, "cursor": cursor,
            "cancels": [e["attempt_id"] for e in notices if e["state"] == "cancel_requested"],
            "stale": [e["attempt_id"] for e in notices if e["state"] in ("stale", "unknown_attempt")]}


def _event_payload(event, kind="generate", *, evaluate_valid=False, evaluate_test=False, training=None, gyro_nominal_hz=10, mag_rate_hz=1, collection_action=None):
    _fields(event, ("seq", "state"), ("phase", "stage", "progress", "reason", "summary", "result"))
    _require(_uint(event["seq"]) and event["seq"] > 0 and event["state"] in ("accepted", *ACTIVE, *TERMINAL))
    if event.get("phase") is not None:
        _require(isinstance(event["phase"], str) and len(event["phase"]) <= 64)
        if event["state"] == "preparing":
            _require(event["phase"] in PHASES)
    for key in ("stage", "reason"):
        if event.get(key) is not None:
            _require(isinstance(event[key], str) and len(event[key]) <= 512)
    if event.get("progress") is not None:
        _require(type(event["progress"]) in (float, int) and 0 <= event["progress"] <= 100)
    if event.get("summary") is not None:
        _require(isinstance(event["summary"], dict) and len(canonical_bytes(event["summary"])) <= 65536)
        if kind in TRAINING and event["state"] == "running":
            from .training_spec import validate_progress
            validate_progress(kind, event["summary"], evaluate_valid=evaluate_valid, evaluate_test=evaluate_test)
        if kind == "generate_batch" and event["state"] in ("running", *TERMINAL) and "batch" in event["summary"]:
            counts = event["summary"]["batch"]
            _fields(counts, ("total", "done", "failed"))
            _require(all(_uint(v) for v in counts.values()) and counts["done"] + counts["failed"] <= counts["total"])
    if event.get("result") is not None:
        result = event["result"]
        if kind in TRAINING:
            _require(event["state"] in TERMINAL)
            from .training_spec import validate_result
            if evaluate_valid or evaluate_test:
                _require(len(canonical_bytes(result)) <= MAX_TRAINING_RESULT_BYTES)
            validate_result(kind, result, event["state"], evaluate_valid=evaluate_valid, training=training,
                            gyro_nominal_hz=gyro_nominal_hz, mag_rate_hz=mag_rate_hz)
        elif kind == "collection":
            from .collection_exec import validate_result
            _require(event["state"] == "succeeded")
            validate_result(result, collection_action)
        else:
            _fields(result, ("node_id", "local_id"), ("assets", "assets_reason", "original_copy_reason"))
        _require(grants.node_id(result["node_id"]) and _id(result["local_id"]))
        if kind in GENERATION and result.get("assets") is not None:
            if kind == "generate":
                _fields(result["assets"], (), ("generation_result", "dataset", "trajectory", "original_copy"))
                _require(bool(result["assets"].keys() & {"generation_result", "dataset", "original_copy"}))
            else:
                _fields(result["assets"], (), ("collection", "original_copy"))
                _require(bool(result["assets"]))
            _require(all(grants.is_digest(v) for v in result["assets"].values()))
        if kind in GENERATION and "assets_reason" in result:
            _require(result.get("assets") is None and result["assets_reason"] == "inventory_pending")
        if "original_copy_reason" in result:
            _require("original_copy" not in (result.get("assets") or {}) and
                     result["original_copy_reason"] in ("missing_input", "unsupported_original", "limit_exceeded",
                                                        "source_mismatch", "inventory_pending", "unsupported_path",
                                                        "not_ready", "metadata_too_large"))
    data = canonical_bytes(event)
    _require(_public(event))
    return data.decode()


def _audit(conn, aid, body, reason, now):
    conn.execute("""INSERT INTO attempt_audit(attempt_id,fence,local_id,events,reason,received_at)
                    VALUES(?,?,?,?,?,?)""", (aid, body["fence"], body["local_id"],
                                             canonical_bytes(body["events"]).decode(), reason, now))
    raise RecordedRejection(reason, 409)


def record_events(conn, node, aid, body, now, interval):
    _protocol(body, ("session_id", "fence", "local_id", "events"))
    lid, batch, fence = body["local_id"], body["events"], body["fence"]
    _require(_id(lid) and _uint(fence) and fence > 0 and isinstance(batch, list) and batch)
    attempt = conn.execute("SELECT * FROM attempts WHERE attempt_id=? AND node_id=?", (aid, node["node_id"])).fetchone()
    if attempt is None:
        from .recovery import pending_attempt
        if pending_attempt(conn, node["node_id"], aid):
            raise ClusterError("unreconciled", 409)
        raise ClusterError("unknown_attempt", 404)
    check_session(conn, node, body["session_id"], now, interval)
    job = _job(conn, attempt["job_id"])
    spec = json.loads(job["spec"])
    evaluate_valid = _evaluation_requested(spec)
    training = spec["params"].get("training")
    source = spec["params"].get("source", {}) if training is not None else {}
    packets = [_event_payload(e, job["kind"], evaluate_valid=evaluate_valid, evaluate_test="test_windows" in spec["inputs"], training=training,
                              collection_action=spec["params"].get("action"),
                              gyro_nominal_hz=source.get("gyro_nominal_hz", 10),
                              mag_rate_hz=source.get("mag_rate_hz", 1)) for e in batch]
    if job["status"] == "unreconciled":
        raise ClusterError("unreconciled", 409)
    if (job["current_attempt"] != attempt["number"] or fence != attempt["fence"]
            or job["status"] == "queued" or attempt["state"] == "abandoned"):
        _audit(conn, aid, body, "stale_fence", now)
    if attempt["local_id"] and attempt["local_id"] != lid:
        raise ClusterError("local_id_mismatch", 409)
    last = attempt["last_event_seq"]
    state = attempt["state"]
    new = {}
    positions = {"preparing": 0, "running": 1, "publishing": 2}
    for event, packet in zip(batch, packets):
        if event.get("result") is not None:
            _require(event["result"]["node_id"] == node["node_id"] and event["result"]["local_id"] == lid)
            if job["kind"] in TRAINING:
                _require(event["result"]["assets"] == json.loads(job["spec"])["inputs"])
        seq = event["seq"]
        if seq <= last:
            prior = new.get(seq)
            if prior is None:
                prior = conn.execute("SELECT payload FROM attempt_events WHERE attempt_id=? AND event_seq=?",
                                     (aid, seq)).fetchone()[0]
            if prior != packet:
                raise ClusterError("event_conflict", 409)
            continue
        if state in TERMINAL:
            _audit(conn, aid, body, "attempt_terminal", now)
        if seq != last + 1:
            raise ClusterError("event_gap", 409, expected_seq=last + 1)
        changed = event["state"]
        _require((seq == 1) == (changed == "accepted"))
        if changed in ACTIVE:
            _require(positions[changed] >= positions[state])
        state = "preparing" if changed == "accepted" else changed
        new[seq], last = packet, seq
    for seq, packet in new.items():
        event = json.loads(packet)
        state = "preparing" if event["state"] == "accepted" else event["state"]
        outcome = event.get("result")
        if outcome and job["kind"] in TRAINING:
            from .result_views import attach_curve_ids
            attach_curve_ids(conn, outcome)
        result = canonical_bytes(outcome).decode() if outcome is not None else None
        phase = event.get("phase", "input_check" if event["state"] == "accepted" else None)
        conn.execute("INSERT INTO attempt_events VALUES(?,?,?,?,?,?)", (aid, seq, fence, event["state"], packet, now))
        conn.execute("""UPDATE attempts SET local_id=?,acked_at=COALESCE(acked_at,?),last_event_seq=?,state=?,
                        phase=?,progress=COALESCE(?,progress),reason=?,result=? WHERE attempt_id=?""",
                     (lid, now, seq, state, phase, event.get("progress"), event.get("reason"), result, aid))
        conn.execute("""UPDATE jobs SET status=?,updated_at=?,result=?,
                     cancel_requested=CASE WHEN ? IN ('succeeded','failed','cancelled') THEN 0 ELSE cancel_requested END
                     WHERE job_id=?""", (state, now, result, state, job["job_id"]))
    conn.execute("UPDATE attempts SET lease_until=? WHERE attempt_id=?", (now + 6 * interval, aid))
    return {"last_seq": last, "job_status": state,
            "cancel_requested": bool(job["cancel_requested"]) and state not in TERMINAL}


def _owned_job(conn, node, jid):
    job = _job(conn, jid)
    if job["issuer_node_id"] != node["node_id"] and "admin" not in json.loads(node["permissions"]):
        raise ClusterError("permission_denied", 403)
    return job


def cancel(conn, node, jid, body, now):
    _protocol(body, ())
    job = _owned_job(conn, node, jid)
    status = job["status"]
    if job["kind"] == "generate" and status in ("running", "publishing"):
        raise ClusterError("cancel_unsupported_running", 409)
    if status not in TERMINAL:
        status = "cancelled" if status == "queued" else status
        conn.execute("UPDATE jobs SET status=?,cancel_requested=?,wait_reason=NULL,updated_at=? WHERE job_id=?",
                     (status, int(status != "cancelled"), now, jid))
    return {"job_id": jid, "status": status, "cancel_requested": status not in TERMINAL}


def retry(conn, node, jid, body, now):
    _protocol(body, ("retry_key", "expected_attempt"), ("abandon_unknown",))
    key, expected = body["retry_key"], body["expected_attempt"]
    abandon = body.get("abandon_unknown", False)
    _require(_id(key) and _uint(expected) and type(abandon) is bool)
    job = _owned_job(conn, node, jid)
    prior = conn.execute("SELECT * FROM job_retries WHERE job_id=? AND retry_key=?", (jid, key)).fetchone()
    if prior:
        if prior["expected_attempt"] != expected:
            raise ClusterError("retry_conflict", 409)
        return {"job_id": jid, "attempt_number": prior["attempt_number"], "status": "queued"}
    if expected != job["current_attempt"]:
        raise ClusterError("attempt_mismatch", 409)
    attempt = _attempt(conn, job)
    status = _status(job, attempt, now)
    if status == "succeeded":
        raise ClusterError("job_succeeded", 409)
    if status == "unknown":
        if not abandon:
            raise ClusterError("attempt_unconfirmed", 409)
        conn.execute("UPDATE attempts SET state='abandoned' WHERE attempt_id=?", (attempt["attempt_id"],))
    elif status not in ("failed", "cancelled"):
        raise ClusterError("attempt_active", 409)
    conn.execute("INSERT INTO job_retries VALUES(?,?,?,?)", (jid, key, expected, expected + 1))
    conn.execute("""UPDATE jobs SET status='queued',wait_reason='waiting_claim',cancel_requested=0,result=NULL,
                    updated_at=? WHERE job_id=?""", (now, jid))
    return {"job_id": jid, "attempt_number": expected + 1, "status": "queued"}
