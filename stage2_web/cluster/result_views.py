"""Public job results. Control metadata and verified payloads use separate requests."""
from contextlib import ExitStack
from hashlib import sha256
import json
import re
import time

from . import artifacts, db, jobs, provider
from .cache_validation import check_limits, confined
from .errors import ClusterError
from .transfer import _length, _response_error, record_bytes


PARTS = {"generation_result": ("settings", "summary", "download"),
         "training_result": ("model", "config"), "training_curve": ("curve",),
         # A batch's collection is fetched whole through a transfer, not opened part by part.
         "collection": (), "evaluation_result": (), "test_evaluation_result": (), "test_evaluation_arrays": (),
         "original_copy": ()}
NAMES = {"settings": ("request.json", "configuration.json"), "summary": ("summary.json",),
         "download": ("results.zip",), "config": ("config.json", "web_result.json"), "curve": ("curve.json",)}
CHUNK = 64 * 1024
PRIVATE = re.compile(r"[A-Za-z]:[\\/]|\\\\|/Users/|(?:^|[\s\"'(=])/|"
                     r"(?:https?://|(?<![\w.-])[a-z][a-z0-9-]{0,62}:\d+\b|(?:localhost|(?:[A-Za-z0-9-]+\.)+[A-Za-z0-9-]+|\[[0-9a-f:]+\]):\d+)|PRIVATE KEY-----|orbit-studio-transfer-grant/1", re.I)
CREDENTIAL = re.compile(r"(?:^|_)(?:private_key|cookie|csrf|challenge|token|invite_code|login_code|"
                        r"grant|signature|endpoint|session_id|authorization|operator_code)(?:_|$)", re.I)


def public(value):
    if isinstance(value, dict):
        return {k: public(v) for k, v in value.items() if not PRIVATE.search(k) and not CREDENTIAL.search(k)}
    if isinstance(value, list):
        return [public(v) for v in value]
    if isinstance(value, str) and PRIVATE.search(value):
        return "비공개"
    return value


def _history_curve(conn, node_id, local_id, model_id):
    row = conn.execute("SELECT record FROM histories WHERE origin_node_id=? AND kind='training' "
                       "AND local_run_id=?", (node_id, local_id)).fetchone()
    if row:
        history = json.loads(row[0])
        if history.get("result_asset_id") == model_id:
            return history.get("curve_asset_id")
    return None


def attach_curve_ids(conn, result):
    """Bind curves to the accepted result while keeping the original event replayable."""
    changed = False
    for run in result.get("children", [result.get("run") or {}]):
        if run.get("result_asset_id") and not run.get("curve_asset_id"):
            curve = _history_curve(conn, result["node_id"], run.get("local_id", result["local_id"]),
                                   run["result_asset_id"])
            if artifacts.is_digest(curve):
                run["curve_asset_id"] = curve
                changed = True
    return changed


def attach_late_curves(conn, history):
    """A terminal event can precede inventory delivery after the publish timeout."""
    rows = conn.execute("SELECT attempt_id,job_id,number,result FROM attempts WHERE node_id=? "
                        "AND local_id IN (?,?) AND result IS NOT NULL",
                        (history["origin_node_id"], history["local_run_id"], history.get("group_id")))
    for row in rows.fetchall():
        outcome = json.loads(row["result"])
        if attach_curve_ids(conn, outcome):
            encoded = jobs.canonical_bytes(outcome).decode()
            conn.execute("UPDATE attempts SET result=? WHERE attempt_id=?", (encoded, row["attempt_id"]))
            conn.execute("UPDATE jobs SET result=? WHERE job_id=? AND current_attempt=?",
                         (encoded, row["job_id"], row["number"]))


def _job_assets(conn, job):
    result = job.get("result") or {}
    local = result.get("local_id")
    if job["kind"] in ("generate", "generate_batch", "collection"):
        kind = "generation_result" if job["kind"] == "generate" else "collection"
        assets = result.get("assets") or {}
        yield kind, result.get("collection_id", local), assets.get(kind)
        if "original_copy" in assets:
            yield "original_copy", result.get("collection_id", local), assets["original_copy"]
        return
    for run in result.get("children", [result.get("run") or {}]):
        local_id = run.get("local_id", local)
        aid = run.get("result_asset_id")
        if not aid:
            continue
        yield "training_result", local_id, aid
        test = run.get("test") or {}
        if test.get("state") == "complete":
            test_id = test.get("asset_id")
            if not test_id:
                late = conn.execute("""SELECT a.asset_id FROM assets a JOIN aliases x USING(asset_id)
                    WHERE a.kind='test_evaluation_result' AND json_extract(a.dependencies,'$.training_result')=?
                    AND x.kind='test_evaluation' AND x.origin_node_id=? AND json_extract(x.item,'$.availability')='confirmed'
                    ORDER BY x.observed_at DESC, a.asset_id LIMIT 1""", (aid, job["target_node_id"])).fetchone()
                test_id = late[0] if late else None
            if test_id:
                yield "test_evaluation_result", local_id, test_id
                arrays = conn.execute("""SELECT a.asset_id FROM assets a JOIN aliases x USING(asset_id)
                    WHERE a.kind='test_evaluation_arrays' AND json_extract(a.dependencies,'$.test_evaluation_result')=?
                    AND x.kind='test_arrays' AND x.origin_node_id=? AND json_extract(x.item,'$.availability')='confirmed'
                    ORDER BY x.observed_at DESC, a.asset_id LIMIT 1""", (test_id, job["target_node_id"])).fetchone()
                if arrays:
                    yield "test_evaluation_arrays", local_id, arrays[0]
        from .evaluate_model import available
        confirmed = next(iter(available(conn, aid)), None)
        evaluation = run.get("evaluation") or {}
        evaluation_id = confirmed["asset_id"] if confirmed is not None else evaluation.get("asset_id")
        if evaluation_id:
            yield "evaluation_result", local_id, evaluation_id
        curve = run.get("curve_asset_id") or _history_curve(conn, job["target_node_id"], local_id, aid)
        if curve:
            yield "training_curve", local_id, curve


def _availability(asset):
    confirmed = [r for r in asset["replicas"] if r["availability"] == "confirmed"]
    authorized = [r for r in confirmed if r["serve"]]
    online = [r for r in authorized if r["online"]]
    if not confirmed:
        return "no_replica"
    if not authorized:
        return "provider_not_authorized"
    if not online:
        return "provider_offline"
    if not any(r["reachable"] and not r.get("failure") for r in online):
        return next((r["failure"] for r in online if r.get("failure")), "provider_unreachable")
    return None


def replica_status(conn, aid, now, interval):
    replicas = []
    for row in conn.execute("""SELECT r.*,n.label,n.display_no,n.revoked,n.permissions,n.provider_endpoint,
                               n.last_seen FROM replicas r JOIN nodes n USING(node_id) WHERE r.asset_id=?
                               ORDER BY r.verified_at DESC,n.display_no""", (aid,)):
        replicas.append(dict(node_id=row["node_id"], label=row["label"], display_no=row["display_no"],
                             online=not row["revoked"] and (row["last_seen"] or 0) >= now - 3 * interval,
                             serve=not row["revoked"] and "serve" in json.loads(row["permissions"]),
                             reachable=bool(row["provider_endpoint"]), availability=row["availability"],
                             last_confirmed_at=row["last_success_at"], last_seen=row["last_seen"]))
    entry = dict(replicas=replicas, last_confirmed_at=max((r["last_confirmed_at"] for r in replicas
                 if r["last_confirmed_at"] is not None), default=None))
    reason = _availability(entry)
    return dict(entry, available=reason is None, reason=reason)


def coordinator_summary(conn, job_id, now, interval):
    job = jobs.detail(conn, job_id, now, interval)
    job["last_confirmed_status"] = conn.execute("SELECT status FROM jobs WHERE job_id=?", (job_id,)).fetchone()[0]
    job["last_event_at"] = job["events"][-1]["received_at"] if job["events"] else job["updated_at"]
    assets = []
    for kind, local, aid in _job_assets(conn, job):
        if not artifacts.is_digest(aid):
            continue
        entry = dict(kind=kind, local_id=local, asset_id=aid, parts=PARTS[kind], **replica_status(conn, aid, now, interval))
        if kind in artifacts.EVALUATION_RESULTS:
            alias = {"evaluation_result": "evaluation", "test_evaluation_result": "test_evaluation",
                     "test_evaluation_arrays": "test_arrays"}[kind]
            row = conn.execute("""SELECT item,local_id FROM aliases WHERE asset_id=? AND kind=?
                                  ORDER BY observed_at DESC LIMIT 1""", (aid, alias)).fetchone()
            if row:
                entry["summary"] = json.loads(row["item"]).get("summary") or {}
                if kind == "test_evaluation_result":
                    entry["test_id"] = row["local_id"]
        assets.append(entry)
    return public({"job": job, "assets": assets})


def _identity(runtime):
    s = runtime.agent.store.read()
    if (s.get("state") != "active" or "read" not in s.get("permissions", ())
            or runtime.clone or runtime.awaiting_session):
        raise ClusterError("permission_denied", 403)
    return (s["network_id"], s["generation"])


def _summary(runtime, job_id, identity, *, allow_stale):
    path = runtime.agent.store.path
    key = (*identity, job_id)
    try:
        doc = public(runtime.agent.relay("/v1/jobs/" + job_id + "/result"))
    except ClusterError as exc:
        if exc.reason in ("permission_denied", "certificate_revoked"):
            with db.transaction(path) as conn:
                conn.execute("DELETE FROM result_summaries WHERE network_id=? AND generation=?", identity)
        if not allow_stale or exc.reason != "coordinator_unreachable":
            raise
        with db.transaction(path, write=False) as conn:
            row = conn.execute("SELECT summary,saved_at FROM result_summaries WHERE network_id=? AND generation=? "
                               "AND job_id=?", key).fetchone()
        if not row:
            raise
        return dict(json.loads(row[0]), stale=True, saved_at=row[1])
    stamp = runtime.clock()
    own_id = runtime.agent.store.read()["node_id"]
    with db.transaction(path) as conn:
        conn.execute("DELETE FROM result_failures WHERE observed_at<?", (stamp - 30,))
        for asset in doc["assets"]:
            aid = asset["asset_id"]
            failures = dict(conn.execute("SELECT node_id,reason FROM result_failures WHERE network_id=? "
                                         "AND generation=? AND asset_id=? ORDER BY observed_at DESC", (*identity, aid)))
            for r in asset["replicas"]:
                r["failure"] = failures.get(r["node_id"])
            reason = _availability(asset)
            local = conn.execute("SELECT 1 FROM cache_entries WHERE asset_id=? AND state='verified'", (aid,)).fetchone()
            if local and own_id not in failures or any(r["node_id"] == own_id and r["serve"] and r["availability"] == "confirmed"
                            and not r["failure"] for r in asset["replicas"]):
                reason = None
            asset.update(available=reason is None, reason=reason, last_error=next(iter(failures.values()), None))
        conn.execute("INSERT OR REPLACE INTO result_summaries VALUES(?,?,?,?,?)",
                     (*key, stamp, json.dumps(doc, separators=(",", ":"), allow_nan=False)))
    return dict(doc, stale=False, saved_at=stamp)


def _failed(runtime, identity, aid, peer, reason):
    with db.transaction(runtime.agent.store.path) as conn:
        conn.execute("INSERT OR REPLACE INTO result_failures VALUES(?,?,?,?,?,?)",
                     (*identity, aid, peer, runtime.clock(), reason))


def verified_chunks(stream, row, count=lambda n: None):
    """Retain at least the last block until the entire manifest digest has matched."""
    digest = sha256()
    remaining = row["bytes"]
    tail = b""
    while remaining:
        block = stream.read(min(remaining, CHUNK))
        if not block:
            raise ClusterError("hash_mismatch", 409)
        count(len(block))
        digest.update(block)
        remaining -= len(block)
        tail += block
        if len(tail) > CHUNK:
            yield tail[:-CHUNK]
            tail = tail[-CHUNK:]
    if stream.read(1) or digest.hexdigest() != row["sha256"]:
        raise ClusterError("hash_mismatch", 409)
    if tail:
        yield tail


def _files(manifest, part):
    names = NAMES["curve"] if part == "curve_file" else NAMES.get(part)
    if part == "curve_bundle":
        from .training_curve import GATE_BUNDLES
        paths = {row["path"] for row in manifest["files"]}
        names = ("curve.json", *(name for bundle in GATE_BUNDLES if bundle[0] in paths for name in bundle))
        if {r["path"] for r in manifest["files"]} != set(names):
            raise ClusterError("protocol_error", 502)
    if part == "model":
        names = ("pretrain_selected.pt" if manifest["schema"] == "stage9-sensor/1" else "best.pt",)
    mapping = {r["path"]: (i, r) for i, r in enumerate(manifest["files"])}
    if any(name not in mapping for name in names):
        raise ClusterError("protocol_error", 502)
    return [mapping[n] for n in names]


def _local(runtime, stack, asset):
    aid = asset["asset_id"]
    try:
        root, info, _ = stack.enter_context(runtime.cache.lease(aid, asset["kind"]))
    except FileNotFoundError:
        return None
    if info["source"] == "cluster_origin":
        nid = runtime.agent.store.read()["node_id"]
        if not any(r["node_id"] == nid and r["serve"] and r["availability"] == "confirmed" for r in asset["replicas"]):
            return None
        wire = (runtime.inventory.exports / "manifests" / (aid + ".json")).read_bytes()
    else:
        wire = runtime.cache._read_manifest(aid)
    doc = artifacts.read_asset_manifest(wire, expected_asset_id=aid)
    check_limits(doc)
    return root, doc


def _read_part(handler, runtime, part, asset, manifest, item, root, identity, job_id):
    binary = part in ("model", "download")
    chunks = {}
    mgr = runtime.transfers
    peer = item["provider"]["node_id"] if item else runtime.agent.store.read()["node_id"]
    for index, row in _files(manifest, part):
        received = 0
        def counted(n):
            nonlocal received
            received += n
        with ExitStack() as stack:
            if item is None:
                stream = stack.enter_context(provider._pinned(confined(root, row["path"])))
            else:
                stream = stack.enter_context(mgr._response(item, "files/" + str(index)))
                if stream.status != 200:
                    raise _response_error(stream)
                if _length(stream) != row["bytes"] or stream.headers.get("ETag") != '"' + row["sha256"] + '"':
                    raise ClusterError("protocol_error", 502)
                stream.length = None
            blocks = verified_chunks(stream, row, counted)
            started = False
            try:
                if binary:
                    # A browser completes a zero-length download as soon as it gets the headers.
                    if not row["bytes"]:
                        next(blocks, None)
                    name = "stage2-" + job_id[:12] + ".zip" if part == "download" else "stage9-" + asset["local_id"][:12] + ".pt"
                    handler.send_response(200)
                    handler.send_header("Content-Disposition", 'attachment; filename="' + name + '"')
                    handler.send_header("Content-Type", "application/zip" if part == "download" else "application/octet-stream")
                    handler.send_header("Content-Length", str(row["bytes"]))
                    handler.send_header("Cache-Control", "no-store")
                    handler.end_headers()
                    started = True
                    for block in blocks:
                        handler.wfile.write(block)
                elif part in ("curve_file", "curve_bundle"):
                    chunks[row["path"]] = b"".join(blocks)
                elif part == "curve":
                    from ..training_curves import display_curve, parse_curve_asset
                    chunks[row["path"]] = display_curve(parse_curve_asset(b"".join(blocks)))
                else:
                    chunks[row["path"]] = json.loads(b"".join(blocks))
            except (OSError, ValueError, ClusterError) as exc:
                reason = exc.reason if isinstance(exc, ClusterError) else "protocol_error"
                if started or item is None:
                    _failed(runtime, identity, asset["asset_id"], peer, reason)
                if started:
                    handler.close_connection = True
                    return None
                raise ClusterError(reason, 409) from None
            finally:
                if item:
                    record_bytes(mgr.path, "received", "view", peer, asset["asset_id"], received)
    with db.transaction(runtime.agent.store.path) as conn:
        conn.execute("DELETE FROM result_failures WHERE network_id=? AND generation=? AND asset_id=? AND node_id=?",
                     (*identity, asset["asset_id"], peer))
    if binary:
        return None
    if part == "curve_file":
        return chunks["curve.json"]
    if part == "curve_bundle":
        return chunks
    if part == "settings":
        return public(dict(request=chunks["request.json"], configuration=chunks["configuration.json"],
                           configuration_source="configuration.json"))
    if part == "config":
        return public(dict(config=chunks["config.json"], web_result=chunks["web_result.json"]))
    return public(next(iter(chunks.values())))


def _body(handler, runtime, identity, job_id, asset, part):
    with ExitStack() as stack:
        local = _local(runtime, stack, asset)
        if local:
            return _read_part(handler, runtime, part, asset, local[1], None, local[0], identity, job_id)
    with runtime.agent.receiving_view():
        return _remote_part(handler, runtime, identity, job_id, asset, part)


def _remote_part(handler, runtime, identity, job_id, asset, part):
    aid = asset["asset_id"]
    exclude = []
    reason = asset["reason"] or "no_replica"
    last_confirmed = asset["last_confirmed_at"]
    started = time.monotonic()
    while True:
        plan = runtime.transfers._plan(aid, [], exclude, purpose="view")
        item = plan[-1]
        if item["state"] != "granted":
            if not exclude and item.get("reason") in ("no_replica", "provider_offline", "provider_not_authorized",
                                                       "provider_unreachable"):
                reason = item["reason"]
                last_confirmed = item.get("last_confirmed_at", last_confirmed)
                interval = item.get("retry_after", 0)
                if reason == "provider_offline" and type(interval) in (int, float) and interval > 0:
                    remaining = min(5, 3 * interval) - (time.monotonic() - started)
                    if remaining > 0:
                        time.sleep(min(interval, remaining))
                        continue
            break
        peer = item["provider"]["node_id"]
        if any(entry["node_id"] == peer for entry in exclude):
            raise ClusterError("invalid_response", 502)
        try:
            _, manifest = runtime.transfers._manifest(item)
            return _read_part(handler, runtime, part, asset, manifest, item, None, identity, job_id)
        except ClusterError as exc:
            if exc.reason not in ("provider_unreachable", "protocol_error", "hash_mismatch", "provider_not_authorized"):
                raise
            reason = exc.reason
            _failed(runtime, identity, aid, peer, reason)
            if reason in ("hash_mismatch", "provider_not_authorized"):
                break
            exclude.append(dict(asset_id=aid, node_id=peer, reason=reason))
    raise ClusterError("result_unavailable", 409, supply_reason=reason, last_confirmed_at=last_confirmed)


def curve_file(runtime, asset_id, *, with_gate=False):
    """Fetch the original curve bytes with a result-view grant and full manifest verification."""
    identity = _identity(runtime)
    with runtime.agent.receiving_view():
        return _remote_part(None, runtime, identity, None, dict(asset_id=asset_id, reason=None,
                            last_confirmed_at=None), "curve_bundle" if with_gate else "curve_file")


def handle(handler, runtime, route):
    if "?" in handler.path:
        raise ClusterError("invalid_request")
    job_id = route[1]
    identity = _identity(runtime)
    doc = _summary(runtime, job_id, identity, allow_stale=len(route) == 3)
    if len(route) == 3:
        from . import home_copy
        if "job" in doc:
            home_copy.annotate(runtime, doc["job"])
        return doc
    part = route[-1]
    local_id = route[3] if len(route) == 5 else (doc["job"].get("result") or {}).get("local_id")
    asset = next((a for a in doc["assets"] if a["local_id"] == local_id and part in a["parts"]), None)
    if not asset:
        raise ClusterError("result_unavailable", 409, supply_reason="no_replica", last_confirmed_at=None)
    return _body(handler, runtime, identity, job_id, asset, part)
