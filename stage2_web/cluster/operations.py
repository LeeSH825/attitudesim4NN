"""Deployment state reported by the agent and acknowledged by the coordinator."""
import re

from . import db, pki
from .errors import ClusterError

COORDINATOR_SCHEMA = """
ALTER TABLE nodes ADD COLUMN local_drain INTEGER NOT NULL DEFAULT 0;
ALTER TABLE nodes ADD COLUMN admin_drain INTEGER NOT NULL DEFAULT 0;
ALTER TABLE nodes ADD COLUMN active_attempts INTEGER NOT NULL DEFAULT 0;
ALTER TABLE nodes ADD COLUMN active_transfers INTEGER NOT NULL DEFAULT 0;
"""
AGENT_SCHEMA = """
CREATE TABLE released_inputs(job_id TEXT NOT NULL, asset_id TEXT NOT NULL, kind TEXT NOT NULL,
                             local_id TEXT NOT NULL, PRIMARY KEY(job_id,asset_id));
CREATE TABLE cache_usage(asset_id TEXT PRIMARY KEY REFERENCES cache_entries ON DELETE CASCADE,
                         last_used REAL NOT NULL);
CREATE TABLE cache_evictions(asset_id TEXT NOT NULL, reason TEXT NOT NULL, removed_at REAL NOT NULL);
"""


def expires(pem):
    return pki.load_cert(pem).not_valid_after_utc.timestamp() if pem else None


def activity(agent):
    with db.transaction(agent.store.path, write=False) as conn:
        active = conn.execute("""SELECT COUNT(*) FROM execution_inbox
            WHERE state NOT IN ('succeeded','failed','cancelled','stale')""").fetchone()[0]
        receiving = conn.execute("""SELECT COUNT(DISTINCT asset_id) FROM transfer_requests
            WHERE state NOT IN ('verified','local','failed')""").fetchone()[0]
    sending = agent.provider.connections() if agent.provider else 0
    return dict(active_attempts=active, active_transfers=receiving + sending + agent.active_views)


def leave_blockers(agent):
    """Work that leaving the network would abandon.

    running: attempts whose local job is being prepared, run or published.
    pending: claimed attempts not started, finished attempts whose result is not reported yet,
    and transfers, including requests waiting for a provider or coordinator.
    """
    with db.transaction(agent.store.path, write=False) as conn:
        running = conn.execute("""SELECT COUNT(*) FROM execution_inbox
            WHERE state IN ('preparing','running','publishing')""").fetchone()[0]
        unreported = conn.execute("""SELECT COUNT(*) FROM execution_inbox i WHERE state!='stale'
            AND state NOT IN ('preparing','running','publishing') AND (state NOT IN ('succeeded','cancelled','failed')
            OR EXISTS (SELECT 1 FROM execution_outbox o WHERE o.attempt_id=i.attempt_id AND sent=0))""").fetchone()[0]
        receiving = conn.execute("""SELECT COUNT(DISTINCT asset_id) FROM transfer_requests
            WHERE state NOT IN ('verified','local','failed')""").fetchone()[0]
    sending = agent.provider.connections() if agent.provider else 0
    return dict(running=running, pending=unreported + receiving + sending + agent.active_views)


def local_status(runtime, state):
    from ..training_readiness import node_readiness
    from .capabilities import _version, job_kinds
    readiness = node_readiness(runtime.store, runtime.training, start=False)
    info = dict(app_version=_version(), protocol_version=1, job_kinds=job_kinds(readiness),
                agent_schema=None, coordinator_schema=state.get("coordinator_schema"), local_drain=bool(state.get("local_drain")),
                admin_drain=bool(state.get("admin_drain")), node_expires_at=expires(state.get("certificate")),
                ca_expires_at=expires(state.get("ca_certificate")), tls_expires_at=state.get("tls_expires_at"),
                active_attempts=0, active_transfers=0)
    if runtime.agent:
        info.update(activity(runtime.agent))
        with db.transaction(runtime.agent.store.path, write=False) as conn:
            info["agent_schema"] = conn.execute("PRAGMA user_version").fetchone()[0]
    if runtime.coordinator:
        with db.transaction(runtime.coordinator.path, write=False) as conn:
            info["coordinator_schema"] = conn.execute("PRAGMA user_version").fetchone()[0]
            network = conn.execute("SELECT server_certificate FROM network").fetchone()
            info["tls_expires_at"] = expires(network[0]) if network else None
    return info


def heartbeat(agent, state):
    with db.transaction(agent.store.path, write=False) as conn:
        # Rotate the page, so an old or unconfirmed pin cannot starve later jobs.
        cursor = state.get("input_check_cursor", "")
        pins = [r[0] for r in conn.execute("""SELECT job_id FROM (
            SELECT job_id FROM job_inputs UNION SELECT job_id FROM released_inputs)
            WHERE length(job_id)=32 ORDER BY job_id<=?,job_id LIMIT 256""", (cursor,))]
    return dict(local_drain=bool(state.get("local_drain")), pins=pins, **activity(agent))


def observe(conn, nid, report):
    if (not isinstance(report, dict) or set(report) != {"local_drain","active_attempts","active_transfers","pins"}
            or type(report["local_drain"]) is not bool
            or any(type(report[k]) is not int or not 0 <= report[k] < 2**31
                   for k in ("active_attempts","active_transfers"))
            or not isinstance(report["pins"], list) or len(report["pins"]) > 256
            or not all(isinstance(k,str) and re.fullmatch("[0-9a-f]{32}", k) for k in report["pins"])):
        raise ClusterError("invalid_request")
    conn.execute("UPDATE nodes SET local_drain=?,active_attempts=?,active_transfers=? WHERE node_id=?",
                 (report["local_drain"],report["active_attempts"],report["active_transfers"],nid))
    if not report["pins"]:
        return []
    # A terminal event is recorded only after the target releases its local job. Queued cancellation
    # has no attempt. Unknown leases and rows restored without matching receipts remain pinned.
    slots = ",".join("?" for _ in report["pins"])
    return [r[0] for r in conn.execute(f"""SELECT job_id FROM jobs j WHERE issuer_node_id=?
        AND job_id IN ({slots}) AND status IN ('succeeded','failed','cancelled')
        AND NOT EXISTS (SELECT 1 FROM attempts a WHERE a.job_id=j.job_id
            AND a.state NOT IN ('succeeded','failed','cancelled'))""", (nid, *report["pins"]))]


def needed_again(conn, issuer, ids):
    if not ids:
        return []
    slots = ",".join("?" for _ in ids)
    return [r[0] for r in conn.execute(f"""SELECT job_id FROM jobs WHERE issuer_node_id=?
        AND job_id IN ({slots}) AND status IN ('queued','preparing','running','publishing')""",(issuer,*ids))]


def release_inputs(agent, pins, released):
    allowed = set(pins)
    with db.transaction(agent.store.path) as conn:
        keys = [(k,) for k in released if k in allowed]
        conn.executemany("INSERT OR REPLACE INTO released_inputs SELECT * FROM job_inputs WHERE job_id=?", keys)
        changed = [r[0] for (key,) in keys for r in conn.execute(
            "DELETE FROM job_inputs WHERE job_id=? RETURNING local_id", (key,))]
    if agent.inventory:
        for key in set(changed):
            agent.inventory.enqueue("job_input", key)


def repin_for_retry(agent, jobs):
    if not jobs:
        return
    with db.transaction(agent.store.path) as conn:
        keys = [(key,) for key in jobs]
        conn.executemany("INSERT OR IGNORE INTO job_inputs SELECT * FROM released_inputs WHERE job_id=?", keys)
        changes = [r for key in keys for r in conn.execute(
            "DELETE FROM released_inputs WHERE job_id=? RETURNING local_id", key)]
    if agent.inventory:
        for row in changes:
            agent.inventory.enqueue("job_input", row[0])


def node_status(conn, row, caps, network):
    cert = conn.execute("SELECT certificate FROM certificates WHERE node_id=? AND state='active'",
                        (row["node_id"],)).fetchone()
    return dict(node_expires_at=expires(cert[0]) if cert else None, **network,
                compatible=bool(caps and caps.get("protocol_version")==1),
                draining=bool(row["local_drain"] or row["admin_drain"]), local_drain=bool(row["local_drain"]),
                admin_drain=bool(row["admin_drain"]), active_attempts=row["active_attempts"],
                active_transfers=row["active_transfers"])


def drain(runtime, body):
    if set(body) not in ({"enabled"},{"enabled","node_id"}) or type(body["enabled"]) is not bool:
        raise ClusterError("invalid_request")
    if "node_id" in body:
        if not runtime.coordinator:
            raise ClusterError("permission_denied",403)
        return runtime.coordinator.admin("drain", body)
    runtime.agent.store.update(local_drain=body["enabled"])
    runtime.wake.set()
    return {"local_drain": body["enabled"]}


def renew_tls(runtime, body):
    if body or not runtime.coordinator or not runtime.listener:
        raise ClusterError("permission_denied",403)
    with runtime.lock:
        state = runtime.agent.store.read()
        key = runtime.agent.load_key(state["server_key_name"])
        pem = runtime.coordinator.admin("renew-tls", {"public_key": key.public_key()})["certificate"]
        cert = runtime.agent.cert_path(state["server_key_name"],pem)
        runtime.listener.set_identity(cert, runtime.agent.key_path(state["server_key_name"]), state["ca_certificate"])
    return {"tls_expires_at": expires(pem)}
