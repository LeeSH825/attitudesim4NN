"""Witness and receipt evidence for an explicitly restored coordinator."""
import json

from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes

from . import db, grants, jobs, ledger, pki
from .errors import ClusterError


AGENT_SCHEMA = """
CREATE TABLE recovery_cancellations(node_id TEXT NOT NULL, job_id TEXT NOT NULL, state TEXT NOT NULL,
    PRIMARY KEY(node_id,job_id));
"""


COORDINATOR_SCHEMA = """
CREATE TABLE recovery_state(singleton INTEGER PRIMARY KEY CHECK(singleton=1), state TEXT NOT NULL,
    started_at REAL NOT NULL, restored_seq INTEGER NOT NULL, restored_chain TEXT NOT NULL,
    restored_generation INTEGER NOT NULL);
CREATE TABLE recovery_reports(node_id TEXT NOT NULL, fingerprint TEXT NOT NULL, serial TEXT NOT NULL,
    seq INTEGER NOT NULL, generation INTEGER NOT NULL, chain_sha256 TEXT NOT NULL, received_at REAL NOT NULL,
    PRIMARY KEY(node_id,fingerprint,generation,seq,chain_sha256));
CREATE TABLE recovery_packets(node_id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, snapshot TEXT NOT NULL,
    complete INTEGER NOT NULL, fence INTEGER NOT NULL, delivery_seq INTEGER NOT NULL);
CREATE TABLE recovery_receipts(node_id TEXT NOT NULL, category TEXT NOT NULL, item_id TEXT NOT NULL,
    document TEXT NOT NULL, PRIMARY KEY(node_id,category,item_id));
CREATE TABLE recovery_issues(job_id TEXT PRIMARY KEY, state TEXT NOT NULL, reason TEXT);
ALTER TABLE enrollments ADD COLUMN previous_node_id TEXT;
CREATE TABLE retired_trust(node_id TEXT PRIMARY KEY,label TEXT NOT NULL,permissions TEXT NOT NULL);
CREATE TABLE recovery_identity(singleton INTEGER PRIMARY KEY CHECK(singleton=1), document TEXT NOT NULL);
"""


def marker(conn):
    return conn.execute("SELECT * FROM recovery_state WHERE singleton=1").fetchone()


def is_recovering(conn):
    row = marker(conn)
    return bool(row and row["state"] in ("recovering", "retired_authority"))


def _auth_peer(cfg, peer_der):
    if not peer_der:
        raise ClusterError("client_certificate_required", 401)
    try:
        peer = x509.load_der_x509_certificate(peer_der)
        peer.verify_directly_issued_by(pki.load_cert(cfg["ca_certificate"]))
        san = peer.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        uri, = san.get_values_for_type(x509.UniformResourceIdentifier)
        node_id = uri.removeprefix("urn:orbit-studio:node:")
        if not grants.node_id(node_id) or not pki.matches_node(peer, node_id):
            raise ValueError
    except (TypeError, ValueError, InvalidSignature, x509.ExtensionNotFound):
        raise ClusterError("certificate_mismatch", 403) from None
    return node_id, peer.fingerprint(hashes.SHA256()).hex(), format(peer.serial_number, "x")


def receive_witness(conn, cfg, peer_der, report, now):
    nid, fp, serial = _auth_peer(cfg, peer_der)
    if report is None:
        # This CA-issued serial still counts even when a new node had not
        # received a signed head before the outage. Sequence zero is no witness.
        conn.execute("INSERT OR IGNORE INTO recovery_reports VALUES(?,?,?,0,?,?,?)",
                     (nid, fp, serial, cfg["generation"], ledger.GENESIS, now))
    else:
        if not isinstance(report, dict) or set(report) != {"head", "signature"}:
            raise ClusterError("invalid_witness")
        head = report["head"]
        generation = head.get("generation") if isinstance(head, dict) else None
        if not ledger.verify_head(head, report["signature"], cfg["ca_certificate"], cfg["network_id"], generation):
            raise ClusterError("invalid_witness")
        conn.execute("INSERT OR IGNORE INTO recovery_reports VALUES(?,?,?,?,?,?,?)",
                     (nid, fp, serial, head["seq"], generation, head["chain_sha256"], now))
    return nid, fp


def _valid_counter(value):
    return jobs._uint(value) and value < (1 << 62)


def _receipt(item):
    category, record = item["category"], item["record"]
    if category == "cancel":
        jobs._fields(record, ("job_id", "state"))
        jobs._require(jobs._id(record["job_id"]) and record["state"] in ("pending","requested","cancelled"))
        return record["job_id"]
    if category == "submission":
        jobs._fields(record, ("request_id", "request_sha256", "spec", "job_id", "state"))
        jobs._require(jobs._id(record["request_id"]) and (record["job_id"] is None or jobs._id(record["job_id"]))
                      and grants.is_digest(record["request_sha256"])
                      and record["state"] in ("pending", "unconfirmed", "confirmed"))
        jobs.validate_spec(record["spec"])
        return record["request_id"]
    if category == "inbox":
        jobs._fields(record, ("attempt_id", "job_id", "number", "fence", "issuer_node_id", "request_sha256",
                              "local_id", "state"))
        jobs._require(all(jobs._id(record[k]) for k in ("attempt_id", "job_id", "local_id"))
                      and grants.node_id(record["issuer_node_id"]) and grants.is_digest(record["request_sha256"])
                      and all(_valid_counter(record[k]) and record[k] > 0 for k in ("fence", "number"))
                      and record["state"] in ("reserved", "accepted", "preparing", "running", "publishing",
                                               "registered", "queued", "stale", *jobs.TERMINAL))
        return record["attempt_id"]
    raise ClusterError("invalid_request")


def receive_packet(conn, cfg, peer_der, body):
    nid, fp, _ = _auth_peer(cfg, peer_der)
    jobs._fields(body, ("snapshot", "phase"), ("fence", "delivery_seq", "items"))
    snap, phase = body["snapshot"], body["phase"]
    jobs._require(jobs._id(snap))
    if phase == "begin":
        jobs._require(all(_valid_counter(body.get(k)) for k in ("fence", "delivery_seq")))
        old = conn.execute("SELECT fingerprint,complete FROM recovery_packets WHERE node_id=?", (nid,)).fetchone()
        if old and old["fingerprint"] == fp and old["complete"]:
            raise ClusterError("recovery_report_complete", 409)
        conn.execute("INSERT OR REPLACE INTO recovery_packets VALUES(?,?,?,0,?,?)",
                     (nid, fp, snap, body["fence"], body["delivery_seq"]))
        conn.execute("DELETE FROM recovery_receipts WHERE node_id=?", (nid,))
    else:
        packet = conn.execute("SELECT * FROM recovery_packets WHERE node_id=?", (nid,)).fetchone()
        jobs._require(packet and packet["snapshot"] == snap and packet["fingerprint"] == fp and not packet["complete"])
        if phase == "end":
            conn.execute("UPDATE recovery_packets SET complete=1 WHERE node_id=?", (nid,))
        elif phase == "items":
            items = body.get("items")
            jobs._require(isinstance(items, list) and 0 < len(items) <= 256)
            for item in items:
                jobs._fields(item, ("category", "record"))
                key = _receipt(item)
                if item["category"] == "inbox":
                    jobs._require(item["record"]["fence"] <= packet["fence"])
                conn.execute("INSERT INTO recovery_receipts VALUES(?,?,?,?)",
                             (nid, item["category"], key, jobs.canonical_bytes(item["record"]).decode()))
        else:
            raise ClusterError("invalid_request")
    return {"received": True}


def send_report(agent, state, *, use_next=False):
    from uuid import uuid4
    hold_reservations(agent.store.path)
    snapshot = uuid4().hex
    def send(phase, **fields):
        agent._request(state, "/v1/recovery/report", dict(snapshot=snapshot, phase=phase, **fields), use_next=use_next)
    with db.transaction(agent.store.path, write=False) as conn:
        send("begin", fence=conn.execute("SELECT COALESCE(MAX(fence),0) FROM execution_inbox").fetchone()[0],
             delivery_seq=conn.execute("SELECT delivery_seq FROM execution_cursor").fetchone()[0])
        for category, query in (("submission", "SELECT request_id,request_sha256,spec,job_id,state FROM submissions"),
                                ("inbox", """SELECT attempt_id,job_id,number,fence,issuer_node_id,request_sha256,
                                             local_id,state FROM execution_inbox""")):
            for row in conn.execute(query):
                record = dict(row)
                if category == "inbox" and record["attempt_id"] in state.get("retired_attempts", ()):
                    continue
                if category == "submission":
                    if (record["state"] in ("following", "evaluated") or
                            record["request_id"] in state.get("retired_submissions", ())):
                        continue
                    record["spec"] = json.loads(record["spec"])
                send("items", items=[dict(category=category, record=record)])
        for row in conn.execute("SELECT job_id,state FROM recovery_cancellations WHERE node_id=?", (state["node_id"],)):
            send("items", items=[dict(category="cancel", record=dict(row))])
    send("end")


def hold_reservations(path):
    with db.transaction(path) as conn:
        conn.execute("""UPDATE agent_state SET document=json_set(document,'$.recovery_holds',
            (SELECT json_group_array(attempt_id) FROM execution_inbox WHERE state NOT IN ('failed','succeeded','cancelled','stale')
            OR EXISTS(SELECT 1 FROM execution_outbox o WHERE o.attempt_id=execution_inbox.attempt_id AND o.sent=0)))""")


def report_needed(conn, peer_der, cfg):
    nid, fp, _ = _auth_peer(cfg, peer_der)
    row = conn.execute("SELECT complete,fingerprint FROM recovery_packets WHERE node_id=?", (nid,)).fetchone()
    return not row or not row["complete"] or row["fingerprint"] != fp


def inspect(conn, cfg):
    row = marker(conn)
    entries = ledger.read_ledger(conn)
    chain = ledger.verify_chain(entries)
    seq, digest = ledger.tip(conn)
    result = {"state": row["state"] if row else "normal", "seq": seq, "chain_sha256": digest,
              "reason": chain["reason"], "can_resume": False, "witnesses": [], "missing": [],
              "receipts": [], "ca_fingerprint": cfg["ca_fingerprint"]}
    if not row:
        return result
    if row["state"] == "retired_authority":
        result["state"] = "recovering"
    original = entries[:row["restored_seq"]]
    result.update(seq=row["restored_seq"], chain_sha256=row["restored_chain"])
    heads = []
    for witness in conn.execute("SELECT * FROM recovery_reports WHERE seq>0 ORDER BY received_at"):
        head = {k: witness[k] for k in ("seq", "chain_sha256", "generation")}
        head["network_id"] = cfg["network_id"]
        heads.append(head)
        result["witnesses"].append({**{k: witness[k] for k in ("node_id","fingerprint","seq","received_at")},
                                    "reason": ledger.compare_with_witness(original, [head])["reason"]})
    comparison = ledger.compare_with_witness(original, heads)
    result["missing"] = [dict(r) for r in conn.execute("""
        SELECT n.node_id,n.label FROM nodes n WHERE n.revoked=0 AND NOT EXISTS(
            SELECT 1 FROM recovery_reports w JOIN certificates c USING(fingerprint)
            JOIN recovery_packets p ON p.node_id=w.node_id AND p.fingerprint=w.fingerprint
            WHERE w.seq>0 AND w.node_id=n.node_id AND c.node_id=n.node_id AND c.state IN ('active','next') AND p.complete=1)
        ORDER BY n.display_no""")]
    from .result_views import public
    result["missing"] = public(result["missing"])
    unknown_credential = conn.execute("""SELECT 1 FROM recovery_reports r WHERE NOT EXISTS
        (SELECT 1 FROM certificates c WHERE c.fingerprint=r.fingerprint AND c.node_id=r.node_id) LIMIT 1""").fetchone()
    result["reason"] = (chain["reason"] or comparison["reason"] or
                        ("retired_authority" if row["state"] == "retired_authority" else None) or
                        ("unrecorded_certificate" if unknown_credential else None) or
                        ("missing_witness" if result["missing"] else None))
    result["can_resume"] = row["state"] == "recovering" and result["reason"] is None
    result["receipts"] = [dict(r) for r in conn.execute("SELECT * FROM recovery_issues ORDER BY job_id")]
    if result["state"] == "recovering":
        missing_admin = unreported_admin(conn)
        for jid, evidence in receipt_groups(conn).items():
            reason = conflict_reason(conn, jid, *evidence, missing_admin)
            result["receipts"].append({"job_id": jid, "state": "unreconciled" if reason else "planned", "reason": reason})
    return result


def receipt_groups(conn):
    groups = {}
    for row in conn.execute("""SELECT r.* FROM recovery_receipts r JOIN recovery_packets p USING(node_id)
                            WHERE p.complete=1 ORDER BY r.node_id,r.category,r.item_id"""):
        doc = json.loads(row["document"])
        jid = doc["job_id"] or doc["request_id"]
        submissions, inbox = groups.setdefault(jid, ([], []))
        if row["category"] == "cancel":
            continue
        (inbox if row["category"] == "inbox" else submissions).append((row["node_id"], doc))
    return groups


def unreported_admin(conn):
    # Reapproval can change rights. A cancellation before the backup outage
    # may still be known only to someone who was an administrator at that time.
    admins = set()
    upto = marker(conn)["restored_seq"]
    for row in conn.execute("""SELECT entry_json FROM security_ledger WHERE seq<=?
        AND json_extract(CAST(entry_json AS TEXT),'$.kind') IN ('permissions_changed','node_revoked')
        ORDER BY seq""", (upto,)):
        entry = json.loads(row[0])
        if "admin" in entry["data"].get("new", ()):
            admins.add(entry["subject"])
        else:
            admins.discard(entry["subject"])
    admins.update(r[0] for r in conn.execute("""SELECT node_id FROM nodes n WHERE revoked=0
        AND EXISTS(SELECT 1 FROM json_each(n.permissions) WHERE value='admin')"""))
    admins.difference_update(r[0] for r in conn.execute("SELECT node_id FROM recovery_packets WHERE complete=1"))
    return bool(admins)


def conflict_reason(conn, jid, receipts, attempts, missing_admin):
    if len(receipts) != 1:
        return "issuer_missing" if not receipts else "receipt_conflict"
    issuer, receipt = receipts[0]
    if receipt["job_id"] != jid or receipt["state"] != "confirmed":
        return "submission_unconfirmed"
    spec, digest = receipt["spec"], receipt["request_sha256"]
    if jobs.request_digest(spec) != digest:
        return "receipt_conflict"
    target = spec["target_node_id"]
    decisions = cancellations(conn, jid)
    if any(row["state"] == "pending" or row["revoked"] != 0 or row["credential"] not in ("active","next")
           or not row["complete"] or row["node_id"] != issuer and "admin" not in json.loads(row["permissions"] or "[]")
           for row in decisions):
        return "cancellation_unconfirmed"
    if attempts and any(row["state"] == "cancelled" for row in decisions):
        return "cancellation_conflict"
    if not attempts and missing_admin:
        return "cancellation_unconfirmed"
    for nid, permission in ((issuer, "submit"), (target, "execute")):
        row = conn.execute("""SELECT n.permissions,n.revoked,p.complete,c.state FROM nodes n
            LEFT JOIN recovery_packets p USING(node_id) LEFT JOIN certificates c ON p.fingerprint=c.fingerprint
            AND c.node_id=n.node_id WHERE n.node_id=?""", (nid,)).fetchone()
        if not row or not row["complete"] or row["state"] not in ("active","next"):
            return "node_unreported"
        if row["revoked"] or permission not in json.loads(row["permissions"]):
            return "permission_denied"
    existing = conn.execute("SELECT * FROM jobs WHERE job_id=? OR (issuer_node_id=? AND request_id=?)",
                            (jid, issuer, receipt["request_id"])).fetchall()
    if any((r["job_id"], r["issuer_node_id"], r["request_id"], r["request_sha256"]) !=
           (jid, issuer, receipt["request_id"], digest) for r in existing):
        return "receipt_conflict"
    numbers = set()
    for nid, attempt in attempts:
        if (nid != target or attempt["issuer_node_id"] != issuer or attempt["request_sha256"] != digest
                or attempt["number"] in numbers):
            return "receipt_conflict"
        numbers.add(attempt["number"])
        collisions = conn.execute("""SELECT * FROM attempts WHERE attempt_id=? OR fence=?
            OR (job_id=? AND number=?)""", (attempt["attempt_id"], attempt["fence"], jid, attempt["number"]))
        for old in collisions:
            if (old["attempt_id"] != attempt["attempt_id"] or old["job_id"] != jid or old["node_id"] != nid
                    or old["fence"] != attempt["fence"] or old["number"] != attempt["number"]
                    or old["local_id"] not in (None, attempt["local_id"])):
                return "receipt_conflict"
    if existing and existing[0]["current_attempt"] > max(numbers, default=0):
        return "attempt_unconfirmed"
    if attempts and max((a for _, a in attempts), key=lambda a: a["number"])["state"] == "stale":
        return "attempt_unconfirmed"
    return None


def reconcile(conn, now):
    groups = receipt_groups(conn)
    missing_admin = unreported_admin(conn)
    for row in conn.execute("SELECT job_id FROM jobs WHERE status NOT IN ('succeeded','failed','cancelled')"):
        groups.setdefault(row[0], ([], []))
    conn.execute("""UPDATE job_counters SET fence=MAX(fence,COALESCE((SELECT MAX(fence) FROM recovery_packets),0)),
                    delivery_seq=MAX(delivery_seq,COALESCE((SELECT MAX(delivery_seq) FROM recovery_packets),0))""")
    for jid, (receipts, attempts) in groups.items():
        prior = conn.execute("SELECT state FROM recovery_issues WHERE job_id=?", (jid,)).fetchone()
        if prior and (prior[0] in ("discarded","resubmit_allowed") or (prior[0] == "recovered" and not cancellations(conn, jid))):
            continue
        reason = conflict_reason(conn, jid, receipts, attempts, missing_admin)
        if reason:
            conn.execute("INSERT OR REPLACE INTO recovery_issues VALUES(?,'unreconciled',?)", (jid, reason))
            conn.execute("""UPDATE jobs SET status='unreconciled',wait_reason=? WHERE job_id=?
                AND status NOT IN ('succeeded','failed','cancelled')""", (reason, jid))
            continue
        issuer, receipt = receipts[0]
        spec = receipt["spec"]
        conn.execute("""INSERT OR IGNORE INTO jobs(job_id,issuer_node_id,request_id,request_sha256,target_node_id,
            kind,spec,status,wait_reason,created_at,updated_at) VALUES(?,?,?,?,?,?,?,'queued','waiting_claim',?,?)""",
            (jid, issuer, receipt["request_id"], receipt["request_sha256"], spec["target_node_id"],
             spec["kind"], jobs.canonical_bytes(spec).decode(), now, now))
        for nid, attempt in sorted(attempts, key=lambda item: item[1]["number"]):
            existing = conn.execute("SELECT * FROM attempts WHERE attempt_id=?", (attempt["attempt_id"],)).fetchone()
            if not existing:
                seq = conn.execute("UPDATE job_counters SET delivery_seq=delivery_seq+1 RETURNING delivery_seq").fetchone()[0]
                conn.execute("""INSERT INTO attempts(attempt_id,job_id,number,node_id,fence,state,lease_until,
                    local_id,delivery_seq,created_at,acked_at) VALUES(?,?,?,?,?,'preparing',0,?,?,?,?)""",
                    (attempt["attempt_id"], jid, attempt["number"], nid, attempt["fence"], attempt["local_id"], seq, now, now))
            else:
                conn.execute("UPDATE attempts SET local_id=?,acked_at=COALESCE(acked_at,?) WHERE attempt_id=?",
                             (attempt["local_id"], now, attempt["attempt_id"]))
            conn.execute("""UPDATE jobs SET current_attempt=MAX(current_attempt,?),status=CASE WHEN status IN
                ('succeeded','failed','cancelled') THEN status ELSE COALESCE((SELECT state FROM attempts
                WHERE attempt_id=?),'preparing') END,wait_reason=NULL WHERE job_id=?""",
                (attempt["number"], attempt["attempt_id"], jid))
        if not attempts:
            conn.execute("UPDATE jobs SET status='queued',wait_reason='waiting_claim' WHERE job_id=? AND status='unreconciled'", (jid,))
        decisions = cancellations(conn, jid)
        if any(row["state"] == "cancelled" for row in decisions):
            conn.execute("UPDATE jobs SET status='cancelled',wait_reason=NULL,cancel_requested=0 WHERE job_id=?", (jid,))
        elif decisions:
            conn.execute("UPDATE jobs SET cancel_requested=1 WHERE job_id=? AND status NOT IN ('succeeded','failed','cancelled')", (jid,))
        conn.execute("INSERT OR REPLACE INTO recovery_issues VALUES(?,'recovered',NULL)", (jid,))


def cancellations(conn, jid):
    return conn.execute("""SELECT r.node_id,json_extract(r.document,'$.state') AS state,p.complete,
        c.state AS credential,n.revoked,n.permissions FROM recovery_receipts r
        JOIN recovery_packets p USING(node_id) LEFT JOIN nodes n USING(node_id)
        LEFT JOIN certificates c ON p.fingerprint=c.fingerprint AND p.node_id=c.node_id
        WHERE r.category='cancel' AND r.item_id=?""", (jid,)).fetchall()


def cancel(runtime, jid, body):
    agent = runtime.agent
    with agent.lock:
        nid = agent.store.read().get("node_id")
        if not nid:
            raise ClusterError("client_certificate_required", 403)
        with db.transaction(agent.store.path) as conn:
            inserted = conn.execute("INSERT OR IGNORE INTO recovery_cancellations VALUES(?,?,'pending')", (nid,jid)).rowcount
        try:
            result = agent.relay("/v1/jobs/" + jid + "/cancel", {"protocol_version": 1, **body})
        except ClusterError as exc:
            if inserted and exc.status < 500:
                with db.transaction(agent.store.path) as conn:
                    conn.execute("DELETE FROM recovery_cancellations WHERE node_id=? AND job_id=?", (nid,jid))
            raise
        outcome = "cancelled" if result["status"] == "cancelled" else "requested" if result["cancel_requested"] else None
        with db.transaction(agent.store.path) as conn:
            if outcome:
                conn.execute("UPDATE recovery_cancellations SET state=? WHERE node_id=? AND job_id=?", (outcome,nid,jid))
            elif inserted:
                conn.execute("DELETE FROM recovery_cancellations WHERE node_id=? AND job_id=?", (nid,jid))
        return result


def guard_submission(conn, issuer, target, request_id, digest):
    if not marker(conn):
        return
    for nid in (issuer, target):
        reported = conn.execute("""SELECT 1 FROM recovery_packets p JOIN certificates c USING(fingerprint)
                                  WHERE p.node_id=? AND c.node_id=p.node_id AND p.complete=1
                                  AND c.state IN ('active','next')""", (nid,)).fetchone()
        if not reported:
            raise ClusterError("unreconciled", 409)
    blocked = conn.execute("""SELECT 1 FROM recovery_receipts r JOIN recovery_issues i
        ON i.job_id=COALESCE(json_extract(r.document,'$.job_id'),r.item_id)
        WHERE i.state IN ('unreconciled','discarded') AND
        ((r.category='submission' AND r.node_id=? AND r.item_id=?)
        OR (r.category='inbox' AND json_extract(r.document,'$.issuer_node_id')=?
            AND json_extract(r.document,'$.request_sha256')=?)) LIMIT 1""",
        (issuer, request_id, issuer, digest)).fetchone()
    if blocked:
        raise ClusterError("unreconciled", 409)


def pending_attempt(conn, node_id, attempt_id):
    if not marker(conn):
        return False
    return bool(conn.execute("""SELECT 1 FROM recovery_receipts r JOIN recovery_issues i
        ON i.job_id=json_extract(r.document,'$.job_id') WHERE r.node_id=? AND r.category='inbox'
        AND r.item_id=? AND i.state='unreconciled'""", (node_id, attempt_id)).fetchone())


def resume(service, conn, cfg):
    status = inspect(conn, cfg)
    if not status["can_resume"]:
        raise ClusterError("recovery_not_latest", 409, cause=status["reason"], missing=status["missing"])
    rotate_generation(service, conn, cfg, "recovery_resumed")
    conn.execute("UPDATE recovery_state SET state='resumed'")
    reconcile(conn, service.clock())
    return inspect(conn, service._config(conn))


def rotate_generation(service, conn, cfg, kind, *, minimum=1, **audit):
    conn.execute("UPDATE network SET generation=MAX(generation+1,?)", (minimum,))
    conn.execute("DELETE FROM transfer_grants")
    conn.execute("UPDATE attempts SET lease_until=0")
    conn.execute("UPDATE nodes SET last_seen=NULL,session_id=NULL,session_seen=NULL")
    updated = service._config(conn)
    service._record(conn, updated, kind, cfg["network_id"], {"previous_generation": cfg["generation"], **audit})


def resolve(conn, body):
    jobs._fields(body, ("job_id", "decision"))
    jid, choice = body["job_id"], body["decision"]
    jobs._require(jobs._id(jid) and choice in ("discard", "allow_resubmit"))
    result = "discarded" if choice == "discard" else "resubmit_allowed"
    if not conn.execute("UPDATE recovery_issues SET state=? WHERE job_id=? AND state='unreconciled'", (result, jid)).rowcount:
        raise ClusterError("invalid_request", 409)
    conn.execute("UPDATE jobs SET status='cancelled',wait_reason=? WHERE job_id=? AND status='unreconciled'", (result, jid))
    conn.execute("""UPDATE attempts SET state='abandoned',lease_until=0 WHERE job_id=?
                    AND state NOT IN ('succeeded','failed','cancelled')""", (jid,))
    return {"state": result, "job_id": jid}


def reset(runtime):
    from .coordinator import PERMISSIONS
    service, agent = runtime.coordinator, runtime.agent
    state = agent.store.read()
    with db.transaction(service.path) as conn:
        if not is_recovering(conn):
            raise ClusterError("invalid_request", 409)
        cfg = service._config(conn)
        ca_key, ca_name = agent.create_key("ca")
        server_key, server_name = agent.create_key("server")
        node_key, node_name = agent.create_key("node")
        now = service.clock()
        ca = pki.create_ca(ca_key, now)
        tls = service.issue_unique(conn, ca, ca_key, server_key.public_key(), cfg["advertise_host"], "server")
        ca_pem = pki.as_pem(ca)
        for cert in conn.execute("SELECT * FROM certificates WHERE state!='revoked'").fetchall():
            service._revoke_cert(conn, cfg, cert, "trust_reset")
        conn.execute("UPDATE enrollments SET state='rejected',reason='invite_revoked',challenge_hash=NULL")
        conn.execute("UPDATE invites SET state='revoked'")
        conn.execute("DELETE FROM retired_trust")
        conn.execute("INSERT INTO retired_trust SELECT node_id,label,permissions FROM nodes")
        conn.execute("UPDATE nodes SET revoked=1,permissions='[]',witness=NULL,witness_seq=0,witness_warning=NULL")
        for table in ("inventory_snapshots", "inventory_cursors", "replicas", "aliases"):
            conn.execute("DELETE FROM " + table)
        conn.execute("UPDATE network SET ca_certificate=?,ca_fingerprint=?,server_certificate=?",
                     (ca_pem, pki.cert_fingerprint(ca_pem), pki.as_pem(tls)))
        rotate_generation(service, conn, cfg, "trust_reset", minimum=state["generation"]+1,
                          previous_ca_sha256=cfg["ca_fingerprint"], ca_sha256=pki.cert_fingerprint(ca_pem))
        cfg = service._config(conn)
        me = state["node_id"]
        conn.execute("UPDATE nodes SET revoked=0,permissions=? WHERE node_id=?", (json.dumps(PERMISSIONS), me))
        service._record(conn, cfg, "permissions_changed", me, {"previous": [], "new": list(PERMISSIONS)})
        service._issued(conn, cfg, tls, me, "server")
        cert = service.issue_unique(conn, ca, ca_key, node_key.public_key(), me, "node")
        fp = service._issued(conn, cfg, cert, me, "node")
        public = pki.public_key_fingerprint(node_key.public_key())
        conn.execute("INSERT INTO certificates VALUES(?,?,?,?,?,'active',NULL)",
                     (fp, format(cert.serial_number,"x"), me, pki.as_pem(cert), public))
        conn.execute("DELETE FROM retired_trust WHERE node_id=?", (me,))
        fields = dict(ca_key_name=ca_name, server_key_name=server_name, key_name=node_name,
                      ca_certificate=ca_pem, ca_fingerprint=cfg["ca_fingerprint"], certificate=pki.as_pem(cert),
                      state="active", permissions=list(PERMISSIONS), generation=cfg["generation"],
                      public_key_sha256=public, next_key_name=None, next_certificate=None, next_csr=None)
        conn.execute("INSERT OR REPLACE INTO recovery_identity VALUES(1,?)", (json.dumps(fields),))
        conn.execute("UPDATE recovery_state SET state='reset'")
        reconcile(conn, now)
        service.retired = True
    # A committed coordinator key manifest lets restart finish an interrupted identity change.
    runtime.listener.close()
    runtime.listener = None
    runtime._start_coordinator(state)
    runtime.wake.set()
    return service.admin("recovery", {})


def sync_identity(agent, path, state):
    """Read the committed key names before opening the TLS listener."""
    if not path.is_file():
        return state
    with db.transaction(path, write=False) as conn:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='recovery_identity'").fetchone():
            return state
        cfg = conn.execute("SELECT generation,ca_fingerprint,ca_certificate,server_certificate FROM network").fetchone()
        if not cfg:
            return state
        recovering = is_recovering(conn)
        row = conn.execute("SELECT document FROM recovery_identity").fetchone()
    if recovering:
        hold_reservations(agent.store.path)
        if cfg["ca_fingerprint"] != state.get("ca_fingerprint"):
            # A backup can belong to a CA retired by a later reset. Use its
            # protected keys for the witness listener only. The local agent
            # keeps its newer pin and this recovery must issue fresh trust.
            listener_state = dict(state, ca_fingerprint=cfg["ca_fingerprint"])
            for kind, field in (("ca", "ca_certificate"), ("server", "server_certificate")):
                expected = pki.public_key_fingerprint(pki.load_cert(cfg[field]).public_key())
                for key in sorted(agent.keys.glob(kind + "-*.pem")):
                    if pki.public_key_fingerprint(agent.load_key(key.name).public_key()) == expected:
                        listener_state[kind + "_key_name"] = key.name
                        break
                else:
                    raise ClusterError("cluster_state_incomplete", 503)
            return listener_state
    if row and cfg["ca_fingerprint"] != state.get("ca_fingerprint"):
        fields = json.loads(row[0])
        history = list(state.get("witness_history", []))
        if state.get("witness"):
            history.append(state["witness"])
        with db.transaction(agent.store.path) as conn:
            state = agent.store._read(conn)
            state.update(**fields, witness={}, witness_history=history, witness_warning=None)
            agent.store._save(conn, state)
            conn.execute("UPDATE execution_outbox SET sent=0")
    # A resumed coordinator can adopt the signed generation itself via the same heartbeat as other nodes.
    return state


def local_action(runtime, name, body):
    from .backup import create_backup, list_backups
    if runtime.coordinator is None:
        raise ClusterError("permission_denied", 403)
    if name == "recovery/resolve":
        return runtime.coordinator.admin(name, body)
    if body:
        raise ClusterError("invalid_request")
    if name == "backup":
        with db.transaction(runtime.coordinator.path, write=False) as conn:
            if is_recovering(conn):
                raise ClusterError("coordinator_recovering", 503)
        return create_backup(runtime.store.folder)
    if name == "backups":
        return list_backups(runtime.store.folder)
    if name == "recovery/reset":
        with runtime.lock:
            return reset(runtime)
    return runtime.coordinator.admin(name, body)
