"""가입·권한·인증·생존 확인. 상태 변경과 보안 원장은 동일한 SQLite 트랜잭션을 쓴다."""
import hashlib
import hmac
import json
import os
import re
import secrets
import time
from contextlib import contextmanager
from uuid import uuid4

from cryptography import x509
from cryptography.hazmat.primitives import hashes

from . import catalog, db, grants, jobs, ledger, pki, transport
from .errors import ClusterError

PERMISSIONS = ("read", "submit", "execute", "serve", "admin")
COORDINATOR_MIGRATIONS = ("""
CREATE TABLE network(
    singleton INTEGER PRIMARY KEY CHECK(singleton=1), network_id TEXT UNIQUE NOT NULL,
    generation INTEGER NOT NULL, name TEXT NOT NULL, advertise_host TEXT NOT NULL,
    bind_host TEXT NOT NULL, port INTEGER NOT NULL, ca_certificate TEXT NOT NULL,
    ca_fingerprint TEXT NOT NULL, server_certificate TEXT NOT NULL);
CREATE TABLE invites(
    invite_id TEXT PRIMARY KEY, code_sha256 TEXT UNIQUE NOT NULL, memo TEXT NOT NULL,
    expires_at REAL NOT NULL, state TEXT NOT NULL);
CREATE TABLE nodes(
    display_no INTEGER PRIMARY KEY, node_id TEXT UNIQUE NOT NULL, label TEXT NOT NULL,
    permissions TEXT NOT NULL, revoked INTEGER NOT NULL DEFAULT 0, last_seen REAL,
    capabilities TEXT, witness_seq INTEGER NOT NULL DEFAULT 0, witness TEXT, witness_warning TEXT);
CREATE TABLE certificates(
    fingerprint TEXT PRIMARY KEY, serial TEXT UNIQUE NOT NULL, node_id TEXT NOT NULL REFERENCES nodes(node_id),
    certificate TEXT NOT NULL, public_key_sha256 TEXT NOT NULL, state TEXT NOT NULL, reason TEXT);
CREATE UNIQUE INDEX node_cert_state ON certificates(node_id,state) WHERE state IN ('active','next');
CREATE TABLE enrollments(
    enrollment_id TEXT PRIMARY KEY, invite_id TEXT NOT NULL REFERENCES invites(invite_id),
    label TEXT NOT NULL, csr TEXT NOT NULL, public_key_sha256 TEXT NOT NULL,
    app_version TEXT NOT NULL, state TEXT NOT NULL, reason TEXT,
    node_id TEXT REFERENCES nodes(node_id), challenge_hash TEXT, certificate_fingerprint TEXT);
CREATE INDEX enroll_by_invite ON enrollments(invite_id,state);
""" + ledger.SCHEMA, catalog.MIGRATION, """
ALTER TABLE nodes ADD COLUMN provider_endpoint TEXT;
CREATE TABLE transfer_grants(
    grant_id TEXT PRIMARY KEY, grant_sha256 TEXT NOT NULL, provider_node_id TEXT NOT NULL,
    recipient_node_id TEXT NOT NULL, asset_id TEXT NOT NULL, purpose TEXT NOT NULL,
    issued_at INTEGER NOT NULL, expires_at INTEGER NOT NULL, generation INTEGER NOT NULL);
""", jobs.MIGRATION, """
ALTER TABLE nodes ADD COLUMN confirmed_session_conflict_at REAL;
""", "ALTER TABLE nodes ADD COLUMN free_train INTEGER;")


@contextmanager
def _request_transaction(path, write):
    rejection = None
    with db.transaction(path, write=write) as conn:
        try:
            yield conn
        except jobs.RecordedRejection as err:
            # The warning/audit survives the HTTP 409. Other errors roll back normally.
            rejection = err
    if rejection is not None:
        raise rejection


def _digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _schema(body, required=(), optional=()):
    if (not isinstance(body, dict) or not set(required) <= body.keys()
            or body.keys() - set(required) - set(optional)):
        raise ClusterError("invalid_request", 400)


def _text(body, field, limit=256, *, empty=False):
    value = body.get(field)
    if (not isinstance(value, str) or len(value) > limit or (not empty and not value.strip())
            or "\0" in value):
        raise ClusterError("invalid_request", 400)
    return value


def _protocol(body):
    if type(body.get("protocol_version")) is not int or body["protocol_version"] != 1:
        raise ClusterError("unsupported_protocol", 400)


def _permissions(body):
    values = body.get("permissions")
    if not isinstance(values, list) or any(v not in PERMISSIONS for v in values) or len(set(values)) != len(values):
        raise ClusterError("invalid_permissions", 400)
    return [p for p in PERMISSIONS if p in values]


def _counts(values, names):
    _schema(values, names)
    if any(type(v) is not int or v < 0 for v in values.values()):
        raise ClusterError("invalid_request", 400)


def _resource_capacity(report):
    counts = ("cpu_total", "cpu_reserved", "memory_total_mib", "memory_reserved_mib")
    _schema(report, (*counts, "waiting"))
    _counts({k: report[k] for k in counts}, counts)
    if (not report["cpu_total"] or not report["memory_total_mib"] or
            report["cpu_reserved"] > report["cpu_total"] or report["memory_reserved_mib"] > report["memory_total_mib"] or
            not isinstance(report["waiting"], list)):
        raise ClusterError("invalid_request")

    def owner(item):
        if (item["kind"] not in ("generate", "training", "evaluation", "sensor_replay") or
                not jobs._id(item["local_id"])):
            raise ClusterError("invalid_request")

    needs = ("cpu_needed", "cpu_free", "memory_needed_mib", "memory_free_mib")
    for entry in report["waiting"]:
        _schema(entry, ("kind", "local_id", *needs, "holders"))
        _counts({k: entry[k] for k in needs}, needs)
        owner(entry)
        if not isinstance(entry["holders"], list):
            raise ClusterError("invalid_request")
        for item in entry["holders"]:
            _schema(item, ("kind", "local_id"))
            owner(item)


def _capabilities(body):
    caps = body["capabilities"]
    _schema(caps, ("protocol_version", "app_version", "job_kinds", "slots", "evaluation", "cpu_count",
                   "cpu_percent", "memory_available", "disk_free", "reference_data"), ("resources",))
    # The heartbeat envelope must speak v1. A peer can still advertise a different
    # execution protocol; keep it online and explain why it cannot claim a v1 job.
    if type(caps["protocol_version"]) is not int or not 1 <= caps["protocol_version"] < 2**31:
        raise ClusterError("unsupported_protocol", 400)
    version = _text(caps, "app_version", 120)
    if version != body["app_version"]:
        raise ClusterError("invalid_request", 400)
    kinds = caps["job_kinds"]
    if not isinstance(kinds, list) or any(k not in ("generate","train_single","train_group") for k in kinds):
        raise ClusterError("invalid_request", 400)
    _schema(caps["slots"], ("generate", "train"))
    for slot in caps["slots"].values():
        _counts(slot, ("total", "used"))
    _counts(caps["evaluation"], ("used", "reserved"))
    if "resources" in caps:
        _resource_capacity(caps["resources"])
    names = ("cpu_count", "memory_available", "disk_free")
    _counts({k: caps[k] for k in names}, names)
    percent = caps["cpu_percent"]
    if type(percent) not in (int, float) or not 0 <= percent <= 100:
        raise ClusterError("invalid_request", 400)
    ref = caps["reference_data"]
    _schema(ref, ("state","reason"))
    _text(ref, "reason", 400, empty=True)
    if ref["state"] not in ("ready", "missing", "unknown"):
        raise ClusterError("invalid_request", 400)
    return caps


class Coordinator:
    def __init__(self, db_path, ca_key, clock=time.time, interval=10):
        self.path = db_path
        self.ca_key = ca_key
        self.clock = clock
        self.interval = interval
        ttl = os.environ.get("ORBIT_STUDIO_CLUSTER_TRANSFER_TTL_S", "300")
        if not re.fullmatch("[0-9]{1,18}", ttl) or int(ttl) < 1:
            raise ClusterError("invalid_request")
        self.transfer_ttl = int(ttl)
        db.migrate(self.path, COORDINATOR_MIGRATIONS)

    @staticmethod
    def _config(conn):
        row = conn.execute("SELECT * FROM network").fetchone()
        if row is None:
            raise ClusterError("network_unconfigured", 409)
        result = dict(row)
        del result["singleton"]
        return result

    def network(self):
        with db.transaction(self.path, write=False) as conn:
            if not conn.execute("SELECT 1 FROM network").fetchone():
                return None
            return self._config(conn)

    def self_identity(self):
        with db.transaction(self.path, write=False) as conn:
            row = conn.execute("""SELECT node_id,certificate FROM certificates JOIN nodes USING(node_id)
                                  WHERE display_no=1 ORDER BY certificates.rowid LIMIT 1""").fetchone()
            return dict(row) if row else None

    def _record(self, conn, cfg, kind, subject, data):
        ledger.append(conn, cfg["network_id"], cfg["generation"], kind, subject, data, self.clock())

    def _head(self, conn, cfg):
        return ledger.sign_head(self.ca_key, cfg["network_id"], cfg["generation"], *ledger.tip(conn), self.clock())

    def _issued(self, conn, cfg, cert, node_id, purpose, **more):
        fp = cert.fingerprint(hashes.SHA256()).hex()
        self._record(conn, cfg, "certificate_issued", node_id, {
            "node_id": node_id, "purpose": purpose, "serial": format(cert.serial_number, "x"),
            "certificate_sha256": fp, "public_key_sha256": pki.public_key_fingerprint(cert.public_key()),
            "expires_at": ledger.utc(cert.not_valid_after_utc.timestamp()), **more})
        return fp

    def _issue_node(self, conn, cfg, key, node_id, state, **more):
        cert = pki.issue(pki.load_cert(cfg["ca_certificate"]), self.ca_key, key, node_id, "node", self.clock())
        fp = self._issued(conn, cfg, cert, node_id, "node", **more)
        pem = pki.as_pem(cert)
        conn.execute("INSERT INTO certificates VALUES(?,?,?,?,?,?,NULL)", (
            fp, format(cert.serial_number, "x"), node_id, pem, pki.public_key_fingerprint(key), state))
        return fp, pem

    def _register(self, conn, cfg, label, key, permissions, *, invite_id=None, node_id=None):
        node_id = node_id or str(uuid4())
        cur = conn.execute("INSERT INTO nodes(node_id,label,permissions) VALUES(?,?,?)",
                           (node_id, label, json.dumps(permissions)))
        info = {"invite_id": invite_id} if invite_id else {}
        self._record(conn, cfg, "node_registered", node_id,
                     {"display_no": cur.lastrowid, "label": label, **info})
        self._record(conn, cfg, "permissions_changed", node_id, {"previous": [], "new": permissions})
        fp, pem = self._issue_node(conn, cfg, key, node_id, "active", **info)
        return {"node_id": node_id, "certificate": pem, "certificate_fingerprint": fp}

    def create(self, name, advertise_host, bind_host, port, server_key, self_csr, label):
        with db.transaction(self.path) as conn:
            if conn.execute("SELECT 1 FROM network").fetchone():
                raise ClusterError("already_configured", 409)
            ca = pki.create_ca(self.ca_key, self.clock())
            server = pki.issue(ca, self.ca_key, server_key.public_key(), advertise_host, "server", self.clock())
            network_id, node_id = str(uuid4()), str(uuid4())
            conn.execute("INSERT INTO network VALUES(1,?,1,?,?,?,?,?,?,?)",
                         (network_id,name,advertise_host,bind_host,port,pki.as_pem(ca),
                          ca.fingerprint(hashes.SHA256()).hex(),pki.as_pem(server)))
            cfg = self._config(conn)
            self._record(conn, cfg, "network_created", network_id, {"name": name, "ca_sha256": cfg["ca_fingerprint"]})
            self._issued(conn, cfg, server, node_id, "server")
            identity = self._register(conn, cfg, label, pki.read_csr(self_csr), list(PERMISSIONS), node_id=node_id)
            return {**cfg, **identity}

    def _invite(self, conn, cfg, body):
        _schema(body, optional=("ttl_s", "memo"))
        ttl = body.get("ttl_s", 86400)
        if type(ttl) is not int or not 1 <= ttl <= 604800:
            raise ClusterError("invalid_request", 400)
        memo = _text(body, "memo", 256, empty=True) if "memo" in body else ""
        code, invite_id = secrets.token_urlsafe(32), str(uuid4())
        expires = self.clock() + ttl
        conn.execute("INSERT INTO invites VALUES(?,?,?,?,'open')", (invite_id, _digest(code), memo, expires))
        self._record(conn, cfg, "invite_created", invite_id, {"expires_at": ledger.utc(expires)})
        return {"invite_code": code, "invite_id": invite_id, "expires_at": expires}

    def _check_invite(self, row):
        if row is None:
            raise ClusterError("invite_unknown", 403)
        if row["state"] in ("revoked", "consumed"):
            raise ClusterError("invite_" + row["state"], 409)
        if self.clock() >= row["expires_at"]:
            raise ClusterError("invite_expired", 410)

    def _enroll(self, conn, body):
        _schema(body, ("protocol_version", "app_version", "invite_code", "csr", "label"))
        _protocol(body)
        version = _text(body, "app_version", 120)
        code = _text(body, "invite_code")
        label = _text(body, "label", 128)
        invite = conn.execute("SELECT * FROM invites WHERE code_sha256=?", (_digest(code),)).fetchone()
        self._check_invite(invite)
        csr = _text(body, "csr", 8192)
        fp = pki.public_key_fingerprint(pki.read_csr(csr))
        eid = secrets.token_urlsafe(32)
        conn.execute("""INSERT INTO enrollments(enrollment_id,invite_id,label,csr,public_key_sha256,app_version,state)
                        VALUES(?,?,?,?,?,?,'pending')""", (eid,invite["invite_id"],label,csr,fp,version))
        return {"enrollment_id": eid, "state": "pending", "public_key_sha256": fp}

    @staticmethod
    def _enrollment(conn, body):
        eid = _text(body, "enrollment_id")
        row = conn.execute("SELECT * FROM enrollments WHERE enrollment_id=?", (eid,)).fetchone()
        if not row:
            raise ClusterError("enrollment_rejected", 404)
        return row

    def _approve(self, conn, cfg, body):
        _schema(body, ("enrollment_id","permissions"))
        row = self._enrollment(conn, body)
        if row["state"] == "rejected":
            raise ClusterError(row["reason"], 409)
        perms = _permissions(body)
        invite_id = row["invite_id"]
        changed = conn.execute("""UPDATE invites SET state='consumed' WHERE invite_id=? AND
                                  state='open' AND expires_at>?""", (invite_id,self.clock())).rowcount
        if not changed:
            self._check_invite(conn.execute("SELECT * FROM invites WHERE invite_id=?", (invite_id,)).fetchone())
            raise ClusterError("invite_consumed", 409)
        self._record(conn, cfg, "invite_consumed", invite_id, {})
        identity = self._register(conn, cfg, row["label"], pki.read_csr(row["csr"]), perms, invite_id=invite_id)
        conn.execute("""UPDATE enrollments SET state='approved',node_id=?,certificate_fingerprint=?
                        WHERE enrollment_id=?""",
                     (identity["node_id"],identity["certificate_fingerprint"],row["enrollment_id"]))
        conn.execute("""UPDATE enrollments SET state='rejected',reason='invite_consumed'
                        WHERE invite_id=? AND state='pending'""", (invite_id,))
        return {"state": "approved", "node_id": identity["node_id"]}

    def _pickup(self, conn, cfg, path, body):
        status = path.endswith("/status")
        _schema(body, ("enrollment_id",) if status else ("enrollment_id","signature","challenge"))
        row = self._enrollment(conn, body)
        if row["state"] == "rejected":
            raise ClusterError("enrollment_rejected", 403)
        if row["state"] != "approved":
            if status:
                return {"state": "pending"}
            raise ClusterError("enrollment_pending", 409)
        cert = conn.execute("SELECT * FROM certificates WHERE fingerprint=?",
                            (row["certificate_fingerprint"],)).fetchone()
        if cert["state"] == "revoked":
            raise ClusterError("certificate_revoked", 403, witness=self._head(conn, cfg))
        eid = row["enrollment_id"]
        if status:
            challenge = secrets.token_urlsafe(32)
            conn.execute("UPDATE enrollments SET challenge_hash=? WHERE enrollment_id=?", (_digest(challenge),eid))
            return {"state": "approved", "challenge": challenge}
        challenge = _text(body, "challenge")
        if (not row["challenge_hash"] or not hmac.compare_digest(row["challenge_hash"], _digest(challenge))
                or not pki.verify_challenge(pki.read_csr(row["csr"]), eid, challenge, _text(body, "signature"))):
            raise ClusterError("invalid_challenge", 403)
        conn.execute("UPDATE enrollments SET challenge_hash=NULL WHERE enrollment_id=?", (eid,))
        return {"node_id": row["node_id"], "certificate": cert["certificate"],
                "ca_certificate": cfg["ca_certificate"], "network_id": cfg["network_id"], "generation": cfg["generation"]}

    def _nodes(self, conn):
        now = self.clock()
        rows = conn.execute("SELECT * FROM nodes ORDER BY display_no")
        nodes = []
        for row in rows:
            seen = row["last_seen"]
            state = "revoked" if row["revoked"] else "pending"
            if not row["revoked"] and seen is not None:
                state = "offline" if now - seen > 3 * self.interval else "online"
            fields = ("node_id","display_no","label","last_seen","witness_seq","witness_warning")
            caps = json.loads(row["capabilities"]) if row["capabilities"] else None
            nodes.append({**{k: row[k] for k in fields}, "state": state,
                          **({"train_wait_reason": jobs._wait(conn, row, "train_single", now, self.interval)}
                             if caps and "resources" in caps else {}),
                          "duplicate_session": row["confirmed_session_conflict_at"] is not None,
                          "last_session_conflict_at": (row["last_session_conflict_at"] if row["last_session_conflict_at"] is not None
                                                       else row["confirmed_session_conflict_at"]),
                          "permissions": json.loads(row["permissions"]),
                          "capabilities": caps})
        return {"nodes": nodes}

    def _revoke_cert(self, conn, cfg, cert, reason):
        conn.execute("UPDATE certificates SET state='revoked',reason=? WHERE fingerprint=?",
                     (reason,cert["fingerprint"]))
        self._record(conn, cfg, "certificate_revoked", cert["node_id"],
                     {"reason": reason, "certificate_sha256": cert["fingerprint"], "serial": cert["serial"]})

    def admin(self, action, body):
        with db.transaction(self.path, write=action not in ("pending","nodes")) as conn:
            cfg = self._config(conn)
            if action == "invite":
                return self._invite(conn, cfg, body)
            if action == "approve":
                return self._approve(conn, cfg, body)
            if action == "nodes":
                return self._nodes(conn)
            if action == "pending":
                rows = conn.execute("""SELECT enrollment_id,label,public_key_sha256,app_version FROM enrollments
                                       WHERE state='pending' ORDER BY rowid""")
                return {"enrollments": [dict(r) for r in rows]}
            if action == "reject":
                _schema(body, ("enrollment_id",))
                row = self._enrollment(conn, body)
                if row["state"] != "pending":
                    raise ClusterError("enrollment_rejected", 409)
                conn.execute("""UPDATE enrollments SET state='rejected',reason='enrollment_rejected'
                                WHERE enrollment_id=?""", (row["enrollment_id"],))
                return {"state": "rejected"}
            if action == "invite_revoke":
                _schema(body, ("invite_id",))
                iid = _text(body, "invite_id")
                self._check_invite(conn.execute("SELECT * FROM invites WHERE invite_id=?", (iid,)).fetchone())
                conn.execute("UPDATE invites SET state='revoked' WHERE invite_id=?", (iid,))
                conn.execute("""UPDATE enrollments SET state='rejected',reason='invite_revoked'
                                WHERE invite_id=? AND state='pending'""", (iid,))
                self._record(conn, cfg, "invite_revoked", iid, {})
                return {"state": "revoked"}
            if action not in ("revoke","permissions","clear_session_warning"):
                raise ClusterError("not_found", 404)
            _schema(body, ("node_id","permissions") if action == "permissions" else ("node_id",))
            nid = _text(body, "node_id")
            node = conn.execute("SELECT * FROM nodes WHERE node_id=?", (nid,)).fetchone()
            if not node:
                raise ClusterError("unknown_node", 404)
            if action == "clear_session_warning":
                conn.execute("UPDATE nodes SET last_session_conflict_at=NULL, confirmed_session_conflict_at=NULL "
                             "WHERE node_id=?", (nid,))
                return {"node_id": nid, "duplicate_session": False}
            if node["revoked"]:
                raise ClusterError("certificate_revoked", 403, witness=self._head(conn, cfg))
            if action == "permissions":
                perms = _permissions(body)
                conn.execute("UPDATE nodes SET permissions=? WHERE node_id=?", (json.dumps(perms),nid))
                self._record(conn, cfg, "permissions_changed", nid, {"previous": json.loads(node["permissions"]), "new": perms})
                return {"permissions": perms}
            certs = conn.execute("SELECT * FROM certificates WHERE node_id=? AND state!='revoked'", (nid,)).fetchall()
            for cert in certs:
                self._revoke_cert(conn, cfg, cert, "node_revoked")
            conn.execute("UPDATE nodes SET revoked=1 WHERE node_id=?", (nid,))
            self._record(conn, cfg, "node_revoked", nid, {})
            return {"state": "revoked"}

    def _peer(self, conn, cfg, peer_der, *, revoked_reason="certificate_revoked"):
        if not peer_der:
            raise ClusterError("client_certificate_required", 401)
        peer = x509.load_der_x509_certificate(peer_der)
        row = conn.execute("SELECT * FROM certificates WHERE fingerprint=? AND serial=?",
                           (peer.fingerprint(hashes.SHA256()).hex(),format(peer.serial_number,"x"))).fetchone()
        if not row:
            raise ClusterError("certificate_unknown", 403)
        nid = row["node_id"]
        node = conn.execute("SELECT * FROM nodes WHERE node_id=?", (nid,)).fetchone()
        if row["state"] == "revoked" or node["revoked"]:
            raise ClusterError(revoked_reason, 403, witness=self._head(conn, cfg))
        if row["state"] not in ("active","next") or not pki.matches_node(peer, nid):
            raise ClusterError("certificate_mismatch", 403)
        return row, node

    def _activate(self, conn, cfg, cert):
        if cert["state"] == "next":
            previous = conn.execute("SELECT * FROM certificates WHERE node_id=? AND state='active'",
                                    (cert["node_id"],)).fetchone()
            self._revoke_cert(conn, cfg, previous, "superseded")
            conn.execute("UPDATE certificates SET state='active' WHERE fingerprint=?", (cert["fingerprint"],))

    def _renew(self, conn, cfg, cert, body):
        _schema(body, ("csr",))
        key = pki.read_csr(_text(body, "csr", 8192))
        fp = pki.public_key_fingerprint(key)
        nid = cert["node_id"]
        pending = conn.execute("SELECT * FROM certificates WHERE node_id=? AND state='next'", (nid,)).fetchone()
        if pending:
            if pending["public_key_sha256"] != fp:
                raise ClusterError("renewal_pending", 409)
            return {"node_id": nid, "certificate": pending["certificate"]}
        if conn.execute("SELECT 1 FROM certificates WHERE public_key_sha256=? AND node_id=?", (fp,nid)).fetchone():
            raise ClusterError("invalid_csr", 400)
        _, pem = self._issue_node(conn, cfg, key, nid, "next", previous_certificate_sha256=cert["fingerprint"])
        return {"node_id": nid, "certificate": pem}

    def _heartbeat(self, conn, cfg, node, cert, body):
        _schema(body, ("protocol_version","app_version","capabilities","witness"), ("provider","session_id","attempts"))
        provider = body.get("provider")
        endpoint = None
        if provider is not None:
            _schema(provider, ("endpoint",))
            endpoint = transport.endpoint_for(*transport.parse_endpoint(provider["endpoint"]))
        _protocol(body)
        _text(body, "app_version", 120)
        caps = _capabilities(body)
        report = body["witness"]
        nid = node["node_id"]
        leases = {}
        if "session_id" in body:
            jobs.check_session(conn, node, body["session_id"], self.clock(), self.interval)
        if "attempts" in body:
            if not body.get("session_id"):
                raise ClusterError("invalid_request")
            leases["attempts"] = jobs.renew_leases(conn, nid, body["attempts"], self.clock(), self.interval)
        if report is not None:
            if (not isinstance(report, dict) or set(report) != {"head","signature"}
                    or not ledger.verify_head(report["head"], report["signature"], cfg["ca_certificate"],
                                              cfg["network_id"], cfg["generation"])):
                raise ClusterError("invalid_witness", 400)
            seq = report["head"]["seq"]
            prior = conn.execute("SELECT chain_sha256 FROM security_ledger WHERE seq=?", (seq,)).fetchone()
            warning = None
            if not prior:
                warning = "witness_ahead"
            elif prior[0] != report["head"]["chain_sha256"]:
                warning = "witness_conflict"
            if seq >= node["witness_seq"]:
                conn.execute("UPDATE nodes SET witness_seq=?,witness=?,witness_warning=? WHERE node_id=?",
                             (seq,json.dumps(report),warning,nid))
        self._activate(conn, cfg, cert)
        slot = caps["slots"]["generate"]
        conn.execute("UPDATE nodes SET last_seen=?,capabilities=?,provider_endpoint=?,free_generate=? WHERE node_id=?",
                     (self.clock(),json.dumps(caps),endpoint,max(0, slot["total"] - slot["used"]),nid))
        revoked = conn.execute("SELECT node_id,fingerprint,reason FROM certificates WHERE state='revoked'")
        return {"state": "online", "permissions": json.loads(node["permissions"]),
                "inventory_cursor": catalog.cursor(conn, nid), **leases,
                "witness": self._head(conn, cfg), "revocations": [dict(r) for r in revoked]}

    def _plan(self, conn, cfg, node, body):
        _schema(body, ("protocol_version", "asset_id", "purpose", "local", "exclude"))
        _protocol(body)
        if (body["purpose"] != "input" or not grants.is_digest(body["asset_id"])
                or not isinstance(body["local"], list) or not isinstance(body["exclude"], list)
                or not all(grants.is_digest(aid) for aid in body["local"])):
            raise ClusterError("invalid_request")
        exclude = set()
        for row in body["exclude"]:
            _schema(row, ("asset_id", "node_id", "reason"))
            if (not grants.is_digest(row["asset_id"]) or not grants.node_id(row["node_id"])
                    or row["reason"] not in ("provider_unreachable", "hash_mismatch", "protocol_error",
                                             "provider_not_authorized")):
                raise ClusterError("invalid_request")
            exclude.add((row["asset_id"], row["node_id"]))
        local = set(body["local"])
        now = self.clock()
        recipient = node["node_id"]
        plan = []
        for asset in catalog.transfer_assets(conn, body["asset_id"]):
            aid = asset["asset_id"]
            asset.update(state="waiting", reason=None)
            if asset["kind"] is None:
                asset["reason"] = "unknown_asset"
            elif asset["kind"] not in grants.KINDS:
                asset["reason"] = "unsupported_kind"
            elif aid in local:
                asset["state"] = "local"
            else:
                provider = catalog.transfer_provider(conn, aid, recipient, exclude, now - 3 * self.interval)
                if provider is None:
                    asset["reason"] = "no_provider"
                else:
                    nid = provider["node_id"]
                    asset["origin"] = catalog.transfer_origin(conn, aid, nid)
                    grant, sig, digest = grants.sign_grant(self.ca_key, cfg, asset, nid, recipient,
                                                           now, self.transfer_ttl)
                    conn.execute("INSERT INTO transfer_grants VALUES(?,?,?,?,?,?,?,?,?)",
                                 (grant["grant_id"], digest, nid, recipient, aid, "input",
                                  grant["issued_at"], grant["expires_at"], cfg["generation"]))
                    asset.update(state="granted", grant=grant, signature=sig, provider=provider)
            plan.append(asset)
        return {"plan": plan, "witness": self._head(conn, cfg)}

    def _verify_transfer(self, conn, cfg, node, body):
        _schema(body, ("protocol_version", "grant_id", "grant_sha256", "asset_id",
                       "recipient_certificate_sha256"))
        _protocol(body)
        if (not re.fullmatch("[0-9a-f]{32}", _text(body, "grant_id", 32))
                or not all(grants.is_digest(body[k]) for k in
                           ("grant_sha256", "asset_id", "recipient_certificate_sha256"))):
            raise ClusterError("invalid_request")
        row = conn.execute("SELECT * FROM transfer_grants WHERE grant_id=?", (body["grant_id"],)).fetchone()
        if not row:
            raise ClusterError("grant_unknown", 403)
        if (row["grant_sha256"] != body["grant_sha256"] or row["asset_id"] != body["asset_id"]
                or row["provider_node_id"] != node["node_id"] or row["generation"] != cfg["generation"]):
            raise ClusterError("grant_mismatch", 403)
        if self.clock() >= row["expires_at"]:
            raise ClusterError("grant_expired", 403)
        cert = conn.execute("""SELECT c.state,n.permissions,n.revoked FROM certificates c
                               JOIN nodes n USING(node_id) WHERE c.fingerprint=? AND c.node_id=?""",
                            (body["recipient_certificate_sha256"], row["recipient_node_id"])).fetchone()
        if not cert or cert["state"] not in ("active", "next") or cert["revoked"]:
            raise ClusterError("certificate_revoked", 403)
        if "read" not in json.loads(cert["permissions"]):
            raise ClusterError("permission_denied", 403)
        return {"state": "valid", "expires_at": row["expires_at"], "witness": self._head(conn, cfg)}

    def catalog(self, query=""):
        """The authenticated coordinator operator reads the same catalog as mTLS peers."""
        with db.transaction(self.path, write=False) as conn:
            return catalog.query_catalog(conn, query, self._nodes(conn)["nodes"])

    def dispatch(self, method, path, body, peer_der):
        path, separator, query = path.partition("?")
        if separator and (method != "GET" or path not in ("/v1/jobs", "/v1/catalog")):
            raise ClusterError("invalid_request")
        with _request_transaction(self.path, write=path != "/v1/ca") as conn:
            cfg = self._config(conn)
            if method == "GET" and path == "/v1/ca":
                return {"ca_certificate": cfg["ca_certificate"]}
            if method == "POST" and path == "/v1/enroll":
                return self._enroll(conn, body)
            if method == "POST" and path in ("/v1/enroll/status","/v1/enroll/certificate"):
                return self._pickup(conn, cfg, path, body)
            verifying = (method, path) == ("POST", "/v1/transfers/verify")
            cert, node = self._peer(conn, cfg, peer_der, revoked_reason=(
                "provider_not_authorized" if verifying else "certificate_revoked"))
            if method == "POST" and path in ("/v1/transfers", "/v1/transfers/verify"):
                planning = path == "/v1/transfers"
                if ("read" if planning else "serve") not in json.loads(node["permissions"]):
                    raise ClusterError("permission_denied" if planning else "provider_not_authorized", 403)
                self._activate(conn, cfg, cert)
                return (self._plan if planning else self._verify_transfer)(conn, cfg, node, body)
            if (method, path) in (("GET", "/v1/catalog"), ("POST", "/v1/inventory")):
                permission = "read" if path == "/v1/catalog" else "serve"
                if permission not in json.loads(node["permissions"]):
                    raise ClusterError("permission_denied", 403)
                self._activate(conn, cfg, cert)
                if permission == "serve":
                    return catalog.receive(conn, node["node_id"], body, self.clock())
                return catalog.query_catalog(conn, query, self._nodes(conn)["nodes"])
            if method == "POST" and path == "/v1/heartbeat":
                return self._heartbeat(conn, cfg, node, cert, body)
            if method == "POST" and path == "/v1/renew":
                self._activate(conn, cfg, cert)
                return self._renew(conn, cfg, cert, body)
            route = transport.route_template(method, path)
            if route in ("/v1/jobs", "/v1/jobs/{id}", "/v1/jobs/{id}/cancel", "/v1/jobs/{id}/retry",
                         "/v1/claims", "/v1/attempts/{id}/events", "/v1/nodes"):
                if method == "GET":
                    permission = "read"
                elif route in ("/v1/claims", "/v1/attempts/{id}/events"):
                    permission = "execute"
                else:
                    permission = "submit"
                if permission not in json.loads(node["permissions"]):
                    raise ClusterError("permission_denied", 403)
                now = self.clock()
                if route == "/v1/jobs":
                    if method == "POST":
                        result = jobs.submit(conn, node, body, now, self.interval)
                    else:
                        result = jobs.list_jobs(conn, query, now, self.interval)
                elif route == "/v1/jobs/{id}":
                    result = jobs.detail(conn, path.split("/")[3], now, self.interval)
                elif route == "/v1/jobs/{id}/cancel":
                    result = jobs.cancel(conn, node, path.split("/")[3], body, now)
                elif route == "/v1/jobs/{id}/retry":
                    result = jobs.retry(conn, node, path.split("/")[3], body, now)
                elif route == "/v1/claims":
                    result = jobs.claim(conn, node, body, now, self.interval)
                elif route == "/v1/attempts/{id}/events":
                    result = jobs.record_events(conn, node, path.split("/")[3], body, now, self.interval)
                else:
                    result = self._nodes(conn)
                self._activate(conn, cfg, cert)
                return result
            raise ClusterError("not_found", 404)
