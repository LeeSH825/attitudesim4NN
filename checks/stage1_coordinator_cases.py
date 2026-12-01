"""실제 SQLite에서 등록의 원자성, 원장과 복원 증인, 권한 및 수신 시각을 검증한다."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import base64
import hashlib
import json
import os
from pathlib import Path
import secrets
import sqlite3
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from cryptography.hazmat.primitives.serialization import Encoding

from checks.stage0_runtime import safe_state
from stage2_web.cluster import db, ledger, pki
from stage2_web.cluster.agent import AGENT_MIGRATIONS, AgentStore
from stage2_web.cluster.coordinator import COORDINATOR_MIGRATIONS, Coordinator
from stage2_web.cluster.errors import ClusterError


class CoordinatorCases(unittest.TestCase):
    def setUp(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        if os.environ.get("ORBIT_STUDIO_CLUSTER_KEY_DIR"):
            safe_state(os.environ["ORBIT_STUDIO_CLUSTER_KEY_DIR"])
        directory = tempfile.TemporaryDirectory(dir=os.environ["TEMP"])
        self.addCleanup(directory.cleanup)
        self.folder = safe_state(directory.name)
        self.path = self.folder / "coordinator.sqlite3"
        self.now = time.time()
        self.ca_key = pki.new_key()
        self.key = pki.new_key()
        self.co = Coordinator(self.path, self.ca_key, clock=lambda: self.now, interval=0.5)
        self.net = self.co.create("시험", "127.0.0.1", "127.0.0.1", 8443, pki.new_key(),
                                  pki.make_csr(self.key), "1번")
        self.der = pki.load_cert(self.net["certificate"]).public_bytes(Encoding.DER)

    def dispatch(self, path, body):
        return self.co.dispatch("POST", "/v1/" + path, body, None)

    def enroll(self, code, key=None):
        return self.dispatch("enroll", dict(invite_code=code, csr=pki.make_csr(key or self.key),
                                           label="신청 PC", app_version="1", protocol_version=1))

    def invite(self, **kwargs):
        return self.co.admin("invite", kwargs)

    def approve(self, request, permissions=None):
        return self.co.admin("approve", dict(enrollment_id=request["enrollment_id"], permissions=permissions or ["read"]))

    def reason(self, expect, function, *args):
        with self.assertRaises(ClusterError) as got:
            function(*args)
        self.assertEqual(expect, got.exception.reason)
        return got.exception

    def beat(self, witness=None, der=None):
        caps = {"protocol_version": 1, "app_version": "1", "job_kinds": ["generate","train_single","train_group"],
                "slots": {"generate": {"total": 1, "used": 0}, "train": {"total": 1, "used": 0}},
                "evaluation": {"used": 2, "reserved": 3}, "cpu_count": 4, "cpu_percent": 21.5,
                "memory_available": 100, "disk_free": 10, "reference_data": {"state": "ready", "reason": ""}}
        return self.co.dispatch("POST", "/v1/heartbeat", dict(witness=witness, app_version="1",
                                capabilities=caps, protocol_version=1), der or self.der)

    def peer(self, label="2번"):
        with db.transaction(self.path) as conn:
            node = self.co._register(conn, self.co._config(conn), label, pki.new_key().public_key(), ["read"])
        return node["node_id"], pki.load_cert(node["certificate"]).public_bytes(Encoding.DER)

    def test_coordinator_node_cannot_be_revoked(self):
        before = len(ledger.read_ledger(self.path))
        self.reason("coordinator_node", self.co.admin, "revoke", {"node_id": self.net["node_id"]})
        self.assertEqual(len(ledger.read_ledger(self.path)), before)
        self.assertIn("witness", self.beat())
        nodes = {n["node_id"]: n["state"] for n in self.co.admin("nodes", {})["nodes"]}
        self.assertNotEqual(nodes[self.net["node_id"]], "revoked")
        peer, der = self.peer()
        self.assertEqual(self.co.admin("revoke", {"node_id": peer}), {"state": "revoked"})
        self.reason("certificate_revoked", self.beat, None, der)

    def test_schema_version_and_future_database(self):
        for schema, migrations in (("coordinator", COORDINATOR_MIGRATIONS), ("agent", AGENT_MIGRATIONS)):
            path = self.folder / (schema + "-version.sqlite3")
            db.migrate(path, migrations)
            with db.transaction(path, write=False) as conn:
                self.assertEqual(len(migrations), conn.execute("PRAGMA user_version").fetchone()[0])
            before = hashlib.sha256(path.read_bytes()).digest()
            db.migrate(path, migrations)
            self.assertTrue(before == hashlib.sha256(path.read_bytes()).digest())
            with db.transaction(path) as conn:
                conn.execute(f"PRAGMA user_version={len(migrations) + 1}")
            before = hashlib.sha256(path.read_bytes()).digest()
            with self.assertRaises(ValueError):
                db.migrate(path, migrations)
            self.assertTrue(before == hashlib.sha256(path.read_bytes()).digest())

    def test_incremental_migrations_are_atomic_and_database_specific(self):
        v2 = "CREATE TABLE test_v2 (note TEXT);"
        bad = "UPDATE network SET name='invalid'; SELECT * FROM nonexistent_table;"
        original = self.co.network()
        for steps in ((v2 + bad,), (v2, bad)):
            with self.subTest(steps=len(steps)), self.assertRaises(sqlite3.OperationalError):
                db.migrate(self.path, COORDINATOR_MIGRATIONS + steps)
            with db.transaction(self.path, write=False) as conn:
                self.assertEqual(conn.execute("PRAGMA user_version").fetchone()[0], len(COORDINATOR_MIGRATIONS))
                self.assertIsNone(conn.execute("SELECT 1 FROM sqlite_schema WHERE name='test_v2'").fetchone())
            self.assertEqual(self.co.network(), original)

        agent_path = self.folder / "agent.sqlite3"
        agent = AgentStore(agent_path)
        agent.update(label="existing")
        with patch("stage2_web.cluster.coordinator.COORDINATOR_MIGRATIONS", COORDINATOR_MIGRATIONS + (v2,)):
            migrated = Coordinator(self.path, self.ca_key)
            self.assertEqual(migrated.network(), original)
            with db.transaction(self.path) as conn:
                self.assertEqual(conn.execute("PRAGMA user_version").fetchone()[0], len(COORDINATOR_MIGRATIONS) + 1)
                conn.execute("INSERT INTO test_v2 VALUES ('retained')")
            snapshot = self.path.read_bytes()
            Coordinator(self.path, self.ca_key)
            self.assertTrue(self.path.read_bytes() == snapshot)
            self.assertEqual(AgentStore(agent_path).read()["label"], "existing")
            with db.transaction(agent_path, write=False) as conn:
                self.assertEqual(conn.execute("PRAGMA user_version").fetchone()[0], len(AGENT_MIGRATIONS))

    def test_invite_boundaries_and_no_plaintext(self):
        invite = self.invite(ttl_s=1)
        other = self.invite()
        req = self.enroll(invite["invite_code"])
        valid = self.enroll(other["invite_code"])
        self.approve(valid)
        self.now += 1
        self.reason("invite_expired", self.approve, req)
        self.reason("invite_expired", self.enroll, invite["invite_code"])
        self.reason("invite_consumed", self.enroll, other["invite_code"])
        self.reason("invite_consumed", self.approve, valid)
        self.reason("invite_unknown", self.enroll, secrets.token_urlsafe(32))
        revoked = self.invite()
        self.co.admin("invite_revoke", {"invite_id": revoked["invite_id"]})
        self.reason("invite_revoked", self.enroll, revoked["invite_code"])
        for path in self.folder.iterdir():
            data = path.read_bytes()
            self.assertTrue(all(v["invite_code"].encode() not in data for v in (other, invite, revoked)))

    def test_concurrent_approval_has_one_committed_issuance(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            for _ in range(20):
                invite = self.invite()
                reqs = [self.enroll(invite["invite_code"]) for _ in range(2)]
                barrier = threading.Barrier(2, timeout=5)
                def race(req):
                    barrier.wait()
                    try:
                        self.approve(req)
                        return "approved"
                    except ClusterError as exc:
                        return exc.reason
                self.assertCountEqual(list(pool.map(race, reqs)), ["approved", "invite_consumed"])
                entries = [json.loads(r["entry_json"]) for r in ledger.read_ledger(self.path)]
                iid = invite["invite_id"]
                self.assertEqual(1, sum(e["subject"] == iid and e["kind"] == "invite_consumed" for e in entries))
                self.assertEqual(1, sum(e["kind"] == "certificate_issued" and e["data"].get("invite_id") == iid for e in entries))

    def test_ledger_hashes_and_earlier_backup(self):
        backup = self.folder / "backup.sqlite3"
        with closing(sqlite3.connect(self.path)) as src, closing(sqlite3.connect(backup)) as dst:
            src.backup(dst)
        # Keep a reader open to retain the WAL, then read the committed change through the path.
        with db.transaction(self.path, write=False) as reader:
            prior = len(ledger.read_ledger(reader))
            self.invite()
            self.assertEqual(len(ledger.read_ledger(reader)), prior)
            self.assertEqual(len(ledger.read_ledger(self.path)), prior + 1)
        peer, der = self.peer()
        self.co.admin("revoke", {"node_id": peer})
        denied = self.reason("certificate_revoked", self.beat, None, der)
        head = denied.details["witness"]
        self.assertTrue(ledger.verify_head(**head, ca_certificate=self.net["ca_certificate"],
                                          network_id=self.net["network_id"], generation=1))
        current = ledger.read_ledger(self.path)
        self.assertTrue(ledger.verify_chain(current)["ok"])
        self.assertTrue(ledger.compare_with_witness(current,[head])["ok"])
        archived = ledger.read_ledger(backup, backup=True)
        self.assertEqual("witness_ahead", ledger.compare_with_witness(archived, [head])["reason"])
        self.assertEqual([backup], list(self.folder.glob("backup.sqlite3*")))
        malformed = json.loads(current[0]["entry_json"])
        malformed["data"]["nested"] = [{"number": 1.5}]
        with self.assertRaises(ValueError):
            ledger.canonical_json(malformed)
        raw = json.dumps(malformed, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        digest = hashlib.sha256(raw).digest()
        row = {"seq": 1, "entry_json": raw, "entry_sha256": digest.hex(),
               "chain_sha256": hashlib.sha256(bytes(32) + digest).hexdigest()}
        self.assertEqual({"ok": False, "seq": 1, "reason": "invalid_entry"}, ledger.verify_chain([row]))
        changed = [dict(row) for row in current]
        changed[2]["entry_json"] += b" "
        self.assertEqual({"ok": False,"seq": 3,"reason": "entry_hash"}, ledger.verify_chain(changed))
        del current[2]
        self.assertEqual({"ok": False,"seq": 3,"reason": "missing_sequence"}, ledger.verify_chain(current))

    def test_head_rejects_modified_fields_and_other_ca(self):
        signed = self.beat()["witness"]
        head = signed["head"]
        ca = self.net["ca_certificate"]
        net = self.net["network_id"]
        self.assertTrue(ledger.verify_head(head,signed["signature"],ca,net,1))
        sig = bytearray(base64.b64decode(signed["signature"]))
        sig[-1] ^= 1
        other = ledger.sign_head(pki.new_key(),net,1,head["seq"],head["chain_sha256"],self.now)
        bad = (
            (head,base64.b64encode(sig).decode(),ca,net,1),
            ({**head,"seq":head["seq"]+1},signed["signature"],ca,net,1),
            ({**head,"chain_sha256":"00"*32},signed["signature"],ca,net,1),
            (head,signed["signature"],ca,net+"x",1),
            (head,signed["signature"],ca,net,2),
            (other["head"],other["signature"],ca,net,1))
        for i, args in enumerate(bad):
            with self.subTest(case=i):
                self.assertFalse(ledger.verify_head(*args))

    def test_witness_warnings_and_rejected_report_atomicity(self):
        signed = self.beat()["witness"]
        seq = signed["head"]["seq"]
        net = self.net["network_id"]
        for shift, warning in ((0, "witness_conflict"), (2,"witness_ahead")):
            witness = ledger.sign_head(self.ca_key, net, 1, seq+shift, "00"*32, self.now)
            self.beat(witness)
            node = self.co.admin("nodes", {})["nodes"][0]
            self.assertEqual(warning, node["witness_warning"])
            self.assertEqual(seq + shift, node["witness_seq"])
        self.now += 20
        mutated = {**signed, "head": {**signed["head"], "seq": seq+5}}
        err = self.reason("invalid_witness", self.beat, mutated)
        self.assertEqual(400, err.status)
        stored = self.co.admin("nodes", {})["nodes"][0]
        self.assertEqual(node["last_seen"], stored["last_seen"])
        self.assertEqual(node["witness_seq"], stored["witness_seq"])

    def test_heartbeat_clock_and_job_gate(self):
        self.beat()
        first = self.co.admin("nodes", {})["nodes"][0]
        self.assertEqual(self.now, first["last_seen"])
        self.now += 1.5
        self.assertEqual("online", self.co.admin("nodes", {})["nodes"][0]["state"])
        self.now += 0.001
        last = self.co.admin("nodes", {})["nodes"][0]
        self.assertEqual("offline", last["state"])
        self.assertEqual((first["last_seen"],first["capabilities"]), (last["last_seen"],last["capabilities"]))
        for perms, code, status in ((["read"],"permission_denied",403), (["submit"],"invalid_request",400)):
            self.co.admin("permissions", dict(node_id=last["node_id"], permissions=perms))
            err = self.reason(code, self.co.dispatch, "POST", "/v1/jobs", {}, self.der)
            self.assertEqual(status, err.status)

    def test_one_use_enrollment_proof(self):
        key = pki.new_key()
        pending = self.enroll(self.invite()["invite_code"], key)
        self.approve(pending)
        eid = pending["enrollment_id"]
        qr = self.dispatch("enroll/status", {"enrollment_id": eid})
        challenge = qr["challenge"]
        proof = dict(enrollment_id=eid, challenge=challenge, signature=pki.sign_challenge(self.key,eid,challenge))
        self.reason("invalid_challenge", self.dispatch, "enroll/certificate", proof)
        proof["signature"] = pki.sign_challenge(key, eid, challenge)
        got = self.dispatch("enroll/certificate", proof)
        self.assertTrue(pki.matches_node(pki.load_cert(got["certificate"]), got["node_id"]))
        self.reason("invalid_challenge", self.dispatch, "enroll/certificate", proof)
        for path in self.folder.iterdir():
            self.assertTrue(challenge.encode() not in path.read_bytes())

    def test_interrupted_renewal_reuses_one_issuance_and_commits_on_success(self):
        key = pki.new_key()
        body = {"csr": pki.make_csr(key)}
        renew = lambda: self.co.dispatch("POST", "/v1/renew", body, self.der)
        issued = renew()
        self.assertTrue(issued == renew())
        self.reason("renewal_pending", self.co.dispatch, "POST", "/v1/renew",
                    {"csr": pki.make_csr(pki.new_key())}, self.der)
        current = pki.load_cert(issued["certificate"]).public_bytes(Encoding.DER)
        self.reason("invalid_request", self.co.dispatch, "POST", "/v1/heartbeat", {}, current)
        self.co.dispatch("GET", "/v1/nodes", {}, self.der)
        self.co.dispatch("GET", "/v1/nodes", {}, current)
        self.reason("certificate_revoked", self.co.dispatch, "GET", "/v1/nodes", {}, self.der)
        records = [json.loads(row["entry_json"]) for row in ledger.read_ledger(self.path)]
        old = pki.cert_fingerprint(self.net["certificate"])
        self.assertEqual(1, sum(e["kind"] == "certificate_issued"
                                and e["data"].get("previous_certificate_sha256") == old for e in records))
        self.assertEqual(1, sum(e["kind"] == "certificate_revoked"
                                and e["data"]["certificate_sha256"] == old
                                and e["data"]["reason"] == "superseded" for e in records))
