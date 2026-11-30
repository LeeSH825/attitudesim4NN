"""Restore guard and crash-boundary tests using genuine SQLite files and signed certificates."""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest

from checks.stage6_test_paths import check_paths
from pathlib import Path
from uuid import uuid4
from unittest.mock import patch

from cryptography.hazmat.primitives.serialization import Encoding

from checks.stage0_runtime import PROJECT, safe_state
from stage2_web.cluster import backup, db, jobs, ledger, pki, recovery
from stage2_web.cluster.coordinator import Coordinator
from stage2_web.cluster.errors import ClusterError
from stage2_web.cluster.restore import restore
from stage2_web.runs import own_storage


def setUpModule():
    check_paths()


class RecoveryGuards(unittest.TestCase):
    def setUp(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        for setting in ("ORBIT_STUDIO_CLUSTER_KEY_DIR","ORBIT_STUDIO_CLUSTER_CACHE_DIR","ORBIT_STUDIO_INSTALL_ROOT"):
            if os.environ.get(setting):
                safe_state(os.environ[setting])
        temp = tempfile.TemporaryDirectory(dir=safe_state(os.environ["TEMP"]))
        self.addCleanup(temp.cleanup)
        self.folder = safe_state(temp.name)
        self.path = self.folder / "cluster/coordinator.sqlite3"
        self.now = time.time()
        self.service = Coordinator(self.path, pki.new_key(), clock=lambda: self.now)
        self.tls_key, self.node_key = pki.new_key(), pki.new_key()
        self.network = self.service.create("복원", "127.0.0.1", "127.0.0.1", 0,
                              self.tls_key, pki.make_csr(self.node_key), "1")
        self.nid = self.network["node_id"]
        self.cert = pki.load_cert(self.network["certificate"]).public_bytes(Encoding.DER)
        self.info = backup.create_backup(self.folder)
        self.snapshot = self.path.parent / "backups" / self.info["name"]

    def mark(self):
        return restore(self.folder, self.snapshot)

    def call(self, path, body):
        return self.service.dispatch("POST", "/v1/" + path, body, self.cert)

    def head(self, *, digest=None, seq=None):
        with db.transaction(self.path, write=False) as conn:
            cfg = self.service._config(conn)
            tip = ledger.tip(conn)
            return ledger.sign_head(self.service.ca_key, cfg["network_id"], cfg["generation"],
                                    seq or tip[0], digest or tip[1], self.now)

    def report(self, head, items=(), *, cert=None):
        def send(route, body):
            return self.service.dispatch("POST", "/v1/" + route, body, self.cert if cert is None else cert)
        reply = send("heartbeat", {"witness":head})
        self.assertEqual(set(reply), {"state","report_required"})
        snap = uuid4().hex
        for body in (dict(phase="begin",fence=937,delivery_seq=832),
                     *((dict(phase="items",items=items),) if items else ()),dict(phase="end")):
            send("recovery/report", dict(snapshot=snap, **body))

    def test_backup_integrity_offline_lock_and_atomic_cutover(self):
        self.assertEqual(backup.metadata(self.snapshot)["sha256"], self.info["sha256"])
        self.assertEqual(backup.list_backups(self.folder)["backups"][0]["seq"], self.info["seq"])
        with own_storage(self.folder), self.assertRaises(RuntimeError):
            self.mark()
        side = self.snapshot.with_suffix(".json")
        data = side.read_bytes()
        side.write_bytes(data.replace(self.info["sha256"].encode(), b"0"*64))
        with self.assertRaises(ValueError):
            self.mark()
        side.write_bytes(data)
        self.service.admin("invite", {})
        tip = ledger.read_ledger(self.path)[-1]["chain_sha256"]
        with patch("stage2_web.cluster.restore.replace_database", side_effect=OSError), self.assertRaises(OSError):
            self.mark()
        self.assertEqual(self.service.admin("recovery", {})["state"], "normal")
        original = self.mark()
        self.assertEqual(ledger.read_ledger(self.path.with_name(original))[-1]["chain_sha256"], tip)
        self.assertEqual(self.service.admin("recovery", {})["state"], "recovering")
        with self.snapshot.open("ab") as stream:
            stream.write(b"x")
        with self.assertRaises(ValueError):
            self.mark()

    def test_operator_backup_and_restore_commands(self):
        def run(module, *args):
            return subprocess.run([sys.executable, "-B", "-m", "stage2_web.cluster." + module,
                                   "--data-dir", str(self.folder), *args],
                                  cwd=PROJECT, stdin=subprocess.DEVNULL, capture_output=True, timeout=45)
        made = run("backup")
        self.assertEqual(made.returncode, 0)
        filename = made.stdout.decode("ascii").strip()
        self.assertRegex(filename, r"^coordinator-[0-9]+T[0-9]+Z\.sqlite3$")
        snap = str(self.path.parent / "backups" / filename)
        with own_storage(self.folder):
            self.assertNotEqual(run("restore", snap).returncode, 0)
        self.assertEqual(run("restore", snap).returncode, 0)
        self.assertEqual(self.service.admin("recovery", {})["state"], "recovering")

    def test_lost_db_requires_matching_agent_and_keys_and_still_checks_witness(self):
        from stage2_web.cluster.agent import AgentStore
        from stage2_web.cluster.keys import ensure_key_dir, write_secret
        ahead = self.head(seq=999)
        self.path.unlink()
        with self.assertRaises(ValueError):
            self.mark()
        self.assertFalse(self.path.exists())
        keys = ensure_key_dir(safe_state(self.folder / "keys"))
        fields = {}
        for kind, field, key in (("ca","ca_key_name",self.service.ca_key), ("server","server_key_name",self.tls_key),
                                 ("node","key_name",self.node_key)):
            fields[field] = kind + "-" + uuid4().hex + ".pem"
            write_secret(keys / fields[field], pki.private_pem(key))
        store = AgentStore(self.folder / "cluster/agent.sqlite3")
        store.update(role="coordinator", **{k:self.network[k] for k in ("network_id","generation","ca_fingerprint",
                     "ca_certificate","certificate","node_id")}, **fields, witness=ahead)
        with patch.dict(os.environ, ORBIT_STUDIO_CLUSTER_KEY_DIR=str(keys)):
            store.update(key_name=fields["server_key_name"])
            with self.assertRaises(ValueError):
                self.mark()
            self.assertFalse(self.path.exists())
            store.update(key_name=fields["key_name"])
            self.assertIsNone(self.mark())
            with self.assertRaises(ClusterError) as trapped:
                self.service.admin("recovery/resume", {})
            self.assertEqual(trapped.exception.details["cause"], "witness_ahead")
            self.path.write_bytes(b"damaged single file")
            preserved = self.mark()
            self.assertEqual(self.path.with_name(preserved).read_bytes(), b"damaged single file")
            self.assertEqual(self.service.admin("recovery", {})["state"], "recovering")

    def test_recovery_routes_hold_without_ledger_or_jobs_writes(self):
        self.mark()
        before = ledger.read_ledger(self.path)
        for path in ("enroll","enroll/certificate","jobs","claims","inventory","transfers","transfers/verify",
                     "attempts/"+"a"*32+"/events", "jobs/"+"a"*32+"/retry","jobs/"+"a"*32+"/cancel"):
            with self.subTest(route=path), self.assertRaises(ClusterError) as trapped:
                self.call(path, {})
            self.assertEqual((trapped.exception.status,trapped.exception.reason), (503,"coordinator_recovering"))
        for action in ("invite","approve","permissions","drain","renew-tls"):
            with self.subTest(action=action), self.assertRaises(ClusterError) as trapped:
                self.service.admin(action, {})
            self.assertEqual(trapped.exception.reason, "coordinator_recovering")
        self.assertEqual(before, ledger.read_ledger(self.path))
        with db.transaction(self.path, write=False) as conn:
            for table in ("jobs","attempts","transfer_grants","invites"):
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM "+table).fetchone()[0], 0)

    def test_missing_ahead_conflict_and_signed_generation(self):
        for reason, head in (("missing_witness",None), ("witness_conflict",self.head(digest="f"*64)),
                             ("witness_ahead",self.head(seq=999))):
            self.mark()
            if head:
                self.report(head)
            with self.assertRaises(ClusterError) as trapped:
                self.service.admin("recovery/resume", {})
            self.assertEqual((trapped.exception.status,trapped.exception.reason,trapped.exception.details["cause"]),
                             (409,"recovery_not_latest",reason))
            self.assertEqual(self.service.network()["generation"], 1)
        self.mark()
        self.report(self.head())
        self.service.admin("recovery/resume", {})
        self.assertEqual(self.service.network()["generation"], 2)
        self.assertTrue(ledger.verify_chain(ledger.read_ledger(self.path))["ok"])
        with self.assertRaises(ClusterError) as trapped:
            self.call("claims", {})
        self.assertEqual(trapped.exception.reason, "generation_mismatch")
        with db.transaction(self.path, write=False) as conn:
            counters = conn.execute("SELECT fence,delivery_seq FROM job_counters").fetchone()
            self.assertGreaterEqual(counters["fence"],937)
            self.assertGreaterEqual(counters["delivery_seq"],832)

    def test_receipt_hash_inbox_only_and_reconnect_existing_attempt(self):
        self.mark()
        fixture = Path(__file__).parent / "fixtures/stage4_job.json"
        spec = dict(json.loads(fixture.read_bytes())["spec"], target_node_id=self.nid)
        rid, jid, aid, local, orphan = (uuid4().hex for _ in range(5))
        digest = jobs.request_digest(spec)
        receipt = dict(request_id=rid,request_sha256=digest,spec=spec,job_id=jid,state="confirmed")
        inbox = dict(attempt_id=aid,job_id=jid,number=1,fence=925,issuer_node_id=self.nid,
                     request_sha256=digest,local_id=local,state="registered")
        conflict = uuid4().hex
        items = [dict(category="submission",record=receipt), dict(category="inbox",record=inbox),
                 dict(category="submission",record=dict(receipt,request_id=uuid4().hex,job_id=conflict,request_sha256="0"*64)),
                 dict(category="inbox",record=dict(inbox,attempt_id=uuid4().hex,job_id=orphan,local_id=uuid4().hex,fence=926))]
        self.report(self.head(), items)
        decision = self.service.admin("recovery/resume", {})
        states = {row["job_id"]:(row["state"],row["reason"]) for row in decision["receipts"]}
        self.assertEqual(states[orphan], ("unreconciled","issuer_missing"))
        self.assertEqual(states[conflict], ("unreconciled","receipt_conflict"))
        with db.transaction(self.path) as conn:
            recovery.reconcile(conn, self.now)
            row, = conn.execute("SELECT * FROM attempts")
            self.assertEqual((row["job_id"],row["attempt_id"],row["fence"],row["local_id"]), (jid,aid,925,local))
            job, = conn.execute("SELECT * FROM jobs")
            self.assertEqual((job["job_id"],job["request_id"],job["request_sha256"]), (jid,rid,digest))
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM jobs WHERE status='queued'").fetchone()[0], 0)
        self.assertEqual(self.service.admin("recovery/resolve", {"job_id":orphan,"decision":"discard"})["state"], "discarded")

    def test_backed_up_job_cannot_be_claimed_until_original_attempt_is_reconciled(self):
        session, request_id, local_id = (uuid4().hex for _ in range(3))
        claim_body = dict(protocol_version=1, session_id=session, cursor=0, active=[], free={"generate":1})
        def claim(conn):
            node = conn.execute("SELECT * FROM nodes WHERE node_id=?", (target,)).fetchone()
            return jobs.claim(conn, node, claim_body, self.now, self.service.interval)["attempts"]

        with db.transaction(self.path) as conn:
            cfg = self.service._config(conn)
            worker = self.service._register(conn, cfg, "실행 노드", pki.new_key().public_key(), ["read","execute"])
            target = worker["node_id"]
            caps = dict(protocol_version=1, job_kinds=["generate"], slots={"generate":{"used":0,"total":1}})
            conn.execute("UPDATE nodes SET capabilities=?,last_seen=?,free_generate=1 WHERE node_id=?",
                         (json.dumps(caps), self.now, target))
            spec = dict(json.loads((PROJECT / "checks/fixtures/stage4_job.json").read_bytes())["spec"], target_node_id=target)
            payload = {k:v for k,v in spec.items() if k != "format"}
            accepted = jobs.submit(conn, {"node_id":self.nid}, dict(payload,protocol_version=1,request_id=request_id),
                                   self.now, self.service.interval)
        jid, digest = accepted["job_id"], accepted["request_sha256"]
        self.snapshot = self.path.parent / "backups" / backup.create_backup(self.folder)["name"]
        with db.transaction(self.path) as conn:
            original, = claim(conn)
        self.mark()
        inbox = dict(job_id=jid, attempt_id=original["attempt_id"], number=original["number"], fence=original["fence"],
                     issuer_node_id=self.nid, local_id=local_id, request_sha256=digest, state="registered")
        cert = pki.load_cert(worker["certificate"]).public_bytes(Encoding.DER)
        self.report(self.head(), [dict(category="inbox", record=inbox)], cert=cert)
        # Exercise the scheduler directly so the outer recovery HTTP gate cannot mask a queued row.
        with db.transaction(self.path) as conn:
            recovery.reconcile(conn, self.now)
            state = conn.execute("SELECT status,wait_reason FROM jobs WHERE job_id=?", (jid,)).fetchone()
            deliveries = claim(conn)
            attempts = conn.execute("SELECT count(*) FROM attempts WHERE job_id=?", (jid,)).fetchone()[0]
            self.assertEqual((tuple(state), len(deliveries), attempts), (("unreconciled","issuer_missing"), 0, 0))

        receipt = dict(request_id=request_id, request_sha256=digest, spec=spec, job_id=jid, state="confirmed")
        self.report(self.head(), [dict(category="submission", record=receipt)])
        self.service.admin("recovery/resume", {})
        with db.transaction(self.path) as conn:
            claim(conn)
            rows = conn.execute("SELECT attempt_id,fence,local_id FROM attempts WHERE job_id=?", (jid,))
            self.assertEqual([tuple(row) for row in rows], [(original["attempt_id"],original["fence"],local_id)])
            self.assertEqual(conn.execute("SELECT status FROM jobs WHERE job_id=?", (jid,)).fetchone()[0], "preparing")

    def test_earlier_authority_never_resumes_even_after_all_old_reports(self):
        new_ca = pki.as_pem(pki.create_ca(pki.new_key(), self.now))
        with db.transaction(self.path) as conn:
            conn.execute("UPDATE network SET ca_certificate=?,ca_fingerprint=?",
                         (new_ca,pki.cert_fingerprint(new_ca)))
        self.mark()
        self.report(self.head())
        status = self.service.admin("recovery", {})
        self.assertEqual((status["state"],status["reason"],status["missing"]), ("recovering","retired_authority",[]))
        with self.assertRaises(ClusterError) as trapped:
            self.service.admin("recovery/resume", {})
        self.assertEqual(trapped.exception.reason, "recovery_not_latest")

    def test_confirmed_or_interrupted_cancellation_never_revives_unclaimed_job(self):
        from types import SimpleNamespace
        import threading
        from stage2_web.cluster.agent import AgentStore
        path = self.folder / "cluster/agent.sqlite3"
        store = AgentStore(path)
        store.update(node_id=self.nid)
        spec = dict(json.loads((Path(__file__).parent / "fixtures/stage4_job.json").read_bytes())["spec"],
                    target_node_id=self.nid)
        confirmed, unknown = uuid4().hex, uuid4().hex
        runtime = SimpleNamespace(agent=SimpleNamespace(store=store,lock=threading.RLock(),
            relay=lambda *_: {"status":"cancelled","cancel_requested":False}))
        recovery.cancel(runtime, confirmed, {})
        def lose_response(*_):
            raise ClusterError("coordinator_unreachable", 503)
        runtime.agent.relay = lose_response
        with self.assertRaises(ClusterError):
            recovery.cancel(runtime, unknown, {})
        self.mark()
        records = []
        for jid in (confirmed,unknown):
            records.append(dict(category="submission",record=dict(request_id=uuid4().hex,job_id=jid,
                                state="confirmed",spec=spec,request_sha256=jobs.request_digest(spec))))
        with db.transaction(path, write=False) as conn:
            records.extend(dict(category="cancel",record=dict(row)) for row in
                           conn.execute("SELECT job_id,state FROM recovery_cancellations"))
        self.report(self.head(),records)
        decision = self.service.admin("recovery/resume", {})
        with db.transaction(self.path, write=False) as conn:
            self.assertEqual(conn.execute("SELECT status FROM jobs WHERE job_id=?", (confirmed,)).fetchone()[0], "cancelled")
            self.assertFalse(conn.execute("SELECT 1 FROM jobs WHERE status='queued'").fetchone())
            self.assertFalse(conn.execute("SELECT 1 FROM attempts").fetchone())
        self.assertTrue(any(r["job_id"] == unknown and r["reason"] == "cancellation_unconfirmed"
                            for r in decision["receipts"]))

    def test_serial_observed_only_after_snapshot_cannot_be_reissued(self):
        self.mark()
        cfg = self.service.network()
        ca = pki.load_cert(cfg["ca_certificate"])
        issued_after = pki.issue(ca,self.service.ca_key,pki.new_key().public_key(),str(uuid4()),"node",self.now)
        peer = issued_after.public_bytes(Encoding.DER)
        self.service.dispatch("POST","/v1/heartbeat",{"witness":None},peer)
        self.report(self.head())
        self.assertEqual(self.service.admin("recovery", {})["reason"], "unrecorded_certificate")
        replacement = pki.issue(ca,self.service.ca_key,pki.new_key().public_key(),str(uuid4()),"node",self.now)
        with db.transaction(self.path) as conn, patch.object(pki,"issue",side_effect=[issued_after,replacement]) as attempted:
            chosen = self.service.issue_unique(conn,ca,self.service.ca_key,pki.new_key().public_key(),self.nid,"node")
            self.assertEqual(chosen.serial_number,replacement.serial_number)
            self.assertEqual(attempted.call_count,2)
