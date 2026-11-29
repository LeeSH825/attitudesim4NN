"""Job ledgers use real certificates, sqlite transactions and a deterministic coordinator clock."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import os
from pathlib import Path
import secrets
import tempfile
from threading import Barrier
import time
import unittest

from cryptography.hazmat.primitives.serialization import Encoding

from checks.stage0_runtime import safe_state
from stage2_web.cluster import db, jobs, pki
from stage2_web.cluster.coordinator import Coordinator
from stage2_web.cluster.errors import ClusterError


FIXTURE = Path(__file__).parent / "fixtures" / "stage4_job.json"


class JobLedgerCases(unittest.TestCase):
    def setUp(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        for key in ("ORBIT_STUDIO_CLUSTER_KEY_DIR", "ORBIT_STUDIO_CLUSTER_CACHE_DIR"):
            if key in os.environ:
                safe_state(os.environ[key])
        root = tempfile.TemporaryDirectory(dir=os.environ["TEMP"])
        self.addCleanup(root.cleanup)
        self.path = safe_state(root.name) / "coordinator.sqlite3"
        self.now = time.time()
        self.co = Coordinator(self.path, pki.new_key(), clock=lambda: self.now, interval=1)
        first = self.co.create("시험", "127.0.0.1", "127.0.0.1", 8443, pki.new_key(),
                               pki.make_csr(pki.new_key()), "1")
        self.issuer = first["node_id"]
        with db.transaction(self.path) as conn:
            cfg = self.co._config(conn)
            second = self.co._register(conn, cfg, "2", pki.new_key().public_key(), ["read", "submit", "execute"])
            third = self.co._register(conn, cfg, "3", pki.new_key().public_key(), ["read"])
        self.target, self.reader = second["node_id"], third["node_id"]
        self.peers = {n["node_id"]: pki.load_cert(n["certificate"]).public_bytes(Encoding.DER)
                      for n in (first, second, third)}
        self.session = secrets.token_hex(16)
        self.lid = secrets.token_hex(16)
        self.fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
        spec = dict(self.fixture["spec"], target_node_id=self.target)
        del spec["format"]
        self.body = dict(spec, request_id=secrets.token_hex(16), protocol_version=1)

    def post(self, route, body, node=None):
        return self.co.dispatch("POST", "/v1/" + route, body, self.peers[node or self.issuer])

    def get(self, route):
        return self.co.dispatch("GET", "/v1/" + route, {}, self.peers[self.reader])

    def reject(self, reason, status, function, *args, **kwargs):
        with self.assertRaises(ClusterError) as trapped:
            function(*args, **kwargs)
        self.assertEqual((reason, status), (trapped.exception.reason, trapped.exception.status))
        return trapped.exception.details

    def submit(self, **changes):
        return self.post("jobs", dict(self.body, **changes))["job_id"]

    def beat(self, *, kinds=None, used=0, attempts=None, session=None, protocol=1, wire_version=1, node=None):
        caps = {"protocol_version": protocol, "app_version": "1", "job_kinds": ["generate"] if kinds is None else kinds,
                "slots": {"generate": {"total": 1, "used": used}, "train": {"total": 1, "used": 0}},
                "evaluation": {"used": 0, "reserved": 0}, "cpu_count": 4, "cpu_percent": 1.5,
                "memory_available": 100, "disk_free": 10, "reference_data": {"state": "ready", "reason": ""}}
        return self.post("heartbeat", {"witness": None, "app_version": "1", "capabilities": caps,
                         "protocol_version": wire_version, "session_id": session or self.session,
                         "attempts": attempts or []}, node or self.target)

    def claim(self, *, node=None, session=None, free=1, cursor=0, active=None):
        return self.post("claims", {"protocol_version": 1, "free": {"generate": free}, "cursor": cursor,
                         "active": active or [], "session_id": session or self.session}, node or self.target)

    def report(self, attempt, *events, **changes):
        body = dict(protocol_version=1, session_id=self.session, local_id=self.lid, events=list(events),
                    fence=attempt["fence"])
        return self.post("attempts/" + attempt["attempt_id"] + "/events", dict(body, **changes), self.target)

    def ready(self):
        self.beat()
        jid = self.submit()
        attempt, = self.claim()["attempts"]
        return "jobs/" + jid, attempt

    def test_canonical_identity_and_issuer(self):
        spec = self.fixture["spec"]
        self.assertEqual(jobs.request_digest(spec), self.fixture["request_sha256"])
        reordered = json.loads(json.dumps(dict(reversed(spec.items())), indent=4))
        self.assertEqual(jobs.request_digest(spec), jobs.request_digest(reordered))
        reordered["params"]["document"]["duration_s"] += 1
        self.assertNotEqual(jobs.request_digest(spec), jobs.request_digest(reordered))
        for bad in (float("nan"), float("inf"), float("-inf"), -0.0, (1,), b"x", {3: None}):
            self.reject("invalid_request", 400, jobs.canonical_bytes, [bad])
        for kind in ("train_single", "train_group", "other"):
            self.reject("invalid_request" if kind == "other" else "unsupported_kind",
                        400, self.submit, kind=kind)
        self.assertFalse(self.get("jobs")["jobs"])
        created = self.post("jobs", self.body)
        repeat = self.post("jobs", self.body)
        self.assertTrue(created["created"])
        self.assertFalse(repeat["created"])
        self.assertEqual(created["job_id"], repeat["job_id"])
        self.reject("request_conflict", 409, self.submit, params=dict(self.body["params"], name="changed"))
        self.assertEqual(len(self.get("jobs")["jobs"]), 1)
        other = self.post("jobs", self.body, self.target)["job_id"]
        self.assertNotEqual(created["job_id"], other)
        page = self.get("jobs?limit=1")
        next_page = self.get("jobs?limit=1&cursor=" + page["next_cursor"])
        self.assertEqual([d["job_id"] for d in page["jobs"] + next_page["jobs"]], [other, created["job_id"]])
        self.assertIsNone(next_page["next_cursor"])
        self.assertEqual([other], [d["job_id"] for d in self.get("jobs?issuer=" + self.target)["jobs"]])
        self.reject("invalid_request", 400, self.get, "jobs?bogus=x")

    def test_structure_and_visibility(self):
        self.reject("unknown_target", 400, self.submit, target_node_id=self.fixture["spec"]["target_node_id"])
        self.co.admin("revoke", {"node_id": self.target})
        self.reject("target_revoked", 409, self.submit)
        spec = deepcopy(self.fixture["spec"])
        for doc in ({"orbit_source": "external"}, {"upload_id": "x"}, {"config": "D:/private/data"}):
            bad = deepcopy(spec)
            bad["params"]["document"] = doc
            self.reject("invalid_request", 400, jobs.validate_spec, bad)
        spec["params"]["document"]["padding"] = "x" * 1024**2
        self.reject("invalid_request", 413, jobs.validate_spec, spec)

    def test_wait_reasons_session_and_claim_ownership(self):
        uri = "jobs/" + self.submit()
        wait_reason = lambda: self.get(uri)["wait_reason"]
        self.assertEqual(wait_reason(), "target_offline")
        self.co.admin("permissions", dict(node_id=self.target, permissions=["read"]))
        self.assertEqual(wait_reason(), "target_not_permitted")
        self.reject("permission_denied", 403, self.claim)
        self.co.admin("permissions", dict(node_id=self.target, permissions=["read", "execute"]))
        self.beat(kinds=["train_single"])
        self.assertEqual(wait_reason(), "target_incompatible")
        self.assertEqual(self.claim()["attempts"], [])
        self.beat(protocol=2)
        self.assertEqual(wait_reason(), "target_incompatible")
        self.assertEqual(self.claim()["attempts"], [])
        self.reject("unsupported_protocol", 400, self.beat, wire_version=2)
        self.assertEqual(wait_reason(), "target_incompatible")
        self.beat()
        self.assertEqual(self.claim(free=0)["attempts"], [])
        self.assertEqual(wait_reason(), "target_busy")
        self.beat()
        self.assertEqual(wait_reason(), "waiting_claim")
        self.assertFalse(self.claim(node=self.issuer)["attempts"])
        conflict = secrets.token_hex(16)
        self.reject("session_conflict", 409, self.beat, session=conflict)
        self.reject("session_conflict", 409, self.claim, session=conflict)
        self.assertEqual(wait_reason(), "target_session_conflict")
        self.beat()  # The incumbent is still responding after the contender was refused.
        listed = next(n for n in self.get("nodes")["nodes"] if n["node_id"] == self.target)
        self.assertTrue(listed["duplicate_session"])
        self.assertEqual(listed["last_session_conflict_at"], self.now)
        self.co.admin("clear_session_warning", {"node_id": self.target})
        self.assertEqual(wait_reason(), "waiting_claim")
        attempt, = self.claim()["attempts"]
        event = {"seq": 1, "state": "accepted"}
        self.reject("session_conflict", 409, self.report, attempt, event, session_id=conflict)
        self.now += 3.1
        self.beat(session=conflict)
        self.assertEqual(self.report(attempt, event, session_id=conflict)["last_seq"], 1)

    def test_restart_and_overlapping_sessions(self):
        def warning():
            node = next(row for row in self.get("nodes")["nodes"] if row["node_id"] == self.target)
            return node["duplicate_session"]

        self.beat()
        next_session = secrets.token_hex(16)
        self.now += 1.5
        self.reject("session_conflict", 409, self.beat, session=next_session)
        self.assertFalse(warning())
        self.now += 3.5
        self.beat(session=next_session)
        self.assertFalse(warning())
        challenger = secrets.token_hex(16)
        for _ in range(2):
            self.now += .5
            self.reject("session_conflict", 409, self.beat, session=challenger)
            self.now += .5
            self.beat(session=next_session)
            self.assertTrue(warning())
        self.now += 4
        self.beat(session=challenger)
        self.assertTrue(warning())
        self.co.admin("clear_session_warning", {"node_id": self.target})
        self.assertFalse(warning())

    def test_only_online_target_can_claim_queued_job(self):
        self.beat()
        other_session = secrets.token_hex(16)
        self.beat(node=self.issuer, session=other_session)
        jid = self.submit()
        self.assertEqual(self.claim(node=self.issuer, session=other_session)["attempts"], [])
        job = self.get("jobs/" + jid)
        self.assertEqual((job["status"], job["wait_reason"], job["attempts"]), ("queued", "waiting_claim", []))
        delivery, = self.claim()["attempts"]
        self.assertEqual(delivery["job_id"], jid)
        attempt, = self.get("jobs/" + jid)["attempts"]
        self.assertEqual((attempt["node_id"], attempt["attempt_id"]), (self.target, delivery["attempt_id"]))

    def test_concurrent_claim_and_cursor_replay(self):
        self.beat()
        jid = self.submit()
        gate = Barrier(2, timeout=5)
        def race(_):
            gate.wait()
            attempt, = self.claim()["attempts"]
            return attempt
        with ThreadPoolExecutor(max_workers=2) as pool:
            first, second = pool.map(race, range(2))
        self.assertEqual(first, second)
        self.assertEqual(first["job_id"], jid)
        self.assertEqual(len(self.get("jobs/" + jid)["attempts"]), 1)
        self.assertEqual(first["lease_until"], self.now + 6)
        cursor = first["delivery_seq"]
        self.assertEqual(self.claim(cursor=cursor, free=0)["attempts"], [first])
        self.report(first, {"seq": 1, "state": "accepted"})
        self.assertEqual(self.claim(cursor=cursor, free=0)["attempts"], [])
        self.assertEqual(self.claim(cursor=0, free=0)["attempts"], [first])

    def test_input_wait_does_not_hold_generation_slot(self):
        uri, waiting = self.ready()
        self.report(waiting, {"seq": 1, "state": "accepted"}, {"seq": 2, "state": "preparing",
                                    "phase": "input_transfer", "reason": "no_provider"})
        queued = self.submit(request_id=secrets.token_hex(16))
        self.assertEqual(self.get("jobs/" + queued)["wait_reason"], "waiting_claim")
        other, = self.claim(cursor=waiting["delivery_seq"])["attempts"]
        self.assertEqual(other["job_id"], queued)
        self.assertEqual(self.get(uri)["attempts"][0]["phase"], "input_transfer")
        self.report(other, {"seq": 1, "state": "accepted"}, {"seq": 2, "state": "failed", "reason": "interrupted"})
        retry = {"protocol_version": 1, "expected_attempt": 1, "retry_key": secrets.token_hex(16)}
        self.post("jobs/" + queued + "/retry", retry)
        fresh, = self.claim(cursor=other["delivery_seq"])["attempts"]
        self.assertEqual(fresh["number"], 2)
        self.assertGreater(fresh["fence"], other["fence"])

    def test_lease_expiry_and_fenced_retry(self):
        uri, first = self.ready()
        self.report(first, {"seq": 1, "state": "accepted"})
        ref = {k: first[k] for k in ("attempt_id", "fence")}
        self.now += 7
        self.assertEqual(self.get(uri)["status"], "unknown")
        self.assertEqual(len(self.get("jobs?status=unknown")["jobs"]), 1)
        wrong = self.beat(attempts=[dict(ref, fence=ref["fence"] + 1)])
        self.assertEqual(wrong["attempts"][0]["state"], "stale")
        self.assertEqual(self.get(uri)["status"], "unknown")
        self.assertFalse(self.claim(cursor=first["delivery_seq"])["attempts"])
        self.beat(attempts=[ref])
        self.assertEqual(self.get(uri)["status"], "preparing")
        retry = {"protocol_version": 1, "retry_key": secrets.token_hex(16), "expected_attempt": 1}
        self.reject("attempt_active", 409, self.post, uri + "/retry", retry)
        self.reject("attempt_mismatch", 409, self.post, uri + "/retry", dict(retry, expected_attempt=2))
        self.now += 7
        self.reject("attempt_unconfirmed", 409, self.post, uri + "/retry", retry)
        self.assertEqual(self.post(uri + "/retry", dict(retry, abandon_unknown=True)), self.post(uri + "/retry", retry))
        self.reject("retry_conflict", 409, self.post, uri + "/retry", dict(retry, expected_attempt=2))
        self.beat()
        second, = self.claim()["attempts"]
        self.assertNotEqual(first["attempt_id"], second["attempt_id"])
        self.assertGreater(second["fence"], first["fence"])
        self.assertTrue(self.claim(active=[ref])["stale"])
        self.reject("stale_fence", 409, self.report, first, {"seq": 2, "state": "succeeded"})
        info = self.get(uri)
        self.assertEqual((info["status"], info["audit_count"]), ("preparing", 1))
        self.assertEqual(info["attempts"][0]["state"], "abandoned")
        old_lid = self.lid
        self.lid = secrets.token_hex(16)
        self.report(second, {"seq": 1, "state": "accepted"}, {"seq": 2, "state": "succeeded"})
        self.assertEqual([a["local_id"] for a in self.get(uri)["attempts"]], [old_lid, self.lid])
        self.reject("job_succeeded", 409, self.post, uri + "/retry",
                    dict(retry, expected_attempt=2, retry_key=secrets.token_hex(16)))

    def test_events_are_contiguous_atomic_and_final(self):
        uri, attempt = self.ready()
        first = {"seq": 1, "state": "accepted"}
        gap = self.reject("event_gap", 409, self.report, attempt, first, {"seq": 3, "state": "running"})
        self.assertEqual(gap["expected_seq"], 2)
        self.assertFalse(self.get(uri)["events"])
        self.report(attempt, first)
        self.report(attempt, first)
        self.reject("event_conflict", 409, self.report, attempt, dict(first, reason="different"))
        self.reject("local_id_mismatch", 409, self.report, attempt, first, local_id=secrets.token_hex(16))
        self.reject("stale_fence", 409, self.report, attempt, first, fence=attempt["fence"] + 1)
        self.assertEqual(self.get(uri)["audit_count"], 1)
        self.report(attempt, {"seq": 2, "state": "running", "stage": "test", "progress": 32})
        self.reject("cancel_unsupported_running", 409, self.post, uri + "/cancel", {"protocol_version": 1})
        self.now += 7
        self.assertEqual(self.get(uri)["status"], "unknown")
        final = {"seq": 4, "state": "succeeded", "result": {"node_id": self.target, "local_id": self.lid}}
        self.report(attempt, {"seq": 3, "state": "publishing"}, final)
        self.assertEqual(self.report(attempt, final)["job_status"], "succeeded")
        self.reject("attempt_terminal", 409, self.report, attempt, {"seq": 5, "state": "failed"})
        done = self.get(uri)
        self.assertEqual(done["result"], final["result"])
        self.assertEqual((done["status"], done["audit_count"], len(done["attempts"]), len(done["events"])),
                         ("succeeded", 2, 1, 4))

    def test_queued_and_inflight_cancel(self):
        self.beat()
        uri = "jobs/" + self.submit()
        cancel = {"protocol_version": 1}
        self.reject("permission_denied", 403, self.post, uri + "/cancel", cancel, self.target)
        self.assertEqual(self.post(uri + "/cancel", cancel)["status"], "cancelled")
        self.assertFalse(self.claim()["attempts"])
        retry = {"protocol_version": 1, "retry_key": secrets.token_hex(16), "expected_attempt": 0}
        self.post(uri + "/retry", retry)
        for seq, finish in enumerate(("cancelled", "succeeded"), start=1):
            first, = self.claim()["attempts"]
            self.lid = secrets.token_hex(16)
            if seq == 1:
                self.report(first, {"seq": 1, "state": "accepted"},
                            {"seq": 2, "state": "preparing", "phase": "local_queue"})
                next_seq = 3
            else:
                next_seq = 2
            self.assertTrue(self.post(uri + "/cancel", cancel)["cancel_requested"])
            ref = {k: first[k] for k in ("attempt_id", "fence")}
            self.assertEqual(self.claim(active=[ref])["cancels"], [ref["attempt_id"]])
            self.assertEqual(self.beat(attempts=[ref])["attempts"][0]["state"], "cancel_requested")
            if seq == 2:
                self.report(first, {"seq": 1, "state": "accepted"})
            self.report(first, {"seq": next_seq, "state": finish})
            self.assertEqual(self.post(uri + "/cancel", cancel)["status"], finish)
            if finish == "cancelled":
                self.post(uri + "/retry", dict(retry, retry_key=secrets.token_hex(16), expected_attempt=1))
