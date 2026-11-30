"""Offline restore, witness freshness and receipt replay with independent TLS/web processes."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
from http.client import HTTPSConnection
import json
import os
from pathlib import Path
import secrets
import sqlite3
import ssl
import tempfile
import unittest

from checks.stage6_test_paths import check_paths

from checks.stage0_runtime import safe_state
from checks.test_stage1_cluster_e2e import LOCAL, Node, http, wait_for
from checks.test_stage2_inventory_e2e import instrument_node, isolate_caches, support_source
from checks.test_stage3_transfer_e2e import meter
from checks.test_stage4_jobs_e2e import FAULTS, cleanup_tree, short_generation, starts
from stage2_web.cluster import grants, pki
from stage2_web.cluster.restore import restore


def setUpModule():
    check_paths()


class RestoreProcesses(unittest.TestCase):
    def setUp(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        for setting in ("ORBIT_STUDIO_CLUSTER_CACHE_DIR", "ORBIT_STUDIO_CLUSTER_KEY_DIR", "ORBIT_STUDIO_INSTALL_ROOT"):
            if os.environ.get(setting):
                safe_state(os.environ[setting])
        root = safe_state(tempfile.mkdtemp(prefix="stage6-restore-", dir=safe_state(os.environ["TEMP"])))
        self.addCleanup(cleanup_tree, root)
        credentials = set()
        self.one, self.two, self.three = nodes = [Node(root, i, credentials) for i in range(1, 4)]
        self.net = dict(advertise_host=LOCAL, bind_host=LOCAL, port=0)
        for node in nodes:
            self.addCleanup(node.stop)
            isolate_caches(node, support_source())
            instrument_node(node)
            node.extra_env.update(ORBIT_STUDIO_CLUSTER_CACHE_DIR=str(safe_state(node.cluster / "cache")),
                                  ORBIT_STUDIO_CLUSTER_RESCAN_S="2")
            with (node.temp / "sitecustomize.py").open("a", encoding="utf8", newline="\n") as setup:
                setup.write(FAULTS)
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda n: n.start(direct_python=True), nodes))
        self.settings = self.one.ok("network", dict(self.net, label="1", name="복원"))
        self.co_port = int(self.settings["endpoint"].split(":")[-1])
        self.n2 = self.join(self.two)
        self.two.ok("provider", self.net)
        self.wait_online(self.n2)

    def join(self, node, *, rejoin=False, invitation=None):
        body = dict(endpoint=self.settings["endpoint"], ca_fingerprint=self.settings["ca_fingerprint"],
                    label=str(node.number), invite_code=(invitation or self.one.invite())["invite_code"])
        enrollment = node.ok("rejoin" if rejoin else "join", body)
        doc = dict(enrollment_id=enrollment["enrollment_id"], permissions=["read","submit","execute","serve"])
        if rejoin:
            doc["reuse_node_id"] = True
        nid = self.one.ok("approve", doc)["node_id"]
        self.wait_online(nid)
        return nid

    def wait_online(self, nid):
        wait_for("새 세대 heartbeat", lambda: any(row["node_id"] == nid and row["state"] == "online"
                 for row in self.one.ok("nodes")["nodes"]), 50)

    def submit(self):
        rid = secrets.token_hex(16)
        doc = self.one.ok("jobs", dict(request_id=rid, target_node_id=self.n2, kind="generate",
                         params=dict(name="복원", document=short_generation())))
        return rid, doc["job_id"]

    def done(self, jid):
        def poll():
            doc = self.one.ok("jobs/" + jid)
            self.assertNotEqual(doc["status"], "failed")
            return doc if doc["status"] == "succeeded" else None
        return wait_for("복구 작업 완료", poll, 160)

    def backup(self):
        info = self.one.ok("backup", {})
        return self.one.cluster / "backups" / info["name"]

    def restore(self, path, *, lost_receipt=None):
        self.one.stop()
        if lost_receipt:
            with closing(sqlite3.connect(self.one.cluster / "agent.sqlite3")) as conn:
                self.assertEqual(conn.execute("DELETE FROM submissions WHERE request_id=?", (lost_receipt,)).rowcount, 1)
                conn.commit()
        self.assertTrue((self.one.cluster / restore(self.one.cluster.parent, path)).is_file())
        self.one.start(direct_python=True)
        self.assertEqual(self.one.ok("recovery")["state"], "recovering")

    def call(self, ctx, path, body):
        return http(HTTPSConnection(LOCAL, self.co_port, context=ctx, timeout=6), "POST", "/v1/" + path,
                    body, {"Content-Type":"application/json"})[:2]

    def grant(self, aid):
        def ready():
            status, result = self.call(self.one.client_context(), "transfers",
                          dict(protocol_version=1, purpose="view", asset_id=aid, local=[], exclude=[]))
            return result["plan"][-1] if status == 200 and result["plan"][-1]["state"] == "granted" else None
        return wait_for("공급 전송권 발급", ready, 40)

    def provider(self, ctx, ticket, *, offset=False):
        ctx.check_hostname = False
        port = int(ticket["provider"]["endpoint"].split(":")[-1])
        aid = ticket["grant"]["asset_id"]
        headers = grants.grant_headers(ticket["grant"], ticket["signature"])
        if offset:
            headers.update({"Range":"bytes=1-", "If-Range":'"' + aid + '"'})
        with closing(HTTPSConnection(LOCAL, port, context=ctx, timeout=5)) as conn:
            conn.request("GET", "/v1/assets/" + aid + ("/files/0" if offset else "/manifest"), headers=headers)
            reply = conn.getresponse()
            return reply.status, reply.read()

    def test_latest_requires_every_active_witness_and_rejects_prior_grant(self):
        n3 = self.join(self.three)
        revoked = self.three.client_context()
        self.one.ok("revoke", {"node_id": n3})
        _, jid = self.submit()
        aid = self.done(jid)["result"]["assets"]["generation_result"]
        original = self.grant(aid)
        old_reader = self.one.client_context()
        self.assertEqual(sha256(self.provider(old_reader, original)[1]).hexdigest(), aid)
        snapshot = self.backup()
        self.two.stop()
        self.restore(snapshot)
        denied, body = self.one.raw("recovery/resume", {})
        self.assertEqual((denied,body["reason"]), (409,"recovery_not_latest"))
        self.assertIn(self.n2, [n["node_id"] for n in body["missing"]])
        self.two.start(direct_python=True)
        wait_for("모든 증인", lambda: self.one.ok("recovery")["can_resume"], 50)
        self.assertEqual(self.one.ok("recovery/resume", {})["state"], "resumed")
        self.wait_online(self.n2)
        # The restarted provider may own a new ephemeral port.
        port = self.two.ok("provider")["endpoint"]
        original["provider"]["endpoint"] = port
        self.assertGreaterEqual(self.provider(old_reader, original)[0], 400)
        self.assertEqual(self.call(revoked, "claims", {})[0], 403)
        self.assertEqual(sha256(self.provider(self.one.client_context(), self.grant(aid))[1]).hexdigest(), aid)

    def test_ahead_blocks_old_trust_and_rejoins_existing_attempt_once(self):
        invite = self.one.invite()
        backup = self.backup()
        n3 = self.join(self.three, invitation=invite)
        revoked = self.three.client_context()
        self.one.ok("revoke", {"node_id": n3})
        self.one.ok("permissions", {"node_id": self.n2, "permissions": ["read","execute","serve"]})
        rid, jid = self.submit()
        finished = self.done(jid)
        original, = finished["attempts"]
        local = original["local_id"]
        self.assertEqual(starts(self.two).count(local), 1)
        aid = finished["result"]["assets"]["generation_result"]
        orphan_rid, orphan_jid = self.submit()
        self.done(orphan_jid)
        ticket = self.grant(aid)
        old_reader = self.one.client_context()
        target = self.two.client_context()
        serial = pki.load_cert(self.two.agent()["certificate"]).serial_number
        self.two.ok("drain", {"enabled": True})
        wait_for("신규 접수 중지", lambda: next(r["local_drain"] for r in self.one.ok("nodes")["nodes"]
                                                 if r["node_id"] == self.n2))
        queued_rid, queued_id = self.submit()
        cancelled_rid, cancelled_id = self.submit()
        self.assertEqual(self.one.ok("jobs/" + cancelled_id + "/cancel", {})["status"], "cancelled")
        self.restore(backup, lost_receipt=orphan_rid)
        wait_for("앞선 증인", lambda: self.one.ok("recovery")["reason"] == "witness_ahead", 40)
        counts = []
        for context, path in ((revoked,"claims"),(target,"jobs"),(old_reader,"transfers"),(target,"transfers/verify"),
                              (target,"attempts/" + original["attempt_id"] + "/events"),(old_reader,"enroll")):
            code, error = self.call(context, path, {})
            counts.append(code)
            self.assertEqual((code,error["reason"]), (503,"coordinator_recovering"))
        before = meter(self.two, "sent", asset=aid)
        for offset in (False, True):
            code, data = self.provider(old_reader, ticket, offset=offset)
            counts.append(code)
            self.assertEqual((code,json.loads(data)["reason"]), (503,"revocation_unknown"))
        self.assertEqual(meter(self.two, "sent", asset=aid), before)
        self.assertEqual(self.one.raw("recovery/resume", {})[0], 409)
        self.assertFalse(any(200 <= status < 300 for status in counts))
        fresh = self.one.ok("recovery/reset", {})
        self.assertNotEqual(fresh["ca_fingerprint"], self.settings["ca_fingerprint"])
        self.settings["ca_fingerprint"] = fresh["ca_fingerprint"]
        self.wait_online(self.one.agent()["node_id"])
        fresh_ctx = self.one.client_context()
        code, refusal = self.call(fresh_ctx, "enroll", dict(protocol_version=1, app_version="1",
            csr=pki.make_csr(pki.new_key()),label="재사용",invite_code=invite["invite_code"]))
        self.assertEqual((code, refusal["reason"]), (409, "invite_revoked"))
        for ctx in (revoked, old_reader, target):
            ctx.load_verify_locations(cadata=self.one.agent()["ca_certificate"])
            with self.assertRaises((ssl.SSLError,OSError)):
                self.call(ctx, "claims", {})
        self.assertEqual(self.join(self.two, rejoin=True), self.n2)
        self.assertNotEqual(pki.load_cert(self.two.agent()["certificate"]).serial_number, serial)
        new_endpoint = wait_for("새 인증서 공급자", lambda: self.two.ok("provider").get("endpoint"), 25)
        ticket["provider"]["endpoint"] = new_endpoint
        with self.assertRaises((ssl.SSLError,OSError)):
            self.provider(old_reader, ticket)
        self.assertGreaterEqual(self.provider(self.one.client_context(), ticket)[0], 400)
        def reconfirmed():
            code, doc = self.one.raw("jobs/" + jid)
            return doc if code == 200 and doc["status"] == "succeeded" else None
        record = wait_for("기존 실행 영수증 대조", reconfirmed, 60)
        self.assertEqual(record["request_id"], rid)
        self.assertEqual([(a["attempt_id"],a["fence"],a["local_id"]) for a in record["attempts"]],
                         [(original["attempt_id"],original["fence"],local)])
        self.assertEqual(starts(self.two).count(local), 1)
        queued = self.one.ok("jobs/" + queued_id)
        self.assertEqual((queued["request_id"],queued["status"],queued["attempts"]), (queued_rid,"queued",[]))
        cancelled = self.one.ok("jobs/" + cancelled_id)
        self.assertEqual((cancelled["request_id"],cancelled["status"],cancelled["attempts"]),
                         (cancelled_rid,"cancelled",[]))
        issues = self.one.ok("recovery")["receipts"]
        self.assertTrue(any(r["job_id"] == orphan_jid and r["state"] == "unreconciled" for r in issues))
        self.assertEqual(self.one.raw("jobs/" + orphan_jid)[0], 404)
