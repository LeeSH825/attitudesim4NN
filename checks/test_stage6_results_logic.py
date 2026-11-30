"""Authorization at both hops, content identity and public result projections."""
import base64
from hashlib import sha256
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from checks.stage6_test_paths import check_paths
from unittest.mock import patch

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec

from checks import stage3_provider_cases
from checks.stage5_transfer_cases import model_manifest
from checks.stage0_runtime import safe_state
from stage2_web.cluster import db, grants, ledger, operations
from stage2_web.cluster.errors import ClusterError
from stage2_web.cluster.result_views import CHUNK, _body, _read_part, handle, public, verified_chunks
from stage2_web.cluster.result_schema import AGENT_SCHEMA
from stage2_web.cluster.training_curve import curve_bytes


def setUpModule():
    check_paths()


class ResultLogic(unittest.TestCase):
    def test_http_helper_only_waits_for_offline_or_unpublished_results(self):
        from checks.stage6_results import read_part
        reader = unittest.mock.Mock()
        def unavailable(cause, status=409):
            return status, {"reason":"result_unavailable", "supply_reason":cause}
        reader.raw.side_effect = [unavailable("no_replica"), unavailable("provider_offline"), (200,{})]
        self.assertEqual(read_part(reader, "jobs/id/result/summary", timeout=2), {})
        self.assertEqual(reader.raw.call_count, 3)
        for response in (unavailable("hash_mismatch"), unavailable("provider_not_authorized"),
                         unavailable("provider_unreachable"), unavailable("provider_offline",503),
                         (409,{"reason":"other", "supply_reason":"provider_offline"})):
            with self.subTest(response=response):
                reader.reset_mock()
                reader.raw.side_effect = [response]
                with self.assertRaises(AssertionError):
                    read_part(reader, "jobs/id/result/summary")
                reader.raw.assert_called_once()

    def test_completed_job_keeps_curve_when_training_share_is_withdrawn(self):
        self._check_completed_curve(late_inventory=False)

    def test_late_inventory_binds_curve_to_already_completed_job(self):
        self._check_completed_curve(late_inventory=True)

    def _check_completed_curve(self, late_inventory):
        from stage2_web.cluster import catalog
        from checks.test_stage4_ledger import JobLedgerCases
        from checks.test_stage5_training_logic import FIXTURES

        control = JobLedgerCases()
        control.setUp()
        self.addCleanup(control.doCleanups)
        spec = json.loads(FIXTURES.read_bytes())[0]["spec"]
        del spec["format"]
        spec["target_node_id"] = control.target
        control.beat(kinds=["generate", "train_single", "train_group"])
        job_id = control.submit(**spec)
        attempt, = control.post("claims", dict(protocol_version=1, session_id=control.session,
                                               free=dict(train=1, generate=0), cursor=0, active=[]),
                                control.target)["attempts"]
        model_id, curve_id = "a" * 64, "c" * 64
        key = (control.target, "training", control.lid)
        def publish():
            asset = dict(asset_id=model_id, kind="training_result", schema="stage9-sensor/1",
                         bytes=10, file_count=2, dependencies={})
            item = dict(asset=asset, availability="confirmed", revision=1, scope="training", status="done",
                        history=dict(curve_asset_id=curve_id))
            with db.transaction(control.path) as conn:
                catalog._modify(conn, *key, item, control.now, set())
        if not late_inventory:
            publish()
        run = dict(method=None, status="done", selected_step=1, selected_round=None, best_rms_deg=1.2,
                   rounds=0, checkpoint_sha256="b" * 64, result_asset_id=model_id, error=None)
        done = dict(seq=2, state="succeeded", result=dict(node_id=control.target, local_id=control.lid,
                                                          assets=spec["inputs"], run=run))
        control.report(attempt, dict(seq=1, state="accepted"), done)
        if late_inventory:
            publish()
        with db.transaction(control.path) as conn:
            conn.execute("DELETE FROM aliases WHERE origin_node_id=? AND kind=? AND local_id=?", key)
            self.assertIsNone(conn.execute("SELECT 1 FROM histories").fetchone())
        control.report(attempt, done)
        summary = control.get("jobs/" + job_id + "/result")
        self.assertEqual(summary["job"]["result"]["run"]["curve_asset_id"], curve_id)
        curve, = (a for a in summary["assets"] if a["kind"] == "training_curve")
        self.assertEqual((curve["asset_id"], curve["available"], curve["reason"]), (curve_id, False, "no_replica"))

    def test_last_block_withheld_on_hash_failure(self):
        data = os.urandom(3 * CHUNK + 1)
        row = {"bytes": len(data), "sha256": sha256(data).hexdigest()}
        self.assertEqual(b"".join(verified_chunks(io.BytesIO(data), row)), data)
        delivered = io.BytesIO()
        with self.assertRaisesRegex(ClusterError, "SHA-256"):
            for block in verified_chunks(io.BytesIO(data[:-1] + bytes([data[-1] ^ 1])), row):
                delivered.write(block)
        self.assertEqual(delivered.getvalue(), data[:-CHUNK])

    def test_cached_summary_requires_current_read_permission(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        with tempfile.TemporaryDirectory(dir=safe_state(os.environ["TEMP"])) as temp:
            path = safe_state(temp) / "agent.sqlite3"
            db.migrate(path, (AGENT_SCHEMA,))
            jid = "b" * 32
            with db.transaction(path) as conn:
                conn.execute("INSERT INTO result_summaries VALUES(?,?,?,?,?)", ("n", 1, jid, 5, '{"assets":[]}'))
            state = dict(state="active", node_id="reader", network_id="n", generation=1, permissions=["read"])
            def unreachable(_):
                raise ClusterError("coordinator_unreachable", 503)
            agent = SimpleNamespace(store=SimpleNamespace(path=path, read=lambda: state), relay=unreachable)
            runtime = SimpleNamespace(agent=agent, clone=False, awaiting_session=False)
            handler = SimpleNamespace(path="/api/cluster/jobs/" + jid + "/result")
            route = ["jobs", jid, "result"]
            self.assertTrue(handle(handler, runtime, route)["stale"])
            state["permissions"] = []
            with self.assertRaises(ClusterError) as denied:
                handle(handler, runtime, route)
            self.assertEqual((denied.exception.status, denied.exception.reason), (403, "permission_denied"))

    def test_corrupt_download_closes_and_records_reason(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        with tempfile.TemporaryDirectory(dir=safe_state(os.environ["TEMP"])) as temp:
            folder = safe_state(temp)
            path = folder / "agent.sqlite3"
            db.migrate(path, (AGENT_SCHEMA,))
            store = SimpleNamespace(path=path, read=lambda: {"node_id": "reader"})
            runtime = SimpleNamespace(agent=SimpleNamespace(store=store), transfers=None, clock=lambda: 123)
            data = os.urandom(2 * CHUNK + 1)
            (folder / "results.zip").write_bytes(data)
            row = {"path": "results.zip", "bytes": len(data), "sha256": "0" * 64}
            headers = {}
            handler = SimpleNamespace(send_response=lambda _: None, send_header=headers.__setitem__,
                                      end_headers=lambda: None, close_connection=False, wfile=io.BytesIO())
            _read_part(handler, runtime, "download", {"asset_id": "a" * 64}, {"files": [row]},
                       None, folder, ("network", 1), "b" * 32)
            self.assertTrue(handler.close_connection)
            self.assertEqual(int(headers["Content-Length"]), len(data))
            self.assertEqual(handler.wfile.getvalue(), data[:-CHUNK])
            with db.transaction(path, write=False) as conn:
                self.assertEqual(conn.execute("SELECT reason FROM result_failures").fetchone()[0], "hash_mismatch")
            (folder / "results.zip").write_bytes(b"")
            row["bytes"] = 0
            headers.clear()
            with self.assertRaises(ClusterError) as invalid:
                _read_part(handler, runtime, "download", {"asset_id": "a" * 64}, {"files": [row]},
                           None, folder, ("network", 1), "b" * 32)
            self.assertEqual(invalid.exception.reason, "hash_mismatch")
            self.assertEqual(headers, {})

    def test_public_result_paths_and_remote_endpoints(self):
        paths = [r"C:\private\a.json", r"\\node\share", "/Users/operator/state", "/tmp/key",
                 "http://localhost:1234/foo", "open 127.0.0.1:54321", "https://peer:9999", "연결 orbit-node:9444"]
        doc = {"v": paths, "private_key": "secret", paths[2]: {}, "nested": {"score": 3.25}, "token": "secret"}
        self.assertEqual(public("2026-11-29T17:04:50Z"), "2026-11-29T17:04:50Z")
        result = public(doc)
        self.assertEqual(result, {"v": ["비공개"] * len(paths), "nested": {"score": 3.25}})

    def test_curve_numeric_projection_and_canonical_bytes(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        with tempfile.TemporaryDirectory(dir=safe_state(os.environ["TEMP"])) as tmp:
            root = safe_state(tmp)
            for file, value in (("pretrain", {"validation": {"value": .5, "step": 2, "path": str(root)}}),
                                ("training", {"round": 3, "phases": [{"objective": 4.25, "secret": str(root)}]}),
                                ("validation", {"round": 3, "mean_rms_deg": .2, "worker": str(root)})):
                (root / (file + ".jsonl")).write_bytes(json.dumps(value).encode())
            expected = {"pretrain": [{"step": 2, "validation": .5}], "selected_step": 2,
                        "training": [{"round": 3, "loss": 4.25, "phases": [{"objective": 4.25}]}],
                        "validation": [{"round": 3, "mean_rms_deg": .2}]}
            for _ in range(2):
                self.assertEqual(curve_bytes(root, {"selected_step": 2}, Path.exists), json.dumps(expected, sort_keys=True, separators=(",", ":")).encode())


class GrantCases(unittest.TestCase):
    # Reuse the real two-listener fixture without rediscovering its stage 3 tests.
    setUp = stage3_provider_cases.ProviderCases.setUp
    for name in ("new_agent", "start_control", "stop_control", "identity", "register", "seed_asset", "plan",
                 "fetch", "denied"):
        locals()[name] = getattr(stage3_provider_cases.ProviderCases, name)

    def test_reads_and_per_file_verify_proceed_while_a_writer_is_open(self):
        from stage2_web.cluster import pki

        grant = self.ticket["grant"]
        verify = dict(protocol_version=1, grant_id=grant["grant_id"], asset_id=self.aid,
                      grant_sha256=sha256(ledger.canonical_json(grant)).hexdigest(),
                      recipient_certificate_sha256=pki.cert_fingerprint(self.peer.store.read()["certificate"]))
        # The transfer fixture seeds only the fields needed to plan a download.
        with db.transaction(self.co.path) as conn:
            conn.execute("UPDATE aliases SET item=json_set(item,'$.usable_for_training',0) WHERE asset_id=?",
                         (self.aid,))
        with db.transaction(self.co.path):
            for path in ("/v1/catalog", "/v1/nodes", "/v1/jobs"):
                self.peer.relay(path)
            for suffix in ("", "/result"):
                with self.assertRaises(ClusterError) as absent:
                    self.peer.relay("/v1/jobs/" + "0" * 32 + suffix)
                self.assertEqual(absent.exception.reason, "unknown_job")
            self.assertEqual(self.agent.relay("/v1/transfers/verify", verify)["state"], "valid")

    def test_first_read_with_renewed_certificate_activates_it_durably(self):
        from cryptography.hazmat.primitives.serialization import Encoding
        from stage2_web.cluster import pki

        old = self.peer.store.read()["certificate"]
        key = pki.new_key()
        renewed = self.peer.relay("/v1/renew", {"csr": pki.make_csr(key)})["certificate"]
        for _ in range(2):
            self.co.dispatch("GET", "/v1/jobs", {}, pki.load_cert(renewed).public_bytes(Encoding.DER))
        with self.assertRaises(ClusterError) as revoked:
            self.co.dispatch("GET", "/v1/jobs", {}, pki.load_cert(old).public_bytes(Encoding.DER))
        self.assertEqual(revoked.exception.reason, "certificate_revoked")
        with db.transaction(self.co.path, write=False) as conn:
            state = conn.execute("SELECT state FROM certificates WHERE fingerprint=?",
                                 (pki.cert_fingerprint(renewed),)).fetchone()[0]
        self.assertEqual(state, "active")

    def test_group_models_from_verified_cache_are_bound_to_their_children(self):
        from stage2_web.cluster.cache import VerifiedCache
        from stage2_web.cluster.transfer import read_metrics

        self.peer.tick()
        cache = VerifiedCache(self.store, self.peer, None, self.peer.keys, root=safe_state(self.root / "result-cache"))
        cache.start()
        self.addCleanup(cache.close)
        runtime = SimpleNamespace(agent=self.peer, cache=cache, clock=lambda: self.now, clone=False,
                                  awaiting_session=False, transfers=None)
        source = self.net["node_id"]
        children = []
        weights = {}
        for i in (1, 2):
            key = str(i) * 32
            weights[key] = bytes([i]) * (CHUNK + i)
            files = {"config.json": json.dumps({"index": i}).encode(), "web_result.json": b"{}",
                     "pretrain_selected.pt": weights[key]}
            aid, wire = model_manifest(files)
            for n, row in enumerate(json.loads(wire)["files"]):
                cache.file_path(aid, n).write_bytes(files[row["path"]])
            cache.publish(aid, wire, {"node_id": source, "run_id": "web_stage9/" + key})
            children.append(dict(local_id=key, result_asset_id=aid, status="done"))
        jid = "c" * 32
        group = {"local_id": "d" * 32, "node_id": source, "children": children}
        with db.transaction(self.co.path) as conn:
            conn.execute("""INSERT INTO jobs(job_id,issuer_node_id,request_id,request_sha256,target_node_id,
                kind,spec,status,created_at,updated_at,result) VALUES(?,?,?,?,?,'train_group','{}','succeeded',?,?,?)""",
                         (jid, source, "e" * 32, "f" * 64, source, self.now, self.now, json.dumps(group)))
        route = ["jobs", jid, "result"]
        handler = SimpleNamespace(path="/api/cluster/" + "/".join(route), send_response=lambda _: None,
                                  send_header=lambda *_: None, end_headers=lambda: None)
        summary = handle(handler, runtime, route)
        self.assertEqual([a["asset_id"] for a in summary["assets"] if a["available"]],
                         [c["result_asset_id"] for c in children])
        before = read_metrics(self.peer.store.path)
        for child in children:
            key = child["local_id"]
            handler.wfile = io.BytesIO()
            self.assertIsNone(handle(handler, runtime, [*route, key, "model"]))
            self.assertEqual(handler.wfile.getvalue(), weights[key])
        for bad in (["model"], ["9" * 32, "model"], [children[0]["local_id"], "download"]):
            with self.assertRaises(ClusterError) as denied:
                handle(handler, runtime, [*route, *bad])
            self.assertEqual(denied.exception.reason, "result_unavailable")
        self.assertEqual(read_metrics(self.peer.store.path), before)

    def test_drain_counts_result_download_until_response_closes(self):
        def blocked_plan(*args, **kwargs):
            self.assertEqual(operations.activity(self.peer)["active_transfers"], 1)
            return [{"state": "waiting"}]
        runtime = SimpleNamespace(agent=self.peer, transfers=SimpleNamespace(_plan=blocked_plan))
        asset = dict(asset_id="a"*64, kind="training_result", reason="provider_offline", last_confirmed_at=0)
        with patch("stage2_web.cluster.result_views._local", return_value=None):
            with self.assertRaises(ClusterError) as denied:
                _body(None, runtime, ("n", 1), "b"*32, asset, "model")
            self.assertEqual(denied.exception.reason, "result_unavailable")
            self.assertEqual(operations.activity(self.peer)["active_transfers"], 0)
            runtime.transfers = SimpleNamespace(_plan=lambda *a, **kw: [{"state": "granted",
                "provider": {"node_id": self.net["node_id"]}}], _manifest=lambda item: (None, {}))
            with patch("stage2_web.cluster.result_views._read_part",
                       side_effect=lambda *a: operations.activity(self.peer)["active_transfers"]):
                self.assertEqual(_body(None, runtime, ("n", 1), "b"*32, asset, "model"), 1)
            self.assertEqual(operations.activity(self.peer)["active_transfers"], 0)

    def test_view_reports_replica_changes_between_summary_and_planning(self):
        from stage2_web.cluster.result_views import _remote_part, replica_status

        aid = "e" * 64
        self.seed_asset(aid, "training_result", {})
        with db.transaction(self.co.path) as conn:
            before = replica_status(conn, aid, self.now, self.co.interval)
            conn.execute("UPDATE nodes SET last_seen=0 WHERE node_id=?", (self.net["node_id"],))
        self.assertTrue(before["available"])
        def plan(aid, local, exclude, purpose):
            return self.peer.relay("/v1/transfers", dict(protocol_version=1, asset_id=aid, local=local,
                                                         exclude=exclude, purpose=purpose))["plan"]
        runtime = SimpleNamespace(transfers=SimpleNamespace(_plan=plan))
        with self.assertRaises(ClusterError) as failure:
            _remote_part(None, runtime, ("network", 1), "b" * 32, dict(asset_id=aid, **before), "model")
        self.assertEqual(failure.exception.reason, "result_unavailable")
        self.assertEqual(failure.exception.details["supply_reason"], "provider_offline")
        self.assertEqual(failure.exception.details["last_confirmed_at"], self.now)

    def test_recent_offline_provider_recovers_during_bounded_replanning(self):
        self.check_replanning("recover")

    def test_recent_offline_provider_returns_409_after_three_intervals(self):
        self.check_replanning("offline")

    def test_hash_or_authorization_failure_never_replans(self):
        for cause in ("hash_mismatch", "provider_not_authorized"):
            with self.subTest(cause=cause):
                self.check_replanning(cause)

    def check_replanning(self, outcome):
        from stage2_web.cluster import result_views
        from uuid import uuid4

        aid = uuid4().hex * 2
        nid = self.net["node_id"]
        self.seed_asset(aid, "training_result", {})
        offline = outcome in ("recover", "offline")
        with db.transaction(self.co.path) as conn:
            conn.execute("UPDATE nodes SET last_seen=? WHERE node_id=?",
                         (self.now - (4*self.co.interval if offline else 0), nid))
        elapsed = [0.]
        def sleep(delay):
            elapsed[0] += delay
            self.now += delay
            if outcome == "recover":
                with db.transaction(self.co.path) as conn:
                    conn.execute("UPDATE nodes SET last_seen=? WHERE node_id=?", (self.now, nid))
        def plan(asset_id, local, exclude, purpose):
            return self.peer.relay("/v1/transfers", dict(protocol_version=1, asset_id=asset_id, local=local,
                                                        exclude=exclude, purpose=purpose))["plan"]
        transfers = unittest.mock.Mock()
        transfers._plan.side_effect = plan
        transfers._manifest.return_value = (None,{})
        if not offline:
            transfers._manifest.side_effect = ClusterError(outcome, 409)
        runtime = SimpleNamespace(agent=self.peer, transfers=transfers, clock=lambda:self.now)
        clock = SimpleNamespace(monotonic=lambda:elapsed[0], sleep=sleep)
        args = (None, runtime, ("network",1), "b"*32, dict(asset_id=aid,reason=None,last_confirmed_at=self.now), "model")
        with patch.object(result_views,"time",clock), patch.object(result_views,"_read_part",return_value=b"model"):
            if outcome == "recover":
                self.assertEqual(result_views._remote_part(*args), b"model")
                self.assertEqual((transfers._plan.call_count,elapsed[0]), (2,self.co.interval))
            else:
                with self.assertRaises(ClusterError) as failure:
                    result_views._remote_part(*args)
                self.assertEqual((failure.exception.status, failure.exception.reason), (409,"result_unavailable"))
                self.assertEqual(failure.exception.details["supply_reason"], "provider_offline" if offline else outcome)
                self.assertEqual(elapsed[0], 3*self.co.interval if offline else 0)
                self.assertEqual(transfers._plan.call_count, 4 if offline else 1)

    def test_provider_checks_view_kind_before_coordinator_verify(self):
        grant = dict(self.ticket["grant"], purpose="view")
        sig = self.co.ca_key.sign(grants.PREFIX + ledger.canonical_json(grant), ec.ECDSA(hashes.SHA256()))
        with patch.object(self.co, "_verify_transfer", wraps=self.co._verify_transfer) as verify:
            self.denied("unsupported_kind", headers=grants.grant_headers(grant, base64.b64encode(sig).decode()))
            verify.assert_not_called()

    def test_coordinator_checks_view_kind_before_any_payload(self):
        with db.transaction(self.co.path) as conn:
            conn.execute("UPDATE transfer_grants SET purpose='view' WHERE grant_id=?", (self.ticket["grant"]["grant_id"],))
        self.denied("unsupported_kind")
        self.seed_asset("a" * 64, "generation_result", {})
        with db.transaction(self.co.path) as conn:
            conn.execute("UPDATE assets SET dependencies=? WHERE asset_id=?", (json.dumps({"member": "a" * 64}), self.aid))
        rejected = self.peer.relay("/v1/transfers", dict(protocol_version=1, asset_id=self.aid, purpose="view",
                                                        local=[], exclude=[]))["plan"]
        self.assertEqual([item["asset_id"] for item in rejected], [self.aid])
        self.assertTrue(all("grant" not in item and item["reason"] == "unsupported_kind" for item in rejected))
