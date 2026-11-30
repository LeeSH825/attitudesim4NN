"""Stage 6 placement controls, retention and independent-launch invariants."""
from contextlib import ExitStack
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from checks.stage0_runtime import safe_state
from checks.stage6_test_paths import check_paths


class OperationsCases(unittest.TestCase):
    def test_heartbeat_continues_while_claim_waits_for_coordinator(self):
        from threading import Event, Thread
        from checks.stage1_agent_cases import AgentCases
        from stage2_web.cluster.execution import Execution
        check_paths()
        case = AgentCases()
        case.setUp()
        self.addCleanup(case.doCleanups)
        runtime = case._runtime(start=False)
        case._network(runtime)
        runtime.store.generation_busy = lambda: False
        runtime.execution = runtime.agent.execution = Execution(runtime)
        entered, heartbeat, release = Event(), Event(), Event()
        dispatch = runtime.coordinator.dispatch

        def slow_claim(method, path, body, peer):
            if path == "/v1/claims":
                entered.set()
                release.wait(5)
            reply = dispatch(method, path, body, peer)
            if path == "/v1/heartbeat" and entered.is_set():
                heartbeat.set()
            return reply

        with patch.object(runtime.coordinator, "dispatch", slow_claim):
            runtime.control_thread = Thread(target=runtime._run_control)
            runtime.thread = Thread(target=runtime._run)
            runtime.control_thread.start()
            runtime.thread.start()
            try:
                self.assertTrue(entered.wait(3), "수령 요청 미도착")
                self.assertTrue(heartbeat.wait(2), "수령이 끝나기 전에 다음 heartbeat가 도착해야 합니다")
            finally:
                release.set()
                runtime.close()

    def test_late_control_reply_cannot_ack_reserve_or_send_after_generation_change(self):
        from uuid import uuid4
        from checks.stage1_agent_cases import AgentCases
        from stage2_web.cluster import db, transport
        from stage2_web.cluster.execution import ControlScopeChanged, Execution, control_round
        check_paths()
        case = AgentCases()
        case.setUp()
        self.addCleanup(case.doCleanups)
        runtime = case._runtime(start=False)
        case._network(runtime)
        agent = runtime.agent
        execution = Execution(runtime)
        agent.tick()
        state = agent.store.read()
        self.assertIsNotNone(agent.execution_scope(state))
        item = dict(attempt_id=uuid4().hex, job_id=uuid4().hex, number=1, fence=1,
                    issuer_node_id=state["node_id"], kind="generate", spec={}, request_sha256="a"*64,
                    cancel_requested=False)
        first = dict(attempts=[item], cursor=1, cancels=[], stale=[])
        execution.reserve(first)

        def late_ack(row, events):
            # The old reply is valid on the wire, generation changes before SQLite commits it.
            agent.store.update(generation=state["generation"] + 1)
            return dict(last_seq=1, cancel_requested=False)

        with control_round(agent, agent.execution_scope(state)):
            with patch.object(execution, "_send", late_ack), self.assertRaises(ControlScopeChanged):
                execution.flush()
            late = dict(first, attempts=[dict(item, attempt_id=uuid4().hex, job_id=uuid4().hex)], cursor=2)
            with self.assertRaises(ControlScopeChanged):
                execution.reserve(late)
            with patch.object(transport, "client_connection") as connect, self.assertRaises(ControlScopeChanged):
                agent.relay("/v1/claims", {})
            connect.assert_not_called()
        with db.transaction(execution.path, write=False) as conn:
            self.assertEqual(conn.execute("SELECT count(*) FROM execution_inbox").fetchone()[0], 1)
            self.assertEqual(conn.execute("SELECT delivery_seq FROM execution_cursor").fetchone()[0], 1)
            self.assertEqual(conn.execute("SELECT sent FROM execution_outbox").fetchone()[0], 0)

    def test_superseded_relay_error_cannot_revoke_current_identity(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        from checks.stage1_agent_cases import AgentCases
        from stage2_web.cluster.errors import ClusterError
        check_paths()
        case = AgentCases()
        case.setUp()
        self.addCleanup(case.doCleanups)
        runtime = case._runtime(start=False)
        case._network(runtime)
        agent = runtime.agent
        state = agent.store.read()
        entered, release = Event(), Event()

        def delayed_revocation(*args):
            entered.set()
            release.wait(5)
            raise ClusterError("certificate_revoked", 403)

        with patch.object(runtime.coordinator, "dispatch", delayed_revocation), ThreadPoolExecutor(1) as pool:
            old = pool.submit(agent.relay, "/v1/nodes")
            try:
                self.assertTrue(entered.wait(3))
                agent.store.update(generation=state["generation"] + 1)
            finally:
                release.set()
            with self.assertRaises(ClusterError) as exc:
                old.result(timeout=5)
        self.assertEqual(exc.exception.reason, "coordinator_reconnecting")
        self.assertEqual(agent.store.read()["state"], "active")

    def test_reporting_source_revision_starts_no_child(self):
        from stage2_web.cluster import capabilities
        with TemporaryDirectory(dir=check_paths()) as tmp:
            root = safe_state(tmp)
            repo, common = root / "repo", root / "metadata"
            repo.mkdir()
            head = common / "worktrees" / "checkout"
            head.mkdir(parents=True)
            (repo / ".git").write_bytes(b"gitdir: ../metadata/worktrees/checkout\n")
            (head / "commondir").write_bytes(b"../..\n")
            (head / "HEAD").write_bytes(b"ref: refs/heads/example\n")
            revision = "b3" * 20
            (common / "packed-refs").write_text(revision + " refs/heads/example\n", encoding="ascii")
            with patch.object(capabilities, "__file__", str(repo / "stage2_web/cluster/capabilities.py")), patch(
                    "subprocess.Popen", side_effect=AssertionError("버전 조회 중 자식 프로세스 시작")):
                self.assertEqual(capabilities._source_revision.__wrapped__(), "source-" + revision[:12])

    def test_drain_blocks_new_attempt_until_both_owners_clear(self):
        from checks.test_stage4_ledger import JobLedgerCases
        from stage2_web.cluster import db, operations
        check_paths()
        case = JobLedgerCases()
        case.setUp()
        self.addCleanup(case.doCleanups)
        case.beat()
        def local(enabled):
            with db.transaction(case.path) as con:
                operations.observe(con,case.target,dict(local_drain=enabled,pins=[],active_attempts=0,active_transfers=1))
        local(True)
        jid = case.submit()
        self.assertEqual(case.get("jobs/"+jid)["wait_reason"],"target_draining")
        self.assertEqual(case.claim()["attempts"],[])
        case.co.admin("drain",dict(node_id=case.target,enabled=True))
        local(False)
        self.assertEqual(case.claim()["attempts"],[])
        case.co.admin("drain",dict(node_id=case.target,enabled=False))
        a, = case.claim()["attempts"]
        self.assertEqual(a["job_id"],jid)
        self.assertEqual(len(case.get("jobs/"+jid)["attempts"]),1)

    def test_tls_renewal_is_live_and_audited(self):
        import socket
        import ssl
        from cryptography import x509
        from checks.stage1_agent_cases import AgentCases
        from stage2_web.cluster import ledger,pki
        check_paths()
        case = AgentCases()
        case.setUp()
        self.addCleanup(case.doCleanups)
        runtime = case._runtime()
        case._network(runtime)
        old = runtime.coordinator.network()
        after = runtime.action("renew-tls",{})
        new = runtime.coordinator.network()
        self.assertEqual(new["ca_fingerprint"],old["ca_fingerprint"])
        self.assertNotEqual(new["server_certificate"],old["server_certificate"])
        self.assertEqual(runtime.status()["deployment"]["tls_expires_at"],after["tls_expires_at"])
        context = ssl.create_default_context(cadata=new["ca_certificate"])
        with socket.create_connection(("127.0.0.1",runtime.listener.server_port),timeout=5) as raw:
            with context.wrap_socket(raw,server_hostname="127.0.0.1") as tls:
                observed = x509.load_der_x509_certificate(tls.getpeercert(binary_form=True))
                self.assertEqual(pki.as_pem(observed),new["server_certificate"])
        rows = ledger.read_ledger(runtime.coordinator.path)
        self.assertTrue(ledger.verify_chain(rows)["ok"])
        import json
        self.assertTrue(any(json.loads(r["entry_json"])["data"].get("certificate_sha256") ==
                            pki.cert_fingerprint(new["server_certificate"]) for r in rows))

    def test_confirmed_terminal_inputs_are_withdrawn(self):
        from checks.test_stage4_ledger import JobLedgerCases
        from stage2_web.cluster import db, operations
        from stage2_web.cluster.agent import AgentStore
        from types import SimpleNamespace
        check_paths()
        case = JobLedgerCases()
        case.setUp()
        self.addCleanup(case.doCleanups)
        job,attempt = case.ready()
        jid = attempt["job_id"]
        missing = "0"*32
        agent = SimpleNamespace(store=AgentStore(case.path.with_name("agent.sqlite3")),inventory=None)
        with db.transaction(agent.store.path) as con:
            for key in (jid,missing):
                con.execute("INSERT INTO job_inputs VALUES(?,?,?,?)",(key,"f"*64,"trajectory","a"*32))
        report = dict(local_drain=False,active_attempts=0,active_transfers=0,pins=[jid,missing])
        with db.transaction(case.path) as con:
            self.assertEqual(operations.observe(con,case.issuer,report),[])
            con.execute("UPDATE jobs SET status='unknown' WHERE job_id=?",(jid,))
            self.assertEqual(operations.observe(con,case.issuer,report),[])
            con.execute("UPDATE jobs SET status='failed' WHERE job_id=?",(jid,))
            self.assertEqual(operations.observe(con,case.issuer,report),[])
            con.execute("UPDATE attempts SET state='failed' WHERE job_id=?",(jid,))
            self.assertEqual(operations.observe(con,case.target,report),[])
            released = operations.observe(con,case.issuer,report)
        self.assertEqual(released,[jid])
        operations.release_inputs(agent,[jid],released)
        with db.transaction(agent.store.path,write=False) as con:
            self.assertEqual([r[0] for r in con.execute("SELECT job_id FROM job_inputs")],[missing])

        operations.repin_for_retry(agent,[jid])
        with db.transaction(agent.store.path,write=False) as con:
            self.assertEqual({r[0] for r in con.execute("SELECT job_id FROM job_inputs")},{missing,jid})

    def test_cleanup_preserves_lease_evicts_oldest_and_records_reason(self):
        from checks.stage3_cache_cases import CacheCases
        from stage2_web.cluster import db
        check_paths()
        case = CacheCases()
        case.setUp()
        self.addCleanup(case.doCleanups)
        ids = []
        for index in range(3):
            key,wire,origin = case.stage({**case.files,"extra.json":str(index).encode()})
            case.cache.publish(key,wire,origin)
            ids.append(key)
        with case.cache.lease(ids[0]):
            with db.transaction(case.cache.db_path) as con:
                con.executemany("INSERT OR REPLACE INTO cache_usage VALUES(?,?)",[(k,i+1) for i,k in enumerate(ids)])
            total = sum(x["bytes"] for x in case.cache.status()["items"])
            case.cache.settings(total-1,False)
            self.assertEqual(len(case.cache.status()["items"]),3)
            case.cache.settings(total-1,True)
            self.assertEqual({x["asset_id"] for x in case.cache.status()["items"]},{ids[0],ids[2]})
            self.assertEqual(case.cache.status()["evictions"][0]["asset_id"],ids[1])
            self.assertEqual(case.cache.status()["evictions"][0]["reason"],"cache_limit")
            case.cache.trim(total)
            self.assertEqual({x["asset_id"] for x in case.cache.status()["items"]},{ids[0]})
            self.assertEqual(case.cache.status()["evictions"][0]["reason"],"transfer_space")

    def test_pin_created_during_eviction_is_preserved(self):
        from checks.stage3_cache_cases import CacheCases
        from stage2_web.cluster import db
        check_paths()
        case = CacheCases()
        case.setUp()
        self.addCleanup(case.doCleanups)
        key,wire,origin = case.stage(case.files)
        case.cache.publish(key,wire,origin)
        remove = case.cache.remove
        def pin_before_retirement(asset_id, *, reason):
            with db.transaction(case.cache.db_path) as conn:
                conn.execute("INSERT INTO job_inputs VALUES(?,?,?,?)",("1"*32,asset_id,"dataset","local"))
            return remove(asset_id,reason=reason)
        with patch.object(case.cache,"remove",side_effect=pin_before_retirement):
            case.cache.settings(0)
        self.assertTrue(case.cache.is_local(key))
        self.assertEqual(case.cache.status()["evictions"],[])

    def test_changed_requirements_run_install_and_check_in_the_new_environment(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from orbit_update import launcher
        with TemporaryDirectory(dir=check_paths()) as tmp, ExitStack() as stack:
            root = safe_state(tmp)
            app = root / "app"
            app.mkdir()
            requirements = app / "requirements.txt"
            commands = stack.enter_context(patch.object(launcher.subprocess, "run"))
            builder = stack.enter_context(patch.object(launcher.venv, "EnvBuilder"))
            def create(folder):
                executable = folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
                executable.parent.mkdir(parents=True)
                executable.touch()
            builder.return_value.create.side_effect = create
            stack.enter_context(patch.dict(os.environ, {"PIP_INDEX_URL":"https://example.invalid/private-index", "PIP_EXTRA_INDEX_URL":""}))
            output = stack.enter_context(redirect_stdout(StringIO()))
            requirements.write_bytes(b"")
            first = launcher._environment(root, app)
            self.assertEqual(first, launcher._environment(root, app))
            requirements.write_bytes(b"# changed\n")
            second = launcher._environment(root, app)
            self.assertNotEqual(first, second)
            self.assertEqual([call.args[0] for call in commands.call_args_list], [
                [str(python), "-I", "-m", "pip", *arg] for python in (first, second)
                for arg in (["install", "-r", str(requirements)], ["check"])])
            self.assertEqual(output.getvalue().count("패키지 색인 example.invalid"), 2)
            self.assertNotIn("private-index", output.getvalue())

    def test_ready_server_opens_root_after_login_file_deadline(self):
        from orbit_update import launcher
        with TemporaryDirectory(dir=check_paths()) as tmp, ExitStack() as stack:
            now = [0.]
            stack.enter_context(patch.object(launcher.time, "monotonic", side_effect=lambda: now[0]))
            def advance(delay):
                now[0] += delay
            stack.enter_context(patch.object(launcher.time, "sleep", side_effect=advance))
            opener = stack.enter_context(patch.object(launcher, "build_opener")).return_value
            opener.open.return_value.__enter__.return_value.status = 200
            opener.open.return_value.__enter__.return_value.read.return_value = b'{"enabled":true,"role":"agent"}'
            proc = unittest.mock.Mock()
            proc.poll.return_value = None
            opened = stack.enter_context(patch.object(launcher.webbrowser, "open"))
            launcher._open_when_ready(proc, 39010, safe_state(tmp), 1, {"ORBIT_STUDIO_CLUSTER_MODE":"on"})
            opened.assert_called_once_with("http://127.0.0.1:39010/")
            self.assertEqual(now[0], 10)

    def test_launcher_setting_and_current_login_only(self):
        from orbit_update import deployment,launcher
        import sys,time
        from secrets import token_urlsafe
        with TemporaryDirectory(dir=check_paths()) as tmp, ExitStack() as stack:
            root = safe_state(tmp)
            stack.enter_context(patch.dict(os.environ))
            os.environ.pop("ORBIT_STUDIO_CLUSTER_MODE",None)
            stack.enter_context(patch.object(sys,"argv",["start.py","--cluster-mode","on","--no-browser"]))
            stack.enter_context(patch.object(launcher,"_apply_pending",side_effect=RuntimeError("시험 종료")))
            self.assertEqual(launcher.main(root),1)
            env = launcher._app_env(root)
            self.assertNotIn("ORBIT_STUDIO_CLUSTER_MODE",env)
            self.assertFalse((root/"settings.json").exists())
            os.environ["ORBIT_STUDIO_CLUSTER_MODE"]="off"
            self.assertEqual(launcher._app_env(root)["ORBIT_STUDIO_CLUSTER_MODE"],"off")
            folder = root/"state/cluster-keys"
            folder.mkdir(parents=True)
            file = folder/"operator-login.txt"
            url = "http://127.0.0.1:39010/#cluster/login/"+token_urlsafe(32)
            file.write_text(url+"\n",encoding="ascii")
            stamp = file.stat().st_mtime_ns
            self.assertTrue(deployment.login_url(root,39010,stamp,env)==url)
            self.assertIsNone(deployment.login_url(root,39010,stamp+1,env))
            self.assertIsNone(deployment.login_url(root,39011,stamp,env))
            self.assertIsNone(deployment.login_url(root,39010,stamp,launcher._app_env(root)))
            opener = stack.enter_context(patch.object(launcher,"build_opener")).return_value
            opener.open.return_value.__enter__.return_value.status = 200
            opener.open.return_value.__enter__.return_value.read.return_value = b'{"enabled":true,"role":"agent"}'
            proc = unittest.mock.Mock()
            proc.poll.return_value = None
            stack.enter_context(patch.object(deployment,"login_url",side_effect=[None,url]))
            stack.enter_context(patch.object(launcher.time,"sleep"))
            opened = stack.enter_context(patch.object(launcher.webbrowser,"open"))
            launcher._open_when_ready(proc,39010,root,stamp,env)
            self.assertTrue(opened.call_count == 1 and opened.call_args.args == (url,))


class ReleasePublishCases(unittest.TestCase):
    def setUp(self):
        from checks.test_update_client import UpdateClientTests

        check_paths()
        self.release = UpdateClientTests()
        self.addCleanup(self.release.doCleanups)
        self.release.setUp()
        self.target = self.release.root / "versions" / self.release.tag

    @unittest.skipUnless(os.name == "nt", "Windows directory sharing")
    def test_install_waits_for_reader_inside_extracted_release(self):
        from threading import Timer
        from time import sleep
        from orbit_update import client

        extract = client._extract
        with ExitStack() as resources:
            def hold_file(archive, payload, prefix):
                extract(archive, payload, prefix)
                reader = resources.enter_context((payload / "my_filter/requirements.txt").open("rb"))
                timer = Timer(0.3, reader.close)

                def wait(delay):
                    # Start the 0.3s hold at the first real sharing refusal.
                    if timer.ident is None:
                        timer.start()
                        resources.callback(timer.join)
                    sleep(delay)

                resources.enter_context(patch.object(client, "sleep", side_effect=wait))

            resources.enter_context(patch.object(client, "_extract", side_effect=hold_file))
            result = client.install_release(self.release.root, self.release.repo, self.release.tag)
        self.assertTrue(result["staged"])
        self.assertEqual((self.target / "my_filter/requirements.txt").read_bytes(), b"numpy")

    @unittest.skipUnless(os.name == "nt", "Windows directory sharing")
    def test_persistent_reader_exhausts_waits_and_leaves_target_absent(self):
        from time import sleep
        from orbit_update import client

        self.target.parent.mkdir()
        payload = self.target.parent / "payload"
        payload.mkdir()
        file = payload / "requirements.txt"
        file.write_bytes(b"numpy")
        with file.open("rb"), patch.object(client, "sleep", wraps=sleep) as waited:
            with self.assertRaises(PermissionError) as failure:
                client._rename_payload(payload, self.target)
        self.assertIn(failure.exception.winerror, (5, 32, 33))
        self.assertEqual([call.args[0] for call in waited.call_args_list], [0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 4.0])
        self.assertFalse(self.target.exists())
        self.assertEqual(file.read_bytes(), b"numpy")

    def test_only_windows_sharing_errors_are_retried(self):
        from orbit_update import client

        for code in (5, 32, 33, 13, None):
            with self.subTest(winerror=code):
                failure = PermissionError(13, "denied")
                if code is not None:
                    failure.winerror = code
                with patch.object(Path, "rename", side_effect=[failure, self.target]) as rename, \
                     patch.object(client, "sleep") as waited:
                    if code in (5, 32, 33):
                        client._rename_payload(self.release.root / "payload", self.target)
                        waited.assert_called_once_with(0.1)
                        self.assertEqual(rename.call_count, 2)
                    else:
                        with self.assertRaises(PermissionError) as refused:
                            client._rename_payload(self.release.root / "payload", self.target)
                        self.assertIs(refused.exception, failure)
                        waited.assert_not_called()
                        rename.assert_called_once()

    def test_concurrent_publication_checks_digest_without_waiting(self):
        import shutil
        from orbit_update import client

        for conflict in (False, True):
            root = self.release.root / ("conflict" if conflict else "same")
            def concurrent_publish(payload, target):
                shutil.copytree(payload, target)
                if conflict:
                    (target / ".github-asset.json").write_text('{"digest":"different"}', encoding="utf8")
                failure = PermissionError(13, "denied")
                failure.winerror = 5
                raise failure

            with self.subTest(conflict=conflict), patch.object(Path, "rename", concurrent_publish), \
                 patch.object(client, "sleep") as waited:
                if conflict:
                    with self.assertRaisesRegex(client.UpdateError, "SHA-256"):
                        client.install_release(root, self.release.repo, self.release.tag)
                else:
                    self.assertTrue(client.install_release(root, self.release.repo, self.release.tag)["staged"])
                waited.assert_not_called()
