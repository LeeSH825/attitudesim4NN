"""Exercise the two-machine driver without opening a socket or invoking a remote shell."""
import argparse
from base64 import b64encode
from email.message import Message
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from checks import stage7_two_machine as driver


UNIT = "orbit-studio-node.service"
GROUP = "/user.slice/user-1000.slice/user@1000.service/app.slice/" + UNIT
LOCAL_ID = "a" * 32
NODE = "00000000-1111-2222-3333-444444444444"


def args(**overrides):
    return SimpleNamespace(**dict(dict(remote_shell=driver.shell_args('["ssh", "test-node"]'),
                                       remote_root="~/orbit_studio_node", run_label="trial-1",
                                       remote_unit=UNIT, remote_ui_port=15013), **overrides))


class TwoMachineTests(unittest.TestCase):

    def test_cgroup_is_private_in_ui_and_observed_through_systemctl(self):
        remote = driver.Remote(args())
        ui = driver.RemoteUI(15013, remote, set())
        job = dict(ok=True, mechanism="systemd_user_service", unit=UNIT, kill_mode="control-group",
                   control_group="비공개", main_pid=120)
        with patch.object(ui, "ok", return_value=dict(state="open", job_object=job)):
            unit = ui.protection()
            self.assertNotIn("control_group", unit)
            job["control_group"] = GROUP
            with self.assertRaises(driver.RoundError):
                ui.protection()
        with patch.object(remote, "call", return_value=f"MainPID=120\nControlGroup={GROUP}\n") as shell:
            self.assertEqual(driver.service_properties(remote, unit)["ControlGroup"], GROUP)
            self.assertIn("-p ControlGroup", shell.call_args.args[0])
            with self.assertRaises(driver.RoundError):
                driver.service_properties(remote, dict(unit, main_pid=121))

    def test_old_invocation_can_be_proven_gone_after_immediate_restart(self):
        remote = Mock()
        invocation = "0" * 32
        props = dict(ActiveState="active", MainPID="220", ControlGroup=GROUP, InvocationID="2" * 32)
        old = {120: ("Mon Nov 30 23:58:59 2026", "old server"), 121: ("Mon Nov 30 23:59:00 2026", "old worker")}
        main = ("Tue Dec 1 00:00:01 2026", "new server")
        child = ("Tue Dec 1 00:00:02 2026", "new child")
        remaining = {220: main, 221: child}
        def observe(global_old, members, first=props, second=props):
            remote.processes.side_effect = [global_old, members]
            remote.properties.side_effect = [first, second]
            return driver.departure_evidence(remote, GROUP, old, invocation, "/state/runtime/stage9/" + LOCAL_ID)

        self.assertEqual(observe({}, {}), "empty_cgroup")
        self.assertEqual(observe({}, remaining), "new_invocation")
        self.assertIsNone(observe({121: old[121]}, remaining))
        self.assertIsNone(observe({}, remaining, dict(props, InvocationID=invocation)))
        self.assertIsNone(observe({}, remaining, second=dict(props, MainPID="222")))
        self.assertIsNone(observe({}, {220: main, 221: old[121]}))
        self.assertIsNone(observe({}, {220: main, 221: (main[0], "unknown process")}))
        self.assertIsNone(observe({}, {220: old[120]}))

    def test_report_audit_captures_remote_proof_and_received_grant(self):
        from checks.stage4_privacy import AuditedNode
        from checks.stage5_privacy import PROOFS, credential_digests, inspect_credentials
        from stage2_web.cluster import pki, provider

        signature = b64encode(b"s" * 70).decode("ascii")
        grant = "g" * 120
        headers = Message()
        headers["X-Orbit-Grant"] = grant
        headers["X-Orbit-Grant-Signature"] = signature
        with tempfile.TemporaryDirectory(dir=driver.preflight()) as path:
            root = Path(path)
            node = SimpleNamespace(temp=root / "temp", number=1)
            node.temp.mkdir()
            with patch("checks.stage5_privacy.observe_enrollment"), patch.object(pki, "verify_challenge", return_value=True), \
                 patch.object(provider._Handler, "_serve", return_value="ok"):
                driver.observe_incoming_credentials(root)
                self.assertTrue(pki.verify_challenge(None, "id", "challenge", signature))
                self.assertEqual(provider._Handler._serve(SimpleNamespace(headers=headers), "asset", 0), "ok")
            hashes = (node.temp / "secret-digests").read_text("ascii").splitlines()
            evidence = (node.temp / PROOFS).read_bytes()
            self.assertFalse(signature.encode() in evidence or any(grant in h or signature in h for h in hashes))
            with self.assertRaises(AssertionError):
                inspect_credentials(signature.encode(), credential_digests([node]), "시험 보고서")
            with self.assertRaises(AssertionError):
                AuditedNode.inspect(node, grant.encode(), set(), "시험 보고서", hashes)

    def test_remote_shell_stdin_and_pid_are_bound_to_the_started_unit(self):
        remote = driver.Remote(args())
        props = dict(main_pid=110, unit=UNIT)
        invocation = "3" * 32
        with patch.object(driver.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout=b"")) as run:
            remote.kill_main(props, invocation)
            (command,), kwargs = run.call_args
            self.assertEqual(command, ["ssh", "test-node", "bash", "-s"])
            script = kwargs["input"]
            self.assertNotIn(b"\r", script)
            for check in (b'-p InvocationID --value', b'-p MainPID --value'):
                self.assertLess(script.index(check), script.index(b"kill -9 110"))
            self.assertEqual(kwargs["stderr"], driver.subprocess.PIPE)
            self.assertEqual(kwargs["stdout"], driver.subprocess.PIPE)
            for pid in [0, 1, -1, "110"]:
                with self.subTest(pid=pid), self.assertRaises(driver.RoundError):
                    remote.kill_main(dict(main_pid=pid, unit=UNIT), invocation)
            self.assertEqual(run.call_count, 1)

    def test_prepare_rejects_active_unit_and_existing_round_before_writes(self):
        remote = driver.Remote(args())
        with patch.object(remote, "call", return_value="/home/test/orbit_studio_node/runs/trial-1") as call:
            remote.prepare()
        script = call.call_args.args[0]
        write = script.index('> "$root/node.env"')
        self.assertLess(script.index('== inactive'), write)
        for name in ("state", "keys"):
            self.assertLess(script.index(f'! -e "$run/{name}"'), write)
            self.assertLess(script.index(f'! -L "$run/{name}"'), write)
        self.assertIn('! -e "$run" || -d "$run"', script)
        self.assertLess(script.index('done < "$root/node.env"'), write)
        self.assertIn('lines+=("$line")', script)
        for fields in [dict(run_label="../old"), dict(remote_root="/tmp/../../root"),
                       dict(remote_root="~/$HOME"), dict(remote_unit="ssh.service")]:
            with self.subTest(fields=fields), self.assertRaises(driver.RoundError):
                driver.Remote(args(**fields))
        for value in ['{}', '[""]', '["ssh", null]']:
            with self.assertRaises(argparse.ArgumentTypeError):
                driver.shell_args(value)

    def test_forwarded_ui_uses_the_remote_loopback_host_and_origin(self):
        ui = driver.RemoteUI(15013, Mock(), set())
        ui.authority = "127.0.0.1:15012"
        with patch.object(driver, "http", return_value=(200, {}, "")) as http:
            self.assertEqual(ui.raw("status"), (200, {}))
        conn, method, path, data, headers = http.call_args.args
        self.assertEqual((conn.host, conn.port), ("127.0.0.1", 15013))
        self.assertEqual((headers["Host"], headers["Origin"]), (ui.authority, "http://" + ui.authority))
        self.assertEqual((method, path, data), ("GET", "/api/cluster/status", None))

    def test_approve_checks_fingerprint_from_both_nodes(self):
        first, ui = Mock(), Mock()
        eid = "e" * 43
        first.invite.return_value = dict(invite_code="mock-invitation")
        keys = {"enrollment_id": eid, "public_key_sha256": "a" * 64}
        info = dict(endpoint="node:8443", ca_fingerprint="3" * 64)
        first.ok.return_value = dict(enrollments=[keys])
        ui.ok.side_effect = [keys, dict(public_key_sha256="b" * 64)]
        with self.assertRaises(driver.RoundError):
            driver.apply_permissions(first, ui, info)
        first.ok.assert_called_once_with("enrollments")
        ui.ok.side_effect = [keys, keys, dict(node_id=NODE)]
        self.assertEqual(driver.apply_permissions(first, ui, info), NODE)
        first.ok.assert_called_with("approve", dict(enrollment_id=eid, permissions=["read", "serve", "execute"]))

    def test_process_observation_requires_exact_worker_directory(self):
        path = "/home/test/orbit_studio_node/runs/trial-1/state/runtime/stage9/" + LOCAL_ID
        command = "/venv/bin/python -B -m stage2_web.stage9_worker " + path
        ps = "\n".join(f" {pid} Mon Nov 30 10:11:12 2026 {cmd}" for pid, cmd in
                       [(121, command), (122, command + "a"), (123, command.replace("/trial-1/", "/trial-2/"))])
        rows = driver.parse_processes(ps)
        self.assertEqual(driver.worker_pids(rows, path), {121})
        self.assertEqual(rows[121][0], "Mon Nov 30 10:11:12 2026")

    def test_recovery_requires_one_same_attempt_and_one_interrupted_local_record(self):
        before = dict(local_id=LOCAL_ID, attempt_id="c" * 32, fence=3)
        jid = "b" * 32
        attempt = dict(before, reason="training_failed")
        job = dict(job_id=jid, status="failed", attempts=[attempt])
        record = dict(cluster={"job_id": jid}, id=LOCAL_ID, status="failed", error="서버가 학습 중 종료되었습니다.")
        driver.matches_recovery(before, job, [record])
        for changed in [dict(fence=4), dict(attempt_id="d" * 32), dict(local_id="e" * 32),
                        dict(reason="local_storage_error")]:
            with self.subTest(changed=changed), self.assertRaises(driver.RoundError):
                driver.matches_recovery(before, dict(job, attempts=[dict(attempt, **changed)]), [record])
        for bad_job, bad_rows in [(dict(job, attempts=[attempt, attempt]), [record]), (job, [record, record]),
                                  (job, [dict(record, error="다른 오류")])]:
            with self.assertRaises(driver.RoundError):
                driver.matches_recovery(before, bad_job, bad_rows)

    def test_login_code_in_report_is_rejected_before_save(self):
        credentials = {"example-login-kept-in-memory"}
        for private in [dict(note=next(iter(credentials))), dict(signature="x"), dict(note="PRIVATE KEY-----")]:
            with self.subTest(field=next(iter(private))), self.assertRaises(driver.PrivateDiagnostics):
                driver.audit_report([], {"steps": [private]}, credentials)
        # Exercise the actual save boundary even if the round ends before the local coordinator starts.
        params = args(report=Path(".tmp/unused-stage7-report.json"), run_label=next(iter(credentials)))
        with patch.object(driver.Remote, "prepare"), patch.object(driver.Remote, "control"), \
             patch.object(driver.RemoteUI, "login", autospec=True, side_effect=lambda ui: ui.credentials.update(credentials)), \
             patch.object(driver.RemoteUI, "protection", side_effect=driver.RoundError("시험 중단")), \
             patch.object(driver, "write_report") as write:
            with self.assertRaises(driver.PrivateDiagnostics):
                driver.run(params)
            write.assert_not_called()

    def test_remote_failures_do_not_include_subprocess_credentials(self):
        secret = b"example-secret-only-in-pipe"
        remote = driver.Remote(args())
        with patch.object(driver.subprocess, "run", return_value=SimpleNamespace(returncode=1, stdout=secret,
                                                                                  stderr=secret)):
            with self.assertRaises(driver.RoundError) as error:
                remote.login_link()
        self.assertNotIn(secret.decode(), str(error.exception))


    def test_model_sha_is_checked_against_remote_file_for_all_three_children(self):
        first, remote, net = Mock(), Mock(), Mock()
        net.ids = {2: NODE}
        local = "a" * 32
        digest = driver.sha256(b"model").hexdigest()
        children = [dict(local_id=c * 32, method=m, checkpoint_sha256=digest, result_asset_id="2" * 64)
                    for c, m in zip("234", ["c2", "c4", "c5"])]
        job = dict(job_id="b" * 32, request_id="c" * 32, kind="train_group", status="succeeded",
                   attempts=[dict(attempt_id="d" * 32, local_id=local, fence=1)],
                   result=dict(node_id=NODE, local_id=local, children=children))
        def read(node, path, timeout):
            if path.endswith("/curve"):
                return {"pretrain": [1]}
            if path.endswith("/model"):
                return b"model"
            cfg = {"code_sha256": driver.CODE_SHA256}
            if children[0]["local_id"] not in path:
                cfg["sensor_nn"] = True
            return {"config": cfg}
        with patch.object(driver, "submit", return_value=job["job_id"]), \
             patch.object(driver, "terminal", return_value=job), patch.object(driver, "read_part", side_effect=read):
            remote.original_sha.return_value = digest
            result = driver.train(first, remote, net, "1" * 64, "train_group")
            self.assertEqual([r["method"] for r in result["models"]], ["c2", "c4", "c5"])
            self.assertEqual([c.args[1] for c in remote.original_sha.call_args_list],
                             ["pretrain_selected.pt", "best.pt", "best.pt"])
            remote.original_sha.return_value = "0" * 64
            with self.assertRaises(driver.RoundError):
                driver.train(first, remote, net, "1" * 64, "train_group")

    def test_transfer_counts_only_the_input_bytes_from_the_designated_peer(self):
        first, ui = Mock(), Mock()
        aid = "a" * 64
        net = SimpleNamespace(ids={1: "first", 2: NODE})
        metric = dict(asset_id=aid, direction="sent", kind="payload", peer_node_id=NODE, bytes=211)
        first.ok.return_value = dict(metrics=[metric, dict(metric, kind="view"), dict(metric, asset_id="b" * 64)])
        ui.ok.return_value = dict(metrics=[dict(metric, direction="received", peer_node_id="first")],
                                  transfers=[dict(asset_id=aid, state="verified", received_bytes=211)],
                                  requests=[dict(asset_id=aid, state="verified", request_id="r")])
        observed = driver.transfer_evidence(first, ui, net, aid)
        self.assertEqual((observed["sent_bytes"], observed["received_bytes"], observed["requests"]), (211, 211, ["r"]))


    def test_group_reuses_verified_input_without_additional_payload(self):
        first, ui = Mock(), Mock()
        aid = "a" * 64
        net = SimpleNamespace(ids={1: "first", 2: NODE})
        sent = dict(asset_id=aid, direction="sent", kind="payload", peer_node_id=NODE, bytes=211)
        received = dict(sent, direction="received", peer_node_id="first")
        first.ok.return_value = dict(metrics=[sent])
        ui.ok.return_value = dict(metrics=[received], transfers=[dict(asset_id=aid, state="local", received_bytes=211)],
                                  requests=[dict(asset_id=aid, state="verified", request_id="first-request"),
                                            dict(asset_id=aid, state="local", request_id="second-request")])
        previous = dict(sent_bytes=211, received_bytes=211, requests=["first-request"])
        observed = driver.transfer_evidence(first, ui, net, aid, previous)
        self.assertEqual((observed["state"], observed["new_requests"]), ("local", ["second-request"]))
        self.assertEqual((observed["additional_sent_bytes"], observed["additional_received_bytes"]), (0, 0))
        sent["bytes"] = received["bytes"] = 422
        with self.assertRaises(driver.RoundError):
            driver.transfer_evidence(first, ui, net, aid, previous)
