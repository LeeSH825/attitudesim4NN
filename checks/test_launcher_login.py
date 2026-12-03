"""실행기가 앱을 운영자 로그인 상태로 여는지, 이미 실행 중이면 그 앱을 여는지 확인한다."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from configparser import ConfigParser
import io
import json
import os
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

from checks.stage0_runtime import PROJECT, safe_state
from checks.stage6_test_paths import check_paths
from orbit_update import deployment, launcher


def _reply(payload):
    response = MagicMock()
    response.__enter__.return_value.status = 200
    response.__enter__.return_value.read.return_value = json.dumps(payload).encode()
    return response


class LauncherLoginTest(unittest.TestCase):
    def setUp(self):
        # CI and the Linux lane run every test with the node network off and their own key folders.
        # The launcher passes its environment on, so this test starts from an installed app's environment.
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        for name in ("ORBIT_STUDIO_CLUSTER_MODE", "ORBIT_STUDIO_CLUSTER_KEY_DIR"):
            os.environ.pop(name, None)
        self.temp = TemporaryDirectory(dir=check_paths())
        self.addCleanup(self.temp.cleanup)
        self.root = safe_state(self.temp.name)
        self.code = "Ab_-" * 10 + "xyz"
        self.link = "http://127.0.0.1:49124/#cluster/login/" + self.code
        keys = self.root / "state" / "cluster-keys"
        keys.mkdir(parents=True)
        (keys / "operator-login.txt").write_text(self.link + "\n", encoding="ascii")

    def test_home_login_keeps_the_code_and_moves_to_the_start_page(self):
        self.assertEqual(deployment.home_login(self.link), "http://127.0.0.1:49124/#login/" + self.code)
        env = launcher._app_env(self.root)
        self.assertEqual(deployment.login_url(self.root, 49124, None, env), self.link)
        self.assertIsNone(deployment.login_url(self.root, 49125, None, env))
        (self.root / "state" / "cluster-keys" / "operator-login.txt").write_text(self.link + "!\n", encoding="ascii")
        self.assertIsNone(deployment.login_url(self.root, 49124, None, env))

    def run_second_start(self, server_replies):
        with ExitStack() as stack:
            stack.enter_context(launcher._session(self.root))  # 첫 실행이 잡고 있는 잠금
            stack.enter_context(patch.object(sys, "argv", ["start", "--port", "49124"]))
            stack.enter_context(patch.object(launcher, "configure_output"))
            opener = stack.enter_context(patch.object(launcher, "build_opener")).return_value
            opener.open.side_effect = server_replies
            opened = stack.enter_context(patch.object(launcher.webbrowser, "open"))
            started = stack.enter_context(patch.object(launcher.subprocess, "Popen"))
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = launcher.main(self.root)
            started.assert_not_called()
            return code, opened, out.getvalue(), err.getvalue()

    def test_second_start_opens_the_running_app_logged_in(self):
        for role, target in (("unconfigured", "http://127.0.0.1:49124/#login/" + self.code),
                             ("coordinator", self.link)):
            with self.subTest(role=role):
                code, opened, out, err = self.run_second_start(
                    [_reply({}), _reply({"enabled": True, "role": role, "session": False})])
                self.assertEqual(code, 0)
                opened.assert_called_once_with(target)
                self.assertEqual(out.strip(), "이미 실행 중인 Orbit Studio를 엽니다.")
                self.assertNotIn(self.code, out + err)

    def test_second_start_without_a_running_app_keeps_the_error(self):
        code, opened, out, err = self.run_second_start(OSError("connection refused"))
        self.assertEqual(code, 1)
        opened.assert_not_called()
        self.assertIn("이미 Orbit Studio가 실행 중이거나 설치 중입니다.", err)

    def test_second_start_with_network_off_opens_the_start_page(self):
        code, opened, _, _ = self.run_second_start([_reply({}), _reply({"enabled": False})])
        self.assertEqual(code, 0)
        opened.assert_called_once_with("http://127.0.0.1:49124/")

    def test_second_start_with_a_non_http_program_on_the_port_keeps_the_error(self):
        from http.client import BadStatusLine

        code, opened, out, err = self.run_second_start(BadStatusLine("garbage"))
        self.assertEqual(code, 1)
        opened.assert_not_called()
        self.assertIn("이미 Orbit Studio가 실행 중이거나 설치 중입니다.", err)
        self.assertNotIn("Traceback", err)

    def test_scheduled_sync_without_a_console_opens_no_window(self):
        (self.root / "current.json").write_text(json.dumps({"tag": "v1.1.1"}), encoding="utf-8")
        for stdout, flags in ((None, getattr(launcher.subprocess, "CREATE_NO_WINDOW", 0) if launcher.os.name == "nt" else 0),
                              (io.StringIO(), 0)):
            with self.subTest(console=stdout is not None), ExitStack() as stack:
                stack.enter_context(patch.object(sys, "argv", ["start", "--sync-tle"]))
                stack.enter_context(patch.object(launcher, "configure_output"))
                stack.enter_context(patch.object(launcher, "_version_dir", return_value=self.root))
                stack.enter_context(patch.object(launcher, "_environment", return_value=self.root / "python.exe"))
                run = stack.enter_context(patch.object(launcher.subprocess, "run"))
                run.return_value.returncode = 0
                stack.enter_context(patch.object(sys, "stdout", stdout))
                self.assertEqual(launcher.main(self.root), 0)
                self.assertEqual(run.call_args.kwargs["creationflags"], flags)

    def test_slow_server_opens_after_original_deadline(self):
        env = launcher._app_env(self.root)
        proc = MagicMock()
        proc.poll.return_value = None
        opener = MagicMock()
        opener.open.side_effect = [OSError()] * 125 + [_reply({}), _reply({"enabled": True, "role": "agent"})]
        with patch.object(launcher, "build_opener", return_value=opener), patch.object(launcher.time, "sleep") as wait, \
                patch.object(launcher.webbrowser, "open") as opened:
            launcher._open_when_ready(proc, 49124, self.root, 0, env)
            self.assertEqual(wait.call_count, 125)
            self.assertTrue(opened.call_count == 1 and opened.call_args.args[0] == self.link)

    def test_browser_wait_reports_early_exit(self):
        proc = MagicMock()
        proc.poll.return_value = 1
        out = io.StringIO()
        with redirect_stdout(out), patch.object(launcher.webbrowser, "open") as opened:
            launcher._open_when_ready(proc, 49124, self.root, 0, launcher._app_env(self.root))
        self.assertIn("서버가 브라우저를 열기 전에 종료되었습니다.", out.getvalue())
        opened.assert_not_called()

    def test_restart_limit_and_reset_after_long_run(self):
        for elapsed, count in (([0] * 6, 6), ([0] * 5 + [61] + [0] * 5, 11)):
            with self.subTest(count=count), ExitStack() as stack:
                stack.enter_context(patch.object(sys, "argv", ["start", "--no-browser", "--port", "0"]))
                stack.enter_context(patch.object(launcher, "configure_output"))
                pending = stack.enter_context(patch.object(launcher, "_apply_pending"))
                stack.enter_context(patch.object(launcher, "_version_dir", return_value=self.root))
                stack.enter_context(patch.object(launcher, "_environment", return_value=sys.executable))
                proc = stack.enter_context(patch.object(launcher.subprocess, "Popen")).return_value.__enter__.return_value
                proc.wait.return_value = 75
                times = [value for duration in elapsed for value in (0, duration)]
                stack.enter_context(patch.object(launcher.time, "monotonic", side_effect=times))
                with redirect_stderr(io.StringIO()) as err:
                    self.assertEqual(launcher.main(self.root), 75)
                self.assertEqual(pending.call_count, count)
                self.assertIn("다섯 번", err.getvalue())

    def test_linux_service_restarts_exit_75(self):
        unit = ConfigParser(interpolation=None)
        unit.read(PROJECT / "scripts/linux/orbit-studio-node.service", encoding="utf-8")
        service = unit["Service"]
        self.assertEqual(service["Restart"], "on-failure")
        self.assertNotIn("RestartPreventExitStatus", service)
        self.assertNotIn("SuccessExitStatus", service)
        self.assertTrue(service["ExecStart"].endswith("/scripts/linux/orbit-studio-node.sh"))
        script = (PROJECT / "scripts/linux/orbit-studio-node.sh").read_text(encoding="utf-8")
        self.assertRegex(script, r'(?m)^exec [^\n]+ -m stage2_web\.server\b')


class AppServerPortTest(unittest.TestCase):
    def test_a_second_listener_cannot_share_the_app_port(self):
        import os
        import socket
        from stage2_web.server import _AppServer

        self.assertEqual(_AppServer.allow_reuse_address, os.name != "nt")
        if os.name != "nt":
            self.skipTest("Windows에서만 SO_REUSEADDR로 같은 포트를 함께 열 수 있다.")
        squatter = socket.socket()
        self.addCleanup(squatter.close)
        squatter.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        squatter.bind(("127.0.0.1", 0))
        squatter.listen()
        with self.assertRaises(OSError):
            _AppServer(("127.0.0.1", squatter.getsockname()[1]), object).server_close()


if __name__ == "__main__":
    unittest.main()
