"""Exercise storage requests through the loopback HTTP server with isolated state."""

from functools import partial
from http.client import HTTPConnection
import json
import os
from threading import Event, Thread
import unittest
from unittest.mock import patch

from checks.stage0_runtime import new_state, safe_state
from stage2_web.runs import RunStore
from stage2_web.server import Handler, _AppServer
from stage2_web.storage import StorageSettings


class StorageWeb(unittest.TestCase):
    def setUp(self):
        import shutil
        self.root = safe_state(new_state())
        self.addCleanup(shutil.rmtree, self.root)
        self.state = self.root / "state"
        self.runtime = self.state / "runtime"
        self.runtime.mkdir(parents=True)
        self.settings = StorageSettings(self.runtime, state=self.state)
        self.addCleanup(self.settings.close)
        self.store = RunStore(self.runtime, start=False, layout=self.settings.start())
        self.addCleanup(self.store.close)
        self.server = _AppServer(("127.0.0.1", 0), partial(Handler, store=self.store, storage=self.settings))
        thread = Thread(target=self.server.serve_forever, kwargs={"poll_interval": .01})
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)
        self.origin = f"http://127.0.0.1:{self.server.server_port}"

    def request(self, method="GET", path="/api/storage", body=None, headers=None):
        h = {"Content-Type": "application/json", "Origin": self.origin}
        h.update(headers or {})
        connection = HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        try:
            payload = body if isinstance(body, bytes) else json.dumps(body).encode() if body is not None else None
            connection.request(method, path, body=payload, headers=h)
            response = connection.getresponse()
            return response.status, json.load(response)
        finally:
            connection.close()

    def test_plan_save_and_cancel(self):
        destination = self.root / "generation"
        body = {"generation": str(destination)}
        self.assertEqual(self.request()[1]["locations"]["generation"]["default"], True)
        before = sorted(self.root.rglob("*"))
        code, plan = self.request("POST", "/api/storage/plan", body)
        self.assertEqual(code, 200, plan)
        self.assertTrue(plan["items"][0]["create"])
        self.assertEqual(before, sorted(self.root.rglob("*")))
        code, saved = self.request("POST", body=body)
        self.assertEqual(code, 200, saved)
        self.assertEqual(saved["pending"]["generation"], str(destination))
        self.assertTrue(destination.is_dir())
        self.assertTrue(saved["locations"]["generation"]["default"])
        self.assertEqual(self.request()[1]["pending"], saved["pending"])
        code, cancelled = self.request("POST", "/api/storage/cancel", {})
        self.assertEqual(code, 200)
        self.assertIsNone(cancelled["pending"])
        self.assertTrue(self.store.jobs.is_relative_to(self.runtime))

    def test_origin_host_and_json(self):
        for path in ("/api/storage", "/api/storage/plan", "/api/storage/cancel", "/api/restart"):
            for body, headers, expected in (
                    (b"", {"Origin": ""}, 403), (b"", {"Origin": "https://example.invalid"}, 403),
                    (b"", {"Host": "example.invalid"}, 403), (b"", {"Content-Type": "text/plain"}, 415),
                    ([], {}, 400), (b"{", {}, 400)):
                with self.subTest(path=path, expected=expected, headers=headers):
                    self.assertEqual(self.request("POST", path, body, headers)[0], expected)
        self.assertEqual(self.request("POST", body={"training": 3})[0], 400)
        self.assertEqual(self.request("POST", "/api/storage/cancel", {"bad": 1})[0], 400)
        self.assertEqual(self.request("POST", "/api/restart", {"bad": 1})[0], 400)

    def test_restart_closes_all_managers_even_after_cleanup_error(self):
        from contextlib import ExitStack
        from types import SimpleNamespace
        from stage2_web import server as app
        order = []
        def fail_close():
            order.append("startup")
            raise OSError("cleanup")
        def stop(server):
            server.restarting = True
        runtime = self.root / "restart-cleanup"
        with ExitStack() as mocks:
            def replace(target, **kwargs):
                return mocks.enter_context(patch(target, **kwargs))
            replace("sys.argv", new=["server", "--port", "0", "--data-dir", str(runtime)])
            replace("stage2_web.server.read_cluster_settings", return_value=SimpleNamespace(enabled=True, key_dir=None))
            replace("stage2_web.server.set_layout")
            settings = replace("stage2_web.storage.StorageSettings").return_value
            settings.start.return_value = self.store.layout
            settings.close.side_effect = lambda: order.append("settings")
            startup = replace("stage2_web.cluster.ownership.Startup").return_value
            startup.close.side_effect = fail_close
            replace("stage2_web.cluster.resources.ResourceLedger.from_environment")
            replace("stage2_web.cluster.web.LocalCluster").return_value.close.side_effect = lambda: order.append("cluster")
            replace("stage2_web.server.DailyTleSync").return_value.close.side_effect = lambda: order.append("tle")
            replace("stage2_web.server.RunStore").return_value.close.side_effect = lambda: order.append("store")
            replace("stage2_web.server._AppServer.serve_forever", new=stop)
            self.assertEqual(app.main(), 75)
        self.assertEqual(order, ["tle", "startup", "cluster", "store", "settings"])
        from stage2_web.runs import own_storage
        with own_storage(runtime):
            self.assertTrue((runtime / ".server.lock").is_file())

    def test_restart_modes(self):
        for install, invocation, expected in (("", "", None), ("", "unit", "systemd"), ("test", "unit", "launcher")):
            with patch.dict(os.environ, ORBIT_STUDIO_INSTALL_ROOT=install, INVOCATION_ID=invocation):
                self.assertEqual(self.request()[1]["restart"], expected)
                if expected is None:
                    status, body = self.request("POST", "/api/restart", {})
                    self.assertEqual(status, 409)
                    self.assertIn("다시 시작", body["error"])
        with patch.dict(os.environ, INVOCATION_ID="test"):
            self.assertEqual(self.request("POST", "/api/restart", {})[0], 202)

    def assert_busy(self, label):
        self.assertIn(label, self.request()[1]["busy"])
        for path in ("/api/storage", "/api/restart"):
            status, response = self.request("POST", path, {} if path.endswith("restart") else
                                            {"analysis": str(self.root / "analysis")})
            self.assertEqual(status, 409)
            self.assertIn(label, response["busy"])
        self.assertFalse((self.root / "analysis").exists())

    def test_status_remains_responsive_while_batch_holds_lock(self):
        with self.store.batches.lock:
            status, info = self.request()
            self.assertEqual(status, 200)
            self.assertIn("일괄 생성 상태 확인 중", info["busy"])
        self.assertNotIn("일괄 생성 상태 확인 중", self.request()[1]["busy"])

    def test_submission_before_history_is_published_blocks_restart(self):
        entered, release = Event(), Event()
        def submit(*args):
            entered.set()
            if not release.wait(10):
                raise TimeoutError
            return {"status": "queued"}

        response = []
        with patch("stage2_web.server.submit_generation", side_effect=submit):
            thread = Thread(target=lambda: response.append(self.request("POST", "/api/jobs", {})))
            thread.start()
            try:
                self.assertTrue(entered.wait(5))
                self.assert_busy("생성 작업")
            finally:
                release.set()
                thread.join()
        self.assertEqual(response[0][0], 202)
        self.assertEqual(self.request()[1]["busy"], [])

    def test_local_busy_work(self):
        cases = [(self.store._records, "생성 작업", {"status": "queued"}),
                 (self.store.batches.records, "일괄 생성", {"status": "running"}),
                 (self.store.training.records, "학습 작업", {"status": "running"}),
                 (self.store.training.groups, "학습 그룹", {"jobs": [{"status": "queued"}]})]
        for records, label, record in cases:
            with self.subTest(label=label), patch.dict(records, {"x": record}):
                self.assert_busy(label)
        for obj, attr, value in ((self.store.experiments, "active_id", "x"), (self.server, "filter_requests", 1)):
            with self.subTest(attr=attr), patch.object(obj, attr, value):
                self.assert_busy("필터 분석")

    def test_persisted_network_work(self):
        import sqlite3
        folder = self.runtime / "cluster"
        folder.mkdir(exist_ok=True)
        connection = sqlite3.connect(folder / "agent.sqlite3")
        self.addCleanup(connection.close)
        for table, state, label in (("transfer_requests", "queued", "자료 전송"),
                                    ("execution_inbox", "running", "이 PC가 맡은 원격 작업")):
            with self.subTest(table=table), connection:
                connection.execute(f"CREATE TABLE {table}(state TEXT)")
                connection.execute(f"INSERT INTO {table} VALUES (?)", (state,))
                connection.commit()
                self.assert_busy(label)
                connection.execute(f"DELETE FROM {table}")
        (folder / "cache-cleanup.pending").touch()
        self.assert_busy("캐시 정리")
