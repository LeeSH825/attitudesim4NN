"""1단계 SQLite, TLS, 로컬 HTTP 및 전용 키 경로의 빠른 대조 시험."""

import ctypes
from functools import partial
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import tempfile
from threading import Lock, RLock, Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from checks.stage0_runtime import safe_state
from checks.stage1_agent_cases import AgentCases
from checks.stage1_coordinator_cases import CoordinatorCases
from stage2_web.cluster import config, keys
from stage2_web.cluster.web import LocalCluster


class LocalSecurityCases(unittest.TestCase):
    def setUp(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        if os.environ.get("ORBIT_STUDIO_CLUSTER_KEY_DIR"):
            safe_state(os.environ["ORBIT_STUDIO_CLUSTER_KEY_DIR"])
        tmp = tempfile.TemporaryDirectory(dir=os.environ["TEMP"])
        self.addCleanup(tmp.cleanup)
        self.root = safe_state(tmp.name)
        self.key_dir = safe_state(self.root / "keys")

    def test_separate_paths(self):
        state = self.root / "state"
        project = self.root / "app"
        store = self.root / "jobs-db"
        with patch.dict(os.environ, {"ORBIT_STUDIO_STATE_DIR": str(state), "ORBIT_STUDIO_CLUSTER_MODE": "on"}), \
             patch.multiple(config, PROJECT_ROOT=project, STATE_ROOT=state, RUNTIME_DIR=state / "runtime"):
            os.environ.pop("ORBIT_STUDIO_CLUSTER_KEY_DIR", None)
            self.assertEqual(config.read_cluster_settings(store).key_dir, state / "cluster-keys")
            for forbidden in (self.root, project, project / "keys", store, store / "keys", state,
                              state / "data" / "keys", state / "runs", state / "runtime"):
                with self.subTest(path=forbidden.name), patch.dict(os.environ, ORBIT_STUDIO_CLUSTER_KEY_DIR=str(forbidden)):
                    with self.assertRaisesRegex(ValueError, "ORBIT_STUDIO_CLUSTER_KEY_DIR"):
                        config.read_cluster_settings(store)
            with patch.object(config, "STATE_ROOT", project), self.assertRaises(ValueError):
                config.read_cluster_settings(store)

    def test_evaluation_reservations_include_sensor_replay(self):
        from stage2_web.cluster.capabilities import _evaluation
        manager = SimpleNamespace(active_id=None, lock=RLock(), sensor_replay_lock=Lock(),
                                  get=lambda _: {"workers": 3, "window_count": 2})
        self.assertEqual(_evaluation(manager), {"used": 0, "reserved": 0})
        child = SimpleNamespace(cmdline=lambda: ["python", "-B", "-m", "stage2_web.experiment_worker"])
        with manager.sensor_replay_lock, patch("psutil.Process") as process, \
                patch("stage2_web.experiment_limits.worker_limits", return_value={"default_workers": 4, "max_workers": 4}):
            process.return_value.children.return_value = [child]
            self.assertEqual(_evaluation(manager), {"used": 1, "reserved": 1})
            manager.active_id = "running"
            self.assertEqual(_evaluation(manager), {"used": 1, "reserved": 3})

    @unittest.skipUnless(os.name == "nt", "Windows DACL 시험")
    def test_private_acl_and_explicit_or_inherited_users_read(self):
        keys.ensure_key_dir(self.key_dir)
        keys.write_secret(self.key_dir / "control", b"control")
        self.assertTrue(keys.read_secret(self.key_dir / "control") == b"control")
        adv, kernel = keys._windows()
        sid = keys._user_sid()
        for inherited in (False, True):
            parent = self.root / ("parent" if inherited else "explicit")
            sd = ctypes.c_void_p()
            sddl = f"D:P(A;OICI;FA;;;{sid})(A;OICI;FR;;;S-1-5-32-545)"
            keys._ok(adv.ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, 1, ctypes.byref(sd), None))
            try:
                attrs = keys.SecurityAttributes(ctypes.sizeof(keys.SecurityAttributes), sd, False)
                keys._ok(kernel.CreateDirectoryW(str(parent), ctypes.byref(attrs)))
            finally:
                kernel.LocalFree(sd)
            target = parent
            if inherited:
                target = parent / "child"
                keys._ok(kernel.CreateDirectoryW(str(target), None))
            with self.subTest(inherited=inherited), self.assertRaisesRegex(ValueError, "S-1-5-32-545"):
                keys.write_secret(target / "blocked", b"control")
            self.assertFalse((target / "blocked").exists())

    def test_web_session_guards_and_idle_expiry(self):
        from stage2_web.server import Handler

        class QuietHandler(Handler):
            def log_message(self, *args):
                pass

        now = [100]
        seen = []
        runtime = SimpleNamespace(start=lambda: None, close=lambda: None,
                                  status=lambda: {"role": "coordinator", "key_dir": str(self.key_dir)},
                                  action=lambda name, body: seen.append(name) or {"ok": True})
        with ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler) as server:
            port = server.server_port
            with patch("stage2_web.cluster.runtime.Runtime", return_value=runtime):
                cluster = LocalCluster(SimpleNamespace(key_dir=self.key_dir), SimpleNamespace(training=None), port)
            cluster.sessions.clock = lambda: now[0]
            server.RequestHandlerClass = partial(QuietHandler, store=None, cluster=cluster)
            thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
            thread.start()
            try:
                origin = f"http://127.0.0.1:{port}"
                def call(method, path, body=None, **headers):
                    connection = HTTPConnection("127.0.0.1", port, timeout=3)
                    try:
                        data = None if body is None else json.dumps(body).encode()
                        connection.request(method, "/api/cluster/" + path, data, headers)
                        response = connection.getresponse()
                        self.assertIsNone(response.getheader("Access-Control-Allow-Origin"))
                        raw = response.read()
                        self.assertFalse(b"PRIVATE KEY" in raw)
                        return response.status, json.loads(raw), response.getheader("Set-Cookie")
                    finally:
                        connection.close()

                code = keys.read_secret(self.key_dir / "operator-login.txt").decode().strip().split("/")[-1]
                headers = {"Content-Type": "application/json", "Origin": origin}
                status, data, cookie = call("POST", "session", {"code": code}, **headers)
                self.assertEqual(status, 200)
                self.assertTrue(all(s in cookie for s in ("HttpOnly", "SameSite=Strict", "Path=/api/cluster")))
                auth = {**headers, "Cookie": cookie.split(";")[0], "X-Orbit-CSRF": data["csrf"]}
                self.assertEqual(call("POST", "session", {"code": code}, **headers)[1]["reason"], "login_invalid")
                self.assertNotIn("key_dir", call("GET", "status")[1])
                self.assertEqual(call("GET", "nodes")[1]["reason"], "operator_session_required")
                self.assertEqual(call("POST", "invite", {}, **auth)[0], 200)
                browser = {"Cookie": auth["Cookie"]}
                denied, document, _ = call("GET", "session")
                self.assertEqual((denied, document.get("reason")), (401, "operator_session_required"))
                for cross in ({"Sec-Fetch-Site": "cross-site"}, {"Origin": "http://localhost:1"}):
                    denied, document, _ = call("GET", "session", **browser, **cross)
                    self.assertEqual((denied, document.get("reason")), (403, "origin_rejected"))
                    self.assertNotIn("csrf", document)
                recovered = []
                for extra in ({}, {"Sec-Fetch-Site": "same-origin", "Origin": origin}):
                    ok, document, _ = call("GET", "session", **browser, **extra)
                    self.assertEqual(ok, 200)
                    recovered.append(document["csrf"])
                self.assertTrue(recovered[0] == recovered[1] == auth["X-Orbit-CSRF"])
                for token in recovered:
                    restored = {**headers, **browser, "X-Orbit-CSRF": token}
                    self.assertEqual(call("POST", "invite", {}, **restored)[0], 200)
                for key, value, reason in (
                    ("Cookie", None, "operator_session_required"), ("X-Orbit-CSRF", None, "csrf_failed"),
                    ("X-Orbit-CSRF", "incorrect", "csrf_failed"), ("Origin", None, "origin_rejected"),
                    ("Origin", "http://localhost:1", "origin_rejected"),
                    ("Sec-Fetch-Site", "cross-site", "origin_rejected"),
                    ("Content-Type", "text/plain", "invalid_request"),
                ):
                    changed = dict(auth)
                    if value is None:
                        del changed[key]
                    else:
                        changed[key] = value
                    with self.subTest(header=key, reason=reason):
                        self.assertEqual(call("POST", "invite", {}, **changed)[1].get("reason"), reason)
                self.assertEqual(seen, ["invite"] * 3)
                now[0] += 12 * 3600
                expired, document, _ = call("GET", "session", **browser)
                self.assertEqual((expired, document.get("reason")), (401, "operator_session_required"))
                self.assertEqual(call("GET", "nodes", **auth)[1]["reason"], "operator_session_required")
            finally:
                server.shutdown()
                thread.join()
                cluster.close()


if __name__ == "__main__":
    unittest.main()
