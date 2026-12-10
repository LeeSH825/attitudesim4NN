"""Single-mode loopback servers, protection failures and installed state continuity."""
from http.client import HTTPConnection
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import psutil

from checks.stage0_runtime import safe_state
from checks.test_stage1_cluster_e2e import Node, http, wait_for
from checks.test_stage2_inventory_e2e import completed, instrument_node, isolate_caches, support_source
from checks.test_stage4_ownership_e2e import PROCESS_SETUP
from orbit_update import launcher

NETWORK = dict(name="8단계", bind_host="127.0.0.1", advertise_host="127.0.0.1", port=0)


class SingleModeServer(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=safe_state(os.environ["TEMP"]))
        self.addCleanup(temp.cleanup)
        self.node = Node(Path(temp.name), 1, set())
        self.addCleanup(self.node.stop)
        isolate_caches(self.node, support_source())
        self.node.extra_env["ORBIT_STUDIO_CLUSTER_CACHE_DIR"] = str(self.node.cluster / "cache")
        instrument_node(self.node)
        with (self.node.temp / "sitecustomize.py").open("a", encoding="utf8", newline="\n") as stream:
            stream.write('\nif "ORBIT_STUDIO_CLUSTER_MODE" in os.environ: os._exit(74)\n')
            stream.write(PROCESS_SETUP)

    def start(self, outside=False):
        self.node.start(mode=None, direct_python=True, outside_unit=outside)
        return wait_for("큐 시작 판정", lambda: (state if (state := self.node.ok("execution"))["state"]
                                               in ("open", "blocked") else None), 45)

    def local_job(self):
        job = self.node.ok("/api/jobs", {"truth": {"gyro_rate_hz": 10, "mag_rate_hz": 1}, "duration_s": 2, "orbit_source": "elements"})["id"]
        completed(self.node, "/api/jobs/" + job)

    def listen_ports(self):
        pid = int((self.node.root / "server-pid").read_text("ascii"))
        return sorted(c.laddr.port for c in psutil.Process(pid).net_connections(kind="tcp")
                      if c.status == psutil.CONN_LISTEN)

    def test_local_generation_and_ui_listener_only(self):
        node = self.node
        self.assertEqual(self.start()["state"], "open")
        code, public, _ = http(HTTPConnection("127.0.0.1", node.port, timeout=5), "GET", "/api/cluster/status")
        self.assertEqual(code, 200)
        self.assertIs(public["network"], False)
        self.assertIs(public["session"], False)
        self.assertIn("protection_warning", public)
        self.assertFalse({"endpoint", "state_dir", "cache_dir", "key_dir"} & public.keys())
        self.assertEqual(self.listen_ports(), [node.port])
        for action, body in (("shares", None), ("shares", {}), ("jobs", {}),
                             ("jobs/" + "0"*32 + "/result", None), ("jobs/" + "0"*32 + "/result/summary", None)):
            with self.subTest(action=action):
                code, doc = node.raw(action, body)
                self.assertEqual((code, doc.get("reason")), (409, "network_required"))
        self.local_job()
        self.assertEqual(self.listen_ports(), [node.port])

    def test_protection_failure_before_and_after_network(self):
        node = self.node
        marker = node.root / "block-job"
        marker.touch()
        self.assertEqual(self.start(outside=True)["state"], "open")
        self.assertTrue(node.ok("status")["protection_warning"])
        def files():
            return {p: (p.read_bytes(), p.stat().st_mtime_ns) for folder in (node.keys, node.cluster)
                    for p in folder.rglob("*") if p.is_file()}
        before = files()
        for action in ("network", "join", "rejoin"):
            code, doc = node.raw(action, NETWORK if action == "network" else {})
            self.assertEqual((code, doc.get("reason")), (409, "protection_unavailable"))
        self.assertTrue(before == files(), "거부된 요청이 키 또는 저장소를 변경했습니다.")
        self.assertEqual(self.listen_ports(), [node.port])
        self.local_job()
        node.stop()
        marker.unlink()
        self.assertEqual(self.start()["state"], "open")
        self.assertTrue(node.ok("network", NETWORK)["network"])
        node.stop()

        marker.touch()
        starts = node.root / "starts"
        baseline = starts.read_bytes() if starts.exists() else b""
        state = self.start(outside=True)
        self.assertEqual(state["state"], "blocked")
        self.assertIn(state["reason"], ("job_object_unavailable", "service_unit_unavailable"))
        self.assertTrue(node.ok("status")["network"])
        for route in ("/api/jobs", "/api/batches", "/api/stage9/jobs", "/api/stage9/groups", "/api/experiments"):
            code, document = node.raw(route, {})
            self.assertEqual((code, document.get("error")), (503, state["error"]))
        self.assertNotIn("queues_open", state["steps"])
        self.assertEqual(starts.read_bytes() if starts.exists() else b"", baseline)
        pid = int((node.root / "server-pid").read_text("ascii"))
        self.assertEqual(psutil.Process(pid).children(recursive=True), [])

    @unittest.skipUnless(sys.platform == "win32", "Windows 설치 실행기의 기존 상태·키 배치")
    def test_installed_network_ignores_saved_mode_and_reuses_identity(self):
        node = self.node
        node.keys = node.state / "cluster-keys"
        site = node.temp / "sitecustomize.py"
        # Simulate the installed release outside the scratch state tree, as in the stage 1 node.
        setup = site.read_text("utf8").replace('keys != root / "keys"', 'keys != state / "cluster-keys"')
        setup = setup.replace('os.environ["ORBIT_STUDIO_CLUSTER_KEY_DIR"]',
                              'os.environ.get("ORBIT_STUDIO_CLUSTER_KEY_DIR", state / "cluster-keys")')
        setup += '\nos.environ.pop("ORBIT_STUDIO_CLUSTER_KEY_DIR", None)\n'
        setup += 'os.environ["ORBIT_STUDIO_INSTALL_ROOT"] = str(root)\n'
        site.write_text(setup, encoding="utf8", newline="\n")
        settings = node.root / "settings.json"
        with patch.dict(os.environ):
            os.environ.pop("ORBIT_STUDIO_CLUSTER_MODE", None)
            install_env = launcher._app_env(node.root)
            node.extra_env["ORBIT_STUDIO_STATE_DIR"] = install_env["ORBIT_STUDIO_STATE_DIR"]
            self.assertEqual(self.start()["state"], "open")
            initial = node.ok("network", NETWORK)
            cert = node.agent()["certificate"]
            keys = {p.name: p.read_bytes() for p in node.keys.glob("*.pem")}
            self.assertTrue(keys)
            for old in ("off", "on"):
                node.stop()
                previous = ('{ "cluster_mode": "' + old + '" }\n').encode()
                settings.write_bytes(previous)
                stamp = settings.stat().st_mtime_ns
                env = launcher._app_env(node.root)
                self.assertNotIn("ORBIT_STUDIO_CLUSTER_MODE", env)
                node.extra_env["ORBIT_STUDIO_STATE_DIR"] = env["ORBIT_STUDIO_STATE_DIR"]
                self.assertEqual(self.start()["state"], "open")
                current = node.ok("status")
                for key in ("network_id", "node_id"):
                    self.assertEqual(current[key], initial[key])
                self.assertTrue(current["network"])
                self.assertTrue(node.agent()["certificate"] == cert)
                self.assertTrue(keys == {p.name: p.read_bytes() for p in node.keys.glob("*.pem")})
                self.assertEqual((settings.read_bytes(), settings.stat().st_mtime_ns), (previous, stamp))
