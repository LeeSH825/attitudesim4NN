"""분산 설정과 패키지 import가 로컬 저장소·리스너보다 먼저 처리되는지 검증한다."""

from dataclasses import FrozenInstanceError
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from textwrap import dedent
import unittest
from unittest.mock import patch

from checks.stage0_runtime import PROJECT, safe_state
from stage2_web.cluster.config import ClusterSettings, read_cluster_settings


class ClusterTest(unittest.TestCase):
    def test_cluster_mode_values(self):
        with patch.dict(os.environ):
            os.environ.pop("ORBIT_STUDIO_CLUSTER_MODE", None)
            self.assertEqual(read_cluster_settings(), ClusterSettings(enabled=False))
            for value in ("", "off", "on"):
                os.environ["ORBIT_STUDIO_CLUSTER_MODE"] = value
                self.assertIs(read_cluster_settings().enabled, value == "on")
            for value in ("1", "ON", " off"):
                os.environ["ORBIT_STUDIO_CLUSTER_MODE"] = value
                with self.assertRaisesRegex(ValueError, "ORBIT_STUDIO_CLUSTER_MODE"):
                    read_cluster_settings()
            with self.assertRaises(FrozenInstanceError):
                ClusterSettings().enabled = True

    def child(self, script, mode="off"):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        with TemporaryDirectory(dir=os.environ["TEMP"]) as parent:
            state = safe_state(Path(parent) / "state")
            env = {**os.environ, "ORBIT_STUDIO_STATE_DIR": str(state),
                   "ORBIT_STUDIO_CLUSTER_MODE": mode, "PYTHONUTF8": "1"}
            result = subprocess.run([sys.executable, "-B", "-c", dedent(script)], cwd=PROJECT,
                                    env=env, capture_output=True, encoding="utf-8", timeout=45)
            runtime = state / "runtime"
            for path in (runtime, runtime / ".server.lock", runtime / "jobs"):
                self.assertFalse(path.exists(), path.name)
            return result

    def test_startup_rejects_mode_before_storage_or_port(self):
        script = """
            import os, sys
            from pathlib import Path
            os.environ["ORBIT_STUDIO_CLUSTER_KEY_DIR"] = str(Path.cwd() / "unsafe-keys")
            def guard(event, args):
                if event == "socket.__new__":
                    raise AssertionError("설정 검사 전에 소켓을 열었습니다.")
            sys.addaudithook(guard)
            from stage2_web.server import main
            main()
        """
        for value, message in (("on", "ORBIT_STUDIO_CLUSTER_KEY_DIR"),
                               ("invalid", "ORBIT_STUDIO_CLUSTER_MODE")):
            with self.subTest(value=value):
                result = self.child(script, value)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(message, result.stderr)

    def test_skeleton_import_has_no_side_effects(self):
        result = self.child("""
            import importlib, os, pkgutil, sys, threading
            before = threading.enumerate()
            def guard(event, args):
                if event in {"os.mkdir", "socket.__new__"} or (
                    event == "open" and args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT)
                ):
                    raise AssertionError(event)
            sys.addaudithook(guard)
            import stage2_web.cluster
            for module in pkgutil.walk_packages(stage2_web.cluster.__path__, "stage2_web.cluster."):
                importlib.import_module(module.name)
            for name in ("artifacts", "artifact_scanners", "inventory", "catalog", "provider",
                         "cache", "cache_validation", "transfer", "grants", "jobs", "execution",
                         "executors", "submitter", "ownership", "job_object", "training_spec", "training_exec", "resources",
                         "backup", "restore", "recovery", "operations", "preflight", "result_schema", "result_views", "training_curve"):
                assert "stage2_web.cluster." + name in sys.modules
            assert threading.enumerate() == before
            assert {"torch", "Basilisk"}.isdisjoint(sys.modules)
        """)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_unsafe_state_rejected_before_open(self):
        for path in (PROJECT, PROJECT / "data", PROJECT / "runs", PROJECT / "stage2_web/runtime"):
            with self.subTest(path=path.name), self.assertRaises(ValueError):
                safe_state(path)
