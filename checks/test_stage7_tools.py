"""CI ordering, diagnostic redaction and lane accounting."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from checks import stage0_ci, stage7_linux_lane as lane
from checks.stage0_runtime import LANE_ROOT, PROJECT, safe_state, sanitize_diagnostic
from checks.stage7_linux_lane import unittest_result


class ToolContracts(unittest.TestCase):
    def test_linux_workflow_requires_systemd(self):
        source = (PROJECT / ".github/workflows/tests.yml").read_text("utf8")
        with patch.object(Path, "read_text", return_value=source.replace("--require-systemd ", "")):
            with self.assertRaises(AssertionError), redirect_stdout(io.StringIO()):
                stage0_ci.check_workflow()

    def test_hosted_scratch_allows_only_lane_under_worktree(self):
        with tempfile.TemporaryDirectory(dir=os.environ["TEMP"]) as temp, patch.dict(os.environ, {
                "GITHUB_ACTIONS": "true", "RUNNER_ENVIRONMENT": "github-hosted", "RUNNER_TEMP": temp,
                "ORBIT_STUDIO_STATE_DIR": str(Path(temp) / "state"), **dict.fromkeys(("TEMP", "TMP", "TMPDIR"), temp)}):
            self.assertEqual(safe_state(LANE_ROOT / "run"), LANE_ROOT / "run")
            with self.assertRaises(ValueError):
                safe_state(PROJECT / ".tmp" / "outside-lane")

    def test_lane_requires_manager_only_in_strict_mode_and_records_group_output(self):
        # Exercise the CLI, unittest transcript parser and report together.
        with tempfile.TemporaryDirectory(dir=os.environ["TEMP"]) as temp:
            base = Path(temp)
            for option, reason, status in (([], lane.NO_USER_MANAGER, 0),
                                           (["--require-systemd"], lane.NO_USER_MANAGER, 1),
                                           (["--require-systemd"], "Windows Job Object", 0)):
                transcript = (f"test_one (checks.example.C.test_one) ... skipped {reason!r}\n"
                              "Ran 1 test in 0.001s\n\nOK (skipped=1)\n")
                result = SimpleNamespace(returncode=0, stderr=transcript, stdout="stdout marker " + "k" * 43)
                path = base / "report.json"
                with self.subTest(option=option, reason=reason), patch.object(lane, "GROUPS", [
                        ("stage1", "test_example", False)]), patch.object(lane, "LANE_ROOT", base), patch.object(
                        lane, "platform_info", return_value={}), patch.object(
                        lane, "invoke", return_value=result), redirect_stdout(io.StringIO()):
                    self.assertEqual(lane.main(["--set", "ci", "--report", str(path), *option]), status)
                    report = json.loads(path.read_bytes())
                    group, = report["groups"]
                    self.assertEqual((report["passed"], group["ok"], group["returncode"]), (not status, not status, 0))
                    self.assertEqual(group.get("required_systemd_skips", []), ["checks.example.C.test_one"] if status else [])
                    self.assertFalse(Path(group["output"]).is_absolute())
                    log = (PROJECT / group["output"]).read_text("utf8")
                    for marker in ("stdout marker", "test_one", reason):
                        self.assertIn(marker, log)
                    self.assertNotIn("k" * 43, log)

    def test_linux_workflow_rejects_swapped_steps(self):
        source = (PROJECT / ".github/workflows/tests.yml").read_text("utf8")
        windows, linux = source.rsplit("\n  linux:", 1)
        first, second = "checks.stage0_ci workflow", "checks.stage0_ci support-data"
        reordered = linux.replace(first, "PLACEHOLDER").replace(second, first).replace("PLACEHOLDER", second)
        with patch.object(Path, "read_text", return_value=windows + "\n  linux:" + reordered):
            with self.assertRaises(AssertionError), redirect_stdout(io.StringIO()):
                stage0_ci.check_workflow()

    def test_posix_paths_and_identity_are_redacted(self):
        message = '"/home/alice/x" "/tmp/dir/log" "/root/secret" alice@labbox'
        with patch.object(os, "name", "posix"), patch.dict(os.environ, {"USER": "alice", "HOSTNAME": "labbox"}):
            self.assertEqual(sanitize_diagnostic(message), '"<path>" "<path>" "<path>" <local>@<local>')

    def test_lane_counts_skips_and_fails_closed_on_incomplete_transcript(self):
        output = ("test_one (checks.example.C.test_one) ... skipped 'Windows Job Object'\n"
                  "test_two (checks.example.C.test_two) ... FAIL\nFAIL: test_two (checks.example.C.test_two)\n"
                  "Ran 2 tests in 0.1s\n\nFAILED (failures=1, skipped=1)\n")
        info = unittest_result(output)
        self.assertTrue(info["complete"])
        self.assertEqual((info["run"], info["passed"], info["failures"], info["errors"], info["skipped"]),
                         (2, 0, 1, 0, 1))
        self.assertEqual(info["failed_ids"], ["checks.example.C.test_two"])
        self.assertEqual(info["skipped_tests"], [{"id": "checks.example.C.test_one", "reason": "Windows Job Object"}])
        self.assertFalse(unittest_result(output.replace("Windows Job Object", ""))["complete"])
        self.assertFalse(unittest_result(output.split("Ran")[0])["complete"])

    def test_subtest_skips_do_not_subtract_successful_methods(self):
        output = ("test_one (checks.example.C.test_one) ... ok\n"
                  "test_two (checks.example.C.test_two) ... \n"
                  "  test_two (checks.example.C.test_two) (i=1) ... skipped 'missing tool'\n"
                  "  test_two (checks.example.C.test_two) (i=2) ... skipped 'missing tool'\n"
                  "Ran 2 tests in 0.1s\n\nOK (skipped=2)\n")
        info = unittest_result(output)
        self.assertTrue(info["complete"])
        self.assertEqual((info["passed"], info["skipped"]), (1, 2))
        setup_skip = unittest_result("setUpClass (checks.example.C) ... skipped 'missing tool'\n"
                                     "Ran 0 tests in 0.001s\n\nOK (skipped=1)\n")
        self.assertTrue(setup_skip["complete"])
        self.assertEqual(setup_skip["passed"], 0)
