"""Exercise the actual form module without starting Chromium or importing the app."""
import shutil
import subprocess
import sys
import unittest

from checks.stage0_runtime import PROJECT
from checks.stage6_test_paths import check_paths


class Placement(unittest.TestCase):
    def run_case(self, name):
        check_paths()
        node = shutil.which("node") or shutil.which("nodejs")
        if not node:
            if sys.platform == "linux":
                self.skipTest("JavaScript 배치 시험에 필요한 Node.js가 PATH에 없습니다.")
            from checks.browser_env import browser_python
            browser = browser_python()
            command = [str(browser), "-B", "-c", (
                "from pathlib import Path; from importlib.util import find_spec; "
                "from os import name; print(Path(find_spec('playwright').origin).parent / 'driver' / "
                "('node.exe' if name == 'nt' else 'node'))")]
            node = subprocess.check_output(command, cwd=PROJECT, text=True).strip()
        case = (PROJECT / "checks/stage6_placement_cases.js").read_text(encoding="utf-8")
        view = "cluster-results.js" if name in ("open-result", "result-variants") else "cluster-placement.js"
        module = "\n".join((PROJECT / "stage2_web/static" / file).read_text(encoding="utf-8")
                            for file in ("stage9-training.js", view))
        source = case.replace("/* Load the placement module here. */", module)
        completed = subprocess.run([node, "--input-type=commonjs", "-", name], input=source,
                                   capture_output=True, cwd=PROJECT, text=True, encoding="utf-8")
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_off_preserves_original_requests_and_form(self):
        self.run_case("off")

    def test_busy_offline_and_resource_wait_can_confirm_and_submit(self):
        self.run_case("queue")

    def test_busy_local_target_accepts_remote_training_input(self):
        self.run_case("local-input")

    def test_drain_incompatible_and_conflicted_targets_cannot_submit(self):
        self.run_case("blocked")

    def test_open_result_survives_supply_refresh_for_the_same_asset(self):
        self.run_case("open-result")

    def test_result_rows_name_each_film_variant(self):
        self.run_case("result-variants")

    def test_local_default_after_reopen(self):
        self.run_case("default")

    def test_download_bytes_include_distinct_dependencies_and_confirmed_copies(self):
        self.run_case("bytes")

    def test_training_requires_test_capability_and_exact_paired_windows(self):
        self.run_case("source-test-windows")
