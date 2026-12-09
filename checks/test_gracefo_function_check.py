"""CI 밖에서 짧은 GF1·GF2 자료로 실제 웹 작업 흐름과 감시기의 양성 대조를 시험한다."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from checks.gracefo_function_check import PROJECT, environment, run, safe_work, summarize_audit
from checks.gracefo_function_fixture import make_sources


class FunctionCheck(unittest.TestCase):
    def test_complete_http_flow(self):
        with TemporaryDirectory(dir=PROJECT / ".tmp") as tmp:
            root = Path(tmp)
            sources = make_sources(root / "inputs")
            report = run(*sources, root / "check", threads=1, port=0)
            self.assertTrue(report["passed"])
            self.assertGreaterEqual(len(report["audit"]["preparation_opens"]), 4)
            self.assertEqual(report["audit"]["forbidden_count"], 0)
            self.assertTrue(Path(report["paired_csv"]).is_file())
            training = [r for r in report["run_steps"] if "checkpoint" in r and "compared_to" not in r]
            expected_names = {f"{kind} {method} 학습" for kind in ("실측", "합성") for method in ("C2", "C3", "C4")}
            self.assertEqual({row["name"] for row in training}, expected_names)
            valid = json.loads((sources[0] / "split_lock.json").read_bytes())["valid"]
            for row in training:
                self.assertEqual(row["model_selection_val_windows"], len(valid))
                self.assertEqual(row["fixed_val_ids"], valid)
                if row["request"]["mode"] != "raw":
                    self.assertEqual((row["request"]["mag_nn"], row["mag_nn"]), ("legacy", "legacy"))
                if row["request"]["mode"] != "sensor":
                    self.assertEqual(row["model_selection_val_ids"], valid)
            evaluations = [r for r in report["run_steps"] if "result_path" in r]
            self.assertEqual(len(evaluations), len(expected_names) + 1)  # 같은 모델의 VALID 강제 재계산 포함
            self.assertTrue(all(r["val_ids"] == valid for r in evaluations))

    def test_monitor_blocks_an_unrelated_child_read(self):
        with TemporaryDirectory(dir=PROJECT / ".tmp") as tmp:
            root = Path(tmp)
            sources = dict(zip(("GF1", "GF2"), make_sources(root / "inputs")))
            work = safe_work(root / "work")
            env, _ = environment(work, sources, 1)
            number = json.loads((sources["GF1"] / "split_lock.json").read_bytes())["test"][0]
            target = sources["GF1"] / "windows" / f"{number:04d}" / "truth.npz"
            code = "import sys; open(sys.argv[1], 'rb').close()"
            process = subprocess.run([sys.executable, "-B", "-c", code, str(target)], env=env,
                                     cwd=PROJECT, capture_output=True)
            self.assertNotEqual(process.returncode, 0)
            audit = summarize_audit(work)
            self.assertEqual(audit["forbidden_count"], 1)
            self.assertEqual(audit["forbidden"][0]["path"], str(target))
            self.assertEqual(audit["preparation_opens"], {})

    def test_reject_outside_and_occupied_work(self):
        with self.assertRaisesRegex(ValueError, "작업 트리"):
            safe_work(PROJECT / "data")
        with TemporaryDirectory(dir=PROJECT / ".tmp") as tmp:
            folder = Path(tmp)
            with patch.dict(os.environ, LOCALAPPDATA=str(folder)), self.assertRaisesRegex(ValueError, "작업 트리"):
                safe_work(folder / "OrbitStudio" / "work")
            (folder / "existing").touch()
            with self.assertRaisesRegex(ValueError, "비어 있는"):
                safe_work(folder)
