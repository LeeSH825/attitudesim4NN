"""기준 평가와 노드 평가의 보고서 및 가져온 창의 투영 검사를 비교한다."""

import json
from pathlib import Path
from shutil import copytree
import unittest

import numpy as np

from checks.compare_options_assemble import assemble
from checks.compare_options_eval import main
from checks.compare_options_report import make_report
from checks.remote_eval_equivalence import _matching, run_equivalence
from checks.test_valid_evaluation import BASE, fixture, test_directory
from srcs.datasets.metadata import sha256_file, write_json


class AssembleTest(unittest.TestCase):
    @unittest.skipUnless((BASE / "checks/compare_options_eval.py").is_file(), "584ecf2 기준 사본 없음")
    def test_legacy_tables_mixed_runs_and_rejection(self):
        with test_directory("valid-report-") as directory:
            args = fixture(directory, 2)
            comparisons = run_equivalence(args)
            self.assertTrue(all(c["bit_identical"] for row in comparisons.values() for c in row.values()))
            work = args.out
            previous = Path(directory) / "previous"
            args.out = Path(directory) / "assembled"
            args.command = "assemble"
            old_folders = []
            new_folders = []
            for i, run in enumerate(args.runs):
                node = work / str(i) / "node"
                copytree(node, run / "evaluation")
                record = json.loads((node / "result.json").read_bytes())
                digest = record["checkpoint_sha256"]
                old = _matching(work / str(i) / "base", digest)
                old_folders.append(previous / old.name)
                copytree(old, old_folders[-1])
                copytree(old.parent / "sources", previous / "sources", dirs_exist_ok=True)
                new_folders.append(args.out / old.name)
            self.assertEqual(main(args), 0)
            legacy_report = make_report(previous, "")
            self.assertFalse(legacy_report["omitted"])
            self.assertEqual(len(legacy_report["groups"]), 2)
            self.assertEqual(make_report(args.out, ""), legacy_report)
            mixed = Path(directory) / "mixed"
            copytree(previous / "sources", mixed / "sources")
            for path in (old_folders[0], new_folders[1]):
                copytree(path, mixed / path.name)
            self.assertEqual(make_report(mixed, ""), legacy_report)
            args.out = previous
            old_marker = old_folders[0] / "result.json"
            stamp = old_marker.stat().st_mtime_ns
            assemble(args, args.runs[0])
            self.assertEqual(old_marker.stat().st_mtime_ns, stamp)
            target = args.runs[0] / "evaluation"
            marker = target / "result.json"
            original = json.loads(marker.read_bytes())
            for key in ("manifest_sha256", "split_sha256", "window_ids", "epochs", "dataset_ids", "selection_sha256"):
                with self.subTest(field=key):
                    write_json(marker, dict(original, **{key: "mismatch"}))
                    with self.assertRaisesRegex(ValueError, key):
                        assemble(args, args.runs[0])
            path = target / "attitude.npz"
            with np.load(path, allow_pickle=False) as archive:
                arrays = dict(archive)
            arrays["mekf_err_deg"][0, 0] += 1
            np.savez_compressed(path, **arrays)
            write_json(marker, dict(original, output_sha256=dict(original["output_sha256"],
                       **{path.name: sha256_file(path)})))
            with self.assertRaisesRegex(ValueError, "배열이 다릅니다"):
                assemble(args, args.runs[0])


if __name__ == "__main__":
    unittest.main()
