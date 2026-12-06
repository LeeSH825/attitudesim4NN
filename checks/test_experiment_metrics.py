import tempfile
import unittest
from pathlib import Path

import numpy as np

from checks.test_web_filters import rotating_window
from stage2_web.experiment_metrics import CI_MIN_GROUPS, build_matrix, ci_group_reason, evaluate_window, summarize
from stage2_web.filter_analysis import analyze_window


class ExperimentMetricsTest(unittest.TestCase):
    def test_bootstrap_groups_checked_on_actual_split_intervals(self):
        def member(name, **kwargs):
            return {"id": name, "label": name, "scenario_id": name, "windows": [{"id": 0}],
                    "split": "TEST", "spacecraft": "CubeSat", "epoch_utc": "2025-01-01T00:00:00Z",
                    "duration_s": 60, **kwargs}

        a = member("a", satellite_id=101)
        b = member("b", spacecraft="Other tag", satellite_id=101)
        c = member("c", spacecraft=None, split="TRAIN")
        collection = {"members": [a, b, c], "group_overlaps": False,
                      "groups": [{"id": m["id"], "dataset_ids": [m["id"]]} for m in (a,b,c)]}
        self.assertIn("겹칩니다", ci_group_reason(collection, "TEST"))
        b.update(satellite_id=None, spacecraft="cubesat")
        self.assertIn("겹칩니다", ci_group_reason(collection, "TEST"))
        b["epoch_utc"] = "2025-01-01T09:01:00+09:00"
        self.assertIsNone(ci_group_reason(collection, "TEST"))  # intervals touch only at their endpoints
        self.assertIn("검증할 수 없습니다", ci_group_reason(collection, "TRAIN"))
        b["epoch_utc"] = a["epoch_utc"]
        collection["groups"] = [{"id": "together", "dataset_ids": ["a", "b"]}, collection["groups"][-1]]
        self.assertIsNone(ci_group_reason(collection, "TEST"))

    def test_trace_and_common_score_share_the_single_run_time_grid(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for seconds in (60, 64):
                manifest = rotating_window(folder, seconds)
                for initial in ("direct", "raw60"):
                    config = {"initial": initial, "gyro_profile": "test", "mag_profile": "test"}
                    metrics, trace = evaluate_window(folder, manifest, config, 60)
                    single = analyze_window(folder, manifest, "test", initial)
                    np.testing.assert_allclose(trace["attitude_error_deg"], single["series"]["attitude_error_deg"])
                    self.assertEqual(metrics["common_samples"], seconds - 60)
                    self.assertAlmostEqual(metrics["native_rmse_deg"], single["metrics"]["tracking_rmse_deg"])
                    if seconds == 60:
                        self.assertIsNone(metrics["common_rmse_deg"])
                    else:
                        self.assertLess(metrics["common_rmse_deg"], 1e-8)

    def test_matrix_varies_film_alone(self):
        conditions = build_matrix({"gyro_profile": "a", "mag_profile": "b", "weights_set": "3600s"})
        by_id = {c["id"]: c["config"] for c in conditions}
        self.assertEqual(len(by_id), 25)
        self.assertNotIn("mekf-calibrated60-raw", by_id)
        self.assertNotIn("split_kalmannet-calibrated60-raw", by_id)
        for initial in ("direct", "raw60", "calibrated60"):
            cfg = by_id[f"split_kalmannet-{initial}-both"]
            self.assertEqual(by_id[f"split_kalmannet-{initial}-both-film"], {**cfg, "film": True})
            self.assertEqual(cfg["split_model"], "PROPOSED")

    def test_common_cohort_equal_scenario_weight_and_failures(self):
        conditions = [{"id": k, "label": k} for k in ("a", "b")]
        rows = []
        for scenario, windows, delta in (("many", 9, -2), ("single", 1, 4)):
            for window in range(windows):
                for cid, value in (("a", 10), ("b", 10 + delta)):
                    rows.append({"dataset_id": scenario, "window_id": window, "condition_id": cid,
                                 "scenario_id": scenario, "group_id": scenario, "status": "done",
                                 "metrics": {"common_rmse_deg": value, "common_p95_deg": value,
                                             "error_at_60_deg": None, "final_error_deg": value}})
        rows.append({**rows[0], "window_id": 20})
        rows.append({**rows[1], "window_id": 20, "status": "failed", "metrics": {}})
        rows.append({**rows[1], "window_id": 21, "metrics": {"common_rmse_deg": None}})
        report = summarize(rows, conditions, "a")
        self.assertEqual(report["common_windows"], 10)
        b = report["summary"][1]
        self.assertEqual((b["attempted"], b["failed"], b["no_tracking"]), (12, 1, 1))
        self.assertEqual((b["delta_deg"], b["improved_fraction"]), (1, 0.5))
        self.assertIsNone(b["ci95_deg"])
        self.assertEqual(summarize(rows, conditions, "b")["summary"][0]["delta_deg"], -1)
        # At least ten scenario groups give a reproducible paired-group bootstrap.
        constant = []
        for group in range(CI_MIN_GROUPS):
            for row in rows[:2]:
                constant.append({**row, "dataset_id": group, "scenario_id": group, "group_id": group})
        self.assertEqual(summarize(constant, conditions, "a")["summary"][1]["ci95_deg"], [-2, -2])
        restricted = summarize(constant, conditions, "a", ci_unavailable_reason="미확인")
        self.assertEqual(restricted["ci_unavailable_reason"], "미확인")
        self.assertIsNone(restricted["summary"][1]["ci95_deg"])
        self.assertEqual(restricted["summary"][1]["delta_deg"], -2)


if __name__ == "__main__":
    unittest.main()
