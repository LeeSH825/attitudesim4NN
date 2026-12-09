"""저장된 초기 상태가 비교 조건, 창별 재생, 내보낸 행에 이어지는지 확인한다."""

import csv
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from .test_gracefo_import import PROFILE, TEST_FILTER_NOISE, fixed_extract
from srcs.datasets import gracefo_import
from srcs.datasets.metadata import sha256_file, write_json
from srcs.training.options import RECORDED_STARTS, START_LABELS
from stage2_web import experiment_comparison, experiment_metrics
from stage2_web.experiment_view import write_experiment_csv
from stage2_web.filter_analysis import EvaluationWindow
from stage2_web.filter_data import prepare_window


class RecordedStartComparison(unittest.TestCase):
    def setUp(self):
        self.state = dict(attitude_std_deg=[.4, .6, .8], bias_rad_s=[0., -.001, .002],
                          bias_std_rad_s=.004, qb_rad2_s3=2e-6)
        self.query = dict(gyro_profile=PROFILE, mag_profile=PROFILE)

    def test_saved_settings_for_main_reference_and_rule_rows(self):
        run = dict(kind="split", sensor_nn=True, joint=False, features=False, id="model",
                   label="고정 센서", profile=PROFILE, checkpoint_sha256="a"*64,
                   options=dict(start="nominal", initial_state=self.state))
        rules = Mock()
        rules.settings.return_value = {"d1_uT": 1., "d3_uT": 2.}
        with patch.object(experiment_metrics, "_group_runs", return_value=[run]), patch.object(
                experiment_metrics, "get_stage9_run", return_value=Mock()):
            matrix = experiment_metrics.matrix_response(self.query, training_group={}, rule_plans=rules)
        rows = [c for c in matrix["conditions"] if "initial_state" in c["config"]]
        self.assertEqual([r["config"]["initial"] for r in rows], [*RECORDED_STARTS, "nominal"])
        self.assertIn("rule_gate", rows[-1]["config"])
        for r in rows:
            self.assertEqual(r["config"]["initial_state"], self.state)
            self.assertEqual(r["initial_state_usage"], "이 모델에는 쓰이지 않음")
            for s in [START_LABELS[r["config"]["initial"]], "0.4 / 0.6 / 0.8°", "-0.001", "0.004 rad/s",
                      "2e-06 rad²/s³", r["initial_state_usage"]]:
                self.assertIn(s, r["label"])
        self.assertIn("참고 행", rows[1]["label"])
        baseline = experiment_metrics.matrix_response(self.query)["conditions"]
        self.assertTrue(all("initial_state" not in r["config"] and "initial_state_usage" not in r for r in baseline))

    def test_identity_and_csv_record_actual_evaluation_values(self):
        def condition(std):
            result = {"id": "measured", "label": "MEKF",
                      "config": {"initial": "reference_first", "initial_state": dict(self.state, bias_std_rad_s=std)}}
            return experiment_metrics.describe_recorded_condition(result, True)
        first, second = condition(.004), condition(.004000000001)
        self.assertNotEqual(first["label"], second["label"])
        self.assertNotEqual(experiment_comparison._condition_key(first), experiment_comparison._condition_key(second))
        result = experiment_comparison.summary_row(first, [], {}, 0, None, None)
        self.assertEqual(result["initial_state"], self.state)
        self.assertIn("참고 행", result["attitude_source"])
        spec = dict(id="experiment", collection_id="set", conditions=[first], split="VALID", common_start_s=0,
                    gyro_profile=PROFILE, mag_profile=PROFILE)
        output = StringIO()
        write_experiment_csv(output, spec, [dict(condition_id=first["id"], delta_deg=0.)], "paired", first["id"])
        row, = csv.DictReader(StringIO(output.getvalue()))
        self.assertEqual(json.loads(row["initial_state"]), self.state)
        self.assertEqual(row["label"], first["label"])
        self.assertEqual(row["initial_state_usage"], first["initial_state_usage"])

    def test_window_replay_keeps_separate_quaternion_sources(self):
        with TemporaryDirectory(dir=os.environ["TEMP"]) as tmp:
            root = Path(tmp)
            fixed_extract(root)
            source = root / "GF1/0001.npz"
            with np.load(source, allow_pickle=False) as f:
                arrays = dict(f)
            arrays["q_nominal_start_wxyz"][:] = [.5, .5, .5, .5]
            np.savez(source, **arrays)
            doc = json.loads(source.with_suffix(".json").read_bytes())
            write_json(source.with_suffix(".json"), dict(doc, npz_sha256=sha256_file(source)))
            dest = root / "시험용_잡음_묶음"
            manifest = gracefo_import._write_bundle(gracefo_import._source_records(root, "GF1"), dest, "GF1", TEST_FILTER_NOISE)
            folder, inputs = prepare_window(dest, manifest, PROFILE, 1)
            prepared, outputs = EvaluationWindow(), []
            for start in (*RECORDED_STARTS, "nominal"):
                config = dict(initial=start, initial_state=self.state, baseline="mekf", **self.query)
                score, series = experiment_metrics.evaluate_window(folder, inputs, config, 0, prepared=prepared)
                self.assertEqual(score["common_samples"], 70)
                self.assertEqual(series["time_s"][0], .598)
                outputs.append(series["q_est_wxyz"])
            self.assertFalse(np.array_equal(outputs[0][0], outputs[1][0]))
            np.testing.assert_array_equal(outputs[0], outputs[2])
