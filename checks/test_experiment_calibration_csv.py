"""기존 실행과 선택지를 기록한 실행의 CSV 열을 확인한다."""

import csv
from io import StringIO
import unittest

from stage2_web.experiment_view import write_experiment_csv


class ExperimentCalibrationCSV(unittest.TestCase):
    def test_rule_exports_append_values_only_to_rule_rows(self):
        from stage2_web.experiment_comparison import summary_row, write_summary_csv

        rule = {"d1_uT": 3.4, "d3_uT": 2.67, "HOLD": 10, "GROW": 0.05, "MAX_CLOSED": 180, "ALPHA": 0.3}
        columns = ["rule_" + key for key in rule]
        raw = dict(id="raw", label="기준", config={})
        gated = dict(id="rule", label="모델 · 규칙 배율 (크기·변화 검사) · 평가 보정값 60초 초기화",
                     config={"rule_gate": rule})
        experiment = dict(id="e", collection_id="data", split="VALID", common_start_s=60,
                          gyro_profile="p", mag_profile="p")

        def export(conditions, kind):
            out = StringIO()
            if kind == "summary":
                rows = [summary_row(c, [], {}, 61, None, None) for c in conditions]
                write_summary_csv(out, dict(rows=rows))
            else:
                rows = [dict(condition_id=c["id"], dataset_id="ds", window_id=1, status="done") for c in conditions]
                write_experiment_csv(out, dict(experiment, conditions=conditions), rows, kind, "raw")
            out.seek(0)
            reader = csv.DictReader(out)
            return reader.fieldnames, list(reader)

        for kind in ("windows", "scenarios", "summary"):
            with self.subTest(kind=kind):
                old, _ = export([raw], kind)
                fields, rows = export([raw, gated], kind)
                self.assertEqual(fields[:len(old)], old)
                self.assertEqual(fields[-len(columns):], columns)
                self.assertFalse(set(old) & set(columns))
                for row in rows:
                    expected = list(map(str, rule.values())) if row["condition_id"] == "rule" else [""] * len(rule)
                    self.assertEqual([row[k] for k in columns], expected)
                    self.assertEqual(row["label"], gated["label"] if row["condition_id"] == "rule" else raw["label"])

    def test_options_in_window_and_paired_exports(self):
        legacy = dict(id="sensor", label="센서", profile="test", joint=False, features=False, warmup=0,
                      pretrain_updates=1, selected_step=1, best_round=None, checkpoint_sha256="d" * 64)
        film = dict(legacy, features=True)
        changed = dict(film, options=dict(gyro_nn="affine_cnn", mag_nn="direction", seed=12,
                                         feature_sources=["hidden", "calibrator"], feature_norm="spread",
                                         feature_control="batch_roll", injection="attention"))
        conditions = [dict(id="raw", config={}), dict(id="old", config={}, stage9=legacy),
                      dict(id="changed", config={}, stage9=changed), dict(id="film", config={}, stage9=film)]
        experiment = dict(id="e", collection_id="test", split="VALID", common_start_s=60,
                          gyro_profile="test", mag_profile="test", conditions=conditions)
        rows = [dict(condition_id=c["id"], dataset_id="sensor", window_id=1, status="done",
                     metrics=dict(common_rmse_deg=1.0)) for c in conditions]
        keys = ["stage9_seed", "stage9_gyro_nn", "stage9_mag_nn", "stage9_feature_sources",
                "stage9_feature_control", "stage9_feature_norm", "stage9_injection"]
        for kind in ("windows", "paired"):
            with self.subTest(kind=kind):
                stream = StringIO()
                write_experiment_csv(stream, experiment, rows, kind, "raw")
                reader = csv.DictReader(StringIO(stream.getvalue()))
                self.assertEqual([k for k in reader.fieldnames if k in keys], keys)
                self.assertEqual([[r[k] for k in keys] for r in reader],
                                 [[""] * len(keys), ["11", "legacy", "legacy", "", "none", "legacy", "film"],
                                  ["12", "affine_cnn", "direction", "hidden+calibrator", "batch_roll", "spread", "attention"],
                                  ["11", "legacy", "legacy", "hidden", "none", "legacy", "film"]])
                stream = StringIO()
                write_experiment_csv(stream, experiment, rows[:1], kind, "raw")
                reader = csv.DictReader(StringIO(stream.getvalue()))
                self.assertEqual([k for k in reader.fieldnames if k in keys], keys)
                raw = next(reader)
                self.assertEqual([raw[key] for key in keys], [""] * len(keys))

    def test_training_start_and_gyro_for_each_record_format(self):
        run = dict(id="split", label="Split", profile="profile", joint=False, features=False, warmup=0,
                   pretrain_updates=1, selected_step=1, best_round=1, checkpoint_sha256="d" * 64)
        conditions = [dict(id="old", config={}, stage9=run)]
        for start in ("raw60", "calibrated60", "direct"):
            conditions.append(dict(id=start, config={"initial": "calibrated60"},
                                   stage9=dict(run, options=dict(start=start, gyro_nn="legacy_uncapped"))))
        experiment = dict(id="e", collection_id="test", split="VALID", common_start_s=60,
                          gyro_profile="profile", mag_profile="profile", conditions=conditions)
        rows = [dict(condition_id=c["id"], dataset_id="data", window_id=1, status="done") for c in conditions]
        for kind in ("windows", "paired"):
            with self.subTest(kind=kind):
                stream = StringIO()
                write_experiment_csv(stream, experiment, rows, kind, "old")
                stream.seek(0)
                values = [(r["initial"], r["stage9_start"], r["stage9_gyro_nn"]) for r in csv.DictReader(stream)]
                self.assertEqual(values, [("raw60", "raw60", "legacy"), ("calibrated60", "raw60", "legacy_uncapped"),
                                          ("calibrated60", "calibrated60", "legacy_uncapped"),
                                          ("calibrated60", "direct", "legacy_uncapped")])
