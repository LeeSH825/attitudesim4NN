"""기존 실행과 선택지를 기록한 실행의 CSV 열을 확인한다."""

import csv
from io import StringIO
import unittest

from stage2_web.experiment_view import write_experiment_csv


class ExperimentCalibrationCSV(unittest.TestCase):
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
