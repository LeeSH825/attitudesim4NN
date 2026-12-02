"""기존 실행과 선택지를 기록한 실행의 CSV 열을 확인한다."""

import csv
from io import StringIO
import unittest

from stage2_web.experiment_view import write_experiment_csv


class ExperimentCalibrationCSV(unittest.TestCase):
    def test_options_in_window_and_paired_exports(self):
        legacy = dict(id="sensor", label="센서", profile="test", joint=False, features=False, warmup=0,
                      pretrain_updates=1, selected_step=1, best_round=None, checkpoint_sha256="d" * 64)
        changed = dict(legacy, options=dict(gyro_nn="affine_cnn", mag_nn="direction", seed=12))
        conditions = [dict(id="raw", config={}), dict(id="old", config={}, stage9=legacy),
                      dict(id="changed", config={}, stage9=changed)]
        experiment = dict(id="e", collection_id="test", split="VALID", common_start_s=60,
                          gyro_profile="test", mag_profile="test", conditions=conditions)
        rows = [dict(condition_id=c["id"], dataset_id="sensor", window_id=1, status="done",
                     metrics=dict(common_rmse_deg=1.0)) for c in conditions]
        keys = ["stage9_seed", "stage9_gyro_nn", "stage9_mag_nn"]
        for kind in ("windows", "paired"):
            with self.subTest(kind=kind):
                stream = StringIO()
                write_experiment_csv(stream, experiment, rows, kind, "raw")
                reader = csv.DictReader(StringIO(stream.getvalue()))
                self.assertEqual([[r[k] for k in keys] for r in reader],
                                 [["", "", ""], ["11", "legacy", "legacy"], ["12", "affine_cnn", "direction"]])
