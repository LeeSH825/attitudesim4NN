"""보정 NN 사전학습이 자력계 교란 초를 정적 보정·손실·척도에서 빼는지 확인한다."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from checks.compare_default_training import compare_values
from checks.compare_options_fixture import PROFILE, make_dataset
from srcs.sensors.calibration import build_sensor
from srcs.training.data import TrainingData, fit_norm
from srcs.training.sensors import loss_scales, pretrain_sensor


ROOT = Path(__file__).resolve().parents[1]
SHIFT = np.array([40., -25., 15.])


class CleanMagCalibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        temp = TemporaryDirectory(dir=ROOT / ".tmp")
        cls.addClassCleanup(temp.cleanup)
        cls.ds = TrainingData(make_dataset(Path(temp.name) / "synthetic", duration=80), PROFILE)

    def window(self, window_id):
        return TrainingData.window(self.ds, window_id)

    def disturbed(self, window_id):
        # 척도를 재는 60–70초 일부와 사전학습 구간이 함께 걸리도록 창마다 위치를 바꾼다.
        mask = np.zeros(self.ds.mag_samples, dtype=bool)
        mask[5 + int(window_id):25 + int(window_id)] = True
        mask[62:66 + int(window_id) % 3] = True
        return mask

    def shifted(self, window_id):
        window = dict(self.window(window_id))
        mag = window["mag_raw_uT"].copy()
        mag[self.disturbed(window_id)] += SHIFT
        window["mag_raw_uT"] = mag
        return window

    def run_calibration(self, *, shift, mask=True):
        masks = self.disturbed if mask else (lambda i: np.zeros(self.ds.mag_samples, dtype=bool))
        with (patch.object(self.ds, "mag_disturbance_mask", side_effect=masks),
              patch.object(self.ds, "window", side_effect=self.shifted if shift else self.window)):
            norm = fit_norm(self.ds)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(53)
                sensor = build_sensor(norm)
            scales = loss_scales(sensor, self.ds)
            result = pretrain_sensor(sensor, self.ds, scales, updates=4, batch=2, seed=11)
        return norm, scales, sensor.state_dict(), result

    def test_disturbed_values_do_not_reach_calibration(self):
        norm, scales, state, result = self.run_calibration(shift=False)
        other = self.run_calibration(shift=True)
        compare_values(norm, other[0], "norm")
        self.assertEqual(scales, other[1])
        for key, value in state.items():
            compare_values(value, other[2][key], key)
        self.assertEqual(result, other[3])

        train = self.ds.ids("TRAIN")
        self.assertEqual(norm["samples"]["mag_disturbed_excluded"], sum(int(self.disturbed(i).sum()) for i in train))
        rows, targets = [], []
        for i in train:
            window = self.window(i)
            keep = ~self.disturbed(i)
            rows.append(np.column_stack((window["mag_raw_uT"][keep], np.ones(keep.sum()))))
            targets.append(window["mag_true_B_uT"][keep])
        x, y = np.concatenate(rows), np.concatenate(targets)
        weights = np.linalg.lstsq(x.T @ x, x.T @ y, rcond=None)[0]
        np.testing.assert_allclose(norm["affine_C"], weights[:3].T, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(norm["affine_d"], weights[3], rtol=1e-9, atol=1e-9)
        for record in result["records"]:
            expected = sum(int(self.disturbed(i)[record["offset"]:record["offset"] + 10].sum()) for i in record["ids"])
            self.assertEqual(record.get("excluded_mag_seconds", 0), expected)
        self.assertTrue(any(r.get("excluded_mag_seconds") for r in result["records"]))

    def test_shift_changes_calibration_without_record(self):
        # 교란 기록이 없으면 같은 값 변화가 정적 보정에 그대로 들어간다(위 시험이 공허하지 않음을 확인).
        norm = self.run_calibration(shift=False, mask=False)[0]
        other = self.run_calibration(shift=True, mask=False)[0]
        self.assertNotIn("mag_disturbed_excluded", norm["samples"])
        self.assertFalse(np.allclose(norm["affine_C"], other["affine_C"]))

    def test_scale_window_fully_disturbed(self):
        sensor = build_sensor(fit_norm(self.ds))
        with patch.object(self.ds, "mag_disturbance_mask", side_effect=lambda i: np.ones(self.ds.mag_samples, bool)):
            with self.assertRaisesRegex(ValueError, "자력계 교란"):
                loss_scales(sensor, self.ds)


if __name__ == "__main__":
    unittest.main()
