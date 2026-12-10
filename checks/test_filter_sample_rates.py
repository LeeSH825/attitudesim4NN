"""생성 주기에 따른 실제 자력계 갱신, 물리적 초 자르기 및 검증 지표."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from srcs.filters.tracking import run_raw60_mekf
from srcs.sensors.timing import window_timing
from srcs.training.data import make_batch
from srcs.training.mag_gate_pretraining import _labels
from srcs.training.sensors import losses_from_outputs
from stage2_web.valid_evaluation import _increment_errors


def window(gyro_hz, mag_hz, seconds=70):
    end = np.arange(1, gyro_hz * seconds + 1) / gyro_hz
    mag = np.arange(1, mag_hz * seconds + 1) / mag_hz
    field = np.column_stack([30 * np.cos(mag / 20), 20 * np.sin(mag / 20), np.ones_like(mag)])
    gyro = np.zeros((len(end), 3))
    attitudes = np.tile([1., 0., 0., 0.], (len(mag) + 1, 1))
    return dict(gyro_start_s=np.r_[0., end[:-1]], gyro_t_s=end, gyro_arrival_s=end,
                mag_t_s=mag, gyro_nominal_hz=gyro_hz, mag_rate_hz=mag_hz,
                gyro_raw_rad_s=gyro, gyro_true_rad_s=gyro, mag_raw_uT=field,
                mag_true_B_uT=field, B_I_uT=field, q_true_wxyz=attitudes)


class FilterSampleRates(unittest.TestCase):
    def test_each_observation_and_sixty_second_start(self):
        for gyro_hz, mag_hz in ((8, 1), (20, 2)):
            with self.subTest(gyro_hz=gyro_hz, mag_hz=mag_hz):
                data = window(gyro_hz, mag_hz)
                timing = window_timing(data)
                self.assertFalse(timing.legacy)
                self.assertEqual(timing.counts[60 * mag_hz], 60 * gyro_hz)
                self.assertTrue(all(len(group) == gyro_hz // mag_hz for group in timing.groups))
                for group in timing.groups:
                    self.assertAlmostEqual(sum(piece.dt for piece in group), 1 / mag_hz, places=12)
                run = run_raw60_mekf(data, dict(gyro_rad_s=1e-5, mag_uT=.1), trace=True)
                self.assertEqual(len(run["initial"]["q_prefix"]), 60 * mag_hz)
                np.testing.assert_array_equal(run["trace_mag_t_s"], timing.mag[60 * mag_hz:])
                np.testing.assert_allclose(run["qhat_wxyz"], data["q_true_wxyz"][1:], atol=1e-12)

    def test_seconds_in_training_and_integral_metrics(self):
        data = window(20, 2)
        ds = SimpleNamespace(window=lambda i: data, window_s=70, mag_rate_hz=2)
        inputs, labels = make_batch(ds, [0], 60, 10, sensor_only=True)
        self.assertEqual(inputs["m"].shape[1], 20)
        np.testing.assert_array_equal(inputs["m"][0], data["mag_raw_uT"][120:])
        self.assertEqual(inputs["active_mask"].sum().item(), 200)
        self.assertEqual(inputs["pieces"]["dt"].shape[:2], (1, 20))
        # 0.5초 중간 자세만 바꿔도 원래 정의한 1초·2초 자이로 증분 손실은 그대로다.
        labels["q"][:, 1::2] = torch.tensor([0., 1., 0., 0.], dtype=labels["q"].dtype)
        zero = torch.zeros_like(inputs["m"])
        out = SimpleNamespace(gyro=inputs["g"][:, inputs["active_start"][0]:], mag=inputs["m"],
                              affine=inputs["m"], mu=zero, log_variance=zero)
        gyro_loss, mag_loss = losses_from_outputs(out, labels)
        self.assertEqual((gyro_loss.item(), mag_loss.item()), (0., 0.))
        errors = _increment_errors(data["gyro_raw_rad_s"], data["q_true_wxyz"], window_timing(data))
        for seconds in (1, 10):
            result = errors[f"gyro_integral_{seconds}s_deg"]
            self.assertEqual(np.flatnonzero(np.isfinite(result))[0], (60 + seconds) * 2 - 1)
            np.testing.assert_array_equal(result[np.isfinite(result)], 0.)

    def test_gate_labels_report_seconds_and_observation_counts(self):
        size = np.zeros((1, 140))
        size[:, :121] = 10.
        size[:, -3:] = 2.
        _, labels, counts = _labels(size, mag_hz=2)
        self.assertEqual(len(labels), 19)
        self.assertEqual(counts, dict(windows=1, open_seconds=8., closed_seconds=1.5,
                                      open_samples=16, closed_samples=3))

    def test_rate_must_match_stored_observation_times(self):
        data = window(20, 2)
        with self.assertRaisesRegex(ValueError, "자력계 측정"):
            window_timing(dict(data, mag_rate_hz=1))
        self.assertTrue(window_timing(window(10, 1)).legacy)
