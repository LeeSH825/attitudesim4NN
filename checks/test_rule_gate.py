"""실험 규칙의 닫힘·강제 해제·임계값과 교란 없는 창의 선택을 확인한다."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from srcs.filters.split_dynamics import body, qexp, qmul, qnormalize
from srcs.training.rule_gate import RuleTracker, checks, fit_rule, select_clean_windows, sensor_stream


def setUpModule():
    torch.set_num_threads(1)


@torch.no_grad()
def reference_checks(mag, field, turn, thresholds=None, first=60):
    """실험의 checks와 같은 순서와 자료형으로 계산한다."""
    mag, field, turn = [torch.as_tensor(v, dtype=torch.float64) for v in (mag, field, turn)]
    n, seconds = mag.shape[:2]
    d1 = (mag.norm(dim=-1) - field.norm(dim=-1)).abs()
    d3 = torch.zeros_like(d1)
    closed = torch.zeros_like(d1, dtype=torch.bool)
    resets = torch.zeros_like(closed)
    track = mag[:, first].clone()
    since_flag = torch.full((n,), 10**6)
    run = torch.zeros(n)
    for t in range(first + 1, seconds):
        pred = body(turn[:, t], track)
        residual = mag[:, t] - pred
        d3[:, t] = residual.norm(dim=-1)
        if thresholds is None:
            track = pred + 0.3 * residual
            continue
        t1, t3 = thresholds
        flag = (d1[:, t] > t1) | (d3[:, t] > t3 + 0.05 * run)
        since_flag = torch.where(flag, torch.zeros_like(since_flag), since_flag + 1)
        shut = since_flag <= 10
        release = shut & (run >= 180)
        shut = shut & ~release
        since_flag = torch.where(release, torch.full_like(since_flag, 10**6), since_flag)
        run = torch.where(shut, run + 1, torch.zeros_like(run))
        closed[:, t] = shut
        resets[:, t] = release
        track = torch.where(shut.unsqueeze(-1), pred, pred + 0.3 * residual)
        track = torch.where(release.unsqueeze(-1), mag[:, t], track)
    return {"d1": d1, "d3": d3, "closed": closed, "resets": resets}


class RuleGateTests(unittest.TestCase):
    def test_rule_dependencies_invalidate_evaluation_identity(self):
        from stage2_web import experiments

        original = experiments.sha256_file
        expected = experiments._implementation_hash()
        for name in ("stage2_web/experiment_rule.py", "srcs/training/rule_gate.py", "srcs/training/gain.py",
                     "srcs/training/sensors.py", "srcs/training/data.py"):
            def changed(path):
                return "0" * 64 if path == experiments.PROJECT / name else original(path)

            with self.subTest(name=name), patch.object(experiments, "sha256_file", changed):
                self.assertNotEqual(experiments._implementation_hash(), expected)

    def test_rule_and_tracking_are_bit_exact_per_window(self):
        rng = np.random.default_rng(17)
        stream = rng.normal(size=(3, 246, 3))
        turn = qexp(torch.from_numpy(stream * 0.02))
        turn[:2, :, 0] = 1
        turn[:2, :, 1:] = 0
        mag = stream.copy()
        mag[:2] = 0
        mag[0, 61:, 0] = 3
        mag[1, 61:, 1] = 1.125
        field = mag.copy()
        field[0] = 0

        dt = np.ones(mag.shape[:2])
        for first in (0, 60):
            for thresholds in (None, (2., 1.)):
                with self.subTest(first=first, thresholds=thresholds):
                    actual = checks(mag, field, turn, thresholds, first=first, mag_dt_s=dt)
                    expected = reference_checks(mag, field, turn, thresholds, first)
                    tracker = RuleTracker(thresholds)
                    for t in range(first, mag.shape[1], 30):
                        block = slice(t, t + 30)
                        chunk = tracker.checks(mag[:, block], field[:, block], turn[:, block], mag_dt_s=dt[:, block])
                        for key in expected:
                            self.assertTrue(torch.equal(chunk[key], expected[key][:, block]), key)
                    for i in range(3):
                        single = checks(mag[i:i+1], field[i:i+1], turn[i:i+1], thresholds, first=first, mag_dt_s=dt[i:i+1])
                        for key in expected:
                            self.assertTrue(torch.equal(actual[key][i], expected[key][i]), key)
                            self.assertTrue(torch.equal(actual[key][i], single[key][0]), key)

        record = checks(mag, field, turn, (2., 1.), mag_dt_s=dt)
        self.assertTrue(record["closed"][0, 61:241].all())
        self.assertTrue(record["resets"][0, 241])
        self.assertFalse(record["closed"][0, 241])
        self.assertTrue(record["closed"][0, 242])
        # 변화 차이는 그대로인데 닫힘 시간에 따라 허용 폭이 넓어져 다시 열린다.
        self.assertEqual(record["d3"][1, 74].item(), 1.125)
        self.assertTrue(record["closed"][1, 61:74].all())
        self.assertFalse(record["closed"][1, 74])
        self.assertFalse(record["resets"][1].any())

    def test_half_second_hold_release_and_follow(self):
        mag = torch.zeros(1, 363, 3, dtype=torch.float64)
        field = torch.zeros_like(mag)
        turn = torch.zeros(1, 363, 4, dtype=torch.float64)
        turn[..., 0] = 1
        dt = torch.full_like(mag[..., 0], 0.5)
        mag[:, 1:, 0] = 3
        rule = checks(mag, field, turn, (2., 1.), first=0, mag_dt_s=dt)
        self.assertTrue(rule["closed"][0, 1:361].all())
        self.assertTrue(rule["resets"][0, 361])
        self.assertFalse(rule["resets"][0, :361].any())
        mag[:, 2:] = 0
        rule = checks(mag, field, turn, (2., 1.), first=0, mag_dt_s=dt)
        self.assertTrue(rule["closed"][0, 1:22].all())
        self.assertFalse(rule["closed"][0, 22])
        tracker = RuleTracker(None)
        tracker.checks(mag[:, :2], field[:, :2], turn[:, :2], mag_dt_s=dt[:, :2])
        self.assertAlmostEqual(tracker.track[0, 0].item(), 3 * (1 - 0.7 ** 0.5), places=14)

    def test_clean_train_selection(self):
        for count, stride in ((630, 21), (45, 1), (29, None)):
            with self.subTest(count=count):
                clean = list(range(3, 3 * count + 1, 3))
                ds = Mock()
                ds.ids.return_value = list(reversed([*clean, 1, 2]))
                ds.mag_disturbance_mask.side_effect = lambda wid: np.array([wid == 1, False, wid == 2])
                if stride is None:
                    with self.assertRaisesRegex(ValueError, "교란 없는 TRAIN 창이 29개로 30개보다 적습니다"):
                        select_clean_windows(ds)
                else:
                    self.assertEqual(select_clean_windows(ds), (count, stride, clean[::stride][:30]))
                ds.ids.assert_called_once_with("TRAIN")

    def test_thresholds_from_calibrated_stream_after_first(self):
        rng = np.random.default_rng(41)
        n, seconds = 30, 95
        gyro = rng.normal(scale=0.01, size=(n, seconds * 10, 3))
        raw = rng.normal(size=(n, seconds, 3))
        raw[:, :61] *= 20
        field = rng.normal(size=(n, seconds, 3))
        ids = list(range(n))
        ds = Mock(window_s=seconds, gyro_nominal_hz=10, mag_rate_hz=1)
        ds.ids.return_value = ids
        ds.mag_disturbance_mask.return_value = np.zeros(seconds, dtype=bool)
        ds.window.side_effect = lambda i: dict(
            gyro_raw_rad_s=gyro[i], mag_raw_uT=raw[i], B_I_uT=field[i],
            gyro_true_rad_s=gyro[i], mag_true_B_uT=raw[i], q_true_wxyz=np.ones((seconds+1, 4)))
        gain = SimpleNamespace(split=SimpleNamespace(use_context=False, needs_details=False))
        sensor = Mock()
        sensor.outputs.side_effect = lambda g, m, *, active_start, **kw: SimpleNamespace(
            gyro=g[:, active_start:] * 0.91, mag=m + 2.)
        true_mag = torch.from_numpy(raw) + 2.
        true_field = torch.from_numpy(field)
        inc = qexp(torch.from_numpy(gyro) * 0.91 * 0.1).reshape(n, seconds, 10, 4)
        true_turn = inc[:, :, 0]
        for j in range(1, 10):
            true_turn = qnormalize(qmul(true_turn, inc[:, :, j]))
        for first in (0, 60):
            for result, want in zip(sensor_stream(gain, sensor, ds, ids, first=first),
                                    (true_mag, true_field, true_turn, torch.ones_like(true_mag[..., 0])), strict=True):
                self.assertTrue(torch.equal(result[:, first:], want[:, first:]))
        cfg = fit_rule(gain, sensor, ds)
        record = reference_checks(true_mag, true_field, true_turn)
        expected = dict(HOLD=10, GROW=0.05, MAX_CLOSED=180, ALPHA=0.3, FIRST=60, quantile=0.999,
                        window_ids=ids, N=30, k=1)
        for key in ("d1", "d3"):
            expected[key + "_uT"] = float(np.quantile(record[key][:, 61:].numpy(), 0.999))
        self.assertEqual(cfg, expected)
