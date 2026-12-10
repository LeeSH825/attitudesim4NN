"""생성 주기에 따른 실제 자력계 갱신, 물리적 초 자르기 및 검증 지표."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from srcs.filters.mag_gate import MagGate, mag_gate_step
from srcs.filters.split_filter import run_split
from srcs.filters.split_gain import build_gain
from srcs.filters.tracking import run_raw60_mekf
from srcs.filters.trusted_start import initialize_trusted60
from srcs.sensors.calibration import build_sensor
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

    @torch.no_grad()
    def test_closed_gate_tracks_seconds_until_reset(self):
        # 실제 창의 관측 시각으로 같은 90초와 180초를 두 주기에서 비교한다.
        for gyro_hz, mag_hz in ((10, 1), (20, 2)):
            with self.subTest(mag_hz=mag_hz):
                times = window_timing(window(gyro_hz, mag_hz, seconds=182)).mag
                gate = MagGate("log_linear")
                gate.u[0] = -1000.
                mag = torch.zeros((1, 3), dtype=torch.float64)
                field = torch.zeros_like(mag)
                dq = mag.new_tensor([[1., 0., 0., 0.]])
                state = mag.clone(), field.clone(), mag.new_zeros((1, 1))
                gate_inputs = []
                hook = gate.register_forward_pre_hook(lambda _, args: gate_inputs.append(args[1].item()))
                self.addCleanup(hook.remove)
                for j, dt in enumerate(np.diff(times, prepend=0.)[:180 * mag_hz + 1]):
                    w, _, _, age, state = mag_gate_step(
                        gate, mag, field, dq, state, torch.tensor([j == 0]), dt=mag.new_tensor([dt]))
                    if j == 0:
                        self.assertEqual((w.item(), age.item()), (1., 0.))
                        mag[0, 0] = 1.
                        continue
                    elapsed = times[j] - times[0]
                    self.assertEqual(w.item(), 0.)
                    expected_age = elapsed if elapsed < 180 else 0.
                    self.assertEqual(age.item(), expected_age)
                    self.assertEqual(state[0][0, 0].item(), float(elapsed == 180))
                    if j == 90 * mag_hz + 1:
                        self.assertEqual(gate_inputs[-1], 1 / (1 + (0.05 * 90) ** 2))

    @torch.no_grad()
    def test_follow_fraction_and_exact_one_second_in_mixed_batch(self):
        gate = MagGate("log_linear")
        gate.u[0] = -0.5  # 모든 행에서 w = 0.5
        mag = torch.ones((3, 3), dtype=torch.float64)
        field = mag * 2
        dq = mag.new_tensor([[1., 0., 0., 0.]]).expand(3, -1)
        previous = mag.new_tensor([[9.], [2.], [1.]])
        state = torch.zeros_like(mag), torch.zeros_like(mag), previous
        dt = mag.new_tensor([1., .5, .49975])
        w, _, _, age, (c, b, _) = mag_gate_step(
            gate, mag, field, dq, state, torch.zeros(3, dtype=torch.bool), dt=dt)
        f = np.array([.3 * .5, 1 - (1 - .3 * .5) ** .5, 1 - (1 - .3 * .5) ** .49975])
        self.assertEqual(c[0, 0].item(), .3 * .5)
        np.testing.assert_allclose(c[:, 0], f, rtol=0, atol=2e-16)
        np.testing.assert_allclose(b[:, 0], 2 * f, rtol=0, atol=4e-16)
        self.assertTrue(torch.equal(age, (1 - w) * (previous[:, 0] + dt)))

    def test_batch_keeps_actual_interval_across_a_cut(self):
        regular = window(20, 2)
        shifted = dict(regular, mag_t_s=regular["mag_t_s"].copy())
        shifted["mag_t_s"][119::2] -= .00025
        ds = SimpleNamespace(window=lambda i: (regular, shifted)[i], window_s=70, mag_rate_hz=2)
        inputs, _ = make_batch(ds, [0, 1], 60, 10, include_qinit=False)
        for i, data in enumerate((regular, shifted)):
            expected = np.diff(data["mag_t_s"][119:140])
            np.testing.assert_array_equal(inputs["mag_dt_s"][i].numpy(), expected)

    @torch.no_grad()
    def test_filter_trace_elapsed_seconds_across_chunks(self):
        data = window(20, 2, seconds=4)
        data["mag_t_s"][::2] -= .00025
        norm = dict(gyro_nn="affine", gyro_S_inv=np.eye(3), gyro_b=np.zeros(3),
                    mmean=np.zeros(3), mstd=np.ones(3), affine_C=np.eye(3), affine_d=np.zeros(3),
                    fieldscale=32., alpha=.4)
        with torch.random.fork_rng(devices=[]):
            sensor = build_sensor(norm)
            gate = MagGate("log_linear")
            gate.u[0] = -1000.
            gain = build_gain(norm, mag_gate=gate)
        result = run_split(data, {}, gain, sensor, initial="direct", chunk_s=1, trace=True)
        times = data["mag_t_s"]
        np.testing.assert_array_equal(result["trace"]["time"], times)
        np.testing.assert_array_equal(result["trace"]["gain_factor"].ravel(), np.r_[1., np.zeros(len(times) - 1)])
        np.testing.assert_allclose(result["trace"]["mag_gate_age_s"].ravel(), times - times[0], rtol=0, atol=1e-15)

    @torch.no_grad()
    def test_trusted_start_uses_the_same_half_second_tracker(self):
        data = window(20, 2, seconds=60)
        timing = window_timing(data)
        field = data["B_I_uT"]
        mag = field.copy()
        mag[:, 0] += 1.5 * np.sin(9 * timing.mag)
        gate = MagGate("log_linear", scales=(1., .5))
        gate.u.copy_(gate.u.new_tensor([.1, -.04, -.08]))
        trusted = initialize_trusted60(data["gyro_raw_rad_s"], mag, field, dict(gyro_rad_s=1e-5, mag_uT=.1),
                                       gate.state_dict(), timing=timing)
        self.assertEqual(trusted["trusted_count"], 120)
        # 영각속도이므로 NumPy 시작 추적과 torch 배율에 같은 몸체 좌표 관측을 넣을 수 있다.
        m, b = torch.from_numpy(mag), torch.from_numpy(field)
        state = m[:1], b[:1], m.new_zeros(1, 1)
        dq = m.new_tensor([[1., 0., 0., 0.]])
        weights = []
        for j in range(1, len(m)):
            weight, _, _, _, state = mag_gate_step(
                gate, m[j:j+1], b[j:j+1], dq, state, torch.tensor([False]), dt=timing.mag[j] - timing.mag[j-1])
            weights.append(weight.item())
        np.testing.assert_allclose(trusted["w"][1:], weights, rtol=0, atol=3e-15)
