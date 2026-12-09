"""도착 전 유지한 각도와 도착 후의 보정을 시각 경계마다 대조한다."""

import unittest

import numpy as np
import torch

from srcs.attitude.quaternion import qangle, qexp
from srcs.filters.acquisition import initialize_raw60, transport_pieces
from srcs.filters.gyro_rotation import gyro_turn
from srcs.filters.mekf import mekf_propagate
from srcs.filters.tracking import run_mekf_from_initial, run_mekf_window
from srcs.filters.trusted_start import initialize_trusted60
from srcs.sensors.timing import CORRECTION, FULL, HOLD, REMAINDER, pack_pieces, piece_angles, window_timing


def measured(end, arrival, mag, first):
    return dict(gyro_start_s=np.r_[first, end[:-1]], gyro_t_s=end,
                gyro_arrival_s=arrival, mag_t_s=mag, gyro_nominal_hz=8)


def tensors(timing, offset=0, length=None, first=0, prefix=None):
    length = len(timing.mag) - offset if length is None else length
    packed = pack_pieces([timing], offset, length, [first], prefix_holds=[prefix])
    return {key: torch.from_numpy(value) for key, value in packed.items()}


class ArrivalTiming(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        end = np.array([-.1, .17, .34, .49, .65, .82, 1., 1.13, 1.37, 1.67, 1.93, 2.12, 2.36, 2.7])
        arrival = np.array([-.08, .19, .7, .7, .72, .86, 1.02, 1.17, 1.4, 1.71, 2., 2.15, 2.38, 2.71])
        self.data = measured(end, arrival, np.arange(3) + .598, -.31)
        self.timing = window_timing(self.data)
        rng = np.random.default_rng(47)
        self.gyro = rng.normal(scale=.1, size=(len(end), 3))

    def test_conservation_and_group_rotation(self):
        t, gyro = self.timing, self.gyro
        self.assertEqual(t.counts[0], 1)
        first = t.groups[0]
        self.assertEqual([(p.index, p.kind) for p in first], [(1, FULL), (2, HOLD), (3, HOLD), (4, HOLD)])
        self.assertEqual(first[0].dt, .17)
        self.assertEqual([(p.kind, p.hold_index) for p in t.groups[1][:3]],
                         [(CORRECTION, 1), (CORRECTION, 1), (REMAINDER, 1)])
        vector = np.zeros_like(gyro)
        for row in [*t.groups, t.tail]:
            self.assertEqual([p.index for p in row], sorted(p.index for p in row))
            for p in row:
                self.assertGreater(p.index, 0)
                vector[p.index] += p.angle(gyro)
        lengths = np.maximum(t.end - np.maximum(0., t.start), 0.)
        np.testing.assert_allclose(vector, gyro * lengths[:, None], atol=1e-14, rtol=1e-12)
        np.testing.assert_allclose([sum(p.dt for p in row) for row in t.groups], np.diff(np.r_[0., t.mag]), atol=1e-14, rtol=0)
        g, packed = torch.from_numpy(gyro[None]), tensors(t)
        angles = piece_angles(g, packed)[0]
        turns = gyro_turn(g, packed)[0].numpy()
        for k, row in enumerate(t.groups):
            np.testing.assert_allclose(angles[k, :len(row)], [p.angle(gyro) for p in row], atol=1e-14, rtol=0)
            attitude, _ = transport_pieces([1., 0., 0., 0.], gyro, row, np.zeros(3))
            self.assertLess(qangle(attitude, turns[k]), 1e-12)

    def test_mekf_bias_and_covariance(self):
        t = self.timing
        gyro = self.gyro.copy()
        gyro[:, :2] = 0.
        zero = np.zeros((len(t.mag), 3))
        data = dict(self.data, gyro_raw_rad_s=gyro, mag_raw_uT=zero, B_I_uT=zero)
        identity, bias, cov = np.array([1., 0., 0., 0.]), np.array([0., 0., .02]), np.eye(6) * .01
        noise = dict(Q=1e-5, Qb=1e-6, R=.2)
        result = run_mekf_from_initial(data, identity, bias, cov, trace=True, **noise)
        lengths = np.maximum(t.end - np.maximum(0., t.start), 0.)
        angle = np.sum((gyro - bias) * lengths[:, None], axis=0)
        self.assertLess(qangle(result["final_q"], qexp(angle)), 1e-12)
        for group in [*t.groups, t.tail]:
            for p in group:
                if p.kind != CORRECTION:
                    _, _, cov = mekf_propagate(identity, bias, cov, p.rate(gyro), p.dt, noise["Q"], noise["Qb"])
        np.testing.assert_array_equal(result["final_P"], cov)
        traced = run_mekf_window(data, dict(gyro_rad_s=.01, mag_uT=.1), gyro_diagnostics=True,
                                 initial=dict(q0=identity, b0=bias, P0=np.eye(6)))
        np.testing.assert_allclose(traced["gyro_rate_rad_s"][1:], gyro[1:] - bias, atol=1e-14, rtol=0)
        np.testing.assert_array_equal(traced["gyro_rate_rad_s"][0], gyro[0])

    def test_update_uses_only_arrived_gyro(self):
        t = self.timing
        future = self.gyro.copy()
        future[t.arrival > t.mag[0]] += [.3, -.4, .5]
        changed = future.copy()
        changed[t.counts[1] - 1] += [.1, .2, -.1]
        field = np.tile([12., 15., -7.], (len(t.mag), 1))
        initial = dict(q0=[1., 0., 0., 0.], b0=[.003, -.007, .01], P0=np.eye(6))
        def run(g):
            data = dict(self.data, gyro_raw_rad_s=g, B_I_uT=field, mag_raw_uT=field)
            return run_mekf_from_initial(data, **initial, Q=1e-6, R=.2, trace=True)["trace"]
        ref, other = run(self.gyro), run(future)
        for key in ref:
            np.testing.assert_array_equal(ref[key][0].view(np.uint64), other[key][0].view(np.uint64), err_msg=key)
        self.assertFalse(np.array_equal(ref["qpost"][0], run(changed)["qpost"][0]))
        packed = tensors(t, length=1)
        turns = [gyro_turn(torch.from_numpy(g[None]), packed) for g in (self.gyro, future, changed)]
        self.assertTrue(torch.equal(turns[0], turns[1]))
        self.assertFalse(torch.equal(turns[0], turns[2]))

    def test_pending_intervals_at_raw_start(self):
        end = np.arange(1, 489) / 8
        mag = np.arange(61) + .598
        arrival = end.copy()
        arrival[(end >= 59.375) & (end <= 59.625)] = 59.68
        t = window_timing(measured(end, arrival, mag, 0.))
        raw = np.random.default_rng(58).normal(scale=.01, size=(len(end), 3))
        corrected = raw + [.02, -.01, .04]
        field = np.column_stack((np.cos(mag / 9), np.sin(mag / 8), np.ones_like(mag)))
        sigmas = dict(gyro_rad_s=.01, mag_uT=.1)
        initial = initialize_raw60(raw, field, field, sigmas, timing=t)
        prefix = initial["gyro_prefix_hold"]
        before = [p for p in t.groups[59] if p.kind == HOLD]
        after = [p for p in t.groups[60] if p.index in {h.index for h in before}]
        self.assertEqual([p.kind for p in after], [CORRECTION, CORRECTION, REMAINDER])
        self.assertEqual({p.hold_index for p in after + before}, {prefix[0]})
        first = t.gyro_slice_start(60, 1)
        g = torch.from_numpy(corrected[None, first:t.counts[61]])
        angles = piece_angles(g, tensors(t, 60, 1, first, prefix))[0, 0].numpy()
        for j, (hold, p) in enumerate(zip(before, after, strict=True)):
            target = corrected[p.index] * (t.end[p.index] - t.start[p.index])
            np.testing.assert_allclose(hold.angle(raw) + p.angle(corrected, prefix), target, atol=1e-14, rtol=0)
            np.testing.assert_allclose(angles[j], p.angle(corrected, prefix), atol=1e-14, rtol=0)
        trusted = initialize_trusted60(corrected, field, field, sigmas,
                                      dict(u=np.zeros(3), s1=1., s3=1., alpha=.5, gamma=.01, t_max=20),
                                      timing=t)
        calibrated = initialize_raw60(corrected, field, field, sigmas, timing=t)
        for init in (trusted, calibrated):
            recorded = init["gyro_prefix_hold"]
            for hold, p in zip(before, after, strict=True):
                target = corrected[p.index] * (t.end[p.index] - t.start[p.index])
                np.testing.assert_allclose(hold.angle(corrected) + p.angle(corrected, recorded), target, atol=1e-14, rtol=0)

    def test_changed_hold_across_multiple_observations(self):
        end = np.array([-.3, .1, 2.9, 3.2])
        t = window_timing(measured(end, [-.2, .35, 2.92, 3.22], np.arange(4) + .2, -.4))
        rates = self.gyro[:len(end)]
        parts = [p for group in t.groups for p in group if p.index == 2]
        self.assertEqual([p.hold_index for p in parts], [0, 1, 1, 1])
        expected = rates[2] * (end[2] - end[1])
        np.testing.assert_allclose(sum(p.angle(rates) for p in parts), expected, atol=1e-14, rtol=0)
        # 첫 관측까지 실제로 사용한 원시값만 남기고 이후 유지값은 보정값에서 읽는다.
        prefix = t.prefix_hold(1, rates)
        corrected = rates + [.1, -.2, .3]
        applied = parts[0].angle(rates) + sum(p.angle(corrected, prefix) for p in parts[1:])
        np.testing.assert_allclose(applied, corrected[2] * (end[2] - end[1]), atol=1e-14, rtol=0)
        first = t.gyro_slice_start(1, 3)
        array = piece_angles(torch.from_numpy(corrected[None, first:]), tensors(t, 1, 3, first, prefix))
        for k, row in enumerate(t.groups[1:]):
            np.testing.assert_allclose(array[0, k, :len(row)], [p.angle(corrected, prefix) for p in row], atol=1e-14, rtol=0)

    def test_no_zero_hold_with_flight_history(self):
        end = np.arange(-64 * 8 + 1, 5400 * 8 + 1) / 8
        t = window_timing(measured(end, end + .086, np.arange(5400) + .598, -64.))
        self.assertGreaterEqual(t.counts[0], 510)
        self.assertEqual(sum(p.hold_index == -1 for group in t.groups for p in group if p.kind == HOLD), 0)

    def test_history_arriving_after_origin(self):
        end = np.array([-.2, 0., .4, 1.1])
        t = window_timing(measured(end, [.1, .15, .5, 1.2], np.array([.2]), -.3))
        packed = tensors(t)
        self.assertEqual((t.counts[0], t.history_count), (0, 2))
        self.assertEqual((packed["first_index"].item(), packed["last_index"].item()), (2, 1))
        self.assertEqual([(p.index, p.hold_index) for p in t.groups[0]], [(2, 1)])
        missing = window_timing(measured(end, [.3, .35, .5, 1.2], np.array([.2]), -.3))
        self.assertIsNone(missing.prefix_hold(1, self.gyro))
        np.testing.assert_array_equal(missing.groups[0][0].angle(self.gyro), np.zeros(3))

    def test_missing_at_next_magnetic_observation(self):
        end = np.array([.1, .6, 1.4, 2.3])
        mag = np.arange(3) + .2
        # 첫 갱신에서 보류한 첫 구간을 두 번째 갱신에서도 정산할 수 없다.
        late = np.array([1.201, 1.21, 1.4, 2.3])
        with self.assertRaisesRegex(ValueError, "다음 자력계 관측까지 도착"):
            window_timing(measured(end, late, mag, 0.))

    @torch.no_grad()
    def test_calibrated_rotations_after_initialization(self):
        from types import SimpleNamespace

        from checks.test_split_timing import calibrated_sensor
        from srcs.attitude.quaternion import qconj, qmul, qnormalize
        from srcs.filters.sensor_nn_mekf import run_sensor_nn_mekf
        from srcs.filters.split_filter import SplitKalmanNet, run_split, trusted_acquisition
        from srcs.training.data import calibrated_acquisition
        from srcs.training.sensors import _mag_check_priors

        mag = np.arange(64) + .598
        end = np.arange(-511, 64 * 8 + 1) / 8 + .02
        arrival = end + .08
        arrival[(end > 59.37) & (end < 59.65)] = 59.70
        w = measured(end, arrival, mag, end[0] - .125)
        t = window_timing(w)
        self.assertEqual([p.kind for p in t.groups[60][:3]], [CORRECTION, CORRECTION, REMAINDER])
        raw = np.column_stack((np.sin(end), np.cos(end / 3), np.sin(end * 2))) * .015
        field = np.column_stack((20. + np.cos(mag / 9), 18. * np.sin(mag / 8), 5. + mag / 12))
        w.update(gyro_raw_rad_s=raw, mag_raw_uT=field.copy(), B_I_uT=field, _timing=t)
        sigmas = dict(gyro_rad_s=.01, mag_uT=.1)
        sensor = calibrated_sensor().eval()
        gain = SplitKalmanNet(30., initial_gain_scale=0., context=True, options={"feature_sources": ["mag_check"]})
        gate = dict(u=np.zeros(3), s1=1., s3=1., alpha=.5, gamma=.01, t_max=20)
        gain.start_gate = gate
        # 전체 원본 이력을 한 번에 넣은 CNN 출력이 구간별 학습·추론의 기준이다.
        all_rows = sensor.outputs(torch.from_numpy(raw[None]), torch.from_numpy(field[None]),
                                  gyro_dt=torch.from_numpy((t.end - t.start)[None]), return_hidden=False)
        corrected, corrected_mag = all_rows.gyro[0].numpy(), all_rows.mag[0].numpy()
        self.assertGreater(np.linalg.norm(corrected[t.counts[60]-1] - raw[t.counts[60]-1]), 1e-6)
        original = initialize_raw60(raw, field, field, sigmas, timing=t)
        ds = SimpleNamespace(sigmas=sigmas, gyro_dt_input="normalized", measurements=lambda i: w,
                             acquisition=lambda i, *, measurements: original)
        calibrated = calibrated_acquisition(w, sigmas, sensor)
        trusted = trusted_acquisition(w, sigmas, sensor, gate)
        self.assertEqual(trusted["T"], 60)
        calibrated_ref = initialize_raw60(corrected, corrected_mag, field, sigmas, timing=t)
        trusted_ref = initialize_trusted60(corrected, corrected_mag, field, sigmas, gate, timing=t)
        self.assertLess(qangle(calibrated["q60"], calibrated_ref["q60"]), 1e-12)
        self.assertLess(qangle(trusted["q_T"], trusted_ref["q_T"]), 1e-12)
        for mode, start, q_key in (("raw60", original, "q60"), ("calibrated60", calibrated, "q60"),
                                    ("trusted60", trusted, "q_T")):
            with self.subTest(mode=mode):
                prefix = t.prefix_hold(60, raw if mode == "raw60" else corrected)
                q = start[q_key]
                reference = []
                for group in t.groups[60:]:
                    for p in group:
                        q = qnormalize(qmul(q, qexp(p.angle(corrected, prefix))))
                    reference.append(q)
                # raw60과 믿을 초는 공개 실행 진입점에서도 시작 상태를 다시 구한다.
                initial = start if mode == "calibrated60" else mode
                split = run_split(w, sigmas, gain, sensor, initial=initial, trace=True, chunk_s=1)
                priors = _mag_check_priors(gain, sensor, ds, [0], len(mag), start=mode, acquisition=lambda i: trusted)
                for values in (split["trace"]["qprior"], split["qhat_wxyz"][60:], priors[0].numpy()):
                    self.assertLess(np.max(qangle(values, reference)), 1e-12)
                # VALID의 믿을 초 비교에서 MEKF는 같은 보정기로 구한 60초 시작을 쓴다.
                mekf_start = "raw60" if mode == "raw60" else calibrated
                mekf = run_sensor_nn_mekf(w, sigmas, sensor, initial=mekf_start, trace=True)
                dq = qmul(qconj(mekf["initial"]["q60"]), mekf["trace"]["qprior"][0])
                self.assertLess(qangle(dq, qmul(qconj(start[q_key]), reference[0])), 1e-12)


if __name__ == "__main__":
    unittest.main()
