"""합성 관측을 이용해 믿을 초 선택, 정지, 자세 및 필터 추적 시작을 검사한다."""

import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from srcs.attitude.quaternion import qmul, qnormalize, rotmat, skew
from srcs.filters.acquisition import InsufficientGeometryError, transport_magnetometer, wahba
from srcs.filters.mag_gate import MagGate
from srcs.filters.split_filter import SplitKalmanNet, run_split, trusted_acquisition
from srcs.filters.trusted_start import initialize_trusted60
from srcs.sensors.calibration import build_sensor


SIGMAS = {"mag_uT": 0.5, "gyro_rad_s": 0.03}
GATE = {"u": np.array([0.15, -1.2, -0.02]), "s1": 1., "s3": 2., "alpha": 0.3, "gamma": 0.05, "t_max": 5}


def observations(n_bad, *, n=300, rate=1):
    t = np.arange(1, n + 1)
    field = np.column_stack((25 + 3 * np.cos(t / 17), 6 * np.sin(t / 13), np.full(n, 19.)))
    gyro = np.tile([0., 0., 0.017], (n * rate, 1))
    mag = Rotation.from_rotvec(np.outer(-0.017 * t, [0., 0., 1.])).apply(field)
    mag[:n_bad] *= 1.8
    return gyro, mag, field


def independent(gyro, mag, field):
    edges = np.arange(len(gyro) + 1, dtype=np.float64)
    m0, rels = np.empty_like(mag), np.empty((len(mag), 4))
    rel = np.array([1., 0., 0., 0.])
    for j in range(len(mag)):
        rel, m0[j] = transport_magnetometer(rel, gyro[j:j+1], edges[j:j+2], mag[j])
        rels[j] = rel

    def gate_w():
        u, s1, s3 = GATE["u"], GATE["s1"], GATE["s3"]
        w = np.empty(len(m0))
        x = np.empty((len(m0), 2))
        size = np.abs(np.linalg.norm(m0, axis=1) - np.linalg.norm(field, axis=1))
        c, b, age = m0[0].copy(), field[0].copy(), 0.
        for j in range(len(m0)):
            r, db = m0[j] - c, field[j] - b
            d3 = abs(np.linalg.norm(r) - np.linalg.norm(db))
            x1 = (size[j] / s1) ** 2
            x3 = d3**2 / (s3**2 + (GATE["gamma"] * age)**2) if j else 0.
            x[j] = (x1, x3)
            logit = 2 + 4 * (u[0] + u[1] * np.log1p(x1) + u[2] * np.log1p(x3))
            w[j] = 1 / (1 + np.exp(-logit))
            if j:
                c, b = c + GATE["alpha"] * w[j] * r, b + GATE["alpha"] * w[j] * db
                age = (1 - w[j]) * (age + 1)
                if age >= GATE["t_max"]:
                    c, b, age = m0[j].copy(), field[j].copy(), 0.
        return w, x

    def solve(m0, field, keep):
        if keep.sum() < 2:
            return None
        try:
            return wahba(field[keep].T @ m0[keep])
        except InsufficientGeometryError:
            return None

    weights, inputs = gate_w()
    T = next((t for t in range(60, 301, 10) if (weights[:t] >= 0.5).sum() >= 60), 300)
    keep = weights[:T] >= 0.5
    R = solve(m0[:T], field[:T], keep)
    count = int(keep.sum())
    fallback = R is None
    if fallback:
        keep[:] = True
        R = wahba(field[:T].T @ m0[:T])
    q = qnormalize(qmul(Rotation.from_matrix(R).as_quat(scalar_first=True), rels[T - 1]))
    info = sum(skew(B).T @ skew(B) / SIGMAS["mag_uT"]**2 for B in field[:T][keep])
    cov = np.linalg.inv(rotmat(q).T @ info @ rotmat(q) + np.eye(3) / np.deg2rad(60.)**2)
    P = np.zeros((6, 6))
    P[:3, :3] = (cov + cov.T) / 2 + np.eye(3) * SIGMAS["gyro_rad_s"]**2 * T
    P[3:, 3:] = np.eye(3) * SIGMAS["gyro_rad_s"]**2
    return T, weights[:T], q, P, count, fallback, inputs[:T]


def acquire(data):
    t = np.arange(1, len(data[1]) + 1)
    return initialize_trusted60(*data, SIGMAS, GATE, gyro_t_s=t, mag_t_s=t, gyro_nominal_hz=1)


class TrustedAcquisitionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def compare_reference(self, data, expected_t, fallback):
        T, weights, q, P, count, all_seconds, inputs = independent(*data)
        result = acquire(data)
        self.assertEqual((T, all_seconds), (expected_t, fallback))
        self.assertEqual((result["T"], result["trusted_count"], result["fallback_all"]), (T, count, fallback))
        np.testing.assert_array_equal(result["q_T"], q)
        np.testing.assert_array_equal(result["w"], weights)
        np.testing.assert_allclose(result["P_T"], P, rtol=1e-13, atol=1e-15)
        np.testing.assert_array_equal(result["bias_T"], np.zeros(3))
        gate = MagGate("log_linear")
        with torch.no_grad():
            gate.u.copy_(torch.from_numpy(GATE["u"]))
            torch_weights = gate(*torch.from_numpy(inputs.T)).numpy()
        np.testing.assert_allclose(weights, torch_weights, atol=1e-15, rtol=1e-15)
        return result

    def test_stop_and_less_than_two(self):
        for n_bad, stop, fallback in ((0, 60, False), (13, 80, False), (250, 300, False), (299, 300, True)):
            with self.subTest(n_bad=n_bad):
                self.compare_reference(observations(n_bad), stop, fallback)

    def test_geometry_fallback(self):
        gyro, mag, field = observations(0)
        gyro[:] = 0.
        field[:60] = [20., 0., 0.]
        mag[:] = field
        mag[60:] *= 2.
        # 먼저 만나는 정지 시점의 고른 방향은 모두 평행하다.
        field[0], mag[0] = [0., 25., 0.], [0., 50., 0.]
        mag[60], field[60] = [20., 0., 0.], [20., 0., 0.]
        self.compare_reference((gyro, mag, field), 70, True)
        field[:] = [20., 0., 0.]
        mag[:] = field
        with self.assertRaisesRegex(RuntimeError, "서로 다른 자기장 방향이 부족해 초기 자세를 결정할 수 없습니다."):
            acquire((gyro, mag, field))

    def test_later_measurements_have_no_effect(self):
        data = observations(16)
        before = acquire(data)
        stop = before["T"]
        for rows in data:
            rows[stop:] = np.nan
        after = acquire(data)
        for key in before:
            np.testing.assert_array_equal(after[key], before[key])

    def test_run_split_tracks_from_saved_or_computed_start(self):
        class IdentitySensor(torch.nn.Module):
            def forward(self, packet):
                return packet["g"], None, packet["m"], None
        gyro, mag, field = observations(14, n=92, rate=10)
        data = {"gyro_raw_rad_s": gyro, "mag_raw_uT": mag, "B_I_uT": field,
                "gyro_t_s": np.arange(1, len(gyro) + 1) / 10, "mag_t_s": np.arange(1, len(mag) + 1)}
        sensor = IdentitySensor()
        model = SplitKalmanNet(33., mag_gate=MagGate("log_linear"))
        model.start_gate = GATE
        result = run_split(data, SIGMAS, model, sensor, initial="trusted60", trace=True)
        initial = result["initial"]
        self.assertEqual((initial["tracking_start_s"], initial["T"], initial["fallback_all"]), (80, 80, False))
        self.assertTrue(np.isnan(result["qhat_wxyz"][:80]).all())
        self.assertTrue(np.isfinite(result["qhat_wxyz"][80:]).all())
        np.testing.assert_array_equal(result["trace"]["time"], np.arange(81, 93))
        np.testing.assert_array_equal(result["initial_state"].q.numpy(), model.initial_state(initial["q_T"][None]).q.numpy())
        with patch("srcs.filters.split_filter.trusted_acquisition", side_effect=AssertionError):
            saved = run_split(data, SIGMAS, model, sensor, initial=initial)
        np.testing.assert_array_equal(saved["qhat_wxyz"].view(np.uint64), result["qhat_wxyz"].view(np.uint64))

    def test_calibration_does_not_mix_future_measurements_into_start(self):
        norm = dict(gmean=np.zeros(3), gstd=np.ones(3), gyro_cap_rad_s=.01,
                    mmean=np.zeros(3), mstd=np.full(3, 30.), affine_C=np.eye(3), affine_d=np.zeros(3))
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(17)
            sensor = build_sensor(norm).eval()
            sensor.gyro.cnn[-1].weight.normal_(std=.02)
            for axis in sensor.mag.axes:
                axis.output.weight[0].normal_(std=.02)
        gyro, mag, field = observations(14, n=100, rate=10)
        window = {"gyro_raw_rad_s": gyro, "mag_raw_uT": mag, "B_I_uT": field}
        before = trusted_acquisition(window, SIGMAS, sensor, GATE)
        T = before["T"]
        self.assertEqual(T, 80)
        # T는 보정 NN의 30초 묶음 안쪽에 있다.
        gyro[T * 10:] += .7
        mag[T:] -= 30.
        field[T:] *= 2.
        after = trusted_acquisition(window, SIGMAS, sensor, GATE)
        for key in before:
            np.testing.assert_array_equal(after[key], before[key])


if __name__ == "__main__":
    unittest.main()
