"""전달 특징의 원소, 기울기와 진단용 추론 제한을 확인한다."""

from importlib import import_module
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

from checks.stage0_runtime import BASE_COPIES
from srcs.attitude.quaternion import body, qexp, qlog, qmul, qnormalize
from srcs.filters.sensor_nn_mekf import sensor_chunk
from srcs.filters.split_context import block_widths, context_blocks, raw_context, tangent_confidence
from srcs.filters.split_filter import run_split
from srcs.filters.split_gain import build_gain
from srcs.sensors.calibration import build_sensor
from srcs.training.options import FEATURE_SOURCES


NORM = {
    "fieldscale": 32.0, "alpha": 0.35,
    "gmean": [0.01, 0.001, -0.02], "gstd": [0.05, 0.02, 0.04],
    "gyro_cap_rad_s": 0.015,
    "gyro_S_inv": [[1.01, 0.03, 0.0], [0.01, 0.98, 0.02], [0.0, 0.04, 1.04]],
    "gyro_b": [0.02, -0.01, 0.003], "gyro_u_scale": [0.01, 0.03, 0.02],
    "gyro_u_cap": [0.002, 0.02, 0.01],
    "mmean": [20., 10., 7.], "mstd": [3., 3., 3.],
    "affine_C": [[1.1, 0., 0.], [0., 0.9, 0.], [0., 0., 1.]], "affine_d": [0.2, -0.1, 0.3],
}


def confidence(q, field, log_variance, rotation):
    # SVD로 얻은 접평면 기저를 평면 안에서 한 번 더 돌린다.
    direction = body(q, field)
    _, _, vh = np.linalg.svd(direction[:, None, :], full_matrices=True)
    basis = vh[:, 1:].transpose(0, 2, 1) @ np.array(
        [[np.cos(rotation), -np.sin(rotation)], [np.sin(rotation), np.cos(rotation)]])
    precision = basis.transpose(0, 2, 1) @ (np.exp(-log_variance)[:, :, None] * basis)
    return np.sort(-np.log(np.linalg.eigvalsh(precision)), axis=-1)


class SplitContextMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        rng = np.random.default_rng(3150)
        cls.g = torch.from_numpy(rng.normal(size=(2, 143, 3)) * 0.05)
        cls.m = torch.from_numpy(rng.normal(size=(2, 14, 3)) * 3 + [20, 10, 7])
        cls.field = torch.from_numpy(rng.normal(size=(2, 14, 3)) + [15, 6, 9])
        cls.q = torch.from_numpy(qexp(rng.normal(size=(2, 14, 3))))
        cls.labels = {"gyro": torch.from_numpy(rng.normal(size=(2, 140, 3)) * 0.02),
                      "mag": torch.from_numpy(rng.normal(size=(2, 14, 3)) + [18, 10, 5])}

    def sensor(self, mode):
        torch.manual_seed(31)
        sensor = build_sensor({**NORM, "gyro_nn": mode})
        with torch.no_grad():
            if mode != "affine":
                sensor.gyro.cnn[-1].weight.normal_(std=0.12)
                sensor.gyro.cnn[-1].bias.normal_(std=0.02)
            for axis in sensor.mag.axes:
                axis.output.weight.normal_(std=0.2)
        return sensor

    @torch.no_grad()
    def test_default_sensor_chunk_matches_reference(self):
        base = BASE_COPIES / "base-0373150"
        if not (base / "srcs/filters/sensor_nn_mekf.py").is_file():
            self.skipTest("기준 코드 사본이 필요합니다.")
        # 별도 패키지 이름으로 두 구현을 함께 열고 같은 가중치와 입력을 사용한다.
        with patch.object(sys, "path", [str(base.parent), *sys.path]), patch.object(sys, "dont_write_bytecode", True):
            reference_chunk = import_module(f"{base.name}.srcs.filters.sensor_nn_mekf").sensor_chunk
            reference_sensor = import_module(f"{base.name}.srcs.sensors.calibration").build_sensor
        rng = np.random.default_rng(3150)
        gyro = torch.from_numpy(rng.normal(0, 0.05, (1, 900, 3)))
        mag = torch.from_numpy(rng.normal(20, 3, (1, 90, 3)))
        for mode in ("legacy", "affine", "affine_cnn"):
            current = self.sensor(mode)
            original = reference_sensor({**NORM, "gyro_nn": mode})
            original.load_state_dict(current.state_dict())
            for start in (0, 60, 73):
                for hidden in (True, False):
                    with self.subTest(gyro_nn=mode, start=start, return_hidden=hidden):
                        expected = reference_chunk(original, gyro, mag, start, start + 7, return_hidden=hidden)
                        actual = sensor_chunk(current, gyro, mag, start, start + 7, return_hidden=hidden, details=False)
                        self.assertEqual(len(actual), 4)
                        for a, b in zip(actual, expected, strict=True):
                            if b is None:
                                self.assertIsNone(a)
                            else:
                                self.assertTrue(torch.equal(a, b))

    @torch.no_grad()
    def test_calibrator_outputs(self):
        for mode in ("legacy", "affine", "affine_cnn"):
            with self.subTest(mode=mode):
                sensor = self.sensor(mode)
                result = []
                if mode != "affine":
                    hook = sensor.gyro.cnn[-1].register_forward_hook(lambda module, args, output: result.append(output))
                out = sensor.outputs(self.g, self.m, active_start=3, details=True)
                if mode != "affine":
                    hook.remove()
                ordinary = sensor.outputs(self.g, self.m, active_start=3)
                self.assertTrue(torch.equal(out.gyro, ordinary.gyro))
                self.assertIsNone(ordinary.gyro_ratio)
                self.assertIsNone(ordinary.gyro_correction)
                if mode == "affine":
                    self.assertIsNone(out.hg)
                    self.assertIsNone(out.gyro_ratio)
                    self.assertIsNone(out.gyro_correction)
                    continue
                self.assertTrue(torch.equal(out.hg, ordinary.hg))
                cap = sensor.gyro.residual_cap.numpy()
                delta = result[0][:, :, -140:].transpose(1, 2).numpy() * sensor.gyro.gyro_std.numpy()
                expected_ratio = np.tanh(delta / cap)
                np.testing.assert_allclose(out.gyro_ratio, abs(expected_ratio), rtol=1e-14, atol=1e-15)
                np.testing.assert_allclose(out.gyro_correction, cap * expected_ratio, rtol=1e-14, atol=1e-16)
                if mode == "legacy":
                    base = self.g[:, 3:].numpy()
                else:
                    base = (self.g[:, 3:].numpy() - NORM["gyro_b"]) @ np.array(NORM["gyro_S_inv"]).T
                np.testing.assert_allclose(out.gyro, base + cap * expected_ratio, rtol=0, atol=1e-15)

    @torch.no_grad()
    def test_window_ema_elapsed_seconds(self):
        out = self.sensor("affine").outputs(self.g, self.m, active_start=3, details=True)
        dt = self.field.new_tensor([1., .5])
        args = (["window"], out)
        _, _, previous = context_blocks(*args, self.field[:, 0], self.q[:, 0], 0, dt=dt)
        _, _, current = context_blocks(*args, self.field[:, 1], self.q[:, 1], 1, dt=dt, window=previous)
        x = torch.linalg.vector_norm(out.gyro[:, 10:20], dim=-1).mean(dim=1)
        y = out.mag[:, 1].norm(dim=-1) - self.field[:, 1].norm(dim=-1)
        for observed, prior, value in zip(current[:2], previous[:2], (x, y), strict=True):
            for axis, tau in enumerate((10, 60)):
                rate = 1 - np.exp(-dt.numpy() / tau)
                expected = prior[:, axis] + torch.from_numpy(rate) * (value - prior[:, axis])
                torch.testing.assert_close(observed[:, axis], expected, rtol=0, atol=1e-14)

    @torch.no_grad()
    def test_raw_vectors(self):
        for mode in ("legacy", "affine", "affine_cnn"):
            with self.subTest(mode=mode):
                out = self.sensor(mode).outputs(self.g, self.m, active_start=3, details=True)
                window = None
                raw_y = []
                for j in range(self.m.shape[1]):
                    samples = slice(10 * j, 10 * (j + 1))
                    gyro = out.gyro[:, samples].numpy()
                    mag, field, q = out.mag[:, j].numpy(), self.field[:, j].numpy(), self.q[:, j].numpy()
                    s = out.log_variance[:, j].numpy()
                    x = np.linalg.norm(gyro, axis=-1).mean(axis=1, keepdims=True)
                    y = np.linalg.norm(mag, axis=-1, keepdims=True) - np.linalg.norm(field, axis=-1, keepdims=True)
                    raw_y.append(y)
                    rates = 1 - np.exp(-1 / np.array([10., 60.]))
                    ema_g = np.repeat(x, 2, axis=1) if j == 0 else ema_g + rates * (x - ema_g)
                    ema_m = np.repeat(y, 2, axis=1) if j == 0 else ema_m + rates * (y - ema_m)
                    std_y = np.concatenate(raw_y[-10:], axis=1).std(axis=1, keepdims=True)
                    rotation = np.tile([1., 0., 0., 0.], (2, 1))
                    for sample in gyro.transpose(1, 0, 2):
                        rotation = qnormalize(qmul(rotation, qexp(sample * 0.1)))
                    dg = (gyro - self.labels["gyro"][:, samples].numpy()).mean(axis=1)
                    dm = mag - self.labels["mag"][:, j].numpy()
                    expected_g, expected_m = [], [out.hm[:, j], out.mu[:, j], s, y]
                    if mode != "affine":
                        expected_g += [out.hg[:, samples.stop - 1], out.gyro_correction[:, samples].mean(1),
                                       out.gyro_ratio[:, samples].mean(1)]
                    expected_g += [gyro.std(axis=1), ema_g, qlog(rotation), dg, np.linalg.norm(dg, axis=1, keepdims=True)]
                    eig = confidence(q, field, s, 0.37)
                    np.testing.assert_allclose(eig, confidence(q, field, s, -0.9), atol=1e-13)
                    self.assertTrue(np.all(eig[:, 0] <= eig[:, 1]))
                    expected_m += [ema_m, std_y, eig, dm, np.linalg.norm(dm, axis=1, keepdims=True)]
                    direction = body(q, field) / np.linalg.norm(field, axis=1, keepdims=True)
                    perpendicular = np.linalg.norm(np.cross(mag, direction), axis=1, keepdims=True)
                    expected_m += [np.log1p(abs(y)), np.log1p(perpendicular)]
                    g, m, window = raw_context(FEATURE_SOURCES, out, self.field[:, j], self.q[:, j], j,
                                                dt=self.field.new_ones(len(self.field)), labels=self.labels, window=window)
                    np.testing.assert_allclose(g, np.concatenate(expected_g, axis=1), rtol=0, atol=1e-13)
                    np.testing.assert_allclose(m, np.concatenate(expected_m, axis=1), rtol=0, atol=1e-13)
                widths = ((0, 192), (0, 7)) if mode == "affine" else ((240, 192), (6, 7))
                widths += ((5, 3), (3, 2), (3, 3), (1, 1), (0, 2))
                self.assertEqual(tuple(block_widths(k, mode) for k in FEATURE_SOURCES), widths)

    def test_tangent_plane_degeneracy(self):
        log_variance = torch.full((2, 3), 0.75, dtype=torch.float64)
        field = self.field[:, 0] * 1e-200
        result = tangent_confidence(self.q[:, 0], field, log_variance)
        torch.testing.assert_close(result, log_variance[:, :2], rtol=0, atol=1e-14)
        with self.assertRaisesRegex(ValueError, "기준장"):
            tangent_confidence(self.q[:, 0], torch.zeros_like(field), log_variance)

    def test_gradients_and_projection(self):
        sensor = self.sensor("legacy")
        out = sensor.outputs(self.g, self.m, active_start=3, details=True)
        g, m, _ = context_blocks(FEATURE_SOURCES, out, self.field[:, 0], self.q[:, 0], 0,
                                  dt=self.field.new_ones(len(self.field)), labels=self.labels)
        for blocks in (g, m):
            for name, value in blocks.items():
                self.assertEqual(value.requires_grad, name == "hidden")
        net = build_gain(NORM, True, options={"feature_sources": list(FEATURE_SOURCES)}).split
        xg, xm = torch.cat(tuple(g.values()), dim=-1), torch.cat(tuple(m.values()), dim=-1)
        zg, zm = net.project_context(xg, xm)
        a1, a2 = (xg.new_ones(2, 480) for _ in range(2))
        with torch.no_grad():
            net.mod_g.weight.fill_(0.01)
            net.mod_m.weight.fill_(0.02)
        sum(t.sum() for t in net.inject_context(a1, a2, zg, zm)).backward()
        for weight in (sensor.gyro.cnn[1].weight, sensor.mag.axes[0].hidden[-1].weight,
                       net.project_g.weight, net.project_m.weight, net.mod_g.weight, net.mod_m.weight):
            self.assertTrue(torch.isfinite(weight.grad).all())
            self.assertGreater(weight.grad.abs().max().item(), 0.)

    def test_single_window_diagnostics(self):
        for option, pattern in (({"feature_control": "batch_roll"}, "batch_roll"),
                                ({"feature_sources": ["oracle_vector"]}, "oracle_vector")):
            model = build_gain(NORM, True, options=option)
            with self.assertRaisesRegex(ValueError, pattern):
                run_split({}, {}, model)
            if pattern == "batch_roll":
                with self.assertRaisesRegex(ValueError, pattern):
                    run_split({}, {}, model, allow_diagnostic=True)
                with self.assertRaisesRegex(ValueError, pattern):
                    model.split.project_context(torch.zeros(1, 240), torch.zeros(1, 192))


if __name__ == "__main__":
    unittest.main()
