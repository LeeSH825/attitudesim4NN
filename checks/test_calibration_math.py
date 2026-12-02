"""합성 TRAIN·VALID로 보정 통계, 목적함수, 구간 추론과 난수 순서를 검사한다."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from checks.compare_options_fixture import GYRO_B, GYRO_S, PROFILE, make_dataset
from srcs.filters.sensor_nn_mekf import sensor_chunk
from srcs.filters.split_filter import run_split
from srcs.filters.split_gain import build_gain
from srcs.sensors.calibration import build_sensor
from srcs.training.data import TrainingData, _GyroAffineFit, fit_norm, make_batch
from srcs.training.gain import make_optimizers, train_round, training_schedule
from srcs.training.sensors import direction_loss, loss_scales, pretrain_sensor, refit_context, sensor_outputs


class CalibrationMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        tmp = Path(__file__).resolve().parents[1] / ".tmp"
        tmp.mkdir(exist_ok=True)
        cls.directory = TemporaryDirectory(dir=tmp)
        cls.addClassCleanup(cls.directory.cleanup)
        path = make_dataset(Path(cls.directory.name) / "data")
        cls.ds = TrainingData(path, PROFILE)
        cls.norm = fit_norm(cls.ds)
        cls.affine = fit_norm(cls.ds, gyro_nn="affine")

    def model(self, gyro, seed=11):
        torch.manual_seed(seed)
        norm = self.norm if gyro == "legacy" else {**self.affine, "gyro_nn": gyro}
        return build_sensor(norm)

    def test_regression_and_scales(self):
        for duration in (80, 120, 220):
            with self.subTest(window_s=duration):
                ds = self.ds
                if duration != ds.window_s:
                    path = make_dataset(Path(self.directory.name) / f"window-{duration}", duration=duration)
                    ds = TrainingData(path, PROFILE)
                self.check_regression_and_scales(ds)

    def check_regression_and_scales(self, ds):
        with patch.object(ds, "window", wraps=ds.window) as read:
            fitted = fit_norm(ds, gyro_nn="affine_cnn")
        self.assertEqual([args.args[0] for args in read.call_args_list], ds.ids("TRAIN"))
        if ds is self.ds:
            self.assertEqual(fitted, {**self.affine, "gyro_nn": "affine_cnn"})
        self.assertFalse(fitted["gyro_affine_fallback"])
        self.assertEqual(fitted["gyro_affine_windows"], 4)
        self.assertEqual(fitted["gyro_affine_block_s"], 100)
        self.assertNotIn("gyro_affine_block_s", self.norm)
        np.testing.assert_allclose(fitted["gyro_S"], GYRO_S, atol=2e-5)
        np.testing.assert_allclose(fitted["gyro_b"], GYRO_B, atol=2e-7)
        windows = [ds.window(i) for i in ds.ids("TRAIN")]
        true = [w["gyro_true_rad_s"] for w in windows]
        raw = [w["gyro_raw_rad_s"] for w in windows]

        def centered(values):
            length = min(1000, len(values))
            blocks = values[:len(values) // length * length].reshape(-1, length, 3)
            return (blocks - blocks.mean(axis=1, keepdims=True)).reshape(-1, 3)

        design = [centered(w) for w in true]
        response = [centered(g) for g in raw]
        x = np.concatenate(design)
        beta = np.linalg.lstsq(x, np.concatenate(response), rcond=None)[0]
        np.testing.assert_allclose(fitted["gyro_S"], beta.T, atol=1e-12, rtol=0)
        inverse = np.linalg.inv(x.T @ x)
        score = np.stack([a.T @ (y - a @ beta) for a, y in zip(design, response)])
        for axis in range(3):
            h = score[:, :, axis]
            cov = inverse @ (h.T @ h) @ inverse.T * len(h) / (len(h) - 1)
            np.testing.assert_allclose(fitted["gyro_S_se"][axis], np.sqrt(np.diag(cov)), atol=1e-12, rtol=0)
        residuals = [g - w @ beta for g, w in zip(raw, true)]
        b = np.concatenate(residuals).mean(axis=0)
        cluster_sums = np.stack([(r - b).sum(axis=0) for r in residuals])
        count = sum(map(len, raw))
        groups = len(raw)
        b_se = np.sqrt((cluster_sums**2).sum(axis=0) * groups / (groups - 1)) / count
        np.testing.assert_allclose(fitted["gyro_b"], b, atol=1e-14, rtol=0)
        np.testing.assert_allclose(fitted["gyro_b_se"], b_se, atol=1e-14, rtol=0)
        u = [np.linalg.solve(beta.T, (g - b).T).T for g in raw]
        sample = np.concatenate([g[::10] for g in u])
        mad = np.median(abs(sample - np.median(sample, axis=0)), axis=0)
        errors = np.concatenate([(g - w)[:len(w) // 600 * 600].reshape(-1, 600, 3).mean(axis=1)
                                 for g, w in zip(u, true)])
        np.testing.assert_allclose(fitted["gyro_u_scale"], np.maximum(1.4826 * mad, 1e-6))
        np.testing.assert_allclose(fitted["gyro_u_cap"], np.maximum(3 * errors.std(axis=0), 1e-9))
        np.testing.assert_allclose(fitted["gyro_S_inv"], np.linalg.inv(beta.T), atol=1e-12)

    def test_slow_bias_during_maneuvers(self):
        t = (np.arange(3000) + 0.5) / 10
        maneuvers = 0.02 * np.cos(2 * np.pi * t[:, None] / [20., 25., 10.])
        fit = _GyroAffineFit()
        true, raw = [], []
        for window in range(4):
            drift = window - 1.5 + (t - 150.) / 300.
            w = maneuvers.copy()
            w[:, 0] += 0.04 * drift
            bias = GYRO_B + drift[:, None] * [0.0006, -0.0003, 0.0001]
            g = w @ GYRO_S.T + bias
            fit.add(g, w)
            true.append(w)
            raw.append(g)
        fitted = fit.result("affine")
        self.assertFalse(fitted["gyro_affine_fallback"])
        w = np.concatenate(true)
        intercept_design = np.column_stack((w, np.ones(len(w))))
        old_beta = np.linalg.lstsq(intercept_design, np.concatenate(raw), rcond=None)[0]
        tolerance = 0.002
        self.assertLessEqual(np.max(np.abs(fitted["gyro_S"] - GYRO_S)), tolerance)
        self.assertGreater(np.max(np.abs(old_beta[:3].T - GYRO_S)), tolerance)

    def test_constant_rotation_within_blocks(self):
        # 구간 사이에는 세 축의 변화가 있지만 각 구간 안에는 변화가 없다.
        levels = np.diag([0.013, -0.023, 0.032])
        fit = _GyroAffineFit()
        for i in range(3):
            w = np.repeat(levels[[i, (i + 1) % 3]], 1000, axis=0)
            fit.add(w @ GYRO_S.T + GYRO_B, w)
        fitted = fit.result("affine")
        self.assertTrue(fitted["gyro_affine_fallback"])
        np.testing.assert_array_equal(fitted["gyro_S"], np.eye(3))
        self.assertEqual(fitted["gyro_S_se"], [[None] * 3 for _ in range(3)])

    def test_low_rotation_fallback(self):
        ds = TrainingData(make_dataset(Path(self.directory.name) / "still", rotating=False), PROFILE)
        for dataset in (ds, self.ds):
            original = dataset.window

            def window(index):
                row = original(index)
                if dataset is self.ds:
                    # 창마다 서로 다른 척도 오차를 넣어 유한한 큰 표준오차를 만든다.
                    return {**row, "gyro_raw_rad_s": row["gyro_raw_rad_s"] + index * 0.2 * row["gyro_true_rad_s"]}
                return row

            with patch.object(dataset, "window", side_effect=window):
                fitted = fit_norm(dataset, gyro_nn="affine")
                windows = [dataset.window(i) for i in dataset.ids("TRAIN")]
            self.assertTrue(fitted["gyro_affine_fallback"])
            for key in ("gyro_S", "gyro_S_inv"):
                np.testing.assert_array_equal(fitted[key], np.eye(3))
            diff = [w["gyro_raw_rad_s"] - w["gyro_true_rad_s"] for w in windows]
            np.testing.assert_allclose(fitted["gyro_b"], np.concatenate(diff).mean(axis=0))
            if dataset is self.ds:
                self.assertGreater(max(np.diag(fitted["gyro_S_se"])), 0.001)

    def test_gyro_architectures(self):
        models = {mode: self.model(mode) for mode in ("legacy", "affine", "affine_cnn")}
        self.assertFalse(list(models["affine"].gyro.parameters()))
        self.assertIsNone(models["affine"].gyro(torch.ones(1, 4, 3, dtype=torch.float64))[1])
        raw = self.ds.window(1)["gyro_raw_rad_s"][50:130]
        expected = (raw - self.affine["gyro_b"]) @ np.array(self.affine["gyro_S_inv"]).T
        for mode, model in models.items():
            for key, value in model.mag.state_dict().items():
                self.assertTrue(torch.equal(value, models["legacy"].mag.state_dict()[key]))
            if mode != "legacy":
                result, _ = model.gyro(torch.from_numpy(raw[None]), active_start=3)
                np.testing.assert_allclose(result.detach()[0], expected[3:], atol=1e-16)
            for different, other in models.items():
                if mode != different:
                    with self.assertRaises(RuntimeError):
                        model.load_state_dict(other.state_dict(), strict=True)
        for key, value in models["legacy"].gyro.cnn.state_dict().items():
            self.assertTrue(torch.equal(value, models["affine_cnn"].gyro.cnn.state_dict()[key]))
        with self.assertRaises(ValueError):
            build_sensor({**self.norm, "gyro_nn": "unknown"})

    @torch.no_grad()
    def test_chunk_alignment(self):
        ds = self.ds
        i = ds.ids("VALID")[0]
        window = ds.window(i)
        gyro = torch.tensor(window["gyro_raw_rad_s"])[None]
        mag = torch.tensor(window["mag_raw_uT"])[None]
        data = {**window, "gyro_t_s": np.arange(1, gyro.shape[1] + 1) / 10,
                "mag_t_s": np.arange(1, ds.window_s + 1)}
        for mode in ("legacy", "affine", "affine_cnn"):
            with self.subTest(gyro_nn=mode):
                sensor = self.model(mode)
                if mode != "affine":
                    sensor.gyro.cnn[-1].weight.normal_(std=0.01)
                for axis in sensor.mag.axes:
                    axis.output.weight[0].normal_(std=0.1)
                inputs, _ = make_batch(ds, [i], 60, 60, include_qinit=False)
                full = sensor_outputs(sensor, inputs)
                gain = build_gain(self.norm, context=mode != "affine")
                if gain.split.use_context:
                    gain.split.mod_g.weight.normal_(std=0.01)
                    gain.split.l4[-1].weight.normal_(std=0.01)
                initial = ds.acquisition(i)
                q = run_split(data, ds.sigmas, gain, sensor, 60, initial=initial)["qhat_wxyz"]
                for chunk in (30, 10):
                    pieces = [sensor_chunk(sensor, gyro, mag, start, start + chunk)
                              for start in range(60, 120, chunk)]
                    for part, origin in zip(zip(*pieces), (full.gyro, full.hg, full.mag, full.hm)):
                        if origin is None:
                            self.assertTrue(all(k is None for k in part))
                        else:
                            torch.testing.assert_close(torch.cat(part, dim=1), origin, rtol=1e-12, atol=1e-12)
                    tracked = run_split(data, ds.sigmas, gain, sensor, chunk, initial=initial)
                    np.testing.assert_allclose(tracked["qhat_wxyz"], q, rtol=1e-12, atol=1e-12)

    def test_direction_loss(self):
        a = torch.tensor([[1., 1e-14, 0.], [0., 2., -1.], [1., 1., 0.]], dtype=torch.float64,
                         requires_grad=True)
        b = torch.tensor([[1., 0., 0.], [2., -1., 1.], [2., 2., 0.]], dtype=torch.float64)
        cross = np.linalg.norm(np.cross(a.detach().numpy(), b.numpy()), axis=-1)
        theta = np.arctan2(cross, (a.detach().numpy() * b.numpy()).sum(axis=-1))
        loss = direction_loss(a, b)
        self.assertAlmostEqual(loss.item(), np.mean(theta**2), places=14)
        loss.backward()
        self.assertTrue(torch.isfinite(a.grad).all())

    def test_scaled_objectives_and_pretrain_rng(self):
        ds = self.ds
        for mode, seed in (("legacy", 11), ("direction", 12)):
            sensor = self.model("affine")
            gain = build_gain(self.norm)
            scales = loss_scales(sensor, ds, mag_nn=mode)
            self.assertEqual(len(scales), 3 + (mode == "direction"))
            self.assertEqual(refit_context(gain, sensor, ds, mag_nn=mode), scales)
            self.assertTrue((gain.split.gmean == 0).all() and (gain.split.gscale == 1).all())
            self.assertTrue((gain.split.mmean != 0).any())
            if mode == "direction":
                inputs, labels = make_batch(ds, ds.ids("TRAIN"), 60, 10, sensor_only=True)
                out = sensor_outputs(sensor, inputs)
                self.assertEqual(scales[3], max(abs(direction_loss(out.mag, labels["mag"]).item()), 1e-8))
            result = pretrain_sensor(sensor, ds, scales, updates=1, batch=2, seed=seed, mag_nn=mode)
            row = result["records"][0]
            expected = row["lg"] / scales[1] + row["lm"] / scales[2]
            self.assertEqual("ld" in row, mode == "direction")
            if mode == "direction":
                expected += row["ld"] / scales[3]
            self.assertAlmostEqual(row["objective"], expected, places=12)
            rng = np.random.default_rng(seed + 100)
            self.assertEqual(row["ids"], rng.choice(ds.ids("TRAIN"), 2, replace=False).tolist())
            self.assertEqual(row["offset"], int(rng.integers(0, ds.window_s - 10)))
            inputs, labels = make_batch(ds, [1], 60, 10)
            opt = make_optimizers(gain, sensor)
            _, rows = train_round(gain, sensor, opt, inputs, labels, None, 0, True, 0, scales, mag_nn=mode)
            row = rows[-1]
            expected = row["att"] / scales[0] + 0.1 * row["lg"] / scales[1] + 0.1 * row["lm"] / scales[2]
            self.assertEqual("ld" in row, mode == "direction")
            if mode == "direction":
                expected += 0.1 * row["ld"] / scales[3]
            self.assertAlmostEqual(row["objective"], expected, places=12)
            wrong = "legacy" if mode == "direction" else "direction"
            with self.assertRaises(ValueError):
                train_round(gain, sensor, opt, inputs, labels, None, 0, True, 0, scales, mag_nn=wrong)

    def test_gain_and_schedule_rng(self):
        ids = list(range(10))
        for seed in (11, 12):
            schedule = list(training_schedule(ids, 10, 2, 70, seed=seed))
            expected = [(np.random.default_rng(seed + n).permutation(ids).tolist(), 60) for n in range(2)]
            self.assertEqual(schedule, expected)
            gain = build_gain(self.norm, context=True, seed=seed)
            for layer, offset in ((gain.split.l1[0], 0), (gain.split.project_g, 10000)):
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(seed + offset)
                    expected = nn.Linear(layer.in_features, layer.out_features, dtype=torch.float32).double()
                self.assertTrue(torch.equal(layer.weight, expected.weight))
                self.assertTrue(torch.equal(layer.bias, expected.bias))


if __name__ == "__main__":
    unittest.main()
