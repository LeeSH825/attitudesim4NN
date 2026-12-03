"""상한 없는 자이로 CNN의 보정값, 저장 형식과 평가 지표를 검사한다."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from torch import nn

from checks.compare_options_eval import sensor_metrics
from checks.compare_options_fixture import PROFILE, make_dataset
from checks.compare_options_report import _cell, _profile_table, _window_values
from checks.test_split_context import NORM
from srcs.filters.acquisition import RAW60_SECONDS
from srcs.filters.split_gain import build_gain
from srcs.sensors.calibration import build_sensor, load_sensor
from srcs.training.artifacts import load_checkpoint
from srcs.training.data import TrainingData, fit_norm, make_batch
from srcs.training.gain import _sensor_outputs
from srcs.training.options import checkpoint_options, validate_feature_options
from srcs.training.runner import _prepare_sensor


MODE = "legacy_uncapped"


class UncappedGyroMath(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        self.legacy = build_sensor(NORM)
        torch.manual_seed(31)
        self.uncapped = build_sensor(dict(NORM, gyro_nn=MODE))

    def test_initial_parameters_and_buffers(self):
        old = self.legacy.state_dict()
        new = self.uncapped.state_dict()
        self.assertEqual(new.keys(), old.keys() - {"gyro.residual_cap"})
        for key, value in new.items():
            with self.subTest(key=key):
                torch.testing.assert_close(value, old[key], rtol=0, atol=0)

    @torch.no_grad()
    def test_small_and_large_corrections(self):
        capped, uncapped = self.legacy.gyro, self.uncapped.gyro
        head = capped.cnn[-1]
        head.weight.fill_(1e-5)
        head.bias.copy_(head.bias.new_tensor([1e-5, 1., -1.]))
        uncapped.cnn[-1].load_state_dict(head.state_dict())

        raw = torch.linspace(-0.1, 0.1, 60, dtype=torch.float64).reshape(1, 20, 3)
        normalized = (raw - capped.mean_u) / capped.std_u
        delta = capped.gyro_std * capped.cnn(normalized.transpose(1, 2)).transpose(1, 2)
        cap = capped.residual_cap
        small = (delta.abs() > 0) & (delta.abs() < 1e-3 * cap)
        large = delta.abs() > 2 * cap
        self.assertTrue(small.any() and large.any())

        corrected, _, correction, ratio = uncapped(raw, details=True)
        _, _, limited, _ = capped(raw, details=True)
        self.assertIsNone(ratio)
        self.assertTrue(torch.equal(correction, delta))
        self.assertTrue(torch.equal(corrected, raw + delta))
        self.assertTrue((limited.abs() <= cap).all())
        self.assertTrue((correction[large].abs() > cap).all())
        # |x - tanh(x)| ≤ |x|³/3.
        error_bound = (delta[small].abs() / cap).square() / 3
        relative_error = (limited[small] - correction[small]).abs() / delta[small].abs()
        self.assertTrue((relative_error <= error_bound + torch.finfo(delta.dtype).eps).all())

    def test_feature_compatibility(self):
        for sources in (["calibrator"], ["hidden", "calibrator"]):
            with self.subTest(sources=sources), self.assertRaisesRegex(ValueError, "상한 비율"):
                validate_feature_options(dict(gyro_nn=MODE, feature_sources=sources), features=True)
        for source in ("hidden", "window", "physical", "oracle_vector", "oracle_magnitude"):
            with self.subTest(source=source):
                options = validate_feature_options(dict(gyro_nn=MODE, feature_sources=[source]), features=True)
                self.assertEqual(options["feature_sources"], [source])


class UncappedGyroTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = Path(__file__).resolve().parents[1] / ".tmp"
        tmp.mkdir(exist_ok=True)
        directory = TemporaryDirectory(dir=tmp)
        cls.addClassCleanup(directory.cleanup)
        root = Path(directory.name)
        cls.ds = TrainingData(make_dataset(root / "dataset", duration=122), PROFILE)
        cls.norm = fit_norm(cls.ds, gyro_nn=MODE)
        config = dict(gyro_nn=MODE, seed=11, pretrain_updates=1, pretrain_batch=2)
        torch.manual_seed(config["seed"])
        cls.sensor = _prepare_sensor(cls.ds, cls.norm, root, config, on_pretrain_record=None)
        cls.path = root / "pretrain_selected.pt"
        cls.loaded = load_sensor(cls.path)

    def test_fit_norm(self):
        self.assertEqual(self.norm, dict(fit_norm(self.ds), gyro_nn=MODE))

    def test_checkpoint_round_trip(self):
        saved = load_checkpoint(self.path)
        self.assertEqual(saved["options"], {"gyro_nn": MODE})
        self.assertEqual(checkpoint_options(saved, path=self.path)["gyro_nn"], MODE)
        self.assertIs(type(self.loaded.gyro), type(self.sensor.gyro))
        self.assertFalse(self.loaded.training)
        expected = self.sensor.state_dict()
        self.assertNotIn("gyro.residual_cap", expected)
        for state in (saved["sensor"], self.loaded.state_dict()):
            self.assertEqual(state.keys(), expected.keys())
            for key, value in state.items():
                with self.subTest(key=key):
                    torch.testing.assert_close(value, expected[key], rtol=0, atol=0)

    @torch.no_grad()
    def test_training_and_inference_paths(self):
        gain = build_gain(self.norm, context=True)
        for offset in (0, 1, 60):
            with self.subTest(offset=offset):
                inputs, _ = make_batch(self.ds, [1], offset, 2, sensor_only=True)
                g, m, start = inputs["g"], inputs["m"], inputs["active_start"]
                self.assertEqual(start > 0, offset > 0)
                direct = self.sensor.outputs(g, m, active_start=start, details=True)
                trained = _sensor_outputs(gain, self.sensor, inputs)
                gyro, _, mag, _ = self.loaded(inputs)
                self.assertIsNone(direct.gyro_ratio)
                self.assertTrue(direct.gyro_correction.abs().max() > 0)
                self.assertTrue(torch.equal(direct.gyro, g[:, start:] + direct.gyro_correction))
                for expected, training, inference in ((direct.gyro, trained.gyro, gyro[:, start:]),
                                                       (direct.mag, trained.mag, mag)):
                    self.assertTrue(torch.equal(training, expected))
                    torch.testing.assert_close(inference, expected, rtol=0, atol=1e-14)

    @torch.no_grad()
    def test_sensor_metrics_and_report(self):
        window = self.ds.window(1)
        g, m = (torch.from_numpy(window[key])[None] for key in ("gyro_raw_rad_s", "mag_raw_uT"))
        gyro, _, mag, _ = self.loaded({"g": g, "m": m})
        metrics = sensor_metrics(window, gyro[0].numpy(), mag[0].numpy(), self.norm)
        self.assertTrue(np.isnan(metrics["cap_fraction"]).all())
        for duration in (1, 10, 60):
            errors = metrics[f"gyro_integral_{duration}s_deg"]
            first = RAW60_SECONDS + duration - 1
            self.assertGreater(len(errors), first)
            self.assertTrue(np.isnan(errors[:first]).all())
            self.assertTrue(np.isfinite(errors[first:]).all())
        for key in ("gyro_error_deg_s", "gyro_truth_deg_s", "mag_angle_deg", "mag_size_uT"):
            self.assertTrue(np.isfinite(metrics[key]).all(), key)

        mask = np.arange(len(mag[0])) >= RAW60_SECONDS
        segment = "no_contact"
        sensor = {key: values[None] for key, values in metrics.items()}
        values = _window_values(sensor, {}, 0, mask, segment)
        run = dict(method="sensor", options=dict(seed=11, gyro_nn=MODE), contacts=[], output_sha256={"sensor.npz": ""},
                   values={(key, segment): {"epoch": value} for key, value in values.items()})
        tables = _profile_table([run], None, "sensor", {"gyro_nn": MODE})["tables"]
        condition = f"gyro_nn={MODE}, mag_nn=legacy"
        cap = tables["cap_fraction"][condition][segment]
        self.assertIsNone(cap["mean"])
        self.assertEqual(cap["n_epochs"], 0)
        self.assertEqual(_cell(cap), "—")
        for key in values:
            self.assertTrue(np.isfinite(tables[key][condition][segment]["mean"]), key)


class GyroRegression(unittest.TestCase):
    @staticmethod
    def _set_head(head):
        head.weight.fill_(0.13)
        head.bias.copy_(head.bias.new_tensor([0.03, -0.05, 0.11]))

    @classmethod
    def _reference(cls, raw, mode, start):
        # f7ddfc3의 축별 정규화, float32 초기화와 보정 연산을 재현한다.
        if mode == "affine":
            corrected = (raw[:, start:] - raw.new_tensor(NORM["gyro_b"])) @ raw.new_tensor(NORM["gyro_S_inv"]).T
            return corrected, None, None, None
        if mode == "legacy":
            base = raw
            normalized = (raw - raw.new_tensor(NORM["gmean"])) / raw.new_tensor(NORM["gstd"])
            cap = raw.new_tensor(NORM["gyro_cap_rad_s"])
        else:
            base = (raw - raw.new_tensor(NORM["gyro_b"])) @ raw.new_tensor(NORM["gyro_S_inv"]).T
            normalized = base / raw.new_tensor(NORM["gyro_u_scale"])
            cap = raw.new_tensor(NORM["gyro_u_cap"])

        x = nn.functional.pad(normalized.transpose(1, 2), (510 - start, 0), mode="replicate")
        factory = {"dtype": torch.float32, "device": "cpu"}
        hidden = []
        count = raw.shape[1] - start
        for width, dilation in zip((16, 32, 64, 128), (1, 4, 16, 64)):
            conv = nn.Conv1d(x.shape[1], width, 7, dilation=dilation, **factory).double()
            bn = nn.BatchNorm1d(width, **factory).double().eval()
            x = nn.functional.gelu(bn(conv(x)))
            hidden.append(x[..., -count:].transpose(1, 2))
        head = nn.Conv1d(128, 3, 1, **factory).double()
        cls._set_head(head)
        scale = (torch.tensor([1, 2, 5], **factory) * math.pi / 180).double()
        delta = scale * head(x)[..., -count:].transpose(1, 2)
        ratio = torch.tanh(delta / cap)
        correction = cap * ratio
        return base[:, -count:] + correction, torch.cat(hidden, dim=-1), correction, ratio.abs()

    @torch.no_grad()
    def test_existing_gyro_modes_bitwise(self):
        start = 3
        raw = torch.linspace(-0.17, 0.21, 72, dtype=torch.float64).reshape(1, 24, 3)
        for mode in ("legacy", "affine", "affine_cnn"):
            with self.subTest(gyro_nn=mode):
                torch.manual_seed(71)
                expected = self._reference(raw, mode, start)
                torch.manual_seed(71)
                gyro = build_sensor({**NORM, "gyro_nn": mode}).gyro
                if mode != "affine":
                    self._set_head(gyro.cnn[-1])
                actual = gyro(raw, active_start=start, details=True)
                for value, reference in zip(actual, expected, strict=True):
                    if reference is None:
                        self.assertIsNone(value)
                    else:
                        self.assertEqual(value.dtype, torch.float64)
                        self.assertTrue(torch.equal(value.contiguous().view(torch.int64),
                                                    reference.contiguous().view(torch.int64)))


if __name__ == "__main__":
    unittest.main()
