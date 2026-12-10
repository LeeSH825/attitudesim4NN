"""작은 불규칙 TRAIN·VAL 창으로 CNN 입력, 센서 선택과 이득 학습을 확인한다."""

from contextlib import nullcontext
from copy import copy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from checks.compare_options_fixture import PROFILE, _dataset
from srcs.attitude.quaternion import qangle, qconj, qexp, qmul, qnormalize
from srcs.datasets.metadata import sha256_file, write_json, write_receipt
from srcs.filters.sensor_nn_mekf import corrected_arrays, run_sensor_nn_mekf
from srcs.filters.split_filter import run_split
from srcs.filters.split_gain import build_gain
from srcs.sensors.calibration import build_sensor
from srcs.sensors.timing import piece_rates
from srcs.training import runner
from srcs.training.data import TrainingData, calibrated_acquisition, fit_norm, make_batch, with_dt_input
from srcs.training.mag_gate_pretraining import sensor_stream as gate_inputs
from srcs.training.rule_gate import sensor_stream as rule_inputs
from srcs.training.options import validate_checkpoint_timing
from srcs.training.sensors import _mag_check_priors
from stage2_web import stage9_sources, valid_evaluation


def irregular_dataset(root, *, duration=80, count=None, splits=("TRAIN", "TRAIN", "VAL", "TEST")):
    _dataset(root, duration, splits, rotating=True)
    manifest = json.loads((root / "manifest.json").read_bytes())
    mag = np.arange(count or duration) + 0.598
    for row in manifest["records"]:
        i = row["id"]
        folder = root / "windows" / f"{i:04d}"
        rng = np.random.default_rng(55 + i)
        ds = rng.uniform(0.123, 0.127, duration * 8 + i - 1)
        ends = np.cumsum(ds)
        ends *= duration / ends[-1]
        ends[-1] = duration
        index = np.minimum((10 * ends).astype(int), duration * 10 - 1)
        # 기존 파일 형식에 표본별 측정 시각과 그 표본에 대응하는 행을 저장한다.
        with np.load(folder / "truth.npz") as data:
            truth = dict(gyro_true_rad_s=data["gyro_true_rad_s"][index],
                         mag_true_B_uT=data["mag_true_B_uT"][:len(mag)],
                         q_true_wxyz=data["q_true_wxyz"][:len(mag) + 1])
        np.savez(folder / "truth.npz", **truth)
        with np.load(folder / f"{PROFILE}.npz") as data:
            raw = dict(gyro_raw_rad_s=data["gyro_raw_rad_s"][index], mag_raw_uT=data["mag_raw_uT"][:len(mag)])
        left = row["start_s"]
        np.savez(folder / f"{PROFILE}.npz", **raw, gyro_t_s=left + ends, gyro_start_s=left + np.r_[0., ends[:-1]],
                 gyro_arrival_s=left + ends, mag_t_s=left + mag)
        with np.load(folder / "field_reference.npz") as data:
            field = data["B_I_uT"][:len(mag)]
        np.savez(folder / "field_reference.npz", time_s=left + mag, B_I_uT=field)
        row.update(write_receipt(root, dict(id=i, split=row["split"], start_s=left, end_s=left + duration), [PROFILE]))
    write_json(root / "manifest.json", dict(manifest, gyro_nominal_hz=8))
    return TrainingData(root, PROFILE)


class IrregularTrainingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.folder = TemporaryDirectory(dir=os.environ["TEMP"])
        cls.addClassCleanup(cls.folder.cleanup)
        cls.root = Path(cls.folder.name)
        cls.ds = irregular_dataset(cls.root / "data")

    def test_norm_and_rounds(self):
        ds = self.ds
        options = dict(gyro_nn="affine_cnn", gyro_dt_input="normalized")
        norm = fit_norm(ds, **options)
        dt = np.concatenate([np.diff(np.r_[0., ds.window(i)["gyro_t_s"]]) for i in ds.ids("TRAIN")])
        self.assertAlmostEqual(norm["gyro_dt_mean_s"], dt.mean(), places=15)
        self.assertAlmostEqual(norm["gyro_dt_std_s"], dt.std(), places=15)
        self.assertEqual(norm["gyro_cap_rad_s"], 3 * ds.sigmas["gyro_rad_s"])
        folder = self.root / "learned"
        run = runner.train(ds, folder, sensor_nn=True, features=True, joint=True, rounds=2, pretrain_updates=2,
                           batch=2, warmup=0, validate_every=1, options=options)
        self.assertEqual(run["rounds"], 2)
        self.assertEqual(run["sensor"].gyro.cnn[1].in_channels, 4)
        for file in ("pretrain_selected.pt", "joint_initial.pt", "best.pt", "resume.pt"):
            saved = runner.load_checkpoint(folder / file)
            validate_checkpoint_timing(saved, 8, "normalized")
            self.assertEqual(saved["options"]["gyro_dt_input"], "normalized")
            with self.assertRaisesRegex(ValueError, "10 Hz"):
                validate_checkpoint_timing(saved, 10)
        self.assertEqual(runner.resume_training(ds, folder)["rounds"], 2)
        other_rate = copy(ds)
        other_rate.gyro_nominal_hz = 10
        with self.assertRaisesRegex(ValueError, "8 Hz.*10 Hz"):
            runner.resume_training(other_rate, folder)
        with self.assertRaisesRegex(ValueError, "시간 간격"):
            runner.train(ds, self.root / "unused", sensor_nn=True, pretrained=folder / "pretrain_selected.pt",
                         batch=2, options={"gyro_nn": "affine_cnn"})

    def test_mismatch_before_reuse(self):
        with self.assertRaisesRegex(ValueError, "10 Hz.*8 Hz"):
            validate_checkpoint_timing({}, 8)
        with self.assertRaisesRegex(ValueError, "시간 간격"):
            validate_checkpoint_timing({}, 10, "normalized")
        with self.assertRaisesRegex(ValueError, "시간 간격"):
            runner.train(self.ds, self.root / "unused", sensor_nn=True,
                         options={"gyro_nn": "affine", "gyro_dt_input": "normalized"})

    def test_rolled_priors_keep_both_windows(self):
        ds = self.ds
        options = dict(feature_control="batch_roll", feature_sources=["mag_check"])
        norm = fit_norm(ds)
        sensor = build_sensor(norm).eval()
        gain = build_gain(norm, context=True, options=options).eval()
        with torch.no_grad(), patch.object(ds, "window", side_effect=AssertionError("참값 읽기")):
            result = _mag_check_priors(gain, sensor, ds, ds.ids("TRAIN"), 10, start="direct")
        self.assertEqual(result.shape, (2, 10, 4))
        self.assertTrue(torch.isfinite(result).all())

    @torch.no_grad()
    def test_raw_and_corrected_prefix_hold(self):
        ds = self.ds
        i = ds.validation_ids[0]
        window = ds.window(i)
        timing = window["_timing"]
        raw = window["gyro_raw_rad_s"]
        norm = fit_norm(ds, gyro_nn="affine")
        norm.update(gyro_b=[.11, -.17, .31], gyro_S_inv=np.eye(3).tolist())
        sensor = build_sensor(norm).eval()
        corrected, mag = corrected_arrays(sensor, raw, window["mag_raw_uT"], timing=timing, start_s=0)
        first, stop = timing.counts[60:62]
        cut, next_cut = timing.mag[59:61]
        s, e = timing.start[first], timing.end[first]
        for mode, initial, hold in (
                ("raw60", ds.acquisition(i), raw[first - 1]),
                ("calibrated60", calibrated_acquisition(window, ds.sigmas, sensor), corrected[first - 1])):
            with self.subTest(mode=mode):
                idx, used = initial["gyro_prefix_hold"]
                self.assertEqual(idx, first - 1)
                np.testing.assert_array_equal(used, hold)
                measured_angle = corrected[first] * (e - s)
                remaining = measured_angle - hold * (cut - s)
                x, _ = make_batch(ds, [i], 60, 1, include_qinit=False, start_mode=mode)
                pieces = x["pieces"]
                rates = torch.from_numpy(corrected[first-1:stop]).unsqueeze(0)
                actual = piece_rates(rates, pieces)[0, 0, 0].numpy()
                np.testing.assert_allclose(hold * (cut - s) + actual * (e - cut), measured_angle, rtol=1e-13, atol=1e-16)
                turn = qexp(remaining)
                for j in range(first + 1, stop):
                    turn = qnormalize(qmul(turn, qexp(corrected[j] * (timing.end[j] - timing.start[j]))))
                turn = qnormalize(qmul(turn, qexp(corrected[stop - 1] * (next_cut - timing.end[stop - 1]))))
                expected = qnormalize(qmul(initial["q60"], turn))
                gain = build_gain(norm, options={"start": mode}).eval()
                tracked = run_split(window, ds.sigmas, gain, sensor, initial=initial, trace=True)
                mekf = run_sensor_nn_mekf(window, ds.sigmas, sensor, initial=initial, trace=True)
                batched = _mag_check_priors(gain, sensor, ds, [i], 61, start=mode)
                for prior in (tracked["trace"]["qprior"][0], mekf["trace"]["qprior"][0], batched[0, 0].numpy()):
                    self.assertLess(qangle(prior, expected), 1e-12)
                for rotations in (gate_inputs(sensor, ds, [i], start_mode=mode)[2], rule_inputs(gain, sensor, ds, [i])[2]):
                    self.assertLess(qangle(rotations[0, 60].numpy(), turn), 1e-12)
                _, _, metrics, diff = valid_evaluation._mekf((i, (corrected, mag), initial, mekf["qhat_wxyz"],
                                                              True, None), ds, norm)
                self.assertLess(diff, 1e-12)
                truth = window["q_true_wxyz"]
                error = np.rad2deg(qangle(turn, qmul(qconj(truth[60]), truth[61])))
                self.assertAlmostEqual(metrics["gyro_integral_1s_deg"][60], error, places=10)

    @torch.no_grad()
    def test_rule_stream_uses_interval_input_on_regular_grid(self):
        folder = self.root / "regular"
        _dataset(folder, 70, ["TRAIN", "VAL"], rotating=True)
        ds = TrainingData(folder, PROFILE)
        norm = fit_norm(ds, gyro_dt_input="normalized")
        sensor = build_sensor(norm).eval()
        gain = build_gain(norm).eval()
        expected = rule_inputs(gain, sensor, with_dt_input(ds, "normalized"), [0])
        for actual, reference in zip(rule_inputs(gain, sensor, ds, [0]), expected):
            self.assertTrue(torch.equal(actual, reference))

    def test_manifest_and_clock_errors(self):
        data = self.root / "invalid"
        irregular_dataset(data)
        manifest = json.loads((data / "manifest.json").read_bytes())
        old = manifest.pop("gyro_nominal_hz")
        write_json(data / "manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "공칭"):
            TrainingData(data, PROFILE).window(0)
        manifest["gyro_nominal_hz"] = old
        row = manifest["records"][0]["profiles"][PROFILE]
        path = data / row["path"]
        with np.load(path) as source:
            arrays = dict(source)
        arrays["gyro_arrival_s"][0] -= .01
        np.savez(path, **arrays)
        row["sha256"] = sha256_file(path)
        write_json(data / "manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "도착"):
            TrainingData(data, PROFILE).window(0)

    def test_batch_uses_observation_count(self):
        ds = irregular_dataset(self.root / "short", duration=71, count=70)
        self.assertEqual((ds.duration_s, ds.window_s), (71, 70))
        manifest = json.loads((ds.path / "manifest.json").read_bytes())
        with patch.object(stage9_sources, "open_dataset", return_value=nullcontext((ds.path, manifest, {"label": "시험"}))):
            with stage9_sources.training_source(None, "dataset", "test") as (summary, _, _):
                self.assertEqual((summary["window_s"], summary["gyro_nominal_hz"]), (70, 8))
        x, y = make_batch(ds, ds.ids("TRAIN"), 60, 10, include_qinit=False)
        self.assertEqual(x["m"].shape[1], 10)
        for b, i in enumerate(ds.ids("TRAIN")):
            timing = ds.window(i)["_timing"]
            first, stop = timing.counts[[60, 70]]
            self.assertEqual(int(x["active_mask"][b].sum()), stop - first)
            self.assertEqual(int(x["gyro_mask"][b].sum()), x["g_lengths"][b])
            np.testing.assert_array_equal(y["gyro"][b][x["active_mask"][b]], ds.window(i)["gyro_true_rad_s"][first:stop])
