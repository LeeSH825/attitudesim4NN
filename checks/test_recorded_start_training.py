"""실측 모양의 고정 창으로 학습·VALID의 기록된 시작 자세를 확인한다."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from checks.compare_options_report import _condition, _reference
from checks.test_gracefo_import import PROFILE, TEST_FILTER_NOISE, fixed_extract
from srcs.attitude.quaternion import qangle, qexp
from srcs.datasets import gracefo_import as importer
from srcs.datasets.metadata import sha256_file, write_json
from srcs.filters.tracking import run_mekf_window
from srcs.sensors.calibration import load_sensor
from srcs.training.__main__ import main as training_cli
from srcs.training.data import TrainingData, make_batch, start_offset
from srcs.training.options import RECORDED_STARTS
from srcs.training.runner import pretrain, resume_training, train
from stage2_web.valid_evaluation import _measure


INITIAL = dict(attitude_std_deg=[.4, .3, .2], bias_rad_s=[.001, 0., -.0003],
               bias_std_rad_s=.0002, qb_rad2_s3=2e-9)


class RecordedStartTraining(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        temporary = TemporaryDirectory(dir=os.environ["TEMP"])
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        fixed_extract(self.root, splits=("TRAIN", "VAL", "VAL", "TEST"))
        directory = self.root / "GF1"
        # 두 VALID 창을 갖는 기존 평가 절차에서 서로 다른 창별 시작 자세를 대조한다.
        for i in (1, 2, 3):
            source = directory / f"{min(i, 2):04d}.npz"
            target = directory / f"{i:04d}.npz"
            with np.load(source, allow_pickle=False) as archive:
                arrays = dict(archive)
            arrays["q_nominal_start_wxyz"] = qexp(np.array([.02 * i, 0., 0.]))
            arrays["q_true_wxyz"][0] = qexp(np.array([0., -.03 * i, 0.]))
            np.savez(target, **arrays)
            row = json.loads(source.with_suffix(".json").read_bytes())
            if i == 3:
                row.update(id=i, t0_gps=210, start_s=210, end_s=280, t0_utc="2019-01-01T00:03:30+00:00",
                           window_name="BOTH-VAL-02", satellite_window_name="C-VAL-BOTH-02")
            write_json(target.with_suffix(".json"), dict(row, npz_sha256=sha256_file(target)))
        report = self.root / "extraction.json"
        doc = json.loads(report.read_bytes())
        doc["windows"]["GF1"]["VAL"] = 2
        write_json(report, doc)
        self.dataset = self.root / "시험용_잡음_묶음"
        importer._write_bundle(importer._source_records(self.root, "GF1"), self.dataset, "GF1", TEST_FILTER_NOISE)
        self.ds = TrainingData(self.dataset, PROFILE)
        self.rows = {i: {"dataset_id": "fixed", "epoch_utc": str(i), "intervals_s": []} for i in (1, 2, 3)}

    def test_batch_reads_pose_at_zero_for_each_window(self):
        for mode in RECORDED_STARTS:
            with self.subTest(mode=mode):
                self.assertEqual(start_offset(mode), 0)
                inputs, labels = make_batch(self.ds, [1, 2], 0, 10, start_mode=mode)
                for row, i in enumerate([1, 2]):
                    source = self.ds.window(i)
                    expected = source["q_nominal_start_wxyz"] if mode == "nominal" else source["q_true_wxyz"][0]
                    np.testing.assert_array_equal(inputs["qinit"][row].numpy(), expected)
                    np.testing.assert_array_equal(labels["q"][row, 1].numpy(), source["q_true_wxyz"][1])
                    self.assertEqual(source["mag_t_s"][0], .598)
        thin = self.ds.measurements(1, reference_first=True)
        self.assertNotIn("q_true_wxyz", thin)
        np.testing.assert_array_equal(thin["q_reference_first_wxyz"], self.ds.window(1)["q_true_wxyz"][0])

    def test_split_training_resume_and_valid_cross_check(self):
        for mode in RECORDED_STARTS:
            with self.subTest(mode=mode):
                output = self.root / mode
                options = dict(start=mode, initial_state=INITIAL, feature_sources=["mag_check"],
                               gyro_cnn_scale_deg_s=[.0002] * 3, attitude_scale_deg=.2)
                trained = train(self.ds, output, sensor_nn=True, features=True, rounds=1, pretrain_updates=0,
                                batch=1, threads=1, validate_every=1, options=options)
                config = json.loads((output / "config.json").read_bytes())
                self.assertEqual(config["initial_state"], INITIAL)
                self.assertEqual(config["initial_state_usage"], "이 모델에는 쓰이지 않음")
                if mode == "reference_first":
                    self.assertIn("참고", config["attitude_source"])
                for key in ("joint_initial.pt", "best.pt", "resume.pt"):
                    saved = torch.load(output / key, weights_only=True)
                    self.assertEqual(saved["options"]["initial_state"], INITIAL)
                    self.assertEqual(saved["options"]["start"], mode)
                self.assertEqual(resume_training(self.ds, output)["best_round"], trained["best_round"])
                log = json.loads((output / "training.jsonl").read_bytes())
                self.assertEqual(log["offset"], 0)
                stats = _measure(self.ds, [2], self.rows, gain=trained["gain"], sensor=trained["sensor"],
                                 norm=saved["norm"], folder=output, start=mode, initial_state=INITIAL)
                self.assertEqual(stats["initial_state"], INITIAL)
                self.assertEqual(stats["initial_state_usage"], "이 모델에는 쓰이지 않음")
                self.assertIn("MEKF", stats["mekf_initial_state_usage"])
                self.assertLessEqual(stats["agreement_max_rad"], 1e-12)

    def test_sensor_only_and_raw_mekf_valid(self):
        options = dict(start="reference_first", initial_state=INITIAL)
        output = self.root / "sensor"
        path = pretrain(self.ds, output, batch=1, pretrain_updates=0, threads=1,
                        options=dict(options, gyro_cnn_scale_deg_s=[.0002] * 3, attitude_scale_deg=.2))
        saved = torch.load(path, weights_only=True)
        self.assertEqual(saved["config"]["pretrain_initial_state_usage"], "센서 보정 손실에는 쓰이지 않음")
        for sensor in (None, load_sensor(path)):
            stats = _measure(self.ds, [2], self.rows, gain=None, sensor=sensor, norm=saved["norm"] if sensor else None,
                             folder=output, mekf_processes=1 if sensor else None, **options)
            self.assertIn("MEKF", stats["initial_state_usage"])
            self.assertIn("참고", stats["attitude_source"])
            if sensor is None:
                window = self.ds.window(2)
                estimate = run_mekf_window(window, self.ds.sigmas, initial="reference_first", initial_state=INITIAL)
                expected = np.rad2deg(qangle(estimate["qhat_wxyz"], window["q_true_wxyz"][1:]))
                with np.load(output / "attitude.npz", allow_pickle=False) as archive:
                    np.testing.assert_array_equal(archive["mekf_err_deg"][0], expected)

    def test_collection_uses_each_member_window_at_zero(self):
        stage = self.root / "컬렉션"
        stage.mkdir()
        manifest = json.loads((self.dataset / "manifest.json").read_bytes())
        (stage / "split_lock.json").write_bytes((self.dataset / "split_lock.json").read_bytes())
        staged = {k: manifest[k] for k in ("window_s", "gyro_nominal_hz", "profile_sigmas", "split_sha256")}
        staged["records"] = [dict(row, source_dataset="원본") for row in manifest["records"]]
        write_json(stage / "manifest.json", staged)
        ds = TrainingData(stage, PROFILE, member_roots={"원본": self.dataset}, cache_mib=0)
        for mode in RECORDED_STARTS:
            ds.check_start_attitudes(mode)
            batch, _ = make_batch(ds, [2, 3], 0, 1, start_mode=mode)
            expected, _ = make_batch(self.ds, [2, 3], 0, 1, start_mode=mode)
            np.testing.assert_array_equal(batch["qinit"].numpy(), expected["qinit"].numpy())

    def test_cli_training_and_distinct_comparison_conditions(self):
        out = self.root / "명령줄"
        source = dict(start="nominal", initial_state=INITIAL)
        with patch("sys.argv", ["training", "train", str(self.dataset), str(out), "--profile", PROFILE, "--start",
                                "nominal", "--initial-state", json.dumps(INITIAL), "--gyro-cnn-scale-deg-s", ".0002", ".0002",
                                ".0002", "--attitude-scale-deg", ".2", "--rounds", "1", "--batch", "1"]):
            training_cli()
        self.assertEqual(json.loads((out / "config.json").read_bytes())["initial_state"], INITIAL)
        reference = _reference(json.dumps(dict(features=False, **source)))
        self.assertEqual(reference["initial_state"], INITIAL)
        first = _condition(source, False)
        self.assertIn("이 모델에는 쓰이지 않음", first)
        self.assertNotEqual(first, _condition(dict(source, initial_state=dict(INITIAL, qb_rad2_s3=2.00000001e-9)), False))
        self.assertNotEqual(first, _condition(dict(source, start="reference_first"), False))
        joint = train(self.ds, self.root / "연계", sensor_nn=True, joint=True, pretrain_updates=0,
                      rounds=1, warmup=0, batch=1, threads=1, options=dict(source, gyro_cnn_scale_deg_s=[.0002] * 3, attitude_scale_deg=.2))
        self.assertEqual(joint["best_round"], 1)

    def test_v1_refused_before_writing_run(self):
        path = self.dataset / "manifest.json"
        write_json(path, dict(json.loads(path.read_bytes()), schema="bee-profile-data-v1"))
        ds = TrainingData(self.dataset, PROFILE)
        for mode in RECORDED_STARTS:
            output = self.root / mode
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "공칭 자세"):
                train(ds, output, rounds=1, batch=1, threads=1, options=dict(start=mode, initial_state=INITIAL))
            self.assertFalse(output.exists())
