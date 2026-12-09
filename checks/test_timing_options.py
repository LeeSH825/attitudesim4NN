"""시간 간격 입력을 로컬 요청·원격 명세·VALID 경로에서 확인한다."""

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from checks.test_irregular_training import irregular_dataset
from srcs.filters.mag_gate import MagGate
from srcs.filters.split_gain import build_gain
from srcs.sensors.calibration import build_sensor
from srcs.training.data import fit_norm, with_dt_input
from srcs.training.options import nondefault_options, resolve_options
from stage2_web.cluster import jobs, training_spec
from stage2_web.cluster.errors import ClusterError
from stage2_web.stage9_jobs import validate_mode_options
from stage2_web.valid_evaluation import _correct_lane, _measure, sensor_metrics


class TimingOptions(unittest.TestCase):
    def test_request_validation(self):
        valid = {"gyro_dt_input": "normalized"}
        self.assertEqual(nondefault_options(valid), valid)
        self.assertNotIn("gyro_dt_input", resolve_options())
        fixtures = Path(__file__).with_name("fixtures") / "stage5_jobs.json"
        spec = json.loads(fixtures.read_bytes())[0]["spec"]
        cfg = spec["params"]["training"]
        cfg.update(mode="joint", pretrain_updates=1, **valid)
        self.assertEqual(jobs.validate_spec(spec), spec)
        invalid_value = "시간 간격 입력 값이 올바르지 않습니다"
        needs_cnn = "시간 간격 입력은 보정 CNN이 있는 자이로 방식에서만 고를 수 있습니다"
        for options, message in (({"gyro_dt_input": "other"}, invalid_value), ({"gyro_dt_input": None}, invalid_value),
                                 (dict(valid, gyro_nn="affine"), needs_cnn)):
            with self.subTest(options=options):
                with self.assertRaises(ValueError) as local:
                    validate_mode_options(options, mode="joint", features=False)
                self.assertEqual(str(local.exception), message)
                with self.assertRaises(ValueError) as core:
                    resolve_options(options)
                self.assertEqual(str(core.exception), message)
                invalid = deepcopy(spec)
                invalid["params"]["training"].update(options)
                with self.assertRaisesRegex(ClusterError, "시간 간격 입력") as error:
                    jobs.validate_spec(invalid)
                self.assertEqual(error.exception.status, 400)
                self.assertEqual(error.exception.payload()["error"], message)
        with self.assertRaisesRegex(ValueError, "시간 간격 입력"):
            validate_mode_options(valid, mode="raw", features=False)

    def test_cli_rejects_invalid_option_before_loading_data(self):
        for mode, value, message in (
                ("affine", "normalized", "시간 간격 입력은 보정 CNN이 있는 자이로 방식에서만 고를 수 있습니다"),
                ("legacy", "unknown", "시간 간격 입력 값이 올바르지 않습니다")):
            result = subprocess.run([sys.executable, "-B", "-m", "srcs.training", "pretrain", ".", ".",
                                     "--gyro-nn", mode, "--gyro-dt-input", value],
                                    capture_output=True, encoding="utf8",
                                    env={**os.environ, "PYTHONIOENCODING": "utf8"}, timeout=30)
            self.assertEqual(result.returncode, 2)
            self.assertTrue(result.stderr.rstrip().endswith(message), result.stderr)
            self.assertNotIn("normalized", result.stderr)

    def test_remote_result_matches_request(self):
        record = dict(method=None, status="done", selected_step=1, selected_round=None,
                      best_rms_deg=None, rounds=None, checkpoint_sha256="a" * 64,
                      result_asset_id="b" * 64, error=None, gyro_dt_input="normalized")
        result = dict(node_id="node", local_id="c" * 32, assets={"source": "d" * 64}, run=record)
        options = {"gyro_dt_input": "normalized"}
        training_spec.validate_result("train_single", result, "succeeded", training=options)
        with self.assertRaises(ClusterError):
            training_spec.validate_result("train_single", result, "succeeded", training={})
        record["gyro_nominal_hz"] = 8
        training_spec.validate_result("train_single", result, "succeeded", training=options, gyro_nominal_hz=8)
        with self.assertRaises(ClusterError):
            training_spec.validate_result("train_single", result, "succeeded", training=options)
        del record["gyro_nominal_hz"]
        with self.assertRaises(ClusterError):
            training_spec.validate_result("train_single", result, "succeeded", training=options, gyro_nominal_hz=8)
        del record["gyro_dt_input"]
        with self.assertRaises(ClusterError):
            training_spec.validate_result("train_single", result, "succeeded", training=options)

    def test_evaluation_uses_recorded_times(self):
        torch.set_num_threads(1)
        with TemporaryDirectory(dir=os.environ["TEMP"]) as tmp:
            root = Path(tmp)
            ds = with_dt_input(irregular_dataset(root / "data", splits=("TRAIN", "TRAIN", "VAL", "VAL")),
                               "normalized")
            norm = fit_norm(ds, gyro_dt_input="normalized")
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(93)
                sensor = build_sensor(norm)
                gain = build_gain(norm)
            rows = {i: dict(dataset_id="fixture", epoch_utc=str(i), intervals_s=[]) for i in range(4)}
            # 두 창의 각자 다른 마지막 자이로 표본까지 보정한다.
            with torch.no_grad():
                gyro, mag = _correct_lane(ds, [0, 1], sensor)
            for i in (0, 1):
                window = ds.window(i)
                self.assertEqual(len(gyro[i]), len(window["gyro_t_s"]))
                metrics = sensor_metrics(window, gyro[i], mag[i], norm)
                counts = window["_timing"].counts
                self.assertEqual(metrics["gyro_integral_1s_deg"].shape, window["mag_t_s"].shape)
                np.testing.assert_array_equal(metrics["gyro_error_deg_s"][0], np.rad2deg(
                    (gyro[i] - window["gyro_true_rad_s"])[:counts[1]].mean(axis=0)))
            result = _measure(ds, ds.ids("VALID"), rows, gain=gain, sensor=sensor, norm=norm, folder=root)
            self.assertLess(result["agreement_max_rad"], 1e-9)
            self.assertTrue(np.isfinite(result["rms_deg"]))
            gain.start_gate = MagGate("log_linear", scales=(1., 2.)).state_dict()
            gain.start_gate["u"].zero_()
            result = _measure(ds, ds.ids("VALID"), rows, gain=gain, sensor=sensor, norm=norm,
                              folder=root, start="trusted60", compact=True)
            np.testing.assert_allclose(result["tracking_start_s"], [59.598, 59.598], rtol=0, atol=1e-12)
            self.assertEqual(result["tracking_start_index"], [60, 60])
            with np.load(root / "attitude.npz") as stored:
                self.assertTrue(np.isnan(stored["split_err_deg"][:, :60]).all())
                self.assertTrue(np.isfinite(stored["split_err_deg"][:, 60:]).all())
