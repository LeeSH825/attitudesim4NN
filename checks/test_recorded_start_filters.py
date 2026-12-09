"""실측 형식의 고정 창으로 0초에 기록된 자세와 초기 공분산을 대조한다."""

from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from .test_gracefo_import import PROFILE, TEST_FILTER_NOISE, fixed_extract
from .test_split_timing import calibrated_sensor
from srcs.datasets import gracefo_import
from srcs.datasets.metadata import sha256_file, write_json
from srcs.datasets.windows import to_run_input
from srcs.filters.sensor_nn_mekf import run_sensor_nn_mekf
from srcs.filters.split_filter import SplitKalmanNet, run_split
from srcs.filters.tracking import run_mekf_from_initial, run_mekf_window
from srcs.training.options import RECORDED_STARTS, resolve_options


class RecordedStartFilters(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        tmp = TemporaryDirectory(dir=os.environ["TEMP"])
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        fixed_extract(root)
        source = root / "GF1/0001.npz"
        with np.load(source, allow_pickle=False) as packet:
            arrays = dict(packet)
        cls.attitudes = {"nominal": [.5, .5, .5, .5], "reference_first": [.5, -.5, .5, -.5]}
        arrays["q_nominal_start_wxyz"][:] = cls.attitudes["nominal"]
        arrays["q_true_wxyz"][0] = cls.attitudes["reference_first"]
        np.savez(source, **arrays)
        doc = json.loads(source.with_suffix(".json").read_bytes())
        write_json(source.with_suffix(".json"), dict(doc, npz_sha256=sha256_file(source)))
        dest = root / "시험용_잡음_묶음"
        gracefo_import._write_bundle(gracefo_import._source_records(root, "GF1"), dest, "GF1", TEST_FILTER_NOISE)
        cls.window_dir = dest / "windows/0001"
        cls.settings = dict(attitude_std_deg=[.2, .3, .4], bias_rad_s=[-.002, .003, -.004],
                            bias_std_rad_s=.005, qb_rad2_s3=2e-6)

    def test_mekf_and_calibrated_sensor_start_at_stored_attitude(self):
        sensor = calibrated_sensor()
        state = self.settings
        P0 = np.diag(np.r_[np.deg2rad(state["attitude_std_deg"])**2, np.full(3, state["bias_std_rad_s"]**2)])
        for mode, q0 in self.attitudes.items():
            data = to_run_input(self.window_dir, PROFILE, start=mode)
            for corrected in (False, True):
                with self.subTest(mode=mode, corrected=corrected):
                    if corrected:
                        result = run_sensor_nn_mekf(data, TEST_FILTER_NOISE, sensor, initial=mode,
                                                    initial_state=state, trace=True)
                        measurements = dict(data, gyro_raw_rad_s=result["gyro_used_rad_s"], mag_raw_uT=result["mag_used_uT"])
                    else:
                        result = run_mekf_window(data, TEST_FILTER_NOISE, initial=mode, initial_state=state, trace=True)
                        measurements = data
                    initial = result["initial"]
                    np.testing.assert_array_equal(initial["q0"], q0)
                    np.testing.assert_array_equal(initial["P0"], P0)
                    np.testing.assert_array_equal(initial["b0"], state["bias_rad_s"])
                    self.assertEqual(initial["initial_state"], state)
                    self.assertEqual(initial["tracking_start_s"], 0)
                    self.assertEqual(result["trace_mag_t_s"][0], .598)
                    if mode == "reference_first":
                        self.assertIn("참고 행", initial["attitude_source"])
                    expected = run_mekf_from_initial(measurements, q0, state["bias_rad_s"], P0,
                                                     Q=TEST_FILTER_NOISE["gyro_rad_s"]**2/8,
                                                     R=TEST_FILTER_NOISE["mag_uT"]**2,
                                                     Qb=state["qb_rad2_s3"], trace=True)
                    np.testing.assert_array_equal(result["qhat_wxyz"], expected["qhat_wxyz"])
                    np.testing.assert_array_equal(result["trace"]["covariance_post"], expected["trace"]["covariance_post"])

    def test_split_starts_at_stored_attitude_and_records_unused_inputs(self):
        gain = SplitKalmanNet(30., initial_gain_scale=0.)
        for mode, q0 in self.attitudes.items():
            data = to_run_input(self.window_dir, PROFILE, start=mode)
            actual = run_split(data, TEST_FILTER_NOISE, gain, initial=mode, initial_state=self.settings, trace=True)
            reference = run_split(data, TEST_FILTER_NOISE, gain, initial="direct", q0=q0, trace=True)
            np.testing.assert_array_equal(actual["initial"]["q_wxyz"], q0)
            self.assertEqual(actual["initial"]["initial_state_usage"], "이 모델에는 쓰이지 않음")
            self.assertEqual(actual["initial"]["initial_state"], self.settings)
            self.assertEqual(actual["trace"]["time"][0], .598)
            np.testing.assert_array_equal(actual["qhat_wxyz"], reference["qhat_wxyz"])

    def test_missing_or_invalid_state_and_old_requests(self):
        for mode in RECORDED_STARTS:
            for key in self.settings:
                with self.subTest(start=mode, missing=key), self.assertRaisesRegex(ValueError, "모두 입력"):
                    resolve_options({"start": mode, "initial_state": {k: v for k, v in self.settings.items() if k != key}})
            for key, values in (("qb_rad2_s3", (-1, False, float("nan"))), ("bias_std_rad_s", (1e300, -1)),
                                ("attitude_std_deg", ([], [0, 1, -1])), ("bias_rad_s", ([0, "1", 0],))):
                for value in values:
                    with self.subTest(start=mode, field=key, value=value), self.assertRaises(ValueError):
                        resolve_options({"start": mode, "initial_state": dict(self.settings, **{key: value})})
        for mode in ("raw60", "calibrated60", "trusted60", "direct"):
            self.assertNotIn("initial_state", resolve_options({"start": mode}))
            for value in (None, self.settings):
                with self.assertRaisesRegex(ValueError, "시작할 때만"):
                    resolve_options({"start": mode, "initial_state": value})

    def test_explicit_zero_bias_uncertainty(self):
        data = to_run_input(self.window_dir, PROFILE, start="nominal")
        settings = dict(self.settings, bias_std_rad_s=0., qb_rad2_s3=0.)
        estimated = run_mekf_window(data, TEST_FILTER_NOISE, initial="nominal", initial_state=settings, trace=True)
        np.testing.assert_array_equal(estimated["final_P"][3:, :], 0.)

    def test_reference_truth_only_opened_for_reference_start(self):
        # 기준값이 없는 복사본도 공칭 자세만 고르면 필터에 쓸 수 있다.
        from unittest.mock import patch
        load_npz = np.load
        def read(path, **kwargs):
            self.assertNotEqual(Path(path).name, "truth.npz")
            return load_npz(path, **kwargs)
        with patch("srcs.datasets.windows.np.load", side_effect=read):
            data = to_run_input(self.window_dir, PROFILE, start="nominal")
        self.assertNotIn("q_true_wxyz", data)
        self.assertNotIn("q_reference_first_wxyz", data)
        raw = deepcopy(data)
        raw.pop("q_nominal_start_wxyz")
        for mode in RECORDED_STARTS:
            with self.assertRaisesRegex(ValueError, "공칭 자세가 없어"):
                run_mekf_window(raw, TEST_FILTER_NOISE, initial=mode, initial_state=self.settings)
