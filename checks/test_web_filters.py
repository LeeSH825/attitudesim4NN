import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from srcs.attitude.quaternion import body, qangle, qexp
from stage2_web.filter_analysis import analyze_window, filter_settings
from stage2_web.filter_data import dataset_details, prepare_window
from stage2_web.filter_options import parse_filter_config


def rotating_window(folder, seconds):
    # 일정한 z축 회전과 시간에 따라 방향이 바뀌는 자기장. 창은 임무 120초부터다.
    gyro_hz = 2
    t = np.arange(seconds + 1)
    omega = np.array([0.0, 0.0, 0.03])
    attitude = qexp(t[:, None] * omega)
    field = np.column_stack((22 * np.cos(t[1:] / 30), 22 * np.sin(t[1:] / 30), np.full(seconds, 30)))
    np.savez(folder / "test.npz", gyro_t_s=120 + np.arange(1, seconds * gyro_hz + 1) / gyro_hz,
             gyro_raw_rad_s=np.tile(omega, (seconds * gyro_hz, 1)), mag_t_s=120 + t[1:],
             mag_raw_uT=body(attitude[1:], field))
    np.savez(folder / "field_reference.npz", time_s=120 + t[1:], B_I_uT=field)
    attitude[1::2] *= -1   # 같은 자세를 나타내는 반대 부호의 쿼터니언도 포함한다.
    np.savez(folder / "truth.npz", q_true_wxyz=attitude)
    return {"window_s": seconds, "gyro_rate_hz": gyro_hz, "mag_rate_hz": 1,
            "profile_sigmas": {"test": {"gyro_rad_s": 0.02, "mag_uT": 0.3}}}


class FilterAnalysisTest(unittest.TestCase):
    def test_calibrated_start_requires_sensor_correction(self):
        params = dict(gyro_profile="test", mag_profile="test", initial="calibrated60")
        for baseline in ("mekf", "split_kalmannet"):
            with self.subTest(baseline=baseline), self.assertRaisesRegex(ValueError, "보정"):
                parse_filter_config(dict(params, baseline=baseline), window_s=64)
            for selected in ("gyro_model", "mag_model"):
                with self.subTest(baseline=baseline, selected=selected):
                    config = parse_filter_config(dict(params, baseline=baseline, **{selected: "PROPOSED"}), window_s=64)
                    self.assertEqual(config.initial, "calibrated60")
                    self.assertTrue(config.calibrated)
        with self.assertRaisesRegex(ValueError, "보정"):
            parse_filter_config(dict(profile="test", method="raw_mekf", initial="calibrated60"), window_s=64)
        with self.assertRaisesRegex(ValueError, "q0"):
            parse_filter_config(dict(params, gyro_model="PROPOSED", q0=[1., 0., 0., 0.]), window_s=64)

    def test_single_sensor_dataset_is_browsable_but_mekf_needs_both(self):
        for kind, sigma_key, missing in (("gyro", "gyro_rad_s", "자력계"), ("mag", "mag_uT", "자이로")):
            with self.subTest(kind=kind):
                channels = {kind: ["test"]}
                manifest = {"duration_s": 5, "window_s": 5, "sensor_profiles": channels,
                            "profile_sigmas": {"test": {sigma_key: 0.2}},
                            "records": [{"id": 0, "start_s": 0, "end_s": 5, "split": "TRAIN"}]}
                detail = dataset_details({"id": "run", "source": "workbench"}, manifest)
                self.assertEqual(detail["sensor_profiles"], channels)
                self.assertEqual(len(detail["windows"]), 1)
                self.assertIn(missing + " 측정값이 없습니다", detail["mekf_input_reason"])
                with self.assertRaisesRegex(ValueError, missing + " 측정값이 없습니다"):
                    prepare_window(Path("."), manifest, "test", window_id=0)

    def test_sensor_temperature_is_a_generation_option(self):
        # 온도는 3단계에서 측정값을 만들 때 결정되므로 필터 API는 이전 UI의 온도 인자를 거부한다.
        for profiles in ({"profile": "test"}, {"gyro_profile": "test", "mag_profile": "test"}):
            params = {**profiles, "initial": "direct", "temperature": {"gyro": False, "mag": True}}
            with self.subTest(profiles=profiles), self.assertRaises(ValueError):
                parse_filter_config(params, window_s=64)

    def test_tracking_starts_at_the_selected_initialization(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            manifest = rotating_window(path, 64)
            for initial, first_update in (("direct", 1), ("raw60", 61)):
                with self.subTest(initial=initial):
                    result = analyze_window(path, manifest, "test", initial)
                    self.assertNotIn("temperature", result)
                    settings, series, metrics = result["settings"], result["series"], result["metrics"]
                    preview = filter_settings(manifest, "test", initial)
                    if initial == "raw60":
                        self.assertIsNone(preview["initial_q_wxyz"])
                        np.testing.assert_allclose(settings["initial_q_wxyz"], series["q_est_wxyz"][59])
                        preview["initial_q_wxyz"] = settings["initial_q_wxyz"]
                    self.assertEqual(settings, preview)
                    # The workbench uses the same assumed noise for every input profile.
                    self.assertAlmostEqual(settings["Q"], 0.001**2 / 2)
                    self.assertAlmostEqual(settings["R"], 1.0)
                    self.assertEqual(series["time_s"], list(range(1, 65)))
                    q_est = np.asarray(series["q_est_wxyz"])
                    q_true = np.asarray(series["q_true_wxyz"])
                    self.assertEqual(q_est.shape, (64, 4))
                    self.assertEqual(q_true.shape, q_est.shape)
                    np.testing.assert_allclose(np.linalg.norm(q_est, axis=1), 1.0)
                    np.testing.assert_allclose(np.linalg.norm(q_true, axis=1), 1.0)
                    self.assertLess(q_true[0, 0], 0.0)
                    np.testing.assert_allclose(np.rad2deg(qangle(q_est, q_true)), series["attitude_error_deg"])
                    self.assertEqual(series["tracking_time_s"], list(range(first_update, 65)))
                    self.assertEqual(metrics["tracking_samples"], 65 - first_update)
                    self.assertEqual(len(series["bias_rad_s"]), metrics["tracking_samples"])
                    self.assertEqual(len(series["innovation_norm_uT"]), metrics["tracking_samples"])
                    self.assertLess(metrics["tracking_rmse_deg"], 1e-8)
                    self.assertLess(metrics["final_error_deg"], 1e-8)
                    self.assertLess(metrics["tracking_innovation_rms_uT"], 1e-8)
                    json.dumps(result, allow_nan=False)

    def test_raw60_window_ending_at_initialization(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            manifest = rotating_window(path, 60)
            result = analyze_window(path, manifest, "test", "raw60")
            self.assertEqual(len(result["series"]["attitude_error_deg"]), 60)
            self.assertLess(result["metrics"]["final_error_deg"], 1e-8)
            self.assertEqual(result["metrics"]["tracking_samples"], 0)
            for key in ("tracking_time_s", "innovation_norm_uT", "bias_rad_s"):
                self.assertEqual(result["series"][key], [])
            for key in ("tracking_rmse_deg", "tracking_max_deg", "tracking_innovation_rms_uT"):
                self.assertIsNone(result["metrics"][key])
            json.dumps(result, allow_nan=False)
