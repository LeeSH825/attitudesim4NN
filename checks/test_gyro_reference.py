"""기존 시간창의 바이어스 복원이 센서 생성 당시 값과 일치하는지 확인한다."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from checks.test_stage3_noise_only import truth_window
from srcs.datasets import write_dataset
from srcs.datasets.metadata import sha256_file, write_json
from srcs.sensors.profiles import load_sensor_config
from srcs.sensors.simulation import SensorStream
from stage2_web.gyro_reference import gyro_bias_truth
from stage2_web.sensor_reference import mag_bias_truth


class GyroReferenceTest(unittest.TestCase):
    def test_legacy_second_window_matches_stored_thermal_and_slow_bias(self):
        with TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            env_dir = base / "environment"
            env_dir.mkdir()
            sun = np.tile([1.5e11, 0., 0.], (9, 1))
            positions = np.tile([7.e6, 0., 0.], (9, 1))
            positions[2:7, 0] *= -1
            env = {"t_s": np.arange(9), "r_I_m": positions, "sun_I_m": sun}
            env_file = env_dir / "environment.npz"
            np.savez(env_file, **env)
            run = env_dir / "run.json"
            write_json(run, {"environment_npz_sha256": sha256_file(env_file)})
            profile = "MTI2_COMMON_SPEC"
            config = load_sensor_config()
            config["profiles"][profile]["gyro"]["use_temperature"] = True
            config["profiles"][profile]["mag"]["use_temperature"] = True
            root = base / "stage3"
            manifest = write_dataset(root, truth_window, duration_s=8, window_s=4,
                                     window_policy="scenario_group", epoch_utc="2026-01-01T00:00:00Z",
                                     profiles=config, env=env, sensor_profiles={"gyro": [profile], "mag": [profile]},
                                     physical_parent_id="stage2-run-sha256:" + sha256_file(run))
            folder = root / "windows" / "0001"
            with np.load(folder / "truth.npz") as archive:
                gyro_truth = archive["gyro_true_rad_s"]
                mag_truth = archive["mag_true_B_uT"]
            sensor_file = folder / (profile + ".npz")
            with np.load(sensor_file) as archive:
                original = dict(archive)
            expected_gyro = original.pop("gyro_bias_true_rad_s")
            expected_mag = original.pop("mag_bias_true_uT")
            self.assertFalse(np.allclose(expected_mag, original["mag_raw_uT"] - mag_truth))
            stream = SensorStream(env, profile, config=config, seed=manifest["seed"], window_s=4, noise_scale=1.)
            stream.sample(truth_window(0, 4))
            ordinary = stream.sample(truth_window(4, 8))
            self.assertEqual(set(original), set(ordinary))
            for key in original:
                np.testing.assert_array_equal(original[key], ordinary[key])
            mag_args = dict(raw=original["mag_raw_uT"], truth=mag_truth)
            np.testing.assert_array_equal(mag_bias_truth(root, manifest, profile, 1, **mag_args), expected_mag)
            np.savez_compressed(sensor_file, **original)
            manifest["records"][1]["profiles"][profile]["sha256"] = sha256_file(sensor_file)
            gyro_args = dict(raw=original["gyro_raw_rad_s"], truth=gyro_truth)
            for reader, args, expected in [(gyro_bias_truth, gyro_args, expected_gyro),
                                           (mag_bias_truth, mag_args, expected_mag)]:
                with self.subTest(reader=reader.__name__):
                    np.testing.assert_allclose(reader(root, manifest, profile, 1, **args), expected,
                                               rtol=0, atol=1e-15)
                    self.assertIsNone(reader(root, {**manifest, "seed": manifest["seed"]+1}, profile, 1, **args))
