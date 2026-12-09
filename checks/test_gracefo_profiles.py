"""기록 전류를 쓰는 자력계 응답과 기존 프로파일의 생성 결과를 검사한다."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np

from checks.test_stage3_noise_only import truth_window
from srcs.datasets import writer
from srcs.sensors import measurements, profiles, response, simulation


def baseline_module(module):
    """기준 커밋의 두 센서 모듈을 디스크 사본 없이 같은 수치 환경에서 비교한다."""
    root = Path(__file__).resolve().parents[1]
    path = Path(module.__file__).relative_to(root).as_posix()
    code = subprocess.check_output(["git", "show", f"9a7fefaea8ba8107c4beaa494ad846b314b86576:{path}"], cwd=root)
    original = ModuleType(module.__name__)
    original.__package__ = module.__package__
    exec(compile(code, path, "exec"), original.__dict__)
    return original


class GracefoProfiles(unittest.TestCase):
    def setUp(self):
        self.config = profiles.load_sensor_config(profiles.GRACEFO_SENSOR_MODEL_PATH)
        self.name = next(iter(self.config["profiles"]))
        self.profile = self.config["profiles"][self.name]
        self.env = dict(r_I_m=np.tile([7.e6, 0., 0.], (9, 1)), sun_I_m=np.tile([1.e11, 0., 0.], (9, 1)))

    def test_profile_values_from_proposal(self):
        expected = {
            "GF1": (701, "a3263471b60fadc67febda78d80e04ac3817f0a1baf05f5bd1bfc70e810f4a9d"),
            "GF2": (702, "e3ecc04e3b9e0f6dd8b106ae7a4739e69e204046ebf3c85ff23320c5c7bb6ec4"),
        }
        self.assertEqual(set(self.config["profiles"]), set(profiles.GRACEFO_SATELLITES))
        for name, profile in self.config["profiles"].items():
            with self.subTest(name=name):
                encoded = json.dumps(profile, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf8")
                self.assertEqual((profile["rng_id"], sha256(encoded).hexdigest()), expected[profiles.GRACEFO_SATELLITES[name]])
        self.assertTrue(set(self.config["profiles"]).isdisjoint(profiles.load_sensor_config()["profiles"]))

    def test_output_matrix_offset_and_recorded_currents(self):
        field = np.array([[13., -25., 17.], [-3., 4., 5.]])
        currents = np.array([[3., -5., 7., -11., 13., 17.], [-10., 1., -8., 2., -3., 6.]])
        temps = np.array([25., 34.])
        for profile in self.config["profiles"].values():
            for thermal in (False, True):
                with self.subTest(rng_id=profile["rng_id"], temperature=thermal):
                    mag = deepcopy(profile["mag"])
                    mag.update(use_temperature=thermal, kb_uT_per_C=[.1, -.2, .3], ks_percent_per_C=[.5, .4, -.3])
                    si = profiles.resolve_sensor_profile(dict(profile, mag=mag))
                    actual = response.mag_clean(field, temps, 0., 0., si, 25., torquer_current_mA=currents)
                    delta = (temps[:, None] - 25.) if thermal else 0.
                    mixed = field @ np.asarray(mag["matrix_A"]).T
                    expected = mixed * (1. + delta * (np.asarray(mag["ks_percent_per_C"]) / 100.))
                    expected += mag["b0_uT"] + delta * np.asarray(mag["kb_uT_per_C"])
                    expected += currents @ np.asarray(mag["torquer_C_uT_per_mA"]).T
                    np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0.)

    def test_invalid_matrices_and_competing_gains(self):
        for key in ("scale_percent", "cross_percent", "cross_deg"):
            with self.subTest(key=key):
                mag = deepcopy(self.profile["mag"])
                if key == "cross_deg":
                    mag.pop("cross_percent")
                mag[key] = [0., .02, 0.]
                with self.assertRaisesRegex(ValueError, "척도와 교차축"):
                    profiles.resolve_sensor_profile(dict(self.profile, mag=mag))
        for key, invalid in (("matrix_A", [[1.]*3]*2), ("torquer_C_uT_per_mA", [[0.]*5]*3),
                             ("matrix_A", [[True]*3]*3), ("torquer_C_uT_per_mA", [[float("nan")]*6]*3)):
            with self.subTest(key=key, invalid=invalid):
                mag = dict(self.profile["mag"], **{key: invalid})
                with self.assertRaisesRegex(ValueError, "행렬|유한한 수"):
                    profiles.resolve_sensor_profile(dict(self.profile, mag=mag))

    def test_missing_currents_and_current_shape(self):
        si = profiles.resolve_sensor_profile(self.profile)
        xy = np.zeros((2, 3))
        with self.assertRaisesRegex(ValueError, "기록된 토커 전류"):
            response.mag_clean(xy, [25., 25.], 0., 0., si)
        for data in (np.zeros((1, 6)), np.zeros((2, 5)), np.full((2, 6), np.nan)):
            with self.subTest(shape=data.shape), self.assertRaisesRegex(ValueError, "토커 전류 6개"):
                response.mag_clean(xy, [25., 25.], 0., 0., si, torquer_current_mA=data)
        with self.assertRaisesRegex(ValueError, "기록된 토커 전류"):
            simulation.SensorStream(self.env, self.name, config=self.config, seed=11, window_s=2, noise_scale=1.)
        with self.assertRaisesRegex(ValueError, "기록된 토커 전류"):
            measurements.sensor_output(truth_window(0, 2), self.profile, *measurements.sensor_rngs(11, 701))
        zero = dict(self.profile["mag"], torquer_C_uT_per_mA=np.zeros((3, 6)))
        si = profiles.resolve_sensor_profile(dict(self.profile, mag=zero))
        np.testing.assert_array_equal(response.mag_clean(xy, [25., 25.], 0., 0., si), [si["mag"]["b0"]]*2)

    def test_legacy_coefficients_and_generated_bytes(self):
        old_profiles = baseline_module(profiles)
        old_response = baseline_module(response)
        config = profiles.load_sensor_config()
        for name, profile in config["profiles"].items():
            if profile["enabled"]:
                with self.subTest(name=name):
                    actual = profiles.resolve_sensor_profile(profile)
                    original = old_profiles.resolve_sensor_profile(profile)
                    self.assertEqual(actual.keys(), original.keys())
                    for key, before in original.items():
                        if isinstance(before, dict):
                            self.assertEqual(before.keys(), actual[key].keys())
                            for k, value in before.items():
                                self.assertEqual(np.asarray(actual[key][k]).tobytes(), np.asarray(value).tobytes())
                        else:
                            self.assertEqual(np.asarray(actual[key]).tobytes(), np.asarray(before).tobytes())
        params = dict(epoch_utc="2019-01-01T00:00:00Z", env=self.env, receipt_s=[], duration_s=8,
                      profiles=config, window_s=2, seed=11)
        with TemporaryDirectory() as tmp:
            legacy = Path(tmp) / "before"
            current = Path(tmp) / "after"
            with (patch.object(writer, "validate_profiles", old_profiles.validate_profiles),
                  patch.multiple(simulation, resolve_sensor_profile=old_profiles.resolve_sensor_profile,
                                 mag_clean=old_response.mag_clean, gyro_clean=old_response.gyro_clean)):
                writer.write_dataset(legacy, truth_window, **params)
            manifest = writer.write_dataset(current, truth_window, **params)
            self.assertTrue(all(r["split"] in {"TRAIN", "VAL", "GUARD"} for r in manifest["records"]))
            paths = [Path("profiles.json"), *(p.relative_to(legacy) for p in legacy.glob("windows/*/*.npz"))]
            self.assertGreater(len(paths), 1)
            for path in paths:
                self.assertEqual((legacy / path).read_bytes(), (current / path).read_bytes(), str(path))


if __name__ == "__main__":
    unittest.main()
