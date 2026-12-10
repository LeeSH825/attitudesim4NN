"""한 센서에 고른 여러 프로파일이 같은 참값에서 각각 측정 파일로 저장되는지 확인한다."""

import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from stage2_web.batch_plan import _disk_estimate
from stage2_web.configuration import build_config, options, sensor_choices
from stage2_web.jobs import run_job
from stage2_web.stage9_sources import _profiles


def _request(sensors, seed=37):
    return {"duration_s": 4, "orbit_source": "elements", "truth": {"gyro_rate_hz": 10, "mag_rate_hz": 1, "chunk_duration_s": 2},
            "stage3": {"enabled": True, "include_in_zip": False, "window_s": 4, "seed": seed, "sensors": sensors}}


class MultiProfileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        types = {sensor["id"]: sensor for sensor in options()["choices"]["stage3_sensor_types"]}
        cls.first, cls.second = [name for name in types["gyro"]["profiles"] if name in types["mag"]["profiles"]][:2]

    def choice(self, name, thermal=False):
        return {"profile": name, "use_temperature": thermal}

    def test_profile_lists_are_checked_and_kept(self):
        a, b = self.first, self.second
        sensors = {"gyro": [self.choice(a), self.choice(b, True)], "mag": self.choice(b, True)}
        saved = build_config(_request(sensors))["stage3"]
        self.assertEqual(saved["sensors"], sensors)
        self.assertEqual(saved["profiles"], [a, b])
        self.assertIs(saved["sensor_model"]["profiles"][a]["gyro"]["use_temperature"], False)
        self.assertIs(saved["sensor_model"]["profiles"][b]["gyro"]["use_temperature"], True)
        self.assertEqual(build_config({**_request(sensors), "stage3": saved})["stage3"], saved)
        self.assertEqual(list(sensor_choices(saved["sensors"])),
                         [("gyro", sensors["gyro"][0]), ("gyro", sensors["gyro"][1]), ("mag", sensors["mag"])])

        # 프로파일 하나짜리 목록은 기존 요청과 같은 객체로 저장한다.
        single = build_config(_request({"gyro": [self.choice(a)]}))["stage3"]
        self.assertEqual(single["sensors"], {"gyro": self.choice(a)})
        self.assertEqual(single, build_config(_request({"gyro": self.choice(a)}))["stage3"])

        for bad in ({"gyro": []}, {"gyro": [self.choice(a), self.choice(a, True)]},
                    {"gyro": [self.choice(a), {"profile": "missing", "use_temperature": False}]},
                    {"gyro": [self.choice(a), {"profile": b}]}, {"gyro": [self.choice(a), "b"]}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                build_config(_request(bad))

    def run_sensors(self, sensors, temp):
        job = Path(temp).resolve()
        summary = run_job(job, build_config(_request(sensors)), None, lambda stage, percent: None)
        root = job / "data" / "stage3"
        return summary, root, json.loads((root / "manifest.json").read_bytes())

    def test_one_truth_writes_each_profile_like_a_single_run(self):
        a, b = self.first, self.second
        both = {"gyro": [self.choice(a), self.choice(b)], "mag": [self.choice(a), self.choice(b)]}
        with TemporaryDirectory() as temp, TemporaryDirectory() as alone_a, TemporaryDirectory() as alone_b:
            summary, root, manifest = self.run_sensors(both, temp)
            self.assertEqual(summary["stage3"]["sensors"], both)
            self.assertEqual(summary["stage3"]["profiles"], [a, b])
            self.assertEqual(manifest["sensor_profiles"], {"gyro": [a, b], "mag": [a, b]})
            self.assertEqual(set(_profiles(manifest)), {a, b})  # 학습 화면은 두 프로파일을 모두 고를 수 있다.
            row = manifest["records"][0]
            self.assertEqual(set(row["profiles"]), {a, b})
            folder = root / row["profiles"][a]["path"]
            self.assertEqual(folder.parent, (root / row["profiles"][b]["path"]).parent)
            self.assertEqual(len(list(folder.parent.glob("truth.npz"))), 1)

            # 프로파일마다 난수열이 따로 정해지므로 함께 만들어도 혼자 만든 측정값과 같다.
            for name, other in ((a, alone_a), (b, alone_b)):
                _, single_root, single = self.run_sensors({kind: self.choice(name) for kind in ("gyro", "mag")}, other)
                single_row = single["records"][0]
                with (np.load(root / row["profiles"][name]["path"]) as raw,
                      np.load(single_root / single_row["profiles"][name]["path"]) as alone,
                      np.load(folder.parent / "truth.npz") as truth,
                      np.load((single_root / single_row["profiles"][name]["path"]).parent / "truth.npz") as alone_truth):
                    self.assertEqual(set(raw.files), set(alone.files))
                    for key in raw.files:
                        np.testing.assert_array_equal(raw[key], alone[key])
                    for key in truth.files:
                        np.testing.assert_array_equal(truth[key], alone_truth[key])
            with np.load(root / row["profiles"][a]["path"]) as first, np.load(root / row["profiles"][b]["path"]) as second:
                self.assertFalse(np.array_equal(first["gyro_raw_rad_s"], second["gyro_raw_rad_s"]))

    def test_disk_estimate_counts_every_profile(self):
        a, b = self.first, self.second
        cfg = build_config(_request({"gyro": self.choice(a), "mag": self.choice(a)}))
        more = deepcopy(cfg)
        more["stage3"]["sensors"] = {"gyro": [self.choice(a), self.choice(b)], "mag": self.choice(a)}
        self.assertGreater(_disk_estimate(more, 1), _disk_estimate(cfg, 1))


if __name__ == "__main__":
    unittest.main()
