"""생성 웹 요청의 서로 다른 Gyro/Mag 프로파일이 측정 파일과 필터 입력까지 이어지는지 확인한다."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np

from srcs.datasets import write_stage2_dataset
from stage2_web.configuration import build_config, options
from stage2_web.filter_analysis import analyze_window, filter_settings
from stage2_web.filter_data import dataset_details, prepare_window
from stage2_web.filter_options import parse_filter_config
from stage2_web.jobs import run_job
from stage2_web.runs import write_json


class SensorSelectionTest(unittest.TestCase):
    def test_only_added_sensor_is_written_to_zip(self):
        name = options()["choices"]["stage3_profiles"][0]
        for kind, raw_key in (("gyro", "gyro_raw_rad_s"), ("mag", "mag_raw_uT")):
            with self.subTest(kind=kind), TemporaryDirectory() as temp:
                selections = {kind: {"profile": name, "use_temperature": False}}
                cfg = build_config({"truth": {"gyro_rate_hz": 10, "mag_rate_hz": 1}, "duration_s": 4, "orbit_source": "elements",
                                    "stage3": {"enabled": True, "include_in_zip": True, "window_s": 4, "sensors": selections}})
                if kind == "gyro":
                    gyro = cfg["stage3"]["sensor_model"]["profiles"][name]["gyro"]
                    gyro.update(b0_deg_s=[0.12, -0.01, 0.04], slow_bias_sd_deg_s=[0., 0., 0.])
                else:
                    mag = cfg["stage3"]["sensor_model"]["profiles"][name]["mag"]
                    mag.update(b0_uT=[0.61, -0.25, 0.8], slow_bias_sd_uT=[0., 0., 0.])
                job = Path(temp).resolve()
                summary = run_job(job, cfg, None, lambda stage, percent: None)
                self.assertEqual(summary["stage3"]["sensors"], selections)
                with ZipFile(job / "results.zip") as archive:
                    manifest = json.loads(archive.read("stage3/manifest.json"))
                    protocol = json.loads(archive.read("stage3/protocol.json"))
                    self.assertEqual(manifest["sensor_profiles"], {kind: [name]})
                    self.assertEqual(protocol["sensor_profiles"], manifest["sensor_profiles"])
                    row = manifest["records"][0]
                    self.assertEqual(set(row["profiles"]), {name})
                    with archive.open("stage3/" + row["profiles"][name]["path"]) as file, np.load(file) as raw:
                        keys = {kind + "_t_s", raw_key}
                        if kind == "gyro":
                            keys.add("gyro_bias_true_rad_s")
                            expected = np.broadcast_to(np.deg2rad(gyro["b0_deg_s"]), raw[raw_key].shape)
                            np.testing.assert_allclose(raw["gyro_bias_true_rad_s"], expected, rtol=1e-14)
                        else:
                            keys.add("mag_bias_true_uT")
                            expected = np.broadcast_to(mag["b0_uT"], raw[raw_key].shape)
                            np.testing.assert_array_equal(raw["mag_bias_true_uT"], expected)
                        self.assertEqual(set(raw.files), keys)
                        self.assertEqual(raw[raw_key].shape, (4 * cfg["truth"][kind + "_rate_hz"], 3))

    def test_local_profiles_reach_filter_when_dataset_excluded_from_zip(self):
        gyro, mag = options()["choices"]["stage3_profiles"][:2]
        selected = {"gyro": {"profile": gyro, "use_temperature": False},
                    "mag": {"profile": mag, "use_temperature": True}}
        channels = {"gyro": [gyro], "mag": [mag]}
        request = {"duration_s": 4, "orbit_source": "elements", "truth": {"gyro_rate_hz": 10, "mag_rate_hz": 1, "chunk_duration_s": 2},
                   "stage3": {"enabled": True, "include_in_zip": False, "window_s": 4, "seed": 37,
                              "sensors": selected}}
        cfg = build_config(request)
        with TemporaryDirectory() as temp:
            job = Path(temp).resolve()
            write_json(job / "configuration.json", cfg)
            write_json(job / "request.json", request)
            summary = run_job(job, cfg, None, lambda stage, percent: None)
            self.assertEqual(summary["stage3"]["sensors"], selected)
            data = job / "data"
            root = data / "stage3"
            manifest = json.loads((root / "manifest.json").read_bytes())
            local_parent_bytes = (data / "manifest.json").read_bytes()
            self.assertEqual(manifest["source_manifest_sha256"], sha256(local_parent_bytes).hexdigest())
            local_parent = json.loads(local_parent_bytes)
            self.assertEqual(local_parent.pop("stage3")["manifest"], "stage3/manifest.json")
            with ZipFile(job / "results.zip") as archive:
                self.assertFalse(any(name.startswith("stage3/") for name in archive.namelist()))
                self.assertEqual(json.loads(archive.read("manifest.json")), local_parent)
                for name in ("environment/environment.npz", "attitude.npz", "truth/chunk-00001.npz"):
                    self.assertEqual(archive.read(name), (data / name).read_bytes())
                for name in ("request.json", "configuration.json"):
                    self.assertEqual(archive.read(name), (job / name).read_bytes())
                    self.assertFalse(json.loads(archive.read(name))["stage3"]["include_in_zip"])
            model = json.loads((root / "profiles.json").read_bytes())
            self.assertEqual(manifest["sensor_profiles"], channels)
            self.assertEqual(json.loads((root / "protocol.json").read_bytes())["sensor_profiles"], channels)
            for kind, choice in selected.items():
                self.assertIs(model["profiles"][choice["profile"]][kind]["use_temperature"], choice["use_temperature"])

            # 같은 2단계 참값·계수·시드를 사용한 기존 방식은 각 장치의 두 채널을 함께 생성한다.
            paired = job / "paired"
            paired_manifest = write_stage2_dataset(data, paired, window_s=4, seed=37,
                                                    noise_scale=cfg["stage3"]["noise_scale"], profiles=model)
            self.assertNotIn("sensor_profiles", paired_manifest)
            row = manifest["records"][0]
            gyro_keys = {"gyro_t_s", "gyro_raw_rad_s", "gyro_bias_true_rad_s"}
            mag_keys = {"mag_t_s", "mag_raw_uT", "mag_bias_true_uT"}
            for name, keys in ((gyro, gyro_keys), (mag, mag_keys)):
                path = row["profiles"][name]["path"]
                with np.load(root / path) as raw, np.load(paired / path) as reference:
                    self.assertEqual(set(raw.files), keys)
                    self.assertEqual(set(reference.files), gyro_keys | mag_keys)
                    for key in keys:
                        np.testing.assert_array_equal(raw[key], reference[key])

            self.assertEqual(dataset_details({"source": "workbench"}, manifest)["sensor_profiles"], channels)
            folder, manifest = prepare_window(root, manifest, gyro, mag_profile=mag)
            config = parse_filter_config({"initial": "direct", "gyro_profile": gyro, "mag_profile": mag}, 4)
            settings = filter_settings(manifest, config=config)
            self.assertEqual(settings["config"]["gyro"]["profile"], gyro)
            self.assertEqual(settings["config"]["mag"]["profile"], mag)
            self.assertEqual(settings["gyro_sigma_rad_s"], 0.001)
            self.assertEqual(settings["mag_sigma_uT"], 1.0)
            sigmas = paired_manifest["profile_sigmas"]
            tuned = parse_filter_config({"initial": "direct", "gyro_profile": gyro, "mag_profile": mag,
                                         "gyro_sigma_rad_s": sigmas[gyro]["gyro_rad_s"],
                                         "mag_sigma_uT": sigmas[mag]["mag_uT"]}, 4)
            self.assertEqual(filter_settings(manifest, config=tuned)["gyro_sigma_rad_s"], sigmas[gyro]["gyro_rad_s"])
            self.assertEqual(filter_settings(manifest, config=tuned)["mag_sigma_uT"], sigmas[mag]["mag_uT"])
            self.assertEqual(analyze_window(folder, manifest, config=config)["metrics"]["tracking_samples"], 4)
            with self.assertRaises(ValueError):
                prepare_window(root, manifest, mag, mag_profile=gyro)
