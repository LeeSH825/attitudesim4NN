"""웹에서 선택한 센서 출력과 실제 다운로드 ZIP의 데이터·생성 설정을 대조한다."""

import json
import unittest
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from srcs.configs import stage3
from stage2_web.configuration import build_config, options
from stage2_web.jobs import run_job


class WebSensorOutputTest(unittest.TestCase):
    def test_sensor_catalog_keeps_all_choices_when_starting_empty(self):
        with patch.object(stage3, "WEB_DEFAULT_SENSOR_TYPES", ()):
            result = options()
        self.assertEqual(result["defaults"]["stage3"]["sensors"], {})
        self.assertEqual(result["defaults"]["stage3"]["profiles"], [])
        self.assertFalse(result["defaults"]["stage3"]["enabled"])
        self.assertFalse(result["defaults"]["stage3"]["include_in_zip"])
        for sensor in result["choices"]["stage3_sensor_types"]:
            self.assertIn(sensor["default_selection"]["profile"], sensor["profiles"])
            self.assertIsInstance(sensor["default_selection"]["use_temperature"], bool)

    def test_sensor_selection_snapshot_and_validation(self):
        catalog = options()["choices"]["stage3_sensor_types"]
        gyro, mag = [sensor["profiles"][i] for i, sensor in enumerate(catalog)]
        sensors = {"gyro": {"profile": gyro, "use_temperature": False},
                   "mag": {"profile": mag, "use_temperature": True}}

        def build(settings):
            return build_config({"truth": {"gyro_rate_hz": 10, "mag_rate_hz": 1}, "duration_s": 4, "orbit_source": "elements",
                                 "stage3": {"window_s": 4, "enabled": True, **settings}})["stage3"]

        saved = build({"sensors": sensors})
        self.assertTrue(saved["include_in_zip"])  # 이전 요청은 생성한 센서 측정값을 ZIP에도 담았다.
        self.assertFalse(build({"sensors": sensors, "include_in_zip": False})["include_in_zip"])
        self.assertEqual(saved["sensors"], sensors)
        self.assertEqual(saved["profiles"], [gyro, mag])
        self.assertIs(saved["sensor_model"]["profiles"][gyro]["gyro"]["use_temperature"], False)
        self.assertIs(saved["sensor_model"]["profiles"][mag]["mag"]["use_temperature"], True)
        self.assertEqual(build(saved), saved)
        edited = deepcopy(saved)
        edited["sensor_model"]["profiles"][gyro]["gyro"]["use_temperature"] = True
        self.assertEqual(build(edited), saved)
        for kind in sensors:
            single = {kind: sensors[kind]}
            stored = build({"sensors": single})
            self.assertEqual(stored["sensors"], single)
            self.assertEqual(stored["profiles"], [sensors[kind]["profile"]])
            self.assertEqual(build(stored), stored)
        self.assertEqual(build({"enabled": False, "sensors": {}}), {"enabled": False})
        empty = build({"enabled": False, "include_in_zip": False, "sensors": {}})
        self.assertEqual(empty["sensors"], {})
        self.assertEqual(empty["profiles"], [])
        self.assertEqual(build(empty), empty)
        for bad in ({"sensors": sensors, "profiles": [gyro]}, {"sensors": {}},
                    {"sensors": sensors, "include_in_zip": "false"}, {"sensors": sensors, "include_in_zip": None},
                    {"sensors": {}, "include_in_zip": True, "enabled": False},
                    {"sensors": {**sensors, "sun": sensors["gyro"]}},
                    {"sensors": {**sensors, "mag": {"profile": mag, "use_temperature": 0}}}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                build(bad)

    def test_legacy_disabled_request_can_keep_a_sensor_snapshot(self):
        choices = options()["choices"]
        name = choices["stage3_profiles"][0]
        model = choices["stage3_sensor_model"]
        model["profiles"] = {name: model["profiles"][name]}
        model["profiles"][name]["gyro"]["b0_deg_s"] = [1, 2, 3]
        sensors = {"gyro": {"profile": name, "use_temperature": False}}
        request = {"duration_s": 4, "orbit_source": "elements",
                   "truth": {"gyro_rate_hz": 8, "mag_rate_hz": 2},
                   "stage3": {"enabled": False, "window_s": 600, "seed": 37, "noise_scale": 0.25,
                              "sensors": sensors, "sensor_model": model}}
        cfg = build_config(request)
        saved = cfg["stage3"]
        self.assertFalse(saved["enabled"])
        self.assertEqual((cfg["truth"]["gyro_rate_hz"], cfg["truth"]["mag_rate_hz"]), (8, 2))
        self.assertEqual((saved["window_s"], saved["seed"], saved["noise_scale"]), (600, 37, 0.25))
        self.assertEqual(saved["sensors"], sensors)
        self.assertEqual(saved["profiles"], [name])
        gyro = saved["sensor_model"]["profiles"][name]["gyro"]
        self.assertFalse(gyro["use_temperature"])
        self.assertEqual(gyro["b0_deg_s"], [1, 2, 3])
        self.assertEqual(build_config({**request, "stage3": saved})["stage3"], saved)

    def test_truth_only_request_works_without_a_sensor_catalog(self):
        base = {"truth": {"gyro_rate_hz": 10, "mag_rate_hz": 1}, "duration_s": 4, "orbit_source": "elements"}
        off = {"enabled": False}
        old_form = {**options()["defaults"]["stage3"], "enabled": False}
        del old_form["include_in_zip"]
        with patch("stage2_web.configuration._sensor_model", side_effect=ValueError("missing sensor catalog")):
            self.assertNotIn("stage3", build_config(base))
            for request in (off, old_form):
                self.assertEqual(build_config({**base, "stage3": request})["stage3"], off)
            new_form = {**off, "include_in_zip": False}
            self.assertEqual(build_config({**base, "stage3": new_form})["stage3"], new_form)

    def test_no_sensors_generates_only_truth(self):
        cfg = build_config({"duration_s": 4, "orbit_source": "elements", "truth": {"gyro_rate_hz": 8, "mag_rate_hz": 2},
                            "stage3": {"enabled": False, "include_in_zip": False, "sensors": {}}})
        with TemporaryDirectory() as temp:
            job = Path(temp)
            summary = run_job(job, cfg, None, lambda stage, percent: None)
            self.assertNotIn("stage3", summary)
            self.assertEqual((summary["gyro_samples"], summary["mag_samples"]), (32, 8))
            self.assertFalse((job / "data" / "stage3").exists())
            with ZipFile(job / "results.zip") as archive:
                self.assertNotIn("stage3", json.loads(archive.read("manifest.json")))
                self.assertFalse(any(name.startswith("stage3/") for name in archive.namelist()))

    def test_flat_sensor_selection_without_temperature(self):
        flat = {"profiles": {"A": {"rng_id": 1, "gyro_asd_deg_s_sqrt_hz": 0.1, "mag_output_rms_uT": 1.0},
                             "B": {"rng_id": 2, "gyro_asd_deg_s_sqrt_hz": 0.2, "mag_output_rms_uT": 2.0}}}
        # 과거 형식에 존재하지 않는 새 센서를 등록해도 기존 잡음 전용 장치를 고를 수 있다.
        native_only = {"optical": {"label": "Optical", "default_profile": None, "supports_temperature": False,
                                   "sigma_key": "optical_rad"}}
        with patch.dict(stage3.SENSOR_TYPES, native_only), patch("stage2_web.configuration._sensor_model", return_value=flat):
            catalog = options()["choices"]["stage3_sensor_types"]
            self.assertEqual([sensor["id"] for sensor in catalog], ["gyro", "mag"])
            self.assertTrue(all(not sensor["supports_temperature"] for sensor in catalog))
            selected = {"gyro": {"profile": "B"}, "mag": {"profile": "A", "use_temperature": False}}
            request = {"truth": {"gyro_rate_hz": 10, "mag_rate_hz": 1}, "duration_s": 2, "orbit_source": "elements",
                       "stage3": {"enabled": True, "window_s": 2, "sensors": selected}}
            stored = build_config(request)["stage3"]
            self.assertEqual(stored["sensors"]["gyro"], {"profile": "B", "use_temperature": False})
            self.assertEqual(stored["sensor_model"], flat)
            selected["mag"]["use_temperature"] = True
            with self.assertRaisesRegex(ValueError, "mag.use_temperature"):
                build_config(request)

    def test_selected_profile_reaches_download(self):
        profiles = options()["choices"]["stage3_profiles"]
        name = profiles[0]
        duration = 4
        cfg = build_config({
            "duration_s": duration, "orbit_source": "elements",
            "truth": {"gyro_rate_hz": 10, "mag_rate_hz": 1, "chunk_duration_s": 2},
            "stage3": {"enabled": True, "profiles": [name], "window_s": duration,
                       "seed": 37, "noise_scale": 0.25},
        })
        with TemporaryDirectory() as temp:
            summary = run_job(Path(temp), cfg, None, lambda stage, percent: None)
            self.assertEqual(summary["stage3"], {"window_s": duration, "saved_windows": 1, "profiles": [name]})
            with ZipFile(Path(temp) / "results.zip") as archive:
                parent = archive.read("manifest.json")
                manifest = json.loads(archive.read(json.loads(parent)["stage3"]["manifest"]))
                self.assertEqual(manifest["source_manifest_sha256"], sha256(parent).hexdigest())
                model = json.loads(archive.read("stage3/profiles.json"))
                self.assertEqual(model, cfg["stage3"]["sensor_model"])
                protocol = json.loads(archive.read("stage3/protocol.json"))
                self.assertEqual((protocol["seed"], protocol["noise_scale"]), (37, 0.25))
                stored = manifest["records"][0]["profiles"]
                self.assertEqual(set(stored), {name})
                with archive.open("stage3/" + stored[name]["path"]) as file, np.load(file) as raw:
                    self.assertEqual(raw["gyro_raw_rad_s"].shape, (duration * cfg["truth"]["gyro_rate_hz"], 3))
                    self.assertEqual(raw["mag_raw_uT"].shape, (duration * cfg["truth"]["mag_rate_hz"], 3))

    def generate_profile(self, name, model, expected_model=None):
        """4초짜리 동일 참값·시드로 웹 실행을 만들고 저장된 설정과 센서 출력을 읽는다."""
        original = deepcopy(model)
        expected = original if expected_model is None else expected_model
        cfg = build_config({
            "truth": {"gyro_rate_hz": 10, "mag_rate_hz": 1},
            "duration_s": 4, "orbit_source": "elements",
            "stage3": {"enabled": True, "window_s": 4, "seed": 37,
                       "noise_scale": 0.25, "profiles": [name], "sensor_model": model},
        })
        self.assertEqual(cfg["stage3"]["sensor_model"], expected)
        with TemporaryDirectory() as temp:
            run_job(Path(temp), cfg, None, lambda stage, percent: None)
            with ZipFile(Path(temp) / "results.zip") as archive:
                self.assertEqual(json.loads(archive.read("stage3/profiles.json")), expected)
                self.assertEqual(model, original)
                manifest = json.loads(archive.read("stage3/manifest.json"))
                raw_path = manifest["records"][0]["profiles"][name]["path"]
                with archive.open("stage3/" + raw_path) as file, np.load(file) as raw:
                    return {key: raw[key] for key in raw.files}

    def test_run_specific_model_changes_measurements(self):
        original_file = Path(stage3.SENSOR_MODEL_PATH).read_bytes()
        choices = options()["choices"]
        name = choices["stage3_profiles"][0]
        model = choices["stage3_sensor_model"]
        model["profiles"] = {name: model["profiles"][name]}
        model["temperature"].update(sunlit_C=32.0, eclipse_C=12.0, tau_s=750.0)
        edited = deepcopy(model)
        edited["profiles"][name]["gyro"]["b0_deg_s"][0] += 1.0

        baseline = self.generate_profile(name, model)
        changed = self.generate_profile(name, edited)
        # 같은 참값, 열 모델, 시드에서 X 영점만 +1 °/s였으므로 모든 X 표본에 같은 rad/s 차이가 난다.
        gyro_diff = changed["gyro_raw_rad_s"][:, 0] - baseline["gyro_raw_rad_s"][:, 0]
        np.testing.assert_allclose(gyro_diff, np.deg2rad(1.0), atol=1e-14, rtol=0)
        np.testing.assert_array_equal(changed["gyro_raw_rad_s"][:, 1:], baseline["gyro_raw_rad_s"][:, 1:])
        for key in ("gyro_t_s", "mag_t_s", "mag_raw_uT"):
            np.testing.assert_array_equal(changed[key], baseline[key])
        self.assertEqual(Path(stage3.SENSOR_MODEL_PATH).read_bytes(), original_file)

    def test_temperature_switches_affect_only_the_selected_sensor(self):
        name = "ST_COMPOSED_LSM6DSV320X_LIS2MDL"
        model = options()["choices"]["stage3_sensor_model"]
        model["profiles"] = {name: model["profiles"][name]}
        profile = model["profiles"][name]
        profile["gyro"]["use_temperature"] = profile["mag"]["use_temperature"] = True
        model["temperature"].update(sunlit_C=40, eclipse_C=10)
        model["reference_C"] = 25

        # 기준은 기존 프로파일 그대로의 출력, 그리고 온도 계수 네 개만 0으로 만든 출력이다.
        # 두 기준 모두 바이어스·비선형·위성 자체 자기장과 백색 잡음을 포함한다.
        zero = deepcopy(model)
        for kind, bias_key in (("gyro", "kb_deg_s_per_C"), ("mag", "kb_uT_per_C")):
            sensor = zero["profiles"][name][kind]
            sensor[bias_key] = [0, 0, 0]
            sensor["ks_percent_per_C"] = [0, 0, 0]
        on = self.generate_profile(name, model)
        off = self.generate_profile(name, zero)
        for key in ("gyro_raw_rad_s", "mag_raw_uT"):
            self.assertFalse(np.array_equal(on[key], off[key]))

        for gyro, mag in ((True, False), (False, True), (False, False)):
            with self.subTest(gyro=gyro, mag=mag):
                edited = deepcopy(model)
                edited["profiles"][name]["gyro"]["use_temperature"] = gyro
                edited["profiles"][name]["mag"]["use_temperature"] = mag
                raw = self.generate_profile(name, edited)
                for key in ("gyro_t_s", "mag_t_s"):
                    np.testing.assert_array_equal(raw[key], on[key])
                np.testing.assert_array_equal(raw["gyro_raw_rad_s"], (on if gyro else off)["gyro_raw_rad_s"])
                np.testing.assert_array_equal(raw["mag_raw_uT"], (on if mag else off)["mag_raw_uT"])

        # 스위치 도입 전 설정은 두 센서 모두 온도를 사용했다.
        legacy = deepcopy(model)
        for kind in ("gyro", "mag"):
            del legacy["profiles"][name][kind]["use_temperature"]
        restored = self.generate_profile(name, legacy, expected_model=model)
        for key in on:
            np.testing.assert_array_equal(restored[key], on[key])

    def test_temperature_switch_requires_boolean(self):
        choices = options()["choices"]
        name = choices["stage3_profiles"][0]
        base = choices["stage3_sensor_model"]
        base["profiles"] = {name: base["profiles"][name]}
        for kind in ("gyro", "mag"):
            for invalid in (0, 1, None, "false"):
                with self.subTest(kind=kind, invalid=invalid):
                    model = deepcopy(base)
                    model["profiles"][name][kind]["use_temperature"] = invalid
                    with self.assertRaisesRegex(ValueError, "use_temperature"):
                        build_config({"truth": {"gyro_rate_hz": 10, "mag_rate_hz": 1}, "duration_s": 4, "orbit_source": "elements",
                                      "stage3": {"enabled": True, "profiles": [name], "window_s": 4,
                                                 "sensor_model": model}})

    def test_invalid_sensor_model_rejected_before_run(self):
        choices = options()["choices"]
        names = choices["stage3_profiles"][:2]
        model = choices["stage3_sensor_model"]
        model["profiles"] = {name: model["profiles"][name] for name in names}
        first, second = names
        for bad_input in ("two_axes", "missing_field", "disabled", "duplicate_rng", "missing_profile"):
            with self.subTest(bad_input=bad_input):
                candidate = deepcopy(model)
                profile = candidate["profiles"][first]
                if bad_input == "two_axes":
                    profile["gyro"]["b0_deg_s"] = [0.0, 0.0]
                elif bad_input == "missing_field":
                    del profile["rng_id"]
                elif bad_input == "disabled":
                    profile["enabled"] = False
                elif bad_input == "duplicate_rng":
                    profile["rng_id"] = candidate["profiles"][second]["rng_id"]
                else:
                    del candidate["profiles"][second]
                with self.assertRaises(ValueError):
                    build_config({"truth": {"gyro_rate_hz": 10, "mag_rate_hz": 1}, "duration_s": 4, "orbit_source": "elements",
                                  "stage3": {"enabled": True, "window_s": 4, "profiles": names,
                                             "sensor_model": candidate}})
