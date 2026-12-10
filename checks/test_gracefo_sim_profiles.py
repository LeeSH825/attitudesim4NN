"""실행별 센서 프로파일 선택, 명시적 표본 주파수와 토커 항 기록을 검사한다."""

from contextlib import closing
from copy import deepcopy
import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from checks.batch_fixtures import isolated_layout, serve
from checks.test_stage3_noise_only import truth_window
from srcs.sensors.profiles import GRACEFO_SENSOR_MODEL_PATH, load_sensor_config
from srcs.sensors.simulation import SensorStream
from stage2_web import configuration
from stage2_web.cluster.submitter import references
from stage2_web.runs import RunStore


class SimulationProfiles(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bee = load_sensor_config()
        cls.gracefo = load_sensor_config(GRACEFO_SENSOR_MODEL_PATH)
        cls.name = next(iter(cls.gracefo["profiles"]))

    def request(self, **settings):
        return {"duration_s": 4, "orbit_source": "elements",
                "truth": {"gyro_rate_hz": 10, "mag_rate_hz": 1},
                "stage3": {"enabled": True, "window_s": 4, "window_policy": "scenario_group",
                           "profiles": [self.name], **settings}}

    def test_merged_catalog_and_legacy_all(self):
        catalog = configuration.options()["choices"]
        bee = configuration._available_profiles(self.bee)
        combined = [*bee, *self.gracefo["profiles"]]
        self.assertEqual(catalog["stage3_profiles"], combined)
        for kind in catalog["stage3_sensor_types"]:
            self.assertEqual(kind["profiles"], combined)
        for name, profile in self.gracefo["profiles"].items():
            self.assertEqual(catalog["stage3_sensor_model"]["profiles"][name], profile)
        old = self.request()
        del old["stage3"]["profiles"], old["truth"]
        saved = configuration.build_config(old)["stage3"]
        self.assertEqual(saved["profiles"], bee)
        self.assertEqual(list(saved["sensor_model"]["profiles"]), bee)
        self.assertNotIn("torquer_term", saved)
        self.assertNotIn(GRACEFO_SENSOR_MODEL_PATH.name, references(old))
        self.assertIn(GRACEFO_SENSOR_MODEL_PATH.name, references(self.request()))

    def test_disagreeing_catalogs(self):
        for key in ("schema", "reference_C", "temperature", "rng_id"):
            other = deepcopy(self.gracefo)
            if key == "schema":
                other[key] = "different"
            elif key == "reference_C":
                other[key] += 1
            elif key == "temperature":
                other[key]["tau_s"] += 1
            else:
                other["profiles"][self.name][key] = next(iter(self.bee["profiles"].values()))[key]
            with (self.subTest(key=key), patch.object(configuration, "_parsed", side_effect=[self.bee, other]),
                  self.assertRaisesRegex(ValueError, key)):
                configuration._sensor_model()

    def test_required_fields_and_read_only_matrices(self):
        for key in ("gyro_rate_hz", "mag_rate_hz"):
            request = self.request(torquer_term="none")
            del request["truth"][key]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                configuration.build_config(request)
        for settings in ({}, {"torquer_term": None}, {"torquer_term": "currents"}):
            with self.subTest(settings=settings), self.assertRaisesRegex(ValueError, "torquer_term"):
                configuration.build_config(self.request(**settings))
        gyro_only = self.request(sensors={"gyro": {"profile": self.name, "use_temperature": False}})
        self.assertNotIn("torquer_term", configuration.build_config(gyro_only)["stage3"])
        gyro_only["stage3"]["torquer_term"] = "none"
        with self.assertRaisesRegex(ValueError, "torquer_term"):
            configuration.build_config(gyro_only)
        bee = configuration._available_profiles(self.bee)[0]
        with self.assertRaisesRegex(ValueError, "torquer_term"):
            configuration.build_config(self.request(profiles=[bee], torquer_term="none"))
        for key in ("matrix_A", "torquer_C_uT_per_mA"):
            request = self.request(torquer_term="none")
            snapshot = configuration.build_config(request)["stage3"]["sensor_model"]
            snapshot["profiles"][self.name]["mag"][key][0][0] += 1
            request["stage3"]["sensor_model"] = snapshot
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                configuration.build_config(request)

    def test_single_run_and_batch_preview(self):
        layout = self.enterContext(isolated_layout())
        store = self.enterContext(closing(RunStore(layout.runtime, layout=layout)))
        api = self.enterContext(serve(store))
        vector = [2., -3., 5.]
        settings = dict(version=1, init_window="allow", field_injection="before_response", manual=[
            dict(kind="external_field", sensor="mag", profile=self.name, unit="uT", start_s=1,
                 duration_s=None, vector=vector, period_s=4, duty=1)])
        request = self.request(torquer_term="none", disturbances=settings,
                               sensors={kind: {"profile": self.name, "use_temperature": False}
                                        for kind in ("gyro", "mag")})
        status, preview = api.request("POST", "/api/disturbances/preview", {"config": request})
        self.assertEqual(status, 200, preview)
        status, batch = api.request("POST", "/api/batches/preview", {
            "base_config": request, "count": 1, "ratios": {"TRAIN": 100, "VALID": 0, "TEST": 0}})
        self.assertEqual(status, 200, batch)
        self.assertEqual(batch["disturbance_counts"], [1])
        status, job = api.request("POST", "/api/jobs", request)
        self.assertEqual(status, 202, job)
        api.wait("/api/jobs/" + job["id"], timeout=240)
        directory = store.jobs / job["id"]
        for file in ("request.json", "configuration.json"):
            saved = json.loads((directory / file).read_bytes())
            self.assertEqual(saved["stage3"]["torquer_term"], "none")
            self.assertEqual((saved["truth"]["gyro_rate_hz"], saved["truth"]["mag_rate_hz"]), (10, 1))
        root = directory / "data/stage3"
        manifest = json.loads((root / "manifest.json").read_bytes())
        snapshot = json.loads((root / "profiles.json").read_bytes())
        self.assertEqual(snapshot["profiles"][self.name], self.gracefo["profiles"][self.name])
        self.assertEqual(manifest["torquer_term"], "none")
        history = json.loads((root / manifest["disturbances"]["file"]).read_bytes())
        self.assertEqual(len(history["disturbances"]), 1)
        entry = manifest["records"][0]["disturbance"]["files"][self.name]
        A = np.array(snapshot["profiles"][self.name]["mag"]["matrix_A"])
        with np.load(root / entry["path"]) as data:
            np.testing.assert_allclose(data["mag_disturbance_uT"], np.tile(A @ vector, (4, 1)))

    def test_omitted_term_equals_zero_current_and_gyro_is_independent(self):
        env = {"r_I_m": np.tile([7e6, 0., 0.], (5, 1)), "sun_I_m": np.tile([1e11, 0., 0.], (5, 1))}
        sample = truth_window(0, 4)
        args = dict(seed=81, window_s=4, noise_scale=1.)
        actual = SensorStream(env, self.name, config=self.gracefo, torquer_term="none", **args).sample(sample)
        zeros = deepcopy(self.gracefo)
        zeros["profiles"][self.name]["mag"]["torquer_C_uT_per_mA"] = np.zeros((3, 6)).tolist()
        expected = SensorStream(env, self.name, config=zeros, **args).sample(sample)
        np.testing.assert_array_equal(actual["mag_raw_uT"], expected["mag_raw_uT"])
        gyro = SensorStream(env, self.name, config=self.gracefo, channels=["gyro"], **args).sample(sample)
        np.testing.assert_array_equal(gyro["gyro_raw_rad_s"], expected["gyro_raw_rad_s"])
