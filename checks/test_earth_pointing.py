"""지구 지향 모드가 본체 지구 지향축을 지구 중심으로, 롤축을 궤도면 법선으로 향하게 하는지 확인한다."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np

from srcs.attitude.guidance import make_attitude
from srcs.configs.attitude import SLEW_CONFIG, resolve_attitude_config
from stage2_web.configuration import build_config
from stage2_web.jobs import run_job


def _circular_env(seconds=120):
    """반지름 7000 km 원궤도와 고정 태양 방향의 합성 환경."""
    t = np.arange(seconds + 1, dtype=np.float64)
    radius, speed = 7.0e6, 7546.0
    rate = speed / radius
    r = radius * np.column_stack((np.cos(rate * t), np.sin(rate * t), np.zeros_like(t)))
    v = speed * np.column_stack((-np.sin(rate * t), np.cos(rate * t), np.zeros_like(t)))
    sun = np.tile([1.496e11, 2.0e10, 3.0e10], (len(t), 1))
    return {"t_s": t, "r_I_m": r, "v_I_m_s": v, "sun_I_m": sun}


class EarthPointingTest(unittest.TestCase):
    def test_config_holds_only_the_earth_target(self):
        options = resolve_attitude_config({"attitude": {"model": "earth_pointing"}})
        self.assertEqual(options["model"], "earth_pointing")
        for key in ("schedule_s", "commands", "ground_stations", "initial_target", "repeat"):
            self.assertNotIn(key, options)
        for extra in ({"schedule_s": {"initial_target": "sun", "transitions": [
                          {"start_s": 1, "end_s": 2, "target": "earth"}]}},
                      {"commands": [{"time_s": 1, "target": "sun"}]},
                      {"repeat": {"mode": "orbit"}}):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                resolve_attitude_config({"attitude": {"model": "earth_pointing", **extra}})

    def test_function_law_refuses_the_elevation_rule(self):
        def law(t, **_):
            return None

        self.assertIs(resolve_attitude_config({"attitude": {"model": law}})["model"], law)
        rule = {"station_id": "yonsei_science_hall", "min_elevation_deg": 10.0}
        with self.assertRaisesRegex(ValueError, "고도각"):
            resolve_attitude_config({"attitude": {"model": law, "station_visibility": rule}})

    def test_body_axes_follow_nadir_and_orbit_normal(self):
        env = _circular_env()
        att = make_attitude(env, {"attitude": {"model": "earth_pointing", "knot_step_s": 1.0}})
        times = np.linspace(0, 120, 37)
        matrices = att(times).as_matrix()
        rows = np.searchsorted(env["t_s"], times)
        on_grid = env["t_s"][rows] == times
        r = env["r_I_m"][rows][on_grid]
        normal = np.cross(r, env["v_I_m_s"][rows][on_grid])
        nadir = -r / np.linalg.norm(r, axis=1, keepdims=True)
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        z_axis = matrices[on_grid] @ np.array([0.0, 0.0, 1.0])
        y_axis = matrices[on_grid] @ np.array([0.0, 1.0, 0.0])
        np.testing.assert_allclose(np.einsum("ij,ij->i", z_axis, nadir), 1.0, atol=1e-12)
        np.testing.assert_allclose(np.einsum("ij,ij->i", y_axis, normal), 1.0, atol=1e-12)

    def test_matches_an_earth_only_schedule(self):
        env = _circular_env()
        earth = make_attitude(env, {"attitude": {"model": "earth_pointing", "knot_step_s": 1.0}})
        scheduled = make_attitude(env, {"attitude": {"model": "scheduled_pointing", "knot_step_s": 1.0,
                                                     "schedule_s": {"initial_target": "earth", "transitions": []}}})
        times = np.linspace(0, 120, 241)
        np.testing.assert_array_equal(earth(times).as_quat(), scheduled(times).as_quat())
        np.testing.assert_array_equal(earth(times, 1), scheduled(times, 1))

    def test_web_request_stores_earth_settings_and_runs(self):
        base = {"truth": {"gyro_rate_hz": 10, "mag_rate_hz": 1}, "duration_s": 4, "orbit_source": "elements"}
        cfg = build_config({**base, "attitude": {"model": "earth_pointing"}})
        self.assertEqual(set(cfg["attitude"]), {"model", "knot_step_s", "sun_axis_B", "roll_axis_B",
                                                "earth_axis_B", "earth_roll_axis_B"})
        self.assertEqual(build_config({**base, "attitude": cfg["attitude"]})["attitude"], cfg["attitude"])
        station = next(iter(SLEW_CONFIG["ground_stations"]))
        rule = {"station_id": station, "min_elevation_deg": 10}
        gated = build_config({**base, "attitude": {"model": "earth_pointing", "station_visibility": rule}})["attitude"]
        self.assertEqual(set(gated) - set(cfg["attitude"]), {"ground_stations", "station_visibility"})
        self.assertEqual(gated["station_visibility"], {**rule, "min_elevation_deg": 10.0, "slew_s": 10.0, "min_contact_s": 20.0})
        self.assertEqual(build_config({**base, "attitude": gated})["attitude"], gated)
        for extra in ({"repeat": {"mode": "orbit"}}, {"commands": [{"time_s": 1, "target": "sun"}]},
                      {"schedule_s": {"initial_target": "earth", "transitions": [
                          {"start_s": 1, "end_s": 2, "target": "sun"}]}}):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                build_config({**base, "attitude": {"model": "earth_pointing", **extra}})

        with TemporaryDirectory() as temp:
            job = Path(temp).resolve()
            run_job(job, cfg, None, lambda stage, percent: None)
            with ZipFile(job / "results.zip") as archive:
                self.assertIn("attitude.npz", archive.namelist())
            with np.load(job / "data" / "attitude.npz") as attitude, \
                    np.load(job / "data" / "environment" / "environment.npz") as environment:
                q = attitude["q_B_to_I_wxyz"][0]
                r = environment["r_I_m"][0]
            w, x, y, z = q
            # 본체 +Z를 J2000으로 돌린 방향 (쿼터니언 회전행렬의 세 번째 열).
            z_axis = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
            self.assertGreater(z_axis @ (-r / np.linalg.norm(r)), 1 - 1e-9)


if __name__ == "__main__":
    unittest.main()
