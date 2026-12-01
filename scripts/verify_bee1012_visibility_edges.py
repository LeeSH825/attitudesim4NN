"""Reproduce real BEE-1012 station-access boundary checks with the project Python."""

import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import brentq, minimize_scalar
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from srcs.attitude.guidance import make_attitude
from srcs.attitude.visibility import visibility_intervals
from srcs.environment.propagation import propagate_environment
from scripts.bee1012_reference import archived_scenario

SITE_ID = "yonsei_science_hall"
TLE_FILE = "data/tle/bee1012_tle_history_20261124.tle"


class Observer:
    """Independent WGS84 site and explicit east, north, up projections."""

    def __init__(self, station):
        self.station = station
        lat, lon = np.deg2rad([station["latitude_deg"], station["longitude_deg"]])
        self.up = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
        self.east = np.array([-np.sin(lon), np.cos(lon), 0.0])
        self.north = np.cross(self.up, self.east)
        e2 = 0.0066943799901413165
        prime = 6378137.0 / np.sqrt(1.0 - e2 * self.up[2] ** 2)
        self.position = (prime + station["height_m"]) * self.up
        self.position[2] -= prime * e2 * self.up[2]

    def elevation(self, position_fixed):
        line = position_fixed - self.position
        return np.rad2deg(np.arctan2(line @ self.up, np.hypot(line @ self.east, line @ self.north)))


def angle_error(axis, direction):
    direction = direction / np.linalg.norm(direction, axis=-1, keepdims=True)
    return np.rad2deg(np.arctan2(np.linalg.norm(np.cross(axis, direction), axis=-1),
                                 np.sum(axis * direction, axis=-1)))


def scenario(utc, duration, selection):
    cfg = archived_scenario(utc, duration, selection)
    return cfg, propagate_environment(cfg)


def attitude(cfg, env, threshold, model="sun_pointing", timed=False):
    # min_contact_s=0 keeps every contact, including the grazing pass this script checks.
    settings = {"model": model, "station_visibility": {"station_id": SITE_ID,
                "min_elevation_deg": float(threshold), "slew_s": 10.0, "min_contact_s": 0.0}}
    if timed:
        settings["schedule_s"] = {"initial_target": "sun", "transitions": []}
    return make_attitude(env, {**cfg, "attitude": settings})


def cut(env, start, stop, *, rebase=False):
    sliced = {key: value[start:stop + 1] for key, value in env.items()
              if np.shape(value)[:1] == (len(env["t_s"]),)}
    if rebase:
        sliced["t_s"] = np.arange(stop - start + 1, dtype=float)
    return sliced


def wheel_response(cfg, env, observer, threshold):
    local = cut(env, 594, 617, rebase=True)
    orbit = CubicHermiteSpline(local["t_s"], local["r_I_m"], local["v_I_m_s"])
    earth = Slerp(local["t_s"], Rotation.from_matrix(local["C_EarthFixed_from_I"]))
    results = {}
    for label, model, timed in [("ideal", "sun_pointing", False), ("wheel_command", "reaction_wheels", False),
                               ("wheel_timed", "reaction_wheels", True)]:
        response = attitude(cfg, local, threshold, model, timed)
        rise, setting = response.station_access_intervals_s[0]
        grid = np.linspace(rise, setting, 501)
        center = (rise + setting) / 2
        los = earth(center).inv().apply(observer.position) - orbit(center)
        actual = response(center)
        reference = response.reference(center)[0] if model == "reaction_wheels" else actual
        metrics = {"max_body_rate_deg_s": np.rad2deg(np.linalg.norm(response(grid, 1), axis=1)).max(),
                   "actual_antenna_error_deg_at_center": angle_error(actual.apply([0, 0, 1]), los),
                   "reference_antenna_error_deg_at_center": angle_error(reference.apply([0, 0, 1]), los)}
        np.testing.assert_allclose(np.linalg.norm(response(grid).as_quat(), axis=1), 1, atol=1e-12, rtol=0)
        assert metrics["reference_antenna_error_deg_at_center"] < 1e-5
        if model == "reaction_wheels":
            metrics["controller_ticks_during_access"] = int(np.sum((response.times >= rise) & (response.times <= setting)))
            metrics["control_step_s"] = float(np.median(np.diff(response.times)))
            assert metrics["actual_antenna_error_deg_at_center"] > 1.0
        results[label] = metrics
    return results


def isolated_pass(observer):
    utc = "2026-10-10T03:30:00Z"
    cfg, env = scenario(utc, 1200, "latest_before_start")
    t = env["t_s"]
    orbit = CubicHermiteSpline(t, env["r_I_m"], env["v_I_m_s"])
    earth = Slerp(t, Rotation.from_matrix(env["C_EarthFixed_from_I"]))

    def elevation(seconds):
        return observer.elevation(earth(seconds).apply(orbit(seconds)))

    native_peak = int(np.argmax(elevation(t)))
    peak = minimize_scalar(lambda seconds: -elevation(seconds), bounds=(native_peak - 1, native_peak + 1),
                           method="bounded", options={"xatol": 1e-10})
    grazing = -peak.fun - 0.000002
    site_los = earth(peak.x).inv().apply(observer.position) - orbit(peak.x)
    measurements = []
    for threshold in (0, 10, 20, 45, grazing):
        expected = [brentq(lambda x: elevation(x) - threshold, a, b)
                    for a, b in [(0, peak.x), (peak.x, t[-1])]]
        actual = visibility_intervals(env, observer.station, threshold)
        np.testing.assert_allclose(actual, [expected], rtol=0, atol=1e-5)
        response = attitude(cfg, env, threshold)
        error = angle_error(response(peak.x).apply([0, 0, 1]), site_los)
        assert error < 1e-5
        measurements.append({"threshold_deg": threshold, "window_s": actual[0],
                             "duration_s": actual[0][1] - actual[0][0],
                             "max_crossing_error_s": float(np.max(abs(np.asarray(actual[0]) - expected))),
                             "peak_antenna_error_deg": error})
    assert elevation(t).max() < grazing
    for no_pass in (-peak.fun, 90.0):
        assert visibility_intervals(env, observer.station, no_pass) == []
    rise, setting = measurements[2]["window_s"]
    for start, end, expected in [(500, 700, [(500, 700)]), (300, 600, [(rise, 600)]),
                                 (600, 900, [(600, setting)]), (0, 300, [])]:
        np.testing.assert_allclose(visibility_intervals(cut(env, start, end), observer.station, 20),
                                   expected, rtol=0, atol=1e-7)
    return {"start_utc": utc, "tle_selection": "latest_before_start", "peak_s": peak.x, "peak_deg": -peak.fun,
            "peak_native_deg": float(elevation(t).max()), "threshold_checks": measurements,
            "clipped_checks": ["inside", "rise_only", "set_only", "outside"],
            "no_duration_checks_deg": [-peak.fun, 90], "requested_slew_each_s": 10.0,
            "grazing_timed_slew_each_s": measurements[-1]["duration_s"] / 2,
            "grazing_attitude": wheel_response(cfg, env, observer, grazing)}


def reset_step(env, observer):
    t, r, v = (env[key] for key in ("t_s", "r_I_m", "v_I_m_s"))
    changes = np.flatnonzero(np.diff(env["tle_record_index"])) + 1
    assert len(changes) == 1
    right = changes[0]
    if len(env.get("tle_reset_t_s", ())):
        event = env["tle_reset_t_s"][0]
        post = env["tle_reset_r_I_m"][0]
    else:
        event, post = t[right], r[right]
    i = right - 1
    elapsed = event - t[i]
    acceleration = (v[i] - v[i-1]) / (t[i] - t[i-1])
    pre = r[i] + elapsed * v[i] + 0.5 * elapsed**2 * acceleration
    rotation = Slerp(t, Rotation.from_matrix(env["C_EarthFixed_from_I"]))(event)
    return event, observer.elevation(rotation.apply(pre)), observer.elevation(rotation.apply(post)), np.linalg.norm(post - pre)


def reset_checks(observer, utc, duration, selection, *, terminal=False):
    cfg, env = scenario(utc, duration, selection)
    event, left, right, jump = reset_step(env, observer)
    threshold = max(0.0, (left + right) / 2)
    spans = visibility_intervals(env, observer.station, threshold)
    fixed = np.einsum("nij,nj->ni", env["C_EarthFixed_from_I"], env["r_I_m"])
    t = env["t_s"]
    interior = abs(t - event) > 1e-7
    eligible = np.zeros(len(t), dtype=bool)
    for a, b in spans:
        eligible |= (t >= a) & (t <= b)
    np.testing.assert_array_equal(eligible[interior], (observer.elevation(fixed) >= threshold)[interior])
    record = {"start_utc": utc, "duration_s": duration, "tle_selection": selection, "reset_s": event,
              "left_elevation_deg": left, "right_elevation_deg": right, "position_jump_m": jump,
              "threshold_deg": threshold, "intervals_s": spans}
    if min(left, right) < threshold < max(left, right) and not terminal:
        assert any(abs(endpoint - event) < 1e-9 for span in spans for endpoint in span)
    if terminal:
        assert abs(t[-1] - event) < 1e-10
        errors = {}
        for label, model, timed in [("ideal", "sun_pointing", False), ("wheel_command", "reaction_wheels", False),
                                   ("wheel_timed", "reaction_wheels", True)]:
            response = attitude(cfg, env, threshold, model, timed)
            rotation = response(t[-1]) if label == "ideal" else response.reference(response.times[-1])[0]
            errors[label] = angle_error(rotation.apply([1, 0, 0]), env["sun_I_m"][-1] - env["r_I_m"][-1])
            assert errors[label] < 1e-6, (utc, label, errors[label])
            if label == "wheel_command" and left > threshold:
                before = response.reference(t[-2])[0]
                old_los = env["C_EarthFixed_from_I"][-2].T @ observer.position - env["r_I_m"][-2]
                record["pre_reset_command_antenna_error_deg"] = angle_error(before.apply([0, 0, 1]), old_los)
                assert record["pre_reset_command_antenna_error_deg"] < 1e-6
        record["final_sun_reference_errors_deg"] = errors
        if right >= threshold:
            # A jump that first reaches the mask at the terminal sample gives no tracking dwell.
            assert not spans
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/bee1012_elevation_validation/edges.json")
    args = parser.parse_args()
    catalog = json.loads((ROOT / "config/ground_stations.json").read_text(encoding="utf-8"))
    station = next(row for row in catalog["ground_stations"] if row["station_id"] == SITE_ID)
    observer = Observer(station)
    result = {"tle_history": TLE_FILE, "station": station, "ordinary_and_grazing": isolated_pass(observer)}
    # Observe the physical initialization independently of the active attitude reference.
    start = "2026-10-10T03:39:58Z"
    cfg, env = scenario(start, 2, "latest_before_start")
    mask = {"station_id": SITE_ID, "min_elevation_deg": 20}
    schedule = {"initial_target": "earth", "transitions": []}
    wheels = make_attitude(env, {**cfg, "attitude": {"model": "reaction_wheels",
                           "schedule_s": schedule, "station_visibility": mask}})
    los = env["C_EarthFixed_from_I"][0].T @ observer.position - env["r_I_m"][0]
    result["timed_wheel_initialization"] = {
        "start_utc": start, "masked_target": SITE_ID, "base_initial_target": "earth",
        "reference_antenna_error_deg": float(angle_error(wheels.reference(0)[0].apply([0, 0, 1]), los)),
        "actual_antenna_error_deg": float(angle_error(wheels(0).apply([0, 0, 1]), los)),
    }
    assert result["timed_wheel_initialization"]["reference_antenna_error_deg"] < 1e-6
    cases = [("2026-11-05T03:30:30Z", 125, "on_tle_arrival"), ("2026-11-22T02:43:45Z", 125, "on_tle_arrival"),
             ("2026-11-05T03:37:00Z", 125, "nearest_each_sample")]
    result["in_flight_resets"] = [reset_checks(observer, *case) for case in cases]
    result["terminal_resets"] = []
    for end in ("2026-11-05T03:31:36Z", "2026-10-26T02:50:55Z"):
        for duration in (60, 66):
            start = (datetime.fromisoformat(end) - timedelta(seconds=duration)).isoformat()
            result["terminal_resets"].append(reset_checks(observer, start, duration, "on_tle_arrival", terminal=True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Passed BEE-1012 visibility edge checks: {args.output}")


if __name__ == "__main__":
    main()
