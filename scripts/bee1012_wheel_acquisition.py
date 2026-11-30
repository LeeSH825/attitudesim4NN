"""Measure achieved antenna acquisition on the archived BEE-1012 nighttime passes."""

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
import csv
import json
from math import ceil, floor
import os
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import CubicHermiteSpline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.bee1012_reference import archived_scenario
from srcs.attitude.ground_station import EarthOrientation, geodetic_position
from srcs.attitude.guidance import make_attitude
from srcs.attitude.visibility import orbit_reset_sampler
from srcs.configs.actuator import resolve_actuator_config
from srcs.environment.propagation import propagate_environment


OUT = ROOT / "output/bee1012_elevation_validation"
LIMITS = (1, 3, 5)
HOLD = 5
MASK = 20
PRODUCT = "CubeSpace-CW0500"
SAVED_JOB = "c147906db5765ac7a5a0d28e8e2f4e9a"


def local_environment(env, first, last):
    kept = ("r_I_m", "v_I_m_s", "sun_I_m", "C_EarthFixed_from_I", "tle_record_index")
    local = {k: env[k][first:last+1] for k in kept if k in env}
    local["t_s"] = np.arange(last-first+1, dtype=float)
    resets = np.asarray(env.get("tle_reset_t_s", []))
    selected = (resets > first) & (resets <= last)
    if selected.any():
        for k in ("tle_reset_t_s", "tle_reset_r_I_m", "tle_reset_v_I_m_s"):
            local[k] = env[k][selected]
        local["tle_reset_t_s"] = local["tle_reset_t_s"] - first
    return local


def held_acquisition(times, error, threshold, start, stop):
    ok = (times >= start) & (times <= stop) & (error <= threshold)
    bounds = np.flatnonzero(np.diff(np.r_[False, ok, False]))
    for left, right in bounds.reshape(-1, 2):
        if times[right-1] - times[left] >= HOLD - 1e-9:
            return float(times[left] - start)
    return None


def measure(env, site, station, cfg, product, timed=True):
    attitude = {"model": "reaction_wheels", "initial_target": "sun",
                "ground_stations": {station["station_id"]: {k: station[k] for k in (
                    "latitude_deg", "longitude_deg", "height_m", "axis_B", "roll_axis_B")}},
                "station_visibility": {"station_id": station["station_id"], "min_elevation_deg": MASK}}
    if timed:
        attitude.update(schedule_s={"initial_target": "sun", "transitions": []})
        attitude["station_visibility"]["slew_s"] = 10
    actuator = resolve_actuator_config({"wheel_product_id": product, "control_step_s": 0.1,
                                       "gains": {"K": 0.035, "P": 0.09}})
    actual = make_attitude(env, {**cfg, "actuator": actuator, "attitude": attitude})
    (start, stop), = actual.station_access_intervals_s
    times = actual.times
    sampler = orbit_reset_sampler(env, env["t_s"], env["r_I_m"], env["v_I_m_s"])
    if sampler is not None:
        positions = sampler.orbit_at(times)[0]
    else:
        positions = CubicHermiteSpline(env["t_s"], env["r_I_m"], env["v_I_m_s"])(times)
    los = EarthOrientation(env).station_position_I(site, times) - positions
    los /= np.linalg.norm(los, axis=1, keepdims=True)
    antenna = actual.rotations.apply(station["axis_B"])
    error = np.degrees(np.arctan2(np.linalg.norm(np.cross(antenna, los), axis=1),
                                 np.einsum("ij,ij->i", antenna, los)))
    assert np.all(np.isfinite(error))
    telemetry = actual.telemetry
    return dict(available_s=float(stop-start), initial_deg=float(np.interp(start, times, error)),
                entry_s={str(d): held_acquisition(times, error, d, start, stop) for d in LIMITS},
                peak_torque_Nm=float(np.abs(telemetry["wheel_torque_Nm"]).max()),
                peak_wheel_speed_rad_s=float(np.abs(telemetry["wheel_speed_rad_s"]).max()))


def run_block(args):
    start, end, station, passes = args
    epoch = datetime.fromisoformat(start)
    cfg = archived_scenario(start, int((datetime.fromisoformat(end) - epoch).total_seconds()), "on_tle_arrival")
    env = propagate_environment(cfg)
    site = geodetic_position(station["latitude_deg"], station["longitude_deg"], station["height_m"])
    lat, lon = np.deg2rad([station["latitude_deg"], station["longitude_deg"]])
    up = np.array([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])
    results = []
    for a_utc, b_utc in passes:
        rise = (datetime.fromisoformat(a_utc) - epoch).total_seconds()
        setting = (datetime.fromisoformat(b_utc) - epoch).total_seconds()
        mid = (ceil(rise) + floor(setting)) // 2
        if (env["C_EarthFixed_from_I"][mid] @ env["sun_I_m"][mid] - site) @ up >= 0:
            continue
        whole = local_environment(env, floor(rise)-2, ceil(setting)+2)
        half = local_environment(env, mid, ceil(setting)+2)
        row = dict(rise_utc=a_utc, set_utc=b_utc, midpoint_utc=(epoch+timedelta(seconds=mid)).isoformat(),
                   midpoint=measure(half, site, station, cfg, PRODUCT),
                   rise=measure(whole, site, station, cfg, PRODUCT),
                   midpoint_command=measure(half, site, station, cfg, PRODUCT, timed=False),
                   midpoint_custom=measure(half, site, station, cfg, None))
        results.append(row)
    return results


def summary(runs, kind):
    initial = [r[kind]["initial_deg"] for r in runs]
    result = dict(count=len(runs), mean_initial_deg=float(np.mean(initial)),
                  peak_wheel_speed_rad_s=max(r[kind]["peak_wheel_speed_rad_s"] for r in runs),
                  peak_torque_Nm=max(r[kind]["peak_torque_Nm"] for r in runs), criteria={})
    for d in LIMITS:
        waits = [r[kind]["entry_s"][str(d)] for r in runs]
        times = [x for x in waits if x is not None]
        result["criteria"][str(d)] = dict(success=len(times), missed=len(waits)-len(times),
                                         mean_s=float(np.mean(times)) if times else None,
                                         median_s=float(np.median(times)) if times else None,
                                         range_s=[min(times),max(times)] if times else None)
    return result


def main():
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    meta = json.loads((OUT/"analysis_settings.json").read_text(encoding="utf-8"))
    with (OUT/"passes.csv").open(encoding="utf-8-sig") as f:
        passes = [(r["start_utc"], r["stop_utc"]) for r in csv.DictReader(f)
                  if int(r["min_elevation_deg"]) == MASK and r["complete"] == "True"]
    blocks = meta["block_boundaries_utc"]
    args = [(a, b, meta["station"], [(x, y) for x, y in passes if
             datetime.fromisoformat(a) <= datetime.fromisoformat(x) < datetime.fromisoformat(y) <= datetime.fromisoformat(b)])
            for a, b in zip(blocks, blocks[1:])]
    assert sum(len(x[-1]) for x in args) == len(passes) == 102
    with ProcessPoolExecutor(max_workers=3) as pool:
        runs = [r for group in pool.map(run_block, args) for r in group]
    assert len(runs) == 52
    details = {k:summary(runs,k) for k in ("midpoint","rise","midpoint_command","midpoint_custom")}
    print(json.dumps(details, indent=2), flush=True)
    output = dict(start_utc=blocks[0], end_utc=blocks[-1], saved_wheel_run=SAVED_JOB,
                  product=PRODUCT, actuator=resolve_actuator_config({"wheel_product_id": PRODUCT}),
                  comparison_actuator=resolve_actuator_config({"wheel_product_id": None}),
                  mask_deg=MASK, hold_s=HOLD, roll_axis_B=meta["station"]["roll_axis_B"],
                  antenna_axis_B=meta["station"]["axis_B"], sample_s=0.1,
                  definition="Start of first in-view run of control samples within tolerance spanning >=5 s. Times from midpoint initialization or actual mask entry. Means exclude unsuccessful passes.",
                  summary=details, passes=runs)
    (OUT/"night_wheel_acquisition.json").write_text(json.dumps(output, ensure_ascii=False, allow_nan=False,
                                                    indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
