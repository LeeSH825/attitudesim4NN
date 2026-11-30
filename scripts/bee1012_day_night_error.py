"""Measure the timed-wheel initial antenna angle for candidate starts in the frozen 20° passes."""

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.bee1012_reference import archived_scenario
from srcs.attitude.ground_station import geodetic_position
from srcs.attitude.pointing import pointing_frames
from srcs.environment.propagation import propagate_environment


FOLDER = ROOT / "output/bee1012_elevation_validation"
MASK = 20


def unit(rows):
    return rows / np.linalg.norm(rows, axis=1)[:, None]


def observe_block(args):
    start, stop, origin, station = args
    end = datetime.fromisoformat(stop)
    begin = datetime.fromisoformat(start)
    env = propagate_environment(archived_scenario(start, int((end - begin).total_seconds()), "on_tle_arrival"))
    # The next block owns the shared endpoint, including any new TLE.
    rot = env["C_EarthFixed_from_I"][:-1]
    r = env["r_I_m"][:-1]
    site = geodetic_position(station["latitude_deg"], station["longitude_deg"], station["height_m"])
    lat, lon = np.deg2rad([station["latitude_deg"], station["longitude_deg"]])
    up = np.array([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])
    rel = np.einsum("nij,nj->ni", rot, r) - site
    visible = (rel @ up) >= np.sin(np.deg2rad(MASK)) * np.linalg.norm(rel, axis=1)
    idx = np.flatnonzero(visible)
    if not len(idx):
        return np.empty((0, 4))
    rot = rot[idx]
    r = r[idx]
    v = env["v_I_m_s"][idx]
    sun = env["sun_I_m"][idx]
    antenna = pointing_frames(r, v, sun, sun_axis_B=[1, 0, 0], roll_axis_B=[0, 1, 0]) @ station["axis_B"]
    to_site = unit(np.einsum("nji,j->ni", rot, site) - r)
    error = np.degrees(np.arctan2(np.linalg.norm(np.cross(antenna, to_site), axis=1),
                                 np.einsum("ij,ij->i", antenna, to_site)))
    day = (np.einsum("nij,nj->ni", rot, sun) - site) @ up >= 0
    to_sun = sun - r
    earth_dist = np.linalg.norm(r, axis=1)
    sep = np.arccos(np.clip(np.einsum("ij,ij->i", unit(-r), unit(to_sun)), -1, 1))
    solar_radius = np.arcsin(695700000 / np.linalg.norm(to_sun, axis=1))
    # Bound the terrestrial limb using polar and equatorial radii. Class 0
    # covers partial shadows and ambiguous limb cases.
    occulted = sep + solar_radius < np.arcsin(6356752.31 / earth_dist)
    sunlit = sep - solar_radius > np.arcsin(6378137 / earth_dist)
    light = sunlit.astype(int) - occulted.astype(int)
    seconds = (begin - datetime.fromisoformat(origin)).total_seconds() + idx
    return np.column_stack((seconds, error, day, light))


def summarize(rows):
    result = {}
    for flag, label in ((1, "day"), (0, "night")):
        group = rows[rows[:, 2] == flag]
        angles = group[:, 1]
        result[label] = dict(count=len(angles), mean_deg=float(angles.mean()),
                             median_deg=float(np.median(angles)), range_deg=[float(angles.min()), float(angles.max())],
                             at_least_example=int(np.sum(angles >= 128.04510844111678)),
                             fully_occulted=int(np.sum(group[:, 3] == -1)), fully_sunlit=int(np.sum(group[:, 3] == 1)))
    return result


def main():
    meta = json.loads((FOLDER / "analysis_settings.json").read_text(encoding="utf-8"))
    edges = meta["block_boundaries_utc"]
    args = [(a, b, edges[0], meta["station"]) for a, b in zip(edges, edges[1:])]
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = np.concatenate(list(pool.map(observe_block, args)))
    cuts = np.r_[0, np.flatnonzero(np.diff(rows[:, 0]) > 1) + 1, len(rows)]
    first, last = cuts[:-1], cuts[1:] - 1
    assert len(first) == 102 and np.all(np.diff(rows[:, 0]) > 0)
    assert rows[0, 0] > 0 and rows[-1, 0] < meta["duration_s"] - 1
    output = dict(start_utc=edges[0], stop_utc=edges[-1], min_elevation_deg=MASK, station=meta["station"],
                  day_definition="Geometric solar center at or above the observer's WGS84 local horizontal",
                  model="Independent Sun-tracking initialization at each eligible instant, +X Sun, +Y roll, +Z antenna",
                  entry="First eligible whole second", midpoint="Middle eligible whole second (earlier on a tie)",
                  entry_per_pass=summarize(rows[first]), midpoint_per_pass=summarize(rows[(first + last) // 2]),
                  each_visible_second=summarize(rows))
    (FOLDER / "day_night_initial_error.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: output[key] for key in ("entry_per_pass", "midpoint_per_pass", "each_visible_second")}))


if __name__ == "__main__":
    main()
