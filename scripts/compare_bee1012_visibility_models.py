"""Cross-check BEE-1012 geometric pass durations against a direct SGP4/ENU calculation.

Run from the project environment with python scripts/compare_bee1012_visibility_models.py.
"""

from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, minimize_scalar
from sgp4.api import Satrec
from sgp4.conveniences import jday_datetime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from srcs.attitude.visibility import visibility_intervals
from srcs.environment.propagation import propagate_environment
from scripts.bee1012_reference import archived_scenario


START = datetime(2026, 10, 9, 2, 3, 38, tzinfo=timezone.utc)
END = datetime(2026, 11, 24, tzinfo=timezone.utc)
DURATION = (END - START).total_seconds()
THRESHOLDS = tuple(range(0, 91, 5))
DATES = ("2026-10-10", "2026-10-21", "2026-11-03", "2026-11-11", "2026-11-22")
STATION_FILE = ROOT / "config/ground_stations.json"
TLE_FILE = ROOT / "data/tle/bee1012_tle_history_20261124.json"
OUTPUT = ROOT / "output/bee1012_elevation_validation/independent_check.json"


def utc(seconds):
    return (START + timedelta(seconds=float(seconds))).isoformat().replace("+00:00", "Z")


def observer(station):
    lat, lon = np.deg2rad([station["latitude_deg"], station["longitude_deg"]])
    height_km = station["height_m"] / 1000
    eccentricity_sq = 1 - (1 - 1 / 298.257223563) ** 2
    normal_km = 6378.137 / np.sqrt(1 - eccentricity_sq * np.sin(lat) ** 2)
    up = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    east = np.array([-np.sin(lon), np.cos(lon), 0.0])
    north = np.cross(up, east)
    site = (normal_km + height_km) * up
    site[2] -= normal_km * eccentricity_sq * np.sin(lat)

    def elevation(ecef_km):
        delta = ecef_km - site
        return np.rad2deg(np.arctan2(delta @ up, np.hypot(delta @ east, delta @ north)))

    return elevation


class DirectSGP4:
    def __init__(self, records, elevation):
        # Read the archived metadata directly, independently of the project's TLE resolver.
        unique = {}
        for record in records:
            source = next(k for k in ("received_at_utc", "fetched_utc", "published_utc") if record.get(k))
            available = datetime.fromisoformat(record[source])
            lines = tuple(record["tle"])
            candidate = (available, datetime.fromisoformat(record["epoch_utc"]), source)
            if lines not in unique or available < unique[lines][0]:
                unique[lines] = candidate
        accepted = sorted(unique, key=lambda lines: unique[lines][0])
        stamps = [unique[lines][0] for lines in accepted]
        epochs = [unique[lines][1] for lines in accepted]
        # BEE's unique archive entries have both timestamps strictly increasing.
        # A different catalog with ties or late revisions needs a tie policy.
        assert all(x < y for x, y in zip(stamps, stamps[1:]))
        assert all(x < y for x, y in zip(epochs, epochs[1:]))
        self.receipts = np.array([(t - START).total_seconds() for t in stamps])
        self.satellites = [Satrec.twoline2rv(*lines) for lines in accepted]
        self.jd, self.fraction = jday_datetime(START)
        self.elevation = elevation
        self.sources = [unique[lines][2] for lines in accepted]
        self.age_h = [(r - t).total_seconds() / 3600 for r, t in zip(stamps, epochs)]

    def __call__(self, seconds):
        times = np.atleast_1d(np.asarray(seconds, dtype=float))
        indices = np.searchsorted(self.receipts, times, side="right") - 1
        if np.any(indices < 0):
            raise ValueError("No BEE-1012 TLE was available at the requested time.")
        position = np.empty((len(times), 3))
        fractions = self.fraction + times / 86400
        for index in np.unique(indices):
            rows = indices == index
            failures, r, _ = self.satellites[index].sgp4_array(np.full(rows.sum(), self.jd), fractions[rows])
            if np.any(failures):
                raise ValueError(f"SGP4 returned {np.unique(failures)}")
            position[rows] = r
        centuries = ((self.jd - 2451545.0) + fractions) / 36525
        sidereal_s = (67310.54841 + (876600 * 3600 + 8640184.812866) * centuries
                      + 0.093104 * centuries**2 - 6.2e-6 * centuries**3)
        theta = (sidereal_s * np.pi / 43200) % (2 * np.pi)
        c, s = np.cos(theta), np.sin(theta)
        x, y, z = position.T
        return self.elevation(np.column_stack([c * x + s * y, c * y - s * x, z]))


def crossings(times, elevations, threshold, elevation_at):
    active = elevations >= threshold
    brackets = np.flatnonzero(active[:-1] != active[1:])
    return [brentq(lambda t: np.asarray(elevation_at(t)).item() - threshold,
                   times[i], times[i + 1], xtol=1e-8) for i in brackets]


def full_period(sgp4):
    bounds = np.r_[0.0, sgp4.receipts[(sgp4.receipts > 0) & (sgp4.receipts < DURATION)], DURATION]
    passages = {n: [] for n in THRESHOLDS}
    for start, stop in zip(bounds, bounds[1:]):
        # A new delivery owns its exact timestamp. The previous arc ends at the left limit.
        times = np.r_[np.arange(start, stop, 10.0), np.nextafter(stop, -np.inf)]
        elevations = sgp4(times)
        peaks = np.flatnonzero((elevations[1:-1] > elevations[:-2]) &
                               (elevations[1:-1] >= elevations[2:])) + 1
        extra = []
        for i in peaks:
            left, right = times[i - 1], times[i + 1]
            peak = minimize_scalar(lambda dt: -sgp4(left + dt).item(), bounds=(0, right - left),
                                   method="bounded", options={"xatol": 1e-7})
            extra.append(left + peak.x)
        # Grazing maxima can also sit between a delivery and the nearest grid point.
        for left, right in ((times[0], times[1]), (times[-2], times[-1])):
            peak = minimize_scalar(lambda dt: -sgp4(left + dt).item(), bounds=(0, right - left),
                                   method="bounded", options={"xatol": 1e-7})
            extra.append(left + peak.x)
        times = np.unique(np.r_[times, extra])
        elevations = sgp4(times)
        for n in THRESHOLDS:
            edges = crossings(times, elevations, n, sgp4)
            if elevations[0] >= n:
                edges.insert(0, start)
            if elevations[-1] >= n:
                edges.append(stop)
            for rise, setting in np.array(edges).reshape(-1, 2):
                spans = passages[n]
                if spans and spans[-1][1] == rise:
                    spans[-1][1] = setting
                else:
                    spans.append([rise, setting])
    summary = []
    for n, spans in passages.items():
        lengths = [setting - rise for rise, setting in spans if 0 < rise < setting < DURATION]
        summary.append({"min_elevation_deg": n, "complete_passes": len(lengths),
                        "clipped_passes_excluded": len(spans) - len(lengths),
                        "mean_duration_s": float(np.mean(lengths)) if lengths else None})
    return summary


def compare_snapshot(day, sgp4, station, elevation):
    midnight = datetime.fromisoformat(day + "T00:00:00+00:00")
    grid = (midnight - START).total_seconds() + np.arange(0, 86400, 30)
    begin = grid[np.argmax(sgp4(grid))] - 600
    cfg = archived_scenario(utc(begin), 1200, "on_tle_arrival")
    env = propagate_environment(cfg)
    times = env["t_s"]
    ecef = np.einsum("nij,nj->ni", env["C_EarthFixed_from_I"], env["r_I_m"]) / 1000
    angles = elevation(ecef)
    ecef_spline = CubicSpline(times, ecef)
    resets = env.get("tle_reset_t_s", [])

    def direct(t):
        return sgp4(begin + t)

    other_angles = direct(times)
    results = []
    for n in (0, 10, 20, 30, 40, 60, 80, 90):
        stage2 = np.asarray(visibility_intervals(env, station, n)).reshape(-1)
        enu = np.asarray(crossings(times, angles, n, lambda t: elevation(ecef_spline(t))))
        other = np.asarray(crossings(times, other_angles, n, direct))
        # Each chosen 20-minute window brackets the complete pass; no comparison root lies on a reset.
        assert np.min(np.abs(np.subtract.outer(enu, resets)), initial=np.inf) > 5.0
        assert angles[0] < n and angles[-1] < n
        assert other_angles[0] < n and other_angles[-1] < n
        np.testing.assert_allclose(enu, stage2, atol=2e-6, rtol=0)
        assert len(other) == len(stage2)
        results.append({"min_elevation_deg": n, "stage2_intervals_s": stage2.reshape(-1, 2).tolist(),
                        "enu_intervals_s": enu.reshape(-1, 2).tolist(), "sgp4_intervals_s": other.reshape(-1, 2).tolist(),
                        "stage2_duration_s": (stage2[1::2] - stage2[::2]).tolist(),
                        "sgp4_duration_s": (other[1::2] - other[::2]).tolist()})
    return {"start_utc": utc(begin), "duration_s": 1200, "stage2_sample_peak_deg": float(angles.max()),
            "stage2_reset_s": np.asarray(resets).tolist(), "results": results}


def main():
    records = json.loads(TLE_FILE.read_text(encoding="utf-8"))["records"]
    stations = json.loads(STATION_FILE.read_text(encoding="utf-8"))["ground_stations"]
    station = next(row for row in stations if row["station_id"] == "yonsei_science_hall")
    elevation = observer(station)
    sgp4 = DirectSGP4(records, elevation)
    report = {
        "start_utc": utc(0), "stop_utc": utc(DURATION), "station": station, "norad_id": 100960,
        "packages": {name: version(name) for name in ("numpy", "scipy", "sgp4", "bsk")},
        "inputs_sha256": {str(f.relative_to(ROOT).as_posix()): hashlib.sha256(f.read_bytes()).hexdigest()
                          for f in (TLE_FILE, TLE_FILE.with_suffix(".tle"), STATION_FILE)},
        "raw_records": len(records), "unique_tles": len(sgp4.sources),
        "availability_sources_in_observation": dict(Counter(s for t, s in zip(sgp4.receipts, sgp4.sources)
                                                            if 0 <= t <= DURATION)),
        "availability_sources_in_archive": dict(Counter(sgp4.sources)),
        "median_archive_availability_minus_epoch_h": float(np.median(sgp4.age_h)),
        "max_archive_availability_minus_epoch_h": max(sgp4.age_h),
        "full_period_method": "Direct SGP4 (TEME) using the most recent available TLE until the next delivery; "
                              "Vallado GMST with UT1 approximated by UTC, zero polar motion, WGS84 local ENU. "
                              "Each TLE arc is bracketed at 10 s with refined summits and root solving. "
                              "Passes touching the observation endpoints are excluded; zero passes yield a null mean.",
        "snapshot_method": "For each of five dates, center a 20-minute orbit simulation on the highest pass from a "
                           "30-second SGP4 preview. Reseed at the run start with the latest available TLE and reset "
                           "on arrival thereafter. Use J2, 1 s integration, no third bodies, drag, or SRP. Compare "
                           "the simulated crossings with independent cubic interpolation of the same 1 Hz Earth-fixed "
                           "Cartesian states and an independent direct SGP4 model. Intervals are mission seconds.",
        "limitations": "These are TLE predictions. Publication and fetch times proxy availability. No tracker or "
                       "local radio contact timings are used. The direct comparison has distinct propagation and "
                       "Earth orientation; a five-snapshot difference is not an accuracy bound for the whole archive.",
        "direct_sgp4": full_period(sgp4),
        "stage2_snapshots": [compare_snapshot(d, sgp4, station, elevation) for d in DATES],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
