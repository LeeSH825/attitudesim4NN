"""Generate the BEE-1012 elevation-duration figure using the local orbit and visibility models."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from srcs.attitude.visibility import visibility_intervals
from srcs.configs.ground_stations import get_ground_station_profile
from srcs.configs.orbit import BEE1012_TLE_PATH
from srcs.scenario.received_tle import received_tle_plan
from scripts.bee1012_reference import archived_scenario


START = datetime(2026, 10, 9, 2, 3, 38, tzinfo=timezone.utc)
STOP = datetime(2026, 11, 24, tzinfo=timezone.utc)
THRESHOLDS = tuple(range(0, 91, 5))
STATION = "yonsei_science_hall"
STATION_CATALOG = ROOT / "config/ground_stations.json"
SPACECRAFT_CATALOG = ROOT / "config/spacecraft.json"


def utc(seconds):
    return (START + timedelta(seconds=float(seconds))).isoformat().replace("+00:00", "Z")


def independent_elevations(env, station):
    # Independent observer position and ENU components at the native 1 Hz epochs.
    lat, lon = np.radians([station["latitude_deg"], station["longitude_deg"]])
    sl, cl, so, co = np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon)
    e2 = 0.0066943799901413165
    radius = 6378137.0 / np.sqrt(1 - e2 * sl**2)
    height = station["height_m"]
    site = [(radius + height) * cl * co, (radius + height) * cl * so,
            (radius * (1 - e2) + height) * sl]
    fixed = np.einsum("nij,nj->ni", env["C_EarthFixed_from_I"], env["r_I_m"])
    x, y, z = (fixed - site).T
    east = -so * x + co * y
    north = -sl * co * x - sl * so * y + cl * z
    up = cl * co * x + cl * so * y + sl * z
    return np.degrees(np.arctan2(up, np.hypot(east, north)))


def measure_block(begin, end):
    from srcs.environment.propagation import propagate_environment
    station = get_ground_station_profile(STATION, path=STATION_CATALOG)
    cfg = archived_scenario(utc(begin), end - begin, "on_tle_arrival")
    env = propagate_environment(cfg)
    elevations = independent_elevations(env, station)
    times = env["t_s"]
    mask_checks = 0
    max_linear_difference = 0.0
    linear_checks = 0
    intervals = {}
    resets = np.asarray(env.get("tle_reset_t_s", []))
    for n in THRESHOLDS:
        spans = visibility_intervals(env, station, n)
        predicted = np.zeros(len(times), dtype=bool)
        for start, stop in spans:
            if not 0 <= start < stop <= times[-1]:
                raise AssertionError((begin, n, start, stop))
            left, right = np.searchsorted(times, [start, stop])
            predicted[left:right] = True
            for t in (start, stop):
                i = np.searchsorted(times, t)
                if (0 < i < len(times) and not np.any((resets > times[i-1]) & (resets <= times[i]))
                        and (elevations[i-1] - n) * (elevations[i] - n) < 0):
                    fraction = (n - elevations[i-1]) / (elevations[i] - elevations[i-1])
                    linear_crossing = times[i-1] + fraction * (times[i] - times[i-1])
                    max_linear_difference = max(max_linear_difference, abs(t - linear_crossing))
                    linear_checks += 1
        # A half-open interval can omit its last instant. Compare interior samples
        # away from equality; exclude the common observation endpoints of this block.
        valid = np.abs(elevations[1:-1] - n) > 1e-8
        if not np.array_equal(predicted[1:-1][valid], (elevations[1:-1] >= n)[valid]):
            raise AssertionError(f"ENU mask disagreement at {utc(begin)} for {n} degrees")
        mask_checks += int(valid.sum())
        # Convert a native endpoint (integer nanoseconds converted to float)
        # back to the exact shared block boundary for joining neighbouring jobs.
        edge_tolerance = 4 * np.spacing(max(1.0, end - begin))
        intervals[n] = [(begin if a == 0 else begin + a,
                         end if abs(b - (end - begin)) <= edge_tolerance else begin + b)
                        for a, b in spans if b > a]
    return begin, end, intervals, mask_checks, linear_checks, max_linear_difference


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def plot(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font = next((face for face in ("Malgun Gothic", "Noto Sans CJK KR", "NanumGothic")
                 if face in font_manager.get_font_names()), None)
    ko = bool(font)
    if font:
        plt.rcParams["font.family"] = font
    n = [r["min_elevation_deg"] for r in summary]
    mean = [r["mean_s"] if r["count"] else np.nan for r in summary]
    counts = [r["count"] for r in summary]
    fig, (ax, hist) = plt.subplots(2, 1, figsize=(9.5, 6.4), sharex=True,
                                   gridspec_kw={"height_ratios": [2.6, 1]}, layout="constrained")
    fig.suptitle("BEE-1012 · 최소 고도각별 지상국 가시 시간" if ko else "BEE-1012 · Geometric visibility per pass",
                 fontsize=18)
    station_label = "연세대 과학관" if ko else "Yonsei Science Hall"
    ax.set_title(f"{station_label}   |   2026-10-09 – 2026-11-24 UTC   |   WGS84 · J2", fontsize=10)
    bands = [[r[key] if r["count"] else np.nan for r in summary] for key in ("p25_s", "p75_s")]
    ax.fill_between(n, *bands, color="#b7dce5", alpha=.85,
                    label="통과 지속 시간의 25–75 백분위" if ko else "25th–75th percentiles of durations")
    ax.plot(n, mean, color="#174e78", lw=2.3, marker="o", ms=4.5,
            label="완전한 통과 1회당 평균" if ko else "Mean per complete pass")
    ax.legend(frameon=False)
    ax.set_ylabel("가시 지속 시간 (초)" if ko else "Visibility duration (s)")
    hist.bar(n, counts, width=3.1, color="#337777")
    for x, y in zip(n, counts):
        hist.annotate(str(y), (x, y), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=8)
    hist.set_ylabel("통과 횟수" if ko else "Pass count")
    hist.set_xlabel("최소 고도각 (°)" if ko else "Minimum elevation (°)")
    hist.set_xticks(n)
    hist.set_ylim(0, max(counts)*1.25)
    for panel in (ax, hist):
        panel.set_axisbelow(True)
        panel.grid(axis="y", color="#dde3e7")
        panel.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(bottom=0)
    hist.set_xlim(-3, 93)
    fig.savefig(path, dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/bee1012_elevation_validation")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    duration = int((STOP - START).total_seconds())
    segments = received_tle_plan(BEE1012_TLE_PATH, start_utc=START, duration_s=duration)["segments"]
    # Split solely at actual TLE resets. Initializing a new job at arbitrary
    # midnights would reseed the spacecraft before the next catalog delivery.
    edges = [0]
    for seg in segments:
        t = seg["reset_s"]
        if t % 1 == 0 and t - edges[-1] >= 86400 and duration - t > 21600:
            edges.append(int(t))
    edges.append(duration)
    jobs = sorted(zip(edges, edges[1:]), key=lambda ab: ab[0] - ab[1])
    completed = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(measure_block, a, b) for a, b in jobs]
        for future in as_completed(futures):
            completed.append(future.result())
            print(f"{len(completed)}/{len(jobs)}  {utc(completed[-1][0])}", flush=True)
    completed.sort(key=lambda block: block[0])
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    summary, all_passes = [], []
    previous = None
    for n in THRESHOLDS:
        windows = []
        for begin, end, by_elevation, *_ in completed:
            for start, stop in by_elevation[n]:
                if stop <= start:
                    continue
                if windows and windows[-1][1] == start:
                    windows[-1][1] = stop
                else:
                    windows.append([start, stop])
        if previous is not None:
            for a, b in windows:
                if not any(u - 1e-7 <= a and b <= v + 1e-7 for u, v in previous):
                    raise AssertionError(f"Unnested pass at {utc(a)} for {n} degrees")
        previous = windows
        lengths = []
        for a, b in windows:
            complete = a > 0 and b < duration
            if complete:
                lengths.append(b - a)
            all_passes.append(dict(min_elevation_deg=n, start_utc=utc(a), stop_utc=utc(b),
                                   duration_s=round(b - a, 7), complete=complete))
        quantiles = np.percentile(lengths, [25, 50, 75]) if lengths else [None] * 3
        summary.append(dict(min_elevation_deg=n, count=len(lengths), clipped=len(windows)-len(lengths),
                            mean_s=np.mean(lengths) if lengths else None, p25_s=quantiles[0],
                            median_s=quantiles[1], p75_s=quantiles[2], total_s=sum(lengths)))
    write_csv(out / "duration_by_elevation.csv", summary)
    write_csv(out / "passes.csv", all_passes)
    metadata = dict(start_utc=utc(0), stop_utc=utc(duration), duration_s=duration,
                    history_id="BEE1012", station=get_ground_station_profile(STATION, path=STATION_CATALOG),
                    mode="on_tle_arrival",
                    earth_gravity="j2", third_bodies=[], atmospheric_drag=None, solar_radiation_pressure=False,
                    integration_step_s=1, earth_fixed_frame="IAU_EARTH", min_elevations_deg=THRESHOLDS,
                    tle_availability_sources=dict(Counter(s["availability_source"] for s in segments)),
                    applied_segments=segments, block_boundaries_utc=[utc(x) for x in edges],
                    source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in (BEE1012_TLE_PATH, BEE1012_TLE_PATH.with_suffix(".json"),
                                             STATION_CATALOG, SPACECRAFT_CATALOG)},
                    independent_mask_comparisons=sum(x[3] for x in completed),
                    independent_linear_crossings=sum(x[4] for x in completed),
                    max_linear_crossing_difference_s=max(x[5] for x in completed))
    (out / "analysis_settings.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    plot(summary, out / "mean_duration.png")


if __name__ == "__main__":
    main()
