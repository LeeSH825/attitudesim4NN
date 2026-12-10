"""Estimate GRACE-FO sensor coefficients using the paired TRAIN survey windows."""
from __future__ import annotations

import argparse
import csv
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter
import warnings as pywarnings

# Python -I excludes the script directory. Only this trusted tools directory
# is added. Input paths are used exclusively as data.
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def read_json(path):
    data = Path(path).read_bytes()
    return json.loads(data.decode("utf-8-sig")), hashlib.sha256(data).hexdigest()


def thread_limit(n):
    if type(n) is not int or not 1 <= n <= 4:
        raise ValueError("threads must be an integer from 1 to 4")
    for key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                "NUMEXPR_MAX_THREADS", "NUMEXPR_NUM_THREADS", "GOTO_NUM_THREADS"):
        os.environ[key] = str(n)


def json_numbers(value):
    """Represent missing/undefined statistics as JSON null (and CSV blanks)."""
    import numpy as np
    if isinstance(value, dict):
        return {k: json_numbers(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_numbers(v) for v in value]
    if isinstance(value, (np.generic, np.ndarray)):
        return json_numbers(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_result(path, data):
    temp = NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                             dir=path.parent, prefix=path.name + ".", delete=False)
    try:
        with temp as stream:
            if path.suffix == ".csv":
                writer = csv.DictWriter(stream, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(json_numbers(data))
            else:
                json.dump(json_numbers(data), stream, indent=2, ensure_ascii=False, allow_nan=False)
                stream.write("\n")
        os.replace(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def field_windows(pairs, reader):
    from coeff_inputs import mag_observations
    from gracefo_survey import US
    for pair in pairs:
        days, rows, hashes = reader.window(pair)
        gni = rows["GNI1B"]
        times = mag_observations(rows["MAG1B"], pair)["t"] / US
        yield pair, days, gni["t"] / US, gni["pos"], gni["flag"], times, hashes


def process_satellite(sat, pairs, args, cfg, allowed_days, limits, kit, model, hashes, warnings):
    from coeff_common import Attitude, body_reference_nT
    from coeff_field import build_field_grids
    from coeff_gyro import GyroAnalysis
    from coeff_inputs import (FIELD_COLUMNS, SENSOR_COLUMNS, WindowReader,
                              gps_day, mag_observations)
    from coeff_mag import MagInversion
    from gracefo_survey import US

    padding = cfg["field"]["grid_padding_s"]
    policy = limits["imu_fraction_overflow_policy"]
    reader = WindowReader(args.cache_dir, sat, allowed_days, FIELD_COLUMNS, padding, policy, hashes)
    fields, field_report = build_field_grids(
        sat, field_windows(pairs, reader), args.gnv_root, model, cfg["field"], args.out_dir, warnings)
    del reader
    mag = MagInversion(sat, cfg)
    gyro = GyroAnalysis(sat, kit, limits, cfg)
    reader = WindowReader(args.cache_dir, sat, allowed_days, SENSOR_COLUMNS, padding, policy, hashes)
    for index, (pair, field) in enumerate(zip(pairs, fields, strict=True), 1):
        _, rows, _ = reader.window(pair)
        sca = rows["SCA1B"]
        attitude = Attitude(sca["t"] / US, sca["q"])
        obs = mag_observations(rows["MAG1B"], pair)
        expected = (pair["t1_gps"] - pair["t0_gps"]) / cfg["mag_sample_s"]
        if len(obs["t"]) != expected:
            raise ValueError(f"{sat} {pair['window_id']}: new/flag-zero MAG count differs from survey")
        t = obs["t"] / US
        date = gps_day(pair["t0_gps"])

        def body_nT(query):
            return body_reference_nT(attitude, field, query)

        mag.add_window(pair["window_id"], date, t, obs["b"] * 1000.0, obs["current"],
                       field.dipole_latitude_deg(t), body_nT, split=pair["split"])
        gyro.add(pair, date, rows["IMU1B"], attitude)
        print(f"{sat} fitted windows {index}/{len(pairs)}", flush=True)
    del reader, fields
    mag_result, mag_rows = mag.finish()
    del mag
    gyro_result, gyro_rows = gyro.finish()
    warnings.extend(f"{sat}: {item}" for item in mag_result["warnings"])
    rejected = sum(w["unsupported_four_gyro_intervals"] for w in gyro_result["windows"])
    if rejected:
        warnings.append(f"{sat}: {rejected} gyro-4 intervals lacked valid four-channel support")
    if not gyro_result["common_scale_fit"]["full_rank"]:
        warnings.append(f"{sat}: the common gyro K fit is rank deficient after removing window means")
    return ({"field": field_report, "mag": mag_result, "gyro": gyro_result},
            {f"allan_mag_{sat}.csv": mag_rows, f"allan_gyro_{sat}.csv": gyro_rows})


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("windows", "cache-dir", "gnv-root", "field-inputs", "kit-analysis-json",
                 "config", "out-dir"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--survey-config", type=Path,
                        help="Survey blocks/gyro limits (default: sibling named in --config)")
    return parser.parse_args()


def main():
    started = perf_counter()
    args = arguments()
    cfg, config_sha = read_json(args.config)
    thread_limit(cfg["threads"])
    from coeff_field import FieldModel
    from coeff_inputs import read_train_manifest, train_pairs

    if args.survey_config is None:
        args.survey_config = args.config.parent / cfg["survey_config_filename"]
    survey, survey_sha = read_json(args.survey_config)
    kit, kit_sha = read_json(args.kit_analysis_json)
    manifest, manifest_sha = read_train_manifest(args.windows)
    blocks = survey["blocks"]
    train_days = set(blocks["TRAIN"])
    if any(train_days.intersection(days) for label, days in blocks.items() if label != "TRAIN"):
        raise ValueError("Survey dates assigned to both TRAIN and another split")
    limits = survey["limits"]
    pairs = train_pairs(manifest, train_days, limits["window_seconds"], cfg["expected_train_pairs"])
    del manifest
    padding = cfg["field"]["grid_padding_s"]
    shifts = (*cfg["stolle_time_shift_s"].values(), cfg["shift_scan_s"]["start"],
              cfg["shift_scan_s"]["stop"])
    if type(padding) is not int or padding < max(abs(x) for x in shifts):
        raise ValueError("Field grid padding must bracket all requested time shifts")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    hashes, warnings, csvs, satellites = {}, [], {}, {}
    with pywarnings.catch_warnings(record=True) as observed_warnings:
        pywarnings.simplefilter("once")
        model = FieldModel(args.field_inputs, cfg["field"])
        for sat in ("C", "D"):
            result, tables = process_satellite(sat, pairs, args, cfg, train_days, limits,
                                               kit, model, hashes, warnings)
            satellites[sat] = result
            csvs.update(tables)
    warnings.extend(dict.fromkeys(f"{w.category.__name__}: {w.message}" for w in observed_warnings))
    for filename, rows in csvs.items():
        write_result(args.out_dir / filename, rows)
    report = {
        "split": "TRAIN", "paired_windows": len(pairs), "config": cfg,
        "train_dates": sorted(train_days), "survey_limits": limits,
        "gyro_geometry": {sat: {k: kit[sat][k] for k in ("H", "R")} for sat in ("C", "D")},
        "input_paths": {name: str(path.resolve()) for name, path in vars(args).items()},
        "input_hashes": {"cache_source_sha256": hashes, "field_sha256": model.hashes,
                         "gnv_md5": {name: info["md5"] for sat in satellites.values()
                                     for name, info in sat["field"]["gnv_hashes"].items()},
                         "kit_analysis_sha256": kit_sha, "windows_manifest_sha256": manifest_sha,
                         "coefficient_config_sha256": config_sha, "survey_config_sha256": survey_sha},
        "packages": {pkg: version(pkg) for pkg in ("numpy", "scipy", "pandas", "chaosmagpy",
                                                   "astropy", "pyerfa")},
        "python": sys.version, "satellites": satellites,
        "warnings": warnings, "elapsed_seconds": perf_counter() - started,
    }
    write_result(args.out_dir / "coeff_result.json", report)
    print(f"Completed {len(pairs)} TRAIN pairs in {report['elapsed_seconds']:.1f} s", flush=True)


if __name__ == "__main__":
    main()
