"""기능 확인 전용 짧은 두 위성 v2 자료. 실제 관측을 사용하지 않는다."""

from collections import Counter
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import numpy as np

from checks.test_gracefo_import import TEST_FILTER_NOISE, fixed_extract
from srcs.datasets.gracefo_import import import_gracefo
from srcs.datasets.metadata import sha256_file, write_json


def make_sources(directory):
    folder = Path(directory)
    extracted = folder / "extracted"
    width = 80
    fixed_extract(extracted, width=width)
    origin = extracted / "GF1/0001.npz"
    with np.load(origin, allow_pickle=False) as data:
        template = dict(data)
    doc = json.loads(origin.with_suffix(".json").read_bytes())
    report = json.loads((extracted / "extraction.json").read_bytes())
    roles = ["TRAIN"] * 3 + ["VAL"] * 3 + ["TEST"] * 2
    pairs = []
    for n, role in enumerate(roles, 1):
        common = dict(split=role, t0_gps=n * width, t1_gps=(n + 1) * width)
        utc = datetime(2019, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=common["t0_gps"])
        pair = dict(common, window_id=f"BOTH-{role}-{n}")
        for key, satellite in (("C", "GF1"), ("D", "GF2")):
            pair[key] = dict(common, window_id=f"{satellite}-{role}-{n}", t0_utc=utc.isoformat())
        pairs.append(pair)
    window_list = folder / "검토_창.json"
    write_json(window_list, pairs)
    report["window_list_sha256"] = sha256_file(window_list)
    for sat, key in (("GF1", "C"), ("GF2", "D")):
        subdir = extracted / sat
        subdir.mkdir(exist_ok=True)
        for n, pair in enumerate(pairs, 1):
            arrays = template.copy()
            end, start = arrays["gyro_t_s"], arrays["gyro_start_s"]
            mag = np.r_[0., arrays["mag_t_s"]]

            def angle(t):
                return 0.001 * np.sin(.12 * t + n)

            q = np.zeros((len(mag), 4))
            q[:, 0], q[:, 3] = np.cos(angle(mag) / 2), np.sin(angle(mag) / 2)
            rates = np.zeros((len(end), 3))
            rates[:, 2] = (angle(end) - angle(start)) / (end - start)
            field = np.stack((9 * np.cos(.05 * mag[1:] + n), 7 * np.sin(.08 * mag[1:]), 23 + np.sin(mag[1:])), axis=1)
            c, s = np.cos(angle(mag[1:])), np.sin(angle(mag[1:]))
            x, y, z = field.T
            body = np.column_stack((c*x+s*y, -s*x+c*y, z))
            arrays.update(q_true_wxyz=q, gyro_true_rad_s=rates, gyro_raw_rad_s=rates + 1e-6,
                          B_I_uT=field, mag_true_B_uT=body, mag_raw_uT=body + .01)
            out = subdir / f"{n:04d}.npz"
            np.savez(out, **arrays)
            write_json(out.with_suffix(".json"), dict(doc, id=n, split=pair["split"], satellite=sat,
                       window_name=pair["window_id"], satellite_window_name=pair[key]["window_id"],
                       t0_utc=pair[key]["t0_utc"], t0_gps=pair["t0_gps"], start_s=pair["t0_gps"],
                       end_s=pair["t1_gps"], window_list_sha256=report["window_list_sha256"],
                       npz_sha256=sha256_file(out)))
        report["windows"][sat] = dict(Counter(roles))
    write_json(extracted / "extraction.json", report)
    outputs = []
    for sat in ("GF1", "GF2"):
        out = folder / sat
        import_gracefo(extracted, out, sat, window_list=window_list, filter_noise=TEST_FILTER_NOISE)
        outputs.append(out)
    return outputs
