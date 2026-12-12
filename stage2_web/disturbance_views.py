"""로컬 생성 설정의 교란 실현과 저장된 센서 기록의 미리보기·다운로드."""

from bisect import bisect_right
import csv
from functools import partial
from io import StringIO
import json
from tempfile import TemporaryFile
from urllib.parse import parse_qs
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile
import shutil

import numpy as np

from srcs.configs import stage3
from srcs.configs.truth import LEGACY_RATES, SamplingRates
from srcs.datasets.split import read_receipt_seconds, scenario_windows, split_windows
from srcs.datasets.windows import profile_filename
from srcs.sensors.profiles import SENSOR_MODEL_SCHEMA


GRAPH_POINTS = 2400
KINDS = {
    "bias_step": "바이어스 계단", "bias_drift": "바이어스 드리프트", "external_field": "외부 자기장",
    "spike": "스파이크", "noise_burst": "잡음 증가", "stuck": "출력 고착", "saturation": "포화",
}
UNITS = {"deg/s": "°/s", "deg/s/h": "°/s/h", "uT": "µT", "uT/h": "µT/h", "ratio": "배"}
SHAPES = {"rectangle": "사각형", "triangle": "삼각형"}


def _shape(event):
    """외부 자기장 크기 옆에 붙이는 모양. 모양 항목이 없는 기록은 사각형이다."""
    return " · " + SHAPES[event.get("shape", "rectangle")] if event["kind"] == "external_field" else ""


def sensor_disturbances(output, cfg, *, normalize_only=False, seed=None, preview_counts=False):
    from srcs.disturbances import normalize, realize
    from srcs.disturbances.attitude_segments import open_attitudes
    from srcs.disturbances.settings import has_attitude_rates, lock_attitudes
    from .configuration import sensor_choices

    duration, width = cfg["duration_s"], output["window_s"]
    if output.get("window_policy") == "scenario_group":
        split = scenario_windows(duration, width)
    else:
        offsets = read_receipt_seconds(stage3.RECEIPTS_PATH, cfg["epoch_utc_iso"])
        split = split_windows(offsets, duration, width)
    starts = [row["start_s"] for row in split["records"] if row["split"] != "GUARD"]
    native = output["sensor_model"].get("schema") == SENSOR_MODEL_SCHEMA
    if "sensors" in output:
        channels = {}
        for kind, choice in sensor_choices(output["sensors"]):
            channels.setdefault(choice["profile"], []).append(kind)
    else:
        channels = {name: list(stage3.sensor_types_for_model(native=native)) for name in output["profiles"]}
    rates = SamplingRates.checked(cfg["truth"]["gyro_rate_hz"], cfg["truth"]["mag_rate_hz"])
    # 생성 전에는 자세 구간표가 없다. 자세 구간별 발생률을 쓰는 생성기는 미리보기에서 빼고 경고로 알린다.
    method = normalize if normalize_only else partial(realize, defer_segmented=True)
    settings = output["disturbances"]
    if has_attitude_rates(settings):
        # 이 생성 설정의 자세에 없는 자세의 칸은 0이어야 한다. 열린 칸이 하나면 임무 전체의 발생률이 된다.
        settings = lock_attitudes(settings, open_attitudes(cfg))
    record = method(settings, output["seed"] if seed is None else seed, duration, channels,
                    saved_starts=starts, window_s=width, native=native, sampling=rates)
    if preview_counts:
        _preview_counts(record, starts, width, rates)
    return record


def _saved_through(tick, hz, starts, width):
    """주어진 표본까지 저장 창에 속하는 누적 표본 수. 창의 왼쪽 경계는 이전 창 소속이다."""
    index = bisect_right(starts, tick // hz) - 1
    if index < 0:
        return 0
    return index * width * hz + min(width * hz, tick - starts[index] * hz)


def _preview_counts(record, starts, width, rates):
    """표본 격자로 활성 표본과 저장 창의 표본 수를 세고, 실제 출력 변화는 생성 후에 센다."""
    for event in record["disturbances"]:
        hz = rates.gyro if event["sensor"] == "gyro" else rates.mag
        total = saved = 0
        for span in event["applied_intervals"]:
            first, last = round(span["start_s"] * hz), round(span["end_s"] * hz)
            total += last - first + 1
            saved += _saved_through(last, hz, starts, width) - _saved_through(first - 1, hz, starts, width)
        event["samples"] = dict.fromkeys(event["profiles"], total)
        event["saved_samples"] = dict.fromkeys(event["profiles"], saved)
        event["affected"] = dict.fromkeys(event["profiles"])


def preview(store, body, catalog_path, ground_station_catalog_path):
    if set(body) == {"replay"} and isinstance(body["replay"], dict):
        from .gracefo_jobs import replay_plan
        return replay_plan(store, body["replay"], preview=True)
    if set(body) == {"config"} and isinstance(body["config"], dict):
        from .submissions import generation_configuration
        _, cfg = generation_configuration(store, body["config"], catalog_path, ground_station_catalog_path)
        if "disturbances" not in cfg.get("stage3", {}):
            raise ValueError("센서 교란을 켜고 교란을 하나 이상 넣으세요.")
        record = sensor_disturbances(cfg["stage3"], cfg, preview_counts=True)
        return {"runs": [{"index": 0, **record}], "warnings": record["warnings"]}
    if set(body) == {"batch"} and isinstance(body["batch"], dict):
        from .batch_plan import build_batch_plan
        plan = build_batch_plan(store, body["batch"], disturbance_preview=True,
                                catalog_path=catalog_path, ground_station_catalog_path=ground_station_catalog_path)
        if "disturbance_counts" not in plan:
            raise ValueError("센서 교란을 켜고 교란을 하나 이상 넣으세요.")
        runs = plan["disturbance_runs"]
        warnings = [f"{row['index'] + 1}번째 실행 · {warning}" for row in runs for warning in row["warnings"]]
        return {"runs": runs, "warnings": warnings, "disturbance_counts": plan["disturbance_counts"]}
    raise ValueError("미리 볼 생성 설정 또는 일괄 생성 설정 하나를 지정하세요.")


def _values(value):
    if isinstance(value, list):
        return "[" + ", ".join(str(v) for v in value) + "]"
    return str(value)


def read_overlay_records(store, dataset_id, manifest, root):
    """Read the saved event and pass records once for the windows of one dataset."""
    from .filter_data import saved_file

    events = {}
    if manifest.get("disturbances"):
        history = json.loads(saved_file(root / "disturbances.json").read_bytes())
        events = {event["id"]: event for event in history["disturbances"]}
    # The generation manifest stays beside the local sensor output. A received asset
    # contains the sensor manifest only, so never infer passes from another run.
    passes = None
    if root.name == "stage3":
        generation = saved_file(root.parent / "manifest.json")
        if generation.is_file():
            attitude = json.loads(generation.read_bytes()).get("attitude", {})
            passes = (attitude.get("station_visibility") or {}).get("intervals_s")
        if passes is None and getattr(store, "jobs", None) and root.parent.parent.parent == store.jobs:
            summary = saved_file(root.parent.parent / "summary.json")
            if summary.is_file():
                visibility = json.loads(summary.read_bytes()).get("station_visibility") or {}
                passes = visibility.get("intervals_s")
    return events, passes


def overlays_for_row(records, row, profiles, *, manifest=None):
    events, intervals = records
    start, stop = row["start_s"], row["end_s"]
    passes = [{"start_s": max(a, start) - start, "end_s": min(b, stop) - start}
              for a, b in (intervals or ()) if a < stop and b > start]
    manifest = manifest or {}
    rates = {"gyro": manifest.get("gyro_nominal_hz", LEGACY_RATES.gyro),
             "mag": manifest.get("mag_rate_hz", LEGACY_RATES.mag)}
    disturbances = []
    for event_id in row.get("disturbance", {}).get("ids", ()):
        event = events[event_id]
        sensor = event["sensor"]
        profile = profiles.get(sensor)
        if profile not in event["profiles"]:
            continue
        # Sensor windows own samples in (start, stop], including the last sample.
        first = start if "t0_gps" in row else start + 1 / rates[sensor]
        magnitude = next((event[k] for k in ("vector", "magnitude", "rate", "factor", "limit") if k in event), None)
        unit = UNITS.get(event.get("unit"), "")
        size = f"{_values(magnitude)} {unit}".strip() + _shape(event) if magnitude is not None else "직전 출력 유지"
        for span in event["applied_intervals"]:
            a, b = max(first, span["start_s"]), min(stop, span["end_s"])
            if a <= b:
                disturbances.append(dict(id=event_id, kind=event["kind"], sensor=sensor, profile=profile,
                                         magnitude=magnitude, unit=unit, size=size, label=KINDS[event["kind"]],
                                         start_s=round(a - start, 9), end_s=round(b - start, 9)))
    return {"disturbances": sorted(disturbances, key=lambda d: (d["start_s"], d["id"])),
            "passes": passes, "passes_known": intervals is not None}


def window_overlays(store, dataset_id, manifest, row, profiles, *, root):
    return overlays_for_row(read_overlay_records(store, dataset_id, manifest, root), row, profiles, manifest=manifest)


def write_record_zip(stream, root):
    from .cluster.disturbance_files import summary_entry, window_entries
    from .collections import verified_input_file
    from .filter_data import saved_file

    manifest = json.loads(saved_file(root / "manifest.json").read_bytes())
    if not manifest.get("disturbances"):
        raise FileNotFoundError("이 데이터셋에 저장된 교란 기록이 없습니다.")
    name, digest = summary_entry(manifest)
    history = verified_input_file(root / name, digest)
    with ZipFile(stream, "w", compression=ZIP_DEFLATED) as archive:
        archive.write(history, name)
        csv_text = StringIO(newline="")
        write_records_csv(csv_text, json.loads(history.read_bytes()))
        archive.writestr("disturbances.csv", csv_text.getvalue().encode("utf-8-sig"))
        archive.writestr("manifest-summary.json",
                         json.dumps(manifest["disturbances"], ensure_ascii=False, indent=2).encode("utf-8"))
        for row in manifest["records"]:
            if row.get("disturbance"):
                for name, digest in window_entries(row):
                    archive.write(verified_input_file(root / name, digest), name, compress_type=ZIP_STORED)


def write_records_csv(stream, record):
    writer = csv.writer(stream)
    writer.writerow(["종류", "센서", "프로파일", "축", "시작 (s)", "끝 (s)", "크기", "저장 창 활성 표본 수 (교란 전체)"])
    for event in record["disturbances"]:
        axis = _values(event.get("axis", event.get("vector", "세 축")))
        magnitude = next((event[k] for k in ("vector", "magnitude", "rate", "factor", "limit") if k in event), None)
        size = "" if magnitude is None else f"{_values(magnitude)} {UNITS[event['unit']]}" + _shape(event)
        for interval in event["applied_intervals"] or [{}]:
            for profile in event["profiles"]:
                writer.writerow([KINDS[event["kind"]], "자이로" if event["sensor"] == "gyro" else "자력계",
                                 profile, axis, interval.get("start_s", ""), interval.get("end_s", ""), size,
                                 event.get("saved_samples", {}).get(profile)])


def _plot_indices(raw, component):
    """첫끝 표본 및 구간별 측정·성분 세 축의 최솟값과 최댓값을 보존한다."""
    count = len(raw)
    if count <= GRAPH_POINTS:
        return np.arange(count)
    bins = (GRAPH_POINTS - 2) // 12
    edges = np.linspace(0, count, bins + 1, dtype=int)
    indices = [0, count - 1]
    for start, end in zip(edges, edges[1:]):
        for values in (raw[start:end], component[start:end]):
            indices.extend(start + values.argmin(axis=0))
            indices.extend(start + values.argmax(axis=0))
    return np.unique(indices)


def sensor_window(root, query):
    from .filter_data import require_analysis_window, saved_file

    params = parse_qs(query, keep_blank_values=True, max_num_fields=2)
    if set(params) != {"window", "profile"} or any(len(v) != 1 for v in params.values()):
        raise ValueError("저장된 창 번호와 센서 프로파일을 하나씩 고르세요.")
    value, profile = params["window"][0], params["profile"][0]
    if not value.isascii() or not value.isdigit():
        raise ValueError("저장된 창 번호를 고르세요.")
    window_id = int(value)
    manifest = json.loads(saved_file(root / "manifest.json").read_bytes())
    entry = next((row for row in manifest["records"] if row["id"] == window_id), None)
    if entry is None or profile not in entry["profiles"]:
        raise ValueError("이 실행에 저장된 창과 프로파일을 고르세요.")
    require_analysis_window(manifest, entry)
    folder = root / "windows" / f"{window_id:04d}"
    filename = profile_filename(profile)
    channels = {}
    delta = {}
    if profile in entry["disturbance"]["files"]:
        with np.load(saved_file(folder / ("disturbance_" + filename)), allow_pickle=False) as file:
            delta = {key: file[key] for key in file if not key.endswith("_ids")}
    with np.load(saved_file(folder / filename), allow_pickle=False) as file:
        for sensor, unit in (("gyro", "rad_s"), ("mag", "uT")):
            if sensor + "_t_s" not in file:
                continue
            t = file[sensor + "_t_s"]
            if manifest.get("schema") == "bee-profile-data-v2" or "mag_rate_hz" in manifest:
                t = entry["start_s"] + t
            raw = file[f"{sensor}_raw_{unit}"]
            component = delta.get(f"{sensor}_disturbance_{unit}")
            if component is None:
                component = np.zeros_like(raw)
            idx = _plot_indices(raw, component)
            measured, difference = raw[idx], component[idx]
            if sensor == "gyro":
                measured, difference = np.rad2deg(measured), np.rad2deg(difference)
            channels[sensor] = {"t_s": t[idx].tolist(), "raw": measured.tolist(), "component": difference.tolist(),
                                "unit": "deg/s" if sensor == "gyro" else "uT", "samples": len(t)}
    return {"window": window_id, "profile": profile, "channels": channels}


def asset_response(handler, path, query):
    from .cluster.artifacts import is_digest
    from .filter_data import open_dataset

    parts = path.split("/")
    if (len(parts) != 5 or not is_digest(parts[3])
            or parts[4] not in ("disturbance-summary", "disturbances.json", "disturbances.csv",
                                "disturbances.zip", "disturbance-window")):
        raise FileNotFoundError("센서 데이터의 결과를 찾을 수 없습니다.")
    with open_dataset(handler.store, "asset:" + parts[3]) as (root, manifest, _):
        if parts[4] == "disturbance-summary":
            return handler._json(200, {"window_s": manifest["window_s"], "profiles": list(manifest["profile_sigmas"]),
                                       "disturbances": manifest.get("disturbances")})
        return result_response(handler, root, parts[4], query)


def result_response(handler, root, kind, query):
    from .filter_data import saved_file

    file = saved_file(root / "disturbances.json")
    if not file.is_file():
        raise FileNotFoundError("이 실행에 저장된 센서 교란 기록이 없습니다.")
    if kind == "disturbances.json":
        return handler._file(file, download_name="disturbances.json")
    if kind == "disturbances.zip":
        with TemporaryFile() as archive:
            write_record_zip(archive, root)
            handler.send_response(200)
            handler.send_header("Content-Type", "application/zip")
            handler.send_header("Content-Disposition", 'attachment; filename="disturbances.zip"')
            handler.send_header("Content-Length", str(archive.tell()))
            handler.end_headers()
            if handler.command != "HEAD":
                archive.seek(0)
                shutil.copyfileobj(archive, handler.wfile, 256 * 1024)
        return
    if kind == "disturbance-window":
        try:
            return handler._json(200, sensor_window(root, query))
        except FileNotFoundError:
            raise FileNotFoundError("선택한 창의 센서 파일을 찾을 수 없습니다.") from None
    handler._csv("disturbances.csv", write_records_csv, json.loads(file.read_bytes()))
