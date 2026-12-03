"""로컬 생성 설정의 교란 실현과 저장된 센서 기록의 미리보기·다운로드."""

import csv
import json
from urllib.parse import parse_qs

import numpy as np

from srcs.configs import stage3
from srcs.datasets.split import read_receipt_seconds, scenario_windows, split_windows
from srcs.datasets.windows import profile_filename
from srcs.sensors.profiles import SENSOR_MODEL_SCHEMA


GRAPH_POINTS = 2400
KINDS = {
    "bias_step": "바이어스 계단", "bias_drift": "바이어스 드리프트", "external_field": "외부 자기장",
    "spike": "스파이크", "noise_burst": "잡음 증가", "stuck": "출력 고착", "saturation": "포화",
}
UNITS = {"deg/s": "°/s", "deg/s/h": "°/s/h", "uT": "µT", "uT/h": "µT/h", "ratio": "배"}


def remote_disturbances(body):
    params = body.get("params")
    if not isinstance(params, dict):
        return False
    if body.get("kind") == "generate":
        source = params.get("document")
    else:
        batch = params.get("request")
        source = batch.get("base_config") if isinstance(batch, dict) else None
    output = source.get("stage3") if isinstance(source, dict) else None
    return isinstance(output, dict) and "disturbances" in output


def sensor_disturbances(output, cfg, *, normalize_only=False, seed=None):
    from srcs.disturbances import normalize, realize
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
    method = normalize if normalize_only else realize
    return method(output["disturbances"], output["seed"] if seed is None else seed, duration, channels,
                  saved_starts=starts, window_s=width, native=native)


def preview_run(index, record):
    """표본 격자로 활성 표본 수를 세고, 측정값이 필요한 성분 집계는 생성 전까지 비워 둔다."""
    for event in record["disturbances"]:
        hz = stage3.GYRO_HZ if event["sensor"] == "gyro" else stage3.MAG_HZ
        count = sum(round(span["end_s"] * hz) - round(span["start_s"] * hz) + 1
                    for span in event["applied_intervals"])
        event["samples"] = dict.fromkeys(event["profiles"], count)
        event["affected"] = dict.fromkeys(event["profiles"])
    return {"index": index, **record}


def preview(store, body, catalog_path, ground_station_catalog_path):
    if set(body) == {"config"} and isinstance(body["config"], dict):
        from .submissions import generation_configuration
        _, cfg = generation_configuration(store, body["config"], catalog_path, ground_station_catalog_path)
        if "disturbances" not in cfg.get("stage3", {}):
            raise ValueError("센서 교란을 켜고 교란을 하나 이상 넣으세요.")
        record = sensor_disturbances(cfg["stage3"], cfg)
        return {"runs": [preview_run(0, record)], "warnings": record["warnings"]}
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


def write_records_csv(stream, record):
    writer = csv.writer(stream)
    writer.writerow(["종류", "센서", "프로파일", "축", "시작 (s)", "끝 (s)", "크기"])
    for event in record["disturbances"]:
        axis = _values(event.get("axis", event.get("vector", "세 축")))
        magnitude = next((event[k] for k in ("vector", "magnitude", "rate", "factor", "limit") if k in event), None)
        size = "" if magnitude is None else f"{_values(magnitude)} {UNITS[event['unit']]}"
        for interval in event["applied_intervals"] or [{}]:
            writer.writerow([KINDS[event["kind"]], "자이로" if event["sensor"] == "gyro" else "자력계",
                             ", ".join(event["profiles"]), axis, interval.get("start_s", ""),
                             interval.get("end_s", ""), size])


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
    from .filter_data import saved_file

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


def result_response(handler, directory, kind, query):
    from .filter_data import saved_file

    root = directory / "data" / "stage3"
    file = saved_file(root / "disturbances.json")
    if not file.is_file():
        raise FileNotFoundError("이 실행에 저장된 센서 교란 기록이 없습니다.")
    if kind == "disturbances.json":
        return handler._file(file, download_name="disturbances.json")
    if kind == "disturbance-window":
        try:
            return handler._json(200, sensor_window(root, query))
        except FileNotFoundError:
            raise FileNotFoundError("선택한 창의 센서 파일을 찾을 수 없습니다.") from None
    handler._csv("disturbances.csv", write_records_csv, json.loads(file.read_bytes()))
