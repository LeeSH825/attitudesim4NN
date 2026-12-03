"""워크벤치 시나리오를 UTC별로 검증하고 실행에 사용할 입력을 고정한다."""

from collections import Counter
from datetime import timedelta
from hashlib import sha256
import json
import shutil

import numpy as np

from srcs.configs.paths import layout_for
from srcs.configs.orbit import SCENARIO_CONFIG
from srcs.datasets.collection_split import SPLITS, assign_splits, fingerprint, split_options
from srcs.datasets.metadata import sha256_file
from srcs.datasets.split import as_utc

from .configuration import build_config, host_memory_capacity, sensor_choices
from .runs import _json_value, write_json


MAX_SEED = 2**32 - 1
# The largest collection a transfer plan carries (cluster.catalog.MAX_GRAPH_ASSETS less the collection).
SHARE_LIMIT = 20_000


def _integer(payload, key, default, minimum):
    value = payload.get(key, default)
    if type(value) is not int or value < minimum:
        raise ValueError(f"{key}에는 {minimum} 이상의 정수를 지정하세요.")
    return value


def _iso(instant):
    return instant.isoformat().replace("+00:00", "Z")


def _disk_estimate(cfg, windows):
    # 환경·자세·참값 청크와 그 ZIP, 센서 데이터셋의 관측·참값 및 창별 파일의 대략적인 비압축 크기.
    seconds, truth, stage3 = cfg["duration_s"], cfg["truth"], cfg["stage3"]
    gyro, mag = truth["gyro_rate_hz"], truth["mag_rate_hz"]
    sensors = stage3.get("sensors")
    if sensors is None:
        n_gyro = n_mag = len(stage3["profiles"])
    else:
        kinds = [kind for kind, _ in sensor_choices(sensors)]
        n_gyro, n_mag = kinds.count("gyro"), kinds.count("mag")
    attitude = 40 / cfg["attitude"]["knot_step_s"]
    if "actuator" in cfg:
        actuator = cfg["actuator"]
        attitude += (64 + 16 * len(actuator["wheels"])) / actuator["control_step_s"]
    physics = seconds * (240 + attitude + 72 * gyro + 96 * mag)
    measurements = windows * (4096 + stage3["window_s"] *
                              (64 * gyro + 88 * mag + n_gyro * 112 * gyro + n_mag * 112 * mag))
    return int(2 * physics + (1 + int(stage3["include_in_zip"])) * measurements + 32768)


def batch_sensor_output(stage3, request, duration):
    """Use the batch seed and window when validating or freezing its base scenario."""
    return {**stage3, "enabled": True, "seed": _integer(request, "sensor_seed", stage3.get("seed", 11), 0),
            "window_s": _integer(request, "window_s", stage3.get("window_s", duration), 1),
            "include_in_zip": stage3.get("include_in_zip", False), "window_policy": "scenario_group"}


def edge_digests(store, payload, **catalog_paths):
    """Digests of the first and last scenario as they resolve now.

    A kept preview is reused only while these still match: a sensor-model edit or a TLE
    sync after the preview changes them.
    """
    return build_batch_plan(store, payload, edges_only=True, **catalog_paths)["edge_digests"]


def build_batch_plan(store, payload, *, directory=None, edges_only=False, disturbance_preview=False, **catalog_paths):
    if not isinstance(payload, dict):
        raise ValueError("일괄 생성 설정을 입력하세요.")
    fields = {"name", "base_config", "count", "replicas", "duration_s", "window_s", "start_utc",
              "spacing_s", "sensor_seed", "ratios", "split_seed", "split_order", "group_overlaps",
              "preview_token", "request_id"}
    if payload.keys() - fields:
        raise ValueError("알 수 없는 일괄 생성 설정: " + ", ".join(sorted(payload.keys() - fields)))
    name = payload.get("name", "")
    if not isinstance(name, str) or len(name.strip()) > 100:
        raise ValueError("묶음 이름을 100자 이내로 지정하세요.")
    base = payload.get("base_config")
    if not isinstance(base, dict) or not isinstance(base.get("stage3", {}), dict):
        raise ValueError("워크벤치의 기준 시나리오와 센서 설정이 필요합니다.")
    base = base.copy()
    base.pop("name", None)
    stage3 = base.get("stage3", {})
    count = _integer(payload, "count", 1, 1)
    replicas = _integer(payload, "replicas", 1, 1)
    total = count * replicas
    duration = _integer(payload, "duration_s", base.get("duration_s", 600), 1)
    sensor_output = batch_sensor_output(stage3, payload, duration)
    window = sensor_output["window_s"]
    if window > duration:
        raise ValueError("창 길이는 실행 길이 이하여야 합니다.")
    spacing = _integer(payload, "spacing_s", duration, 1 if count > 1 else 0)
    sensor_seed = sensor_output["seed"]
    if sensor_seed + total - 1 > MAX_SEED:
        raise ValueError("마지막 실행의 센서 시드가 4294967295를 초과합니다.")
    ratios, split_seed, overlaps = split_options({
        "ratios": payload.get("ratios", dict(zip(SPLITS, (70, 15, 15)))),
        "seed": payload.get("split_seed", 42), "group_overlaps": payload.get("group_overlaps", True),
    })
    start = as_utc(payload.get("start_utc", base.get("epoch_utc_iso", SCENARIO_CONFIG["epoch_utc_iso"])))
    split_order = payload.get("split_order", "seeded")
    if split_order not in ("chronological", "seeded"):
        raise ValueError("분할 순서는 seeded 또는 chronological 중에서 선택하세요.")
    last = start + timedelta(seconds=(count - 1) * spacing)
    end = last + timedelta(seconds=duration)
    if "disturbances" in stage3 and stage3.get("enabled") is False:
        raise ValueError("센서 교란을 넣으려면 센서 데이터셋 생성을 켜세요.")
    sensors = stage3.get("sensors")
    if sensors is not None and (not isinstance(sensors, dict) or not sensors):
        raise ValueError("일괄 생성에 사용할 센서를 기준 시나리오에 하나 이상 추가하세요.")
    upload_id = base.pop("upload_id", None)
    external_hash = None
    initial_state = None
    if base.get("orbit_source") == "external":
        upload = store.upload_path(upload_id)
        trajectory = np.load(upload, mmap_mode="r", allow_pickle=False)
        if count != 1 or as_utc(base.get("epoch_utc_iso")) != start or len(trajectory) - 1 != duration:
            raise ValueError("외부 궤적은 원본 시작 UTC·길이를 유지한 시나리오 1개에서 센서 반복을 설정하세요.")
        initial_state = trajectory[0, :3].copy(), trajectory[0, 3:].copy()
        external_hash = sha256_file(upload)
        del trajectory
    elif upload_id is not None:
        raise ValueError("외부 궤적 모드에서 업로드한 궤도를 사용하세요.")

    base["duration_s"] = duration
    base["stage3"] = sensor_output
    capacity = host_memory_capacity()
    window_count = duration // window
    digest = sha256()
    estimated_bytes = 0
    repeat = None
    station_visibility = None
    edges = {}
    disturbance_counts = []
    disturbance_runs = []
    for index in ((0, count - 1) if edges_only else range(count)):
        epoch = _iso(start + timedelta(seconds=index * spacing))
        try:
            cfg = build_config({**base, "epoch_utc_iso": epoch}, memory_capacity=capacity, **catalog_paths)
            if initial_state is not None and cfg["attitude"].get("repeat"):
                from .configuration import resolve_attitude_repeat
                resolve_attitude_repeat(cfg, initial_state=initial_state)
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"시나리오 {index + 1} ({epoch}): {exc}") from exc
        # The TLE file path differs per PC, as for a single remote generation (submitter.json_config).
        portable = {**cfg, "tle": {k: v for k, v in cfg["tle"].items() if k != "path"}} if "tle" in cfg else cfg
        encoded = json.dumps(portable, sort_keys=True, allow_nan=False, default=_json_value).encode()
        digest.update(encoded)
        if index in (0, count - 1):
            edges[index] = sha256(encoded).hexdigest()
        if edges_only:
            continue
        if "disturbances" in stage3:
            from .disturbance_views import sensor_disturbances
            for replica in range(replicas):
                run_index = index * replicas + replica
                preview_edge = disturbance_preview and run_index in (0, total - 1)
                record = sensor_disturbances(cfg["stage3"], cfg, seed=sensor_seed + run_index,
                                             preview_counts=preview_edge)
                disturbance_counts.append(len(record["disturbances"]))
                if preview_edge:
                    disturbance_runs.append({"index": run_index, **record})
        estimated_bytes += replicas * _disk_estimate(cfg, window_count)
        if index == 0:
            repeat = cfg["attitude"].get("repeat")
            station_visibility = cfg["attitude"].get("station_visibility")
        if directory is not None:
            write_json(directory / f"scenario-{index}.json", cfg)
    if edges_only:
        return {"edge_digests": [edges[0], edges[count - 1]]}
    free = shutil.disk_usage(layout_for(store).batches.parent).free
    estimated_groups = 1 if overlaps and spacing < duration else count
    groups = [{"id": str(i), "first_utc": _iso(start + timedelta(seconds=i * spacing))}
              for i in range(estimated_groups)]
    groups, can_split = assign_splits(groups, ratios, split_seed, split_order=split_order)
    split_counts = Counter(item["split"] for item in groups)
    warnings = []
    if sensors is not None and set(sensors) != {"gyro", "mag"}:
        warnings.append("단일 센서 학습 데이터를 생성합니다. 현재 자세 필터의 RMSE 평가에는 자이로와 자력계가 모두 필요합니다.")
    if spacing < duration and count > 1:
        warnings.append("인접한 시나리오의 UTC 구간이 겹칩니다." +
                        (" 같은 그룹으로 묶습니다." if overlaps else " 서로 다른 분할에 배정될 수 있습니다."))
    if not can_split:
        warnings.append("양의 비율을 설정한 각 분할에 독립 시나리오가 하나 이상 필요합니다.")
    if duration % window:
        warnings.append(f"각 실행의 마지막 {duration % window:,}초는 완전한 창이 아니어서 제외합니다.")
    if estimated_bytes > free:
        warnings.append("예상 결과 크기가 저장소의 남은 공간보다 큽니다. 실행 수 또는 길이를 줄여 주세요.")
    if total > SHARE_LIMIT:
        warnings.append(f"실행이 {SHARE_LIMIT:,}개를 넘는 묶음은 다른 노드로 전송할 수 없습니다. 생성한 PC에서는 그대로 쓸 수 있습니다.")
    result = {"name": name.strip(), "count": count, "replicas": replicas, "total_runs": total,
              "duration_s": duration, "total_duration_s": duration * total, "window_s": window,
              "windows_per_run": window_count, "total_windows": total * window_count,
              "first_utc": _iso(start), "last_utc": _iso(last), "end_utc": _iso(end), "spacing_s": spacing,
              "sensor_seed": sensor_seed, "last_sensor_seed": sensor_seed + total - 1,
              "ratios": ratios, "split_seed": split_seed, "split_order": split_order, "group_overlaps": overlaps,
              "estimated_groups": estimated_groups,
              "estimated_split_groups": {k: split_counts[k] for k in SPLITS},
              "estimated_bytes": estimated_bytes, "attitude_repeat": repeat,
              "external_sha256": external_hash, "upload_id": upload_id}
    if disturbance_counts:
        result["disturbance_counts"] = disturbance_counts
    if station_visibility is not None:
        result["station_visibility"] = station_visibility
    # The upload ID is local to each PC. Leave it out so another node that receives the same
    # trajectory reaches the same token.
    token = fingerprint([{k: v for k, v in result.items() if k != "upload_id"}, digest.hexdigest(), base])
    if disturbance_preview:
        result["disturbance_runs"] = disturbance_runs
    if upload_id is not None:
        base["upload_id"] = upload_id
    if directory is not None:
        write_json(directory / "template.json", base)
    return {**result, "free_bytes": free, "can_create": can_split and estimated_bytes <= free,
            "can_split": can_split, "warnings": warnings, "preview_token": token,
            "edge_digests": [edges[0], edges[count - 1]]}
