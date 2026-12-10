"""같은 궤도 창의 실측·합성 TEST 결과를 원본 분할과 평가 조건으로 대조한다."""

import csv
import json
from math import isfinite

import numpy as np

from srcs.filters.acquisition import DEFAULT_INITIAL_Q_WXYZ
from srcs.training.options import SCALE_FIELDS, scale_values
from .collections import get_collection, verify_member
from .experiment_comparison import _filter_config, _interval
from .experiment_metrics import condition_scale_description
from .experiment_view import _csv_value
from .filter_data import open_dataset
from .filter_options import parse_filter_config


METRICS = {
    "window_rmse_deg": "창 전체 자세 오차 RMS",
    "common_rmse_deg": "공통 추적 구간 자세 오차 RMS",
    "native_rmse_deg": "자체 추적 구간 자세 오차 RMS",
    "common_p95_deg": "공통 추적 구간 자세 오차 95백분위",
    "common_max_deg": "공통 추적 구간 최대 자세 오차",
    "error_at_60_deg": "60번째 자력계 관측 자세 오차",
    "final_error_deg": "마지막 자세 오차",
}


def _members(store, collection, selected_id=None):
    for member in collection["members"]:
        if (member["split"] != "TEST" or not member["windows"]
                or selected_id is not None and member["id"] != selected_id):
            continue
        try:
            with open_dataset(store, member["id"]) as (root, manifest, _):
                if (manifest.get("schema") != "bee-profile-data-v2"
                        or manifest.get("satellite") not in ("GF1", "GF2")
                        or manifest.get("data_kind") not in ("실측", "합성")):
                    continue
                verify_member(collection, member["id"], manifest, root, split="TEST")
        except (OSError, ValueError):
            if selected_id is not None:
                raise
            continue
        yield member, manifest


def pair_choices(store):
    items, collections = [], {}
    for experiment in store.experiments.list():
        if experiment["split"] != "TEST":
            continue
        spec = store.experiments.get(experiment["id"])
        cid = spec["collection_id"]
        if cid not in collections:
            try:
                collections[cid] = list(_members(store, get_collection(store, cid)))
            except FileNotFoundError:
                collections[cid] = []
        for member, manifest in collections[cid]:
            for condition in spec["conditions"]:
                key = json.dumps([spec["id"], member["id"], condition["id"]], ensure_ascii=False)
                title = f"{manifest['name']} · {spec['name']} · {condition['label']} · {condition_scale_description(condition)}"
                items.append(dict(id=key, kind=manifest["data_kind"], label=title))
    return {"choices": items, "metrics": METRICS}


def _selected_result(store, selector):
    try:
        ids = json.loads(selector)
    except (TypeError, ValueError):
        ids = None
    if not isinstance(ids, list) or len(ids) != 3 or not all(isinstance(v, str) and v for v in ids):
        raise ValueError("실측 또는 합성의 저장된 실행 조건을 선택하세요.")
    experiment, dataset, condition = ids
    spec = store.experiments.get(experiment)
    if spec["split"] != "TEST":
        raise ValueError("실측·합성 짝 비교에는 TEST 결과만 쓸 수 있습니다.")
    selected = next((c for c in spec["conditions"] if c["id"] == condition), None)
    collection = get_collection(store, spec["collection_id"])
    source = next(_members(store, collection, dataset), None)
    if selected is None or source is None:
        raise ValueError("선택한 묶음과 실행 조건의 TEST 결과를 찾을 수 없습니다.")
    return spec, *source, selected


def _settings(spec, manifest, condition):
    run = condition.get("stage9", {})
    raw = condition["config"]
    if run:
        # 실험에 고정한 체크포인트 지문으로 식별한다. 원래 가중치 파일을 다시 열지 않는다.
        cfg = _filter_config(condition)
    else:
        request = {k: v for k, v in raw.items() if k not in SCALE_FIELDS}
        cfg = parse_filter_config(request, manifest["window_s"], manifest=manifest).document()
        for kind in ("gyro", "mag"):
            sensor = cfg.pop(kind)
            cfg[kind + "_profile"] = sensor.pop("profile")
            if sensor["model"] == "none":
                sensor.pop("weights_set")
            cfg[kind] = sensor
    cfg.update(scale_values({**run.get("options", {}), **raw}))
    if cfg["initial"] == "direct" and cfg.get("q0") is None:
        cfg["q0"] = tuple(DEFAULT_INITIAL_Q_WXYZ)
    cfg["checkpoint_sha256"] = run.get("checkpoint_sha256") or condition["config"].get("stage9_sha256")
    if spec.get("raw_noise") and not run and cfg["baseline"] == "mekf" and all(
            cfg[k]["model"] == "none" for k in ("gyro", "mag")):
        from .evaluation_noise import resolve_noise
        actual = resolve_noise(spec["raw_noise"], manifest["profile_sigmas"], spec["gyro_profile"], spec["mag_profile"])
        cfg.update(gyro_sigma_rad_s=actual["gyro_rad_s"], mag_sigma_uT=actual["mag_uT"])
    for kind, unit in (("gyro", "rad_s"), ("mag", "uT")):
        profile = cfg.pop(kind + "_profile", spec[kind + "_profile"])
        field = f"{kind}_sigma_{unit}"
        if cfg.get(field) is None:
            cfg[field] = manifest["profile_sigmas"][profile][f"{kind}_{unit}"]
        if not isinstance(cfg[field], (int, float)) or not isfinite(cfg[field]):
            raise ValueError("평가에 쓴 필터 잡음이 확인된 자료를 선택하세요.")
    cfg.pop("profile", None)
    return cfg


def _test_results(store, side, metric):
    spec, member, manifest, condition = side
    selected = {w["id"] for w in member["windows"]}
    records = {r["id"]: r for r in manifest["records"] if r["id"] in selected and r["split"] == "TEST"}
    values = {}
    for row in store.experiments.rows(spec["id"], dataset=member["id"], condition=condition["id"], windows=records):
        key = row["window_id"]
        if (row["dataset_id"] != member["id"] or row["condition_id"] != condition["id"]
                or key not in records):
            continue
        if row["split"] != "TEST" or row["manifest_sha256"] != member["manifest_sha256"]:
            raise ValueError("저장한 TEST 결과와 원본 묶음의 지문이 다릅니다.")
        value = row.get("metrics", {}).get(metric)
        if key in values or row["status"] != "done" or type(value) not in (int, float) or not isfinite(value):
            raise ValueError(f"TEST 창 {key}의 선택한 지표에 완료된 결과 하나가 필요합니다.")
        values[key] = (value, row)
    if not records or records.keys() != selected or records.keys() != values.keys():
        raise ValueError("두 묶음의 TEST 창마다 선택한 지표의 완료된 결과가 필요합니다.")
    return records, values


def compare_pairs(store, params):
    if set(params) != {"measured", "synthetic", "metric"} or params["metric"] not in METRICS:
        raise ValueError("실측 결과와 합성 실현의 결과, 비교할 창별 지표를 선택하세요.")
    left, right = (_selected_result(store, params[k]) for k in ("measured", "synthetic"))
    a, b = left[2], right[2]
    if a["data_kind"] != "실측" or b["data_kind"] != "합성" or a["satellite"] != b["satellite"]:
        raise ValueError("같은 위성의 실측 결과와 합성 결과를 각각 선택하세요.")
    if (b.get("source_manifest_sha256") != left[1]["manifest_sha256"]
            or a["window_list_sha256"] != b["window_list_sha256"]):
        raise ValueError("합성을 만든 원본 실측 묶음과 창 목록이 일치해야 합니다.")
    if _settings(left[0], a, left[3]) != _settings(right[0], b, right[3]):
        raise ValueError("두 실행의 모델·시작 방식·초기 상태·필터 잡음·D·자이로 CNN 크기가 일치해야 합니다.")
    lr, lv = _test_results(store, left, params["metric"])
    rr, rv = _test_results(store, right, params["metric"])
    if lr.keys() != rr.keys():
        raise ValueError("두 묶음의 TEST 창 번호 집합이 다릅니다.")
    rows = []
    for key in sorted(lr):
        if any(lr[key][f] != rr[key][f] for f in ("window_name", "t0_gps", "truth_sha256", "field_sha256")):
            raise ValueError(f"TEST 창 {key}의 시각 또는 기준 자료가 다릅니다.")
        measured, mrow = lv[key]
        synthetic, srow = rv[key]
        if (mrow["common_start_s"] != srow["common_start_s"]
                or sorted(mrow["checkpoint_sha256"].values()) != sorted(srow["checkpoint_sha256"].values())):
            raise ValueError(f"TEST 창 {key}의 공통 추적 시작 또는 모델 가중치가 다릅니다.")
        rows.append(dict(window_id=key, name=lr[key]["window_name"], measured=measured, synthetic=synthetic,
                         difference=measured - synthetic))
    columns = {k: np.array([row[k] for row in rows]) for k in ("measured", "synthetic", "difference")}
    return dict(metric=params["metric"], metric_label=METRICS[params["metric"]], rows=rows,
                mean={k: float(np.mean(v)) for k, v in columns.items()},
                median={k: float(np.median(v)) for k, v in columns.items()}, ci95=_interval(columns["difference"]))


def write_pairs_csv(stream, result):
    writer = csv.writer(stream)
    writer.writerow(["창 번호", "이름", "지표 (°)", "실측 (°)", "합성 (°)", "실측 − 합성 (°)", "95 % 하한 (°)", "95 % 상한 (°)"])
    cols = ("measured", "synthetic", "difference")
    for row in result["rows"]:
        writer.writerow([row["window_id"], _csv_value(row["name"]), result["metric_label"], *(row[k] for k in cols), "", ""])
    for key, title in (("mean", "평균"), ("median", "중앙값")):
        writer.writerow(["", title, result["metric_label"], *(result[key][k] for k in cols),
                         *(result["ci95"] if key == "mean" else ["", ""])])
