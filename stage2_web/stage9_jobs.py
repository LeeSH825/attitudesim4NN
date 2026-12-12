"""웹 학습 요청, 실행 이력과 진행 상태. 학습별 NN·난수·스레드는 자식 프로세스에 둔다."""

from contextlib import ExitStack, nullcontext
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from itertools import product
import json
import math
from pathlib import Path
import subprocess
import sys
from threading import RLock
from uuid import uuid4

from srcs.configs.paths import layout_for
from srcs.datasets.collection_split import fingerprint
from srcs.datasets.metadata import sha256_file
from srcs.training.options import (
    NEW_REQUEST_GYRO_NN,
    RECORDED_STARTS, SCALE_FIELDS, START_LABELS, scale_values, FEATURE_FIELDS, FIELDS, GYRO_MODES, GyroTimeInputNeedsCNN, MAG_DISTURBANCE_LOSSES, MAG_GATE_FIELDS, MAG_MODES, WEB_RECORDED, canonical_feature_sources, diagnostic_reason,
    given_mag_gate_settings, mag_gate_settings, nondefault_options, option_fields, resolve_options, validate_feature_options, validate_start_control,
)

from .collections import CollectionConflictError
from .filter_data import require_recorded_start
from .mag_gate_options import mag_gate_label, web_mag_gate
from .runs import IDENTIFIER, PROJECT, inventory_changed, read_json, write_json
from .stage9_sources import training_source
from .training_readiness import IMPORT_CAUSES, TrainingReadiness


DEFAULT_READINESS = TrainingReadiness()
GROUP_METHODS = [
    {"id": "c2", "label": "C2 · 센서 NN + MEKF", "mode": "sensor", "features": False},
    {"id": "c3", "label": "C3 · 원시 센서 + Split", "mode": "raw", "features": False},
    {"id": "c4", "label": "C4 · 센서 고정 + Split", "mode": "frozen", "features": False},
    {"id": "c5", "label": "C5 · 센서 고정 + Split FiLM", "mode": "frozen", "features": True},
    {"id": "c6", "label": "C6 · 센서 연계 + Split", "mode": "joint", "features": False},
    {"id": "c7", "label": "C7 · 센서 연계 + Split FiLM", "mode": "joint", "features": True},
]

FILTER_FIELDS = FEATURE_FIELDS
SENSOR_FIELDS = tuple(key for key in FIELDS if key not in FILTER_FIELDS)
MAX_FILTER_JOBS = 32
SOURCE_LABELS = dict(hidden="은닉", calibrator="보정량", window="변동", physical="물리량",
                     oracle_vector="참값 벡터", oracle_magnitude="참값 크기", mag_check="자력계 검사")
INJECTION_LABELS = dict(shift="이동", gain_scale="이득 배율", attention="어텐션", gain_sigmoid="이득 0–1")


def _integer(params, key, minimum):
    value = params.get(key)
    if type(value) is not int or value < minimum:
        raise ValueError(f"{key}에는 {minimum} 이상의 정수가 필요합니다.")
    return value


def require_web_start(payload):
    if "start" not in payload:
        raise ValueError("초기화 방식을 선택하세요.")


def with_new_request_gyro(payload):
    """보정 NN을 쓰는 새 요청에 gyro_nn이 없으면 NEW_REQUEST_GYRO_NN을 넣은 사본을 돌려준다."""
    if not isinstance(payload, dict) or "gyro_nn" in payload:
        return payload
    methods = payload.get("methods")
    if "mode" in payload:
        uses_sensor_nn = payload["mode"] in ("joint", "frozen", "sensor")
    else:
        uses_sensor_nn = isinstance(methods, list) and any(method != "c3" for method in methods)
    return dict(payload, gyro_nn=NEW_REQUEST_GYRO_NN) if uses_sensor_nn else payload


def _validate_training_options(options, *, features, frozen, joint, raw_only, sensor_only=False):
    values = validate_feature_options(options, features=features, joint=joint)
    if not frozen and values["start"] == "trusted60":
        raise ValueError("믿을 초 60개 시작은 보정 NN을 고정한 학습에서만 고를 수 있습니다.")
    if not frozen and values["start"] not in ("raw60", *RECORDED_STARTS) and not (sensor_only and values["start"] == "calibrated60"):
        raise ValueError("초기화 방식은 센서 고정 Split(C4, C5)에서만 변경할 수 있습니다.")
    if raw_only and "gyro_dt_input" in values:
        raise GyroTimeInputNeedsCNN()
    if raw_only and any(values[k] != FIELDS[k][0] for k in ("gyro_nn", "mag_nn")):
        raise ValueError("원시 센서 기법에는 자이로·자력계 보정 옵션을 적용할 수 없습니다.")


def validate_mode_options(options, *, mode, features):
    _validate_training_options(options, features=features, frozen=mode == "frozen", joint=mode == "joint",
                               raw_only=mode == "raw", sensor_only=mode == "sensor")


def validate_group_options(options, methods):
    features = any(m["features"] for m in GROUP_METHODS if m["id"] in methods)
    raw_only = bool(methods) and all(method == "c3" for method in methods)
    frozen = not methods or any(m in ("c4", "c5") for m in methods)
    _validate_training_options(options, features=features, frozen=frozen, joint=bool({"c6", "c7"}.intersection(methods)),
                               raw_only=raw_only, sensor_only=bool(methods) and set(methods) <= {"c2", "c3"})


def _web_options(options, *, features, mode="frozen"):
    if "feature_sources" in options:
        sources = options["feature_sources"]
        canonical = canonical_feature_sources(sources)
        if len(sources) != len(canonical):
            raise ValueError("전달 특징 목록에 중복이 있습니다.")
        options = dict(options, feature_sources=canonical)
    validate_mode_options(options, mode=mode, features=features)
    return nondefault_options(options, features=features, keep=WEB_RECORDED if "start" in options else ())


def filter_method_counts(methods, variants):
    return {m["id"]: len(variants) if m["features"] else 1 for m in GROUP_METHODS
            if m["id"] in methods and m["mode"] != "sensor"}


def group_filter_variants(payload, methods):
    if any(key in payload for key in FILTER_FIELDS):
        raise ValueError("묶음의 필터 옵션은 filter_variants 목록에 넣으세요.")
    rows = payload.get("filter_variants", [{}])
    if not isinstance(rows, list) or not rows:
        raise ValueError("filter_variants에는 필터 조합이 하나 이상 필요합니다.")
    if sum(filter_method_counts(methods, rows).values()) > MAX_FILTER_JOBS:
        raise ValueError(f"묶음마다 필터 학습 작업은 {MAX_FILTER_JOBS}개 이하로 선택하세요.")
    film = any(m["features"] for m in GROUP_METHODS if m["id"] in methods)
    variants = []
    for row in rows:
        if not isinstance(row, dict) or row.keys() - FILTER_FIELDS:
            raise ValueError("필터 조합에는 알려진 필터 옵션만 지정하세요.")
        if _has_trusted_start(payload):
            validate_start_control("trusted60", row.get("feature_control"))
        variant = _web_options(row, features=True)
        if variant in variants:
            raise ValueError("필터 조합 목록에 같은 조합이 있습니다.")
        variants.append(variant)
    if variants != [{}] and not film:
        raise ValueError("필터 조합을 적용할 FiLM 기법을 선택하세요.")
    return variants


def _variant_label(variant):
    parts = []
    if "feature_sources" in variant:
        parts.append("특징 " + "+".join(SOURCE_LABELS[s] for s in variant["feature_sources"]))
    if variant.get("feature_control") == "batch_roll":
        parts.append("대조군 다른 창")
    if variant.get("feature_norm") == "spread":
        parts.append("정규화 창 전체")
    if variant.get("injection", "film") != "film":
        parts.append("전달 " + INJECTION_LABELS[variant["injection"]])
    if diagnostic_reason(variant):
        parts.append("진단용")
    return " · ".join(parts)


def _evaluate_valid(payload):
    value = payload.get("evaluate_valid", False)
    if type(value) is not bool:
        raise ValueError("학습 뒤 평가 여부를 켜거나 끄세요.")
    return value


def _settings(payload, source, *, auto_warmup=False, pretrained_asset=None):
    if not source.get("test_windows"):
        raise ValueError("이 데이터에는 TEST 창이 없어 최종 평가를 할 수 없습니다.")
    name = payload.get("name", "")
    if not isinstance(name, str) or len(name) > 100:
        raise ValueError("학습 이름은 100자 이내로 지정하세요.")
    mode, profile = payload.get("mode"), payload.get("profile")
    if mode not in ("joint", "frozen", "raw", "sensor") or profile not in source["profiles"]:
        raise ValueError("학습 방식과 데이터에 저장된 센서 프로파일을 선택하세요.")
    features = payload.get("features")
    if type(features) is not bool or features and mode not in ("frozen", "joint"):
        raise ValueError("센서 NN과 Split 이득망을 함께 쓸 때 FiLM을 선택할 수 있습니다.")
    if "filter_variants" in payload:
        raise ValueError("단일 학습의 필터 옵션은 요청에 직접 지정하세요.")
    options = _web_options(option_fields(payload, keep_start=True), features=features, mode=mode)
    scale_values(options, required=bool(source.get("gracefo") or source.get("gracefo_measured")))
    require_recorded_start(options.get("start"), source.get("recorded_starts", ()))
    gate = web_mag_gate(payload, frozen=mode == "frozen", sigmoid=options.get("injection") == "gain_sigmoid")
    if gate.get("mag_gate_training") in ("frozen", "finetune") or options.get("start") == "trusted60":
        from srcs.datasets.mag_disturbance import validate_gate_classes
        validate_gate_classes(profile not in source.get("mag_gate_no_clean_profiles", ()),
                              profile not in source.get("mag_gate_no_disturbance_profiles", ()))
    params = dict(name=name.strip() or f"{source['label']} · {profile}", mode=mode, profile=profile,
                  features=features, source_kind=source["kind"], source_id=source["id"],
                  batch=_integer(payload, "batch", 1), threads=_integer(payload, "threads", 1),
                  cache_mib=_integer(payload, "cache_mib", 0), **options, **gate)
    if _evaluate_valid(payload):
        params["evaluate_valid"] = True
    if options.get("feature_control") == "batch_roll":
        batch = params["batch"]
        valid = source["validation_windows"]
        if batch < 2 or source["train_windows"] % batch == 1 or valid < 2 or valid % batch == 1:
            raise ValueError("batch_roll에는 모든 학습·검증 묶음마다 두 개 이상의 창이 필요합니다.")
    pretrained = payload.get("pretrained")
    if pretrained is not None:
        from .stage9_checkpoints import get_stage9_run
        if mode not in ("joint", "frozen") or not isinstance(pretrained, str):
            raise ValueError("사전학습 센서는 센서 NN을 쓰는 Split 학습에서 재사용할 수 있습니다.")
        expected = payload.get("pretrained_sha256")
        if not isinstance(expected, str) or len(expected) != 64:
            raise ValueError("선택한 사전학습 가중치의 SHA-256이 필요합니다.")
        if pretrained_asset is not None:
            if pretrained != "asset:" + pretrained_asset:
                raise ValueError("선택한 사전학습 가중치의 자산 ID가 다릅니다.")
        else:
            run = get_stage9_run(pretrained, expected)
            if run.kind != "sensor" or run.profile != profile:
                raise ValueError("같은 프로파일의 사전학습 센서를 선택하세요.")
            metadata = run.public()
            sensor_options = resolve_options(metadata.get("options"))
            requested = resolve_options(options)
            if any(requested.get(k) != sensor_options.get(k) for k in ("gyro_nn", "mag_nn", "gyro_dt_input")):
                raise ValueError("사전학습 센서와 요청의 자이로·자력계 보정 옵션이 다릅니다.")
            if (requested.get("gyro_nn") != "affine" and
                    scale_values(requested)["gyro_cnn_scale_deg_s"] != scale_values(sensor_options)["gyro_cnn_scale_deg_s"]):
                raise ValueError("사전학습 센서와 요청의 자이로 CNN 출력 크기가 다릅니다.")
            if metadata.get("gyro_nominal_hz", 10) != source.get("gyro_nominal_hz", 10):
                raise ValueError("사전학습 센서와 선택한 자료의 공칭 자이로 주파수가 다릅니다.")
            if source["kind"] == "dataset":
                matched = (source["manifest_sha256"], source["split_sha256"]) == (run.manifest_sha256, run.split_sha256)
            else:
                matched = (metadata.get("training_source") or {}).get("fingerprint") == source["fingerprint"]
            matched = matched and run.validation_window_count == source["validation_windows"]
            if not matched:
                raise ValueError("같은 데이터와 고정 분할에서 사전학습한 센서를 선택하세요.")
        params.update(pretrained=pretrained, pretrained_sha256=expected)
    params["pretrain_updates"] = (_integer(payload, "pretrain_updates", int(mode == "sensor"))
                                  if mode != "raw" and pretrained is None else None)
    if mode != "sensor":
        passes = _integer(payload, "passes", 1)
        first = 0 if options.get("start") in ("direct", *RECORDED_STARTS) else 60
        total = math.ceil(source["train_windows"] / params["batch"]) * ((source["window_s"] - first) // 10) * passes
        rounds = total if payload.get("rounds") is None else _integer(payload, "rounds", 1)
        warmup = 0
        if mode == "joint":
            warmup = (min(100, rounds - 1) if auto_warmup and payload.get("warmup") is None
                      else _integer(payload, "warmup", 0))
        if rounds > total or rounds <= warmup:
            raise ValueError(f"실행 라운드는 warmup({warmup})보다 크고 전체 일정({total}) 이하여야 합니다.")
        params.update(passes=passes, rounds=rounds, warmup=warmup, validate_every=_integer(payload, "validate_every", 1))
    return params


def _recorded_source(source):
    return {k: v for k, v in source.items() if k not in ("recorded_starts", "gracefo_measured", "gracefo")}


def _job(params, source, key=None):
    key = key or uuid4().hex
    return dict(id=key, name=params["name"], run_id=f"web_stage9/{key}", status="queued", request=params,
                source=_recorded_source(source), created_at=datetime.now(timezone.utc).isoformat(),
                **({"gracefo": source["gracefo"]} if source.get("gracefo") else {}))


def _group_methods(payload):
    selected = payload.get("methods")
    valid = {method["id"] for method in GROUP_METHODS}
    if (not isinstance(selected, list) or not selected or
            any(not isinstance(key, str) or key not in valid for key in selected) or
            len(set(selected)) != len(selected)):
        raise ValueError("비교 학습할 기법을 하나 이상 중복 없이 선택하세요.")
    if payload.get("pretrained") is not None:
        raise ValueError("여러 필터 학습은 선택한 데이터로 공통 센서를 한 번 사전학습합니다.")
    return [m["id"] for m in GROUP_METHODS if m["id"] in selected]


def _option_lists(payload):
    return {key for key in SENSOR_FIELDS if key not in SCALE_FIELDS and isinstance(payload.get(key), list)}


def _group_gate(payload, methods, variants):
    return web_mag_gate(payload, frozen=bool({"c4", "c5"}.intersection(methods)),
                        sigmoid="c5" in methods and any(v.get("injection") == "gain_sigmoid" for v in variants))


def _has_trusted_start(payload):
    start = payload.get("start")
    return start == "trusted60" or isinstance(start, list) and "trusted60" in start


def _source_for_submission(store, payload):
    kwargs = {}
    if _has_trusted_start(payload) and "mode" in payload:
        validate_start_control("trusted60", payload.get("feature_control"))
        if payload["mode"] != "frozen":
            raise ValueError("믿을 초 60개 시작은 보정 NN을 고정한 학습에서만 고를 수 있습니다.")
    if (payload.get("mag_gate_training") in ("frozen", "finetune") or _has_trusted_start(payload)) and isinstance(payload.get("profile"), str):
        kwargs["gate_profile"] = payload["profile"]
        kwargs["gate_threshold"] = mag_gate_settings(given_mag_gate_settings(payload))["mag_gate_min_disturbance_uT"]
    return training_source(store, payload.get("source_kind"), payload.get("source_id"), **kwargs)


def expand_group_payload(payload):
    """옵션 표 순서대로 하나의 요청을 단일 조합 요청들로 펼친다."""
    if not _evaluate_valid(payload) and "evaluate_valid" in payload:
        payload = {k: v for k, v in payload.items() if k != "evaluate_valid"}
    methods = _group_methods(payload) if "methods" in payload else []
    if "mag_disturbance_loss" in payload:
        loss = payload["mag_disturbance_loss"]
        values = loss if isinstance(loss, list) else [loss]
        if not values or any(v not in MAG_DISTURBANCE_LOSSES for v in values) or len(set(values)) != len(values):
            raise ValueError("mag_disturbance_loss에는 include 또는 exclude를 중복 없이 선택하세요.")
        if values == ["include"] or not {"c6", "c7"}.intersection(methods):
            payload = {k: v for k, v in payload.items() if k != "mag_disturbance_loss"}
        elif len(values) == 1:
            payload = dict(payload, mag_disturbance_loss=values[0])
    variants = group_filter_variants(payload, methods)
    gate = _group_gate(payload, methods, variants)
    if "mag_gate" in payload and not gate:
        payload = {k: v for k, v in payload.items() if k != "mag_gate"}
    if "filter_variants" in payload:
        payload = {k: v for k, v in payload.items() if k != "filter_variants"}
        if variants != [{}]:
            payload["filter_variants"] = variants
    fields = option_fields(payload, keep_start=True)
    axes = _option_lists(payload)
    if not axes:
        options = resolve_options(fields)
        validate_group_options(options, methods)
        return [payload]
    starts = payload.get("start")
    starts = starts if isinstance(starts, list) else [starts]
    state = fields.pop("initial_state", None)
    if "initial_state" in payload and not any(s in RECORDED_STARTS for s in starts):
        raise ValueError("초기 상태 수치는 공칭 자세 또는 기준 자세 첫 값에서 시작할 때만 입력하세요.")
    choices = {}
    orders = {"gyro_nn": GYRO_MODES, "mag_nn": MAG_MODES, "mag_disturbance_loss": MAG_DISTURBANCE_LOSSES,
              "start": ("raw60", "calibrated60", "direct", "trusted60", *RECORDED_STARTS)}
    count = 1
    for key, value in fields.items():
        values = value if key in axes else [value]
        if not values:
            raise ValueError(f"{key}에서 한 가지 이상 선택하세요.")
        for candidate in values:
            resolve_options({key: candidate, **({"initial_state": state} if key == "start" and candidate in RECORDED_STARTS else {})})
        if len({fingerprint(v) for v in values}) != len(values):
            raise ValueError(f"{key} 선택 목록에 중복이 있습니다.")
        count *= len(values)
        if count > 64:
            raise ValueError("한 번에 만들 수 있는 학습 묶음은 64개 이하입니다.")
        choices[key] = sorted(values, key=orders[key].index) if key in orders else values
    base = {k: v for k, v in payload.items() if k not in fields and k != "initial_state"}
    request_id = base.get("request_id", fingerprint(base)[:32])
    if not isinstance(request_id, str) or not IDENTIFIER.fullmatch(request_id):
        raise ValueError("학습 요청 ID는 소문자 16진수 32자리여야 합니다.")
    name = base.get("name", "")
    if not isinstance(name, str):
        raise ValueError("학습 묶음 이름은 문자열이어야 합니다.")
    name = name.strip() or str(base.get("profile", "학습 묶음"))
    labels = {"gyro_nn": "자이로", "mag_nn": "자력계", "seed": "시드"}
    if "start" in fields:
        labels["start"] = "초기화"
    result, raw_split_seen = [], set()
    for selection in product(*choices.values()):
        selected = dict(zip(choices, selection))
        if selected.get("start") in RECORDED_STARTS:
            selected["initial_state"] = state
        options = resolve_options(selected)
        validate_group_options(options, methods)
        fields_text = [f"{label} {START_LABELS[options[k]] if k == 'start' and options[k] in RECORDED_STARTS else options[k]}"
                       for k, label in labels.items()]
        if "gyro_dt_input" in options:
            fields_text.append("시간 간격 입력")
        suffix = " · " + " · ".join(fields_text)
        title = (name[:max(0, 100 - len(suffix))] + suffix)[:100]
        sparse = nondefault_options(options, keep=WEB_RECORDED if "start" in fields else ())
        entry = dict(base, **sparse, name=title, request_id=fingerprint([request_id, sparse])[:32])
        if "c3" in methods:
            # C3에는 보정 NN이 없어 저장된 시작 자세가 아니면 원시 60초로 시작한다.
            # 시작 방식만 다른 묶음에서는 같은 C3를 한 번만 학습한다.
            start = options.get("start", "raw60")
            key = fingerprint([{k: v for k, v in selected.items() if k not in ("start", "initial_state")},
                               [start, state] if start in RECORDED_STARTS else "raw60"])
            if key in raw_split_seen:
                entry["methods"] = [method for method in methods if method != "c3"]
                if not entry["methods"]:
                    continue
            raw_split_seen.add(key)
        result.append(entry)
    return result


def preview_group_payload(store, payload, *, cluster=None):
    require_web_start(payload)
    payload = with_new_request_gyro(payload)
    entries = expand_group_payload(payload)
    kind, key = payload.get("source_kind"), payload.get("source_id")
    groups = []
    with ExitStack() as inputs:
        if cluster is not None and isinstance(key, str) and key.startswith("asset:"):
            from .cluster.training_spec import catalog_training_source
            source, _ = catalog_training_source(cluster, {"kind": kind, "asset_id": key[6:]})
        else:
            source, _, _ = inputs.enter_context(training_source(store, kind, key))
        for entry in entries:
            request = dict(entry, request_id=entry.get("request_id", fingerprint(entry)[:32]))
            plan = _group_plan(request, source)
            variants = plan.get("filter_variants", [{}])
            counts = filter_method_counts(plan["methods"], variants)
            row = dict(name=plan["name"], request_id=plan["id"], options=plan.get("options", {}),
                       filter_count=sum(counts.values()), method_counts=counts, payload=request,
                       jobs=[dict(method=job["method"], dependency_only=job["dependency_only"],
                                  start=job["request"]["start"], gyro_nn=job["request"]["gyro_nn"])
                             for job in plan["jobs"]])
            if "filter_variants" in plan:
                row["filter_variants"] = variants
            groups.append(row)
    return dict(count=len(groups), groups=groups)


def _group_name(name, source, payload):
    return name.strip() or f"{source['label']} · {payload.get('profile', '')}"


def _group_plan(payload, source):
    methods = _group_methods(payload)
    variants = group_filter_variants(payload, methods)
    gate = _group_gate(payload, methods, variants)
    options = nondefault_options(option_fields(payload, keep_start=True), keep=WEB_RECORDED if "start" in payload else ())
    if not {"c6", "c7"}.intersection(methods):
        options.pop("mag_disturbance_loss", None)
    validate_group_options(options, methods)
    name = payload.get("name", "")
    if not isinstance(name, str) or len(name) > 100:
        raise ValueError("학습 묶음 이름은 100자 이내로 지정하세요.")
    name = _group_name(name, source, payload)
    key = payload.get("request_id", uuid4().hex)
    if not isinstance(key, str) or not IDENTIFIER.fullmatch(key):
        raise ValueError("학습 요청 ID는 소문자 16진수 32자리여야 합니다.")
    jobs, parent = [], None
    common = {k: v for k, v in payload.items() if k not in FIELDS and k not in MAG_GATE_FIELDS and k != "filter_variants"}
    for method in GROUP_METHODS:
        tag, mode, label = method["id"], method["mode"], method["label"]
        shared_sensor = tag == "c2" and any(m != "c3" for m in methods)
        if tag not in methods and not shared_sensor:
            continue
        applied = {k: v for k, v in options.items() if mode != "raw" or k in ("seed", *SCALE_FIELDS)}
        if mode != "joint":
            applied.pop("mag_disturbance_loss", None)
        if options.get("start") in RECORDED_STARTS:
            applied.update(start=options["start"], initial_state=options["initial_state"])
        elif "start" in options and mode != "frozen" and not (mode == "sensor" and options["start"] == "calibrated60"):
            applied["start"] = "raw60"
        if mode == "frozen":
            applied.update(gate)
        for variant in variants if method["features"] else [{}]:
            suffix = f" · {label}"
            if "gyro_dt_input" in applied:
                suffix += " · 시간 간격 입력"
            if applied.get("mag_disturbance_loss") == "exclude":
                suffix += " · 자력계 교란 초 제외"
            if variant:
                suffix += " · " + _variant_label(variant)
            if mode == "frozen" and gate:
                suffix += " · " + mag_gate_label(gate)
            child_name = (name[:max(0, 100 - len(suffix))] + suffix)[:100]
            params = _settings({**common, **applied, **variant, "mode": mode, "features": method["features"],
                                "name": child_name}, source, auto_warmup=True)
            job = _job(params, source)
            job.update(group_id=key, method=tag, dependency_only=tag not in methods,
                       depends_on=parent if mode in ("joint", "frozen") else None)
            jobs.append(job)
            if shared_sensor:
                parent = job["id"]
    options.update(gate)
    source = _recorded_source(source)
    identity = [name, {k: v for k, v in source.items() if k != "test_windows"}, methods, [job["request"] for job in jobs]]
    if options:
        identity.append(options)
    extra = {}
    if variants != [{}]:
        extra["filter_variants"] = variants
        identity.append(extra)
    digest = fingerprint(identity)
    return dict(id=key, name=name, source=source, profile=payload["profile"], methods=methods,
                jobs=jobs, created_at=jobs[0]["created_at"], request_sha256=digest,
                **({"options": options} if options else {}), **extra)


def _group_summary(group):
    states = [job["status"] for job in group["jobs"]]
    if all(s == "queued" for s in states):
        status = "queued"
    elif any(s in ("queued", "running") for s in states):
        status = "running"
    elif "failed" in states:
        status = "failed"
    elif "cancelled" in states and not (group.get("cancelled_during_evaluation") or group.get("cancelled_during_test_evaluation")):
        status = "cancelled"
    else:
        status = "done"
    return {**{k: v for k, v in group.items() if k not in ("jobs", "cancelled_during_evaluation")},
            "status": status, "total": len(states),
            "completed": states.count("done"), "failed": states.count("failed"), "cancelled": states.count("cancelled")}


def _last_record(path):
    """기록 중인 마지막 행을 건너뛰고 완료된 JSONL 행 하나만 읽는다."""
    try:
        stream = path.open("rb")
    except FileNotFoundError:
        return {}
    with stream:
        pos = stream.seek(0, 2)
        data = b""
        while pos and data.count(b"\n") < 3:
            step = min(pos, 4096)
            pos -= step
            stream.seek(pos)
            data = stream.read(step) + data
    complete = data.split(b"\n")[1 if pos else 0:-1]
    for line in reversed(complete):
        try:
            record = json.loads(line)
        except (ValueError, UnicodeError):
            continue
        if isinstance(record, dict):
            return record
    return {}


class WorkerFailure(Exception):
    def __init__(self, directory, code):
        try:
            detail = read_json(directory / "error.json")
        except (OSError, ValueError):
            detail = {}
        if not isinstance(detail, dict):
            detail = {}
        self.message = detail.get("error") if isinstance(detail.get("error"), str) else None
        self.cause = detail.get("cause") if detail.get("cause") in IMPORT_CAUSES else None
        name = detail.get("exception")
        self.exception = name if isinstance(name, str) and name.isidentifier() else None
        self.exit_code = code
        super().__init__(self.message if self.message is not None else f"학습 프로세스 종료 코드 {code}")


def _failure_record(exc, clustered):
    worker = isinstance(exc, WorkerFailure)
    cause = exc.cause if worker else None
    name = exc.exception if worker else type(exc).__name__
    code = exc.exit_code if worker else None
    failure = dict(error=str(exc), error_cause=cause, error_exception=name, exit_code=code)
    if clustered:
        from .cluster.artifact_scanners import _public_error
        message = _public_error(exc.message if worker else str(exc))
        if message in (None, "local_error"):
            parts = [cause, name, f"exit_{code}" if code is not None else None]
            message = " · ".join(part for part in parts if part)
        failure["error"] = message
        if getattr(exc, "reason", None) == "resource_exceeds_budget":
            failure["reason"] = exc.reason
    return failure


class TrainingJobs:
    def __init__(self, store, output_root=None, *, start=True):
        self.store = store
        self.readiness = DEFAULT_READINESS
        self.folder = layout_for(store).training_jobs
        self.folder.mkdir(exist_ok=True)
        self.group_folder = self.folder / "groups"
        self.group_folder.mkdir(exist_ok=True)
        self.output = Path(output_root) if output_root else layout_for(store).runs / "web_stage9"
        self.lock = RLock()
        self.pool = None
        self.records = {}
        self.groups = {}
        self.active = None
        self.stop_evaluation = None
        self.dispatching = set()
        self.withheld = set()
        self.input_leases = {}
        self.closing = False
        for path in sorted(self.folder.glob("*/job.json")):
            if IDENTIFIER.fullmatch(path.parent.name):
                job = read_json(path)
                self.records[job["id"]] = job
        for path in self.group_folder.glob("*.json"):
            if IDENTIFIER.fullmatch(path.stem):
                group = read_json(path)
                self.groups[group["id"]] = group
                self.records.update((job["id"], job) for job in group["jobs"])
        self.model_evaluations = {job["run_id"]: job["id"] for job in sorted(
            (j for j in self.records.values() if j.get("kind") == "evaluate_model"), key=lambda j: j["created_at"])}
        if start:
            self.reconcile()
            self.open_queue()

    def classify(self):
        with self.lock:
            return {job["id"]: self._has_marker(job["id"]) for job in self.records.values()
                    if job["status"] == "running"}

    def _has_marker(self, key):
        return (self.output / key / "web_result.json").is_file() or (self.folder / key / "result.json").is_file()

    def reconcile(self):
        with self.lock:
            for key, has_marker in self.classify().items():
                if self.records[key].get("kind") == "evaluate_model":
                    summary = self._evaluation_summary(key)
                    if summary:
                        try:
                            self._complete_evaluation(key, summary)
                        except (OSError, ValueError):
                            self._end_evaluation(key, "failed", "평가 결과의 모델 또는 입력 지문을 확인하세요.")
                    else:
                        self._update(key, evaluation=dict(state="queued", done=0, total=0))
                    continue
                if has_marker:
                    try:
                        if ((self.records[key]["request"].get("evaluate_valid") or self.records[key].get("cluster", {}).get("test_windows"))
                                and not (self.output / key / "web_result.json").is_file()):
                            raise ValueError("학습 완료 기록이 없습니다.")
                        self._finish(key, recovering=True)
                        continue
                    except (OSError, ValueError, KeyError, TypeError):
                        pass
                self._update(key, status="failed", error="서버가 학습 중 종료되었습니다.")
            for local_id in list(self.input_leases):
                self._release_finished_inputs(local_id)

    def _queue_order(self, job):
        group = self.groups.get(job.get("group_id"))
        if group:
            index = next(i for i, child in enumerate(group["jobs"]) if child["id"] == job["id"])
            return group["created_at"], group["id"], index
        return job["created_at"], job["id"], ""

    def _recover_input_leases(self, owner, resolver):
        if owner in self.input_leases:
            return True
        record = self.groups.get(owner) or self.records[owner]
        source = record["source"]
        with ExitStack() as pins:
            try:
                if source.get("asset_id") or record.get("kind") != "evaluate_model":
                    pins.enter_context(resolver.lease(source.get("asset_id"), source["kind"]))
                test = record.get("cluster", {}).get("test_windows")
                if test:
                    pins.enter_context(resolver.lease_test_windows(test))
                if record.get("kind") == "evaluate_model" and record["request"].get("model_asset"):
                    pins.enter_context(resolver.lease(record["request"]["model_asset"], "training_result"))
                model = record.get("request", {}).get("pretrained")
                if model and model.startswith("asset:"):
                    pins.enter_context(resolver.lease(model[6:], "training_result"))
            except FileNotFoundError:
                return False
            self.retain_inputs(owner, pins)
            return True

    def restore_inputs(self, resolver, attempts):
        """Pin unfinished owners after cache recovery and before serving cache removal."""
        with self.lock:
            # cache.start() removed the old process's lease tokens. Retrying
            # service startup on this manager must rebuild them as well.
            while self.input_leases:
                _, old = self.input_leases.popitem()
                old.close()
            for job in self.records.values():
                if (job.get("kind") == "evaluate_model" and "cluster" not in job and job["source"].get("asset_id")
                        and job["status"] in ("queued", "running")):
                    self._recover_input_leases(job["id"], resolver)
            for attempt in attempts:
                if attempt["kind"] not in ("train_single", "train_group", "evaluate_model"):
                    continue
                owner = attempt["local_id"]
                record = self.groups.get(owner) or self.records.get(owner)
                if record is None:
                    continue
                cluster = record.get("cluster") or {}
                if any(cluster.get(k) != attempt[k] for k in ("attempt_id", "request_sha256")):
                    continue
                if any(j["status"] in ("queued", "running") for j in record.get("jobs", [record])):
                    self._recover_input_leases(owner, resolver)

    @staticmethod
    def _waiting(job):
        return job["status"] == "queued" or (job["status"] == "running" and any(
            job.get(field, {}).get("state") == "queued" for field in ("evaluation", "test_evaluation")))

    def _dispatch_recovered(self, key):
        job = self.records[key]
        if not self._waiting(job):
            return
        if "cluster" in job or job.get("kind") == "evaluate_model" and job["source"].get("asset_id"):
            owner = job.get("group_id") or key
            resolver = getattr(self.store, "asset_resolver", None)
            if resolver is None:
                self.withheld.add(key)
                return
            if not self._recover_input_leases(owner, resolver):
                error = "복구할 학습 입력 또는 사전학습 모델 사본을 찾을 수 없습니다."
                if "test_evaluation" in job:
                    self._update(key, **self._test_end(key, "failed", error))
                elif "evaluation" in job:
                    self._end_evaluation(key, "failed", error)
                    if self.records[key].get("test_evaluation", {}).get("state") == "queued":
                        self._update(key, **self._test_end(key, "failed", error))
                else:
                    self._update(key, status="failed", error=error)
                return
        self.pool.submit(self._run, key)

    def open_queue(self, *, cluster_ids=None):
        with self.lock:
            if self.pool is not None:
                return
            self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stage9")
            from .heldout_evaluation import resume_imports
            resume_imports(self)
            for job in sorted(self.records.values(), key=self._queue_order):
                if job["status"] == "done" and job.get("test_evaluation", {}).get("state") in ("queued", "running"):
                    self.pool.submit(self._final_test, job["id"])
                if self._waiting(job):
                    owner = job.get("group_id") or job["id"]
                    if cluster_ids is not None and "cluster" in job and owner not in cluster_ids:
                        self.withheld.add(job["id"])
                    else:
                        self._dispatch_recovered(job["id"])

    def resume_cluster(self, local_ids):
        with self.lock:
            for key in sorted(self.withheld, key=lambda k: self._queue_order(self.records[k])):
                job = self.records[key]
                if "cluster" not in job or (job.get("group_id") or key) in local_ids:
                    self.withheld.remove(key)
                    self._dispatch_recovered(key)

    def _update(self, key, **changes):
        with self.lock:
            record = {**self.records[key], **changes}
            final_test = (changes.get("status") == "done" and "result" in record and "cluster" not in record
                          and record.get("kind") != "evaluate_model"
                          and record.get("source", {}).get("test_windows", 0) > 0
                          and "test_evaluation" not in record)
            if final_test:
                record["test_evaluation"] = dict(state="queued", split="TEST")
                if self.pool is not None and not self.closing:
                    self.pool.submit(self._final_test, key)
            if "group_id" not in record:
                write_json(self.folder / key / "job.json", record)
                self.records[key] = record
                inventory_changed(self.store, "training", key)
                return
            group = self.groups[record["group_id"]]
            jobs = []
            for job in group["jobs"]:
                if job["id"] == key:
                    job = record
                elif (job["depends_on"] == key and job["status"] == "queued"
                      and record["status"] in ("cancelled", "failed")):
                    job = dict(job, status=record["status"], error="공통 센서 사전학습이 완료되지 않았습니다.")
                jobs.append(job)
            self._save_group(dict(group, jobs=jobs))

    def _final_test(self, key):
        from .heldout_evaluation import evaluate_run
        with self.lock:
            job = self.records[key]
            if self.closing or job["status"] != "done":
                return
            self._update(key, test_evaluation=dict(state="running", split="TEST"))
        try:
            checked = evaluate_run(self, job["run_id"], job["result"].get("checkpoint_sha256"), automatic=True)
        except Exception as exc:
            checked = dict(state="failed", split="TEST", error=str(exc))
        self._update(key, test_evaluation=checked)

    def _save_group(self, group):
        # 한 파일을 교체해야 묶음 전체가 등록된다. 복구 시에도 같은 작업 순서와 의존 관계를 읽는다.
        write_json(self.group_folder / (group["id"] + ".json"), group)
        self.groups[group["id"]] = group
        changed = []
        if getattr(self.store, "inventory_hook", None) is not None:
            changed = [job["id"] for job in group["jobs"] if self.records.get(job["id"]) != job]
        self.records.update((job["id"], job) for job in group["jobs"])
        inventory_changed(self.store, "training", group["id"])
        for key in changed:
            inventory_changed(self.store, "training", key)

    def create_group(self, payload, *, cluster=None):
        with getattr(self.store, "registration", nullcontext)():
            return self._create_group(payload, cluster=cluster)

    def _create_group(self, payload, *, cluster=None):
        if cluster is None:
            require_web_start(payload)
            payload = with_new_request_gyro(payload)
        multiple = bool(_option_lists(payload))
        if multiple and cluster is not None:
            raise ValueError("원격 학습 요청 하나에는 조합 하나만 지정하세요.")
        entries = expand_group_payload(payload)
        with _source_for_submission(self.store, payload) as (source, _, _):
            plans = [_group_plan(entry, source) for entry in entries]
        with self.lock:
            # 조합·예산·기존 ID 충돌을 모두 확인한 뒤 대기열에 등록한다.
            for group in plans:
                if cluster is not None:
                    if group["id"] in self.records:
                        from .cluster.errors import ClusterError
                        raise ClusterError("local_id_mismatch")
                    group["cluster"] = dict(cluster)
                    for job in group["jobs"]:
                        job["cluster"] = dict(cluster)
                existing = self.groups.get(group["id"])
                if existing:
                    if cluster is not None:
                        self._check_attempt(existing, cluster)
                    if existing["request_sha256"] != group["request_sha256"]:
                        raise CollectionConflictError("이미 저장한 학습 요청 ID의 기법, 설정 또는 입력이 다릅니다.")
                elif self.closing:
                    raise ValueError("서버 종료 중에는 새 학습을 시작할 수 없습니다.")
            for group in plans:
                if group["id"] not in self.groups:
                    self._save_group(group)
                    if self.pool is not None:
                        for job in group["jobs"]:
                            self.pool.submit(self._run, job["id"])
            results = [self.get_group(group["id"]) for group in plans]
            return {"groups": results, "count": len(results)} if multiple else results[0]

    def list_groups(self):
        with self.lock:
            return sorted((_group_summary(g) for g in self.groups.values()), key=lambda g: g["created_at"], reverse=True)

    def get_group(self, key, *, latest_evaluation=True):
        with self.lock:
            group = self._get_group(key)
            return {**_group_summary(group),
                    "jobs": [self.get(j["id"], latest_evaluation=latest_evaluation) for j in group["jobs"]]}

    def _get_group(self, key):
        try:
            return self.groups[key]
        except KeyError:
            raise FileNotFoundError("저장된 학습 묶음을 찾을 수 없습니다.") from None

    def _cancel_changes(self, job):
        if job["status"] not in ("queued", "running"):
            return {}
        if "evaluation" in job or "test_evaluation" in job:
            if self.active and self.active[0] == job["id"] and self.stop_evaluation:
                self.stop_evaluation()
                self.active[1].wait()
            if job.get("cluster", {}).get("test_windows"):
                changes = self._test_end(job["id"], "skipped")
                if "test_evaluation" not in job:
                    changes.update(self._evaluation_marker(job["id"], "skipped"))
                return changes
            return self._evaluation_marker(job["id"], "skipped")
        return {"status": "cancelled"}

    def cancel_group(self, key):
        with self.lock:
            group = self._get_group(key)
            if any(j["status"] == "running" and j.get("test_evaluation", {}).get("state") in ("queued", "running")
                   for j in group["jobs"]):
                group = dict(group, cancelled_during_test_evaluation=True)
            elif any(j["status"] == "running" and j.get("evaluation", {}).get("state") in ("queued", "running")
                   for j in group["jobs"]):
                # Keep the time of the group cancellation distinct from earlier, individually skipped evaluations.
                group = dict(group, cancelled_during_evaluation=True)
            jobs = [dict(job, **self._cancel_changes(job)) for job in group["jobs"]]
            self._save_group(dict(group, jobs=jobs))
            if self.active and self.records[self.active[0]].get("group_id") == key and self.active[1].poll() is None:
                self.active[1].terminate()
            self._release_finished_inputs(key)
            return self.get_group(key)

    def list(self):
        with self.lock:
            return sorted(self.records.values(), key=lambda r: r["created_at"], reverse=True)

    def _evaluation_marker(self, key, state, error=None):
        evaluation = {"state": state}
        if error:
            evaluation["error"] = error
        standalone = self.records[key].get("kind") == "evaluate_model"
        directory = self._evaluation_directory(key)
        try:
            directory.mkdir(exist_ok=True)
            write_json(directory / "result.json", evaluation)
        except OSError:
            # The job record can still preserve the trained model if the evaluation output is unwritable.
            pass
        status = ("failed" if state == "failed" else "cancelled") if standalone else "done"
        return {"status": status, "evaluation": evaluation, **({"error": error} if standalone and error else {})}

    def _end_evaluation(self, key, state, error=None):
        changes = self._evaluation_marker(key, state, error)
        if changes["status"] == "done":
            self._after_selection(key, evaluation=changes["evaluation"])
        else:
            self._update(key, **changes)

    def _evaluation_directory(self, key):
        root = self.folder if self.records[key].get("kind") == "evaluate_model" else self.output
        return root / key / "evaluation"

    def _evaluation_summary(self, key):
        return self._summary_at(self._evaluation_directory(key))

    @staticmethod
    def _summary_at(directory):
        marker = directory / "result.json"
        try:
            result = read_json(marker)
        except (OSError, ValueError):
            return None
        if not isinstance(result, dict):
            return None
        state = result.get("state")
        if state == "complete":
            if not isinstance(result.get("window_ids"), list) or not isinstance(result.get("evaluated_by"), dict):
                return None
            count = len(result["window_ids"])
            return dict(state=state, done=count, total=count, windows=count,
                        split_rms_deg=result.get("split_rms_deg"), mekf_rms_deg=result.get("mekf_rms_deg"),
                        node_id=result["evaluated_by"].get("node_id"),
                        **({"fallback_windows": result["fallback_windows"]} if "fallback_windows" in result else {}))
        if state == "failed":
            return dict(state=state, error=result.get("error") or "평가 프로세스가 정상적으로 끝나지 않았습니다.")
        if state == "skipped":
            return dict(state=state)
        return None

    def _complete_evaluation(self, key, summary):
        job = self.records[key]
        status = "done"
        if job.get("kind") == "evaluate_model":
            if summary["state"] == "complete":
                from . import model_evaluation
                model_evaluation.pinned_model(self, job)
                target = model_evaluation.model_folder(self, job["run_id"]) / "evaluation"
                model_evaluation.preserve_training_evaluation(self, job["run_id"], job["request"])
                model_evaluation.publish_result(self._evaluation_directory(key), target, job["request"])
            else:
                status = "failed" if summary["state"] == "failed" else "cancelled"
        extra = {"error": summary["error"]} if status == "failed" else {}
        if job.get("kind") != "evaluate_model":
            self._after_selection(key, evaluation=summary)
        else:
            self._update(key, status=status, evaluation=summary, **extra)

    def _after_selection(self, key, *, recovering=False, **changes):
        job = self.records[key]
        if not job.get("cluster", {}).get("test_windows"):
            self._update(key, status="done", **changes)
            return
        if recovering:
            checkpoint = changes["result"]["checkpoint_sha256"]
            summary = self._terminal_test(key, checkpoint)
            if summary:
                self._update(key, status="done", test_evaluation=summary, **changes)
                return
        self._update(key, test_evaluation=dict(state="queued", split="TEST", done=0,
                                              total=job["source"]["test_windows"]), **changes)

    def _terminal_test(self, key, checkpoint):
        try:
            summary = read_json(self.output / key / "test-evaluation.json")
        except (OSError, ValueError):
            return None
        if not isinstance(summary, dict) or summary.get("checkpoint_sha256") != checkpoint:
            return None
        if (summary.get("state") == "complete" and summary.get("node_id")
                and isinstance(summary.get("id"), str) and IDENTIFIER.fullmatch(summary["id"])):
            from .cluster.artifacts import TEST_WINDOWS_MANIFEST
            from .heldout_evaluation import _directory
            if (_directory(self.store) / summary["id"] / "identity" / TEST_WINDOWS_MANIFEST).is_file():
                return summary
        if summary.get("state") == "skipped":
            return dict(state="skipped", split="TEST")
        if summary.get("state") == "failed":
            # A child can finish just before the supervisor persists the job record.
            return dict(state="failed", split="TEST", error="TEST 평가를 완료하지 못했습니다.")
        return None

    def _test_end(self, key, state, error=None):
        summary = dict(state=state, split="TEST")
        if error:
            summary["error"] = error
        try:
            digest = self.records[key]["result"]["checkpoint_sha256"]
            write_json(self.output / key / "test-evaluation.json", dict(summary, checkpoint_sha256=digest))
        except (OSError, KeyError):
            pass
        return dict(status="done", test_evaluation=summary)

    def submit_evaluation(self, run_id, **settings):
        from .model_evaluation import submit
        return submit(self, run_id, **settings)

    def _finish(self, key, *, recovering=False, total=0):
        with self.lock:
            if self.records[key]["status"] != "running":
                return
            marker = self.output / key / "web_result.json"
            if marker.is_file():
                result = read_json(marker)
            else:
                result = read_json(self.folder / key / "result.json")
            job = self.records[key]
            filename = "pretrain_selected.pt" if job["request"]["mode"] == "sensor" else "best.pt"
            if not (marker.parent / "config.json").is_file() or not (marker.parent / filename).is_file():
                raise ValueError("학습 완료에 필요한 선택 가중치 또는 설정이 없습니다.")
            if "checkpoint_sha256" in result or "group_id" in job or "cluster" in job:
                digest = sha256_file(marker.parent / filename)
                if result.get("checkpoint_sha256", digest) != digest:
                    raise ValueError("학습 완료 후 선택된 가중치가 변경되었습니다.")
                if "group_id" in job or "cluster" in job:
                    result["checkpoint_sha256"] = digest
            if not marker.is_file() or "group_id" in job or "cluster" in job:
                write_json(marker, result)
            if not job["request"].get("evaluate_valid") or (recovering and "test_evaluation" in job):
                self._after_selection(key, recovering=recovering, result=result)
                return
            evaluation = self._evaluation_summary(key) if recovering else None
            if evaluation is not None:
                self._after_selection(key, recovering=recovering, result=result, evaluation=evaluation)
            else:
                self._update(key, result=result, evaluation=dict(state="queued" if recovering else "running",
                             done=0, total=job.get("evaluation", {}).get("total", total)))

    def get(self, key, *, latest_evaluation=True):
        with self.lock:
            record = dict(self.records[key])
            if latest_evaluation and record["status"] == "done" and record.get("kind") != "evaluate_model":
                latest = self.model_evaluations.get(record.get("run_id"))
                if latest:
                    record.update(evaluation=self.get(latest)["evaluation"], evaluation_job_id=latest)
        if record["status"] == "done" and record.get("kind") != "evaluate_model":
            record["run_settings"] = (record.get("result") or {}).get("run_settings")
            if record["run_settings"] is None and (record.get("source") or {}).get("validation_windows") == 16:
                record["legacy_selection"] = "16창 선택"
        if record["status"] == "running":
            for field in ("evaluation", "test_evaluation"):
                if record.get(field, {}).get("state") != "running":
                    continue
                try:
                    progress = read_json(self.folder / key / (field + "_progress.json"))
                    total = record[field]["total"]
                    if progress["total"] == total and 0 <= progress["done"] <= total:
                        record[field] = dict(record[field], done=progress["done"])
                except (FileNotFoundError, ValueError, TypeError, KeyError):
                    pass
            out = self.output / key
            step = _last_record(out / "pretrain.jsonl")
            training = _last_record(out / "training.jsonl")
            val = _last_record(out / "validation.jsonl")
            record["progress"] = dict(pretrain_step=step.get("step", step.get("validation", {}).get("step")),
                                      round=training.get("round"), val_rms=val.get("mean_rms_deg"))
        if record["status"] == "failed":
            log = self.folder / key / "worker.log"
            if log.is_file():
                record["worker_log"] = str(log.absolute())
        return record

    @staticmethod
    def _check_attempt(record, cluster):
        from .cluster.errors import ClusterError
        prior = record.get("cluster") or {}
        if any(prior.get(k) != cluster[k] for k in ("attempt_id", "request_sha256")):
            raise ClusterError("local_id_mismatch")

    def find_cluster(self, local_id):
        with self.lock:
            if local_id in self.groups:
                return self.get_group(local_id, latest_evaluation=False)
            if local_id in self.records:
                return self.get(local_id, latest_evaluation=False)
            return None

    def training_busy(self):
        with self.lock:
            return bool(self.dispatching or any(key not in self.withheld and job["status"] in ("queued", "running")
                                                for key, job in self.records.items()))

    def queue_predecessor(self, local_id):
        """Identify the other record occupying the single training executor."""
        with self.lock:
            group = self.groups.get(local_id)
            if group:
                if any(job["status"] != "queued" for job in group["jobs"]):
                    return None
            elif self.records.get(local_id, {}).get("status") != "queued":
                return None
            for key in self.dispatching:
                if key != local_id and self.records[key].get("group_id") != local_id:
                    return key
            return None

    def retain_inputs(self, local_id, leases):
        """Transfer prepared leases to their local owner across queue and group-child gaps."""
        with self.lock:
            record = self.groups.get(local_id) or self.records[local_id]
            children = record.get("jobs", [record])
            if (local_id not in self.input_leases and not self.closing and
                    any(j["status"] in ("queued", "running") for j in children)):
                self.input_leases[local_id] = leases.pop_all()

    def _release_finished_inputs(self, local_id):
        if local_id not in self.input_leases or not self.settled(local_id):
            return
        record = self.groups.get(local_id) or self.records[local_id]
        if all(j["status"] not in ("queued", "running") for j in record.get("jobs", [record])):
            self.input_leases.pop(local_id).close()

    def settled(self, local_id):
        with self.lock:
            group = self.groups.get(local_id)
            keys = {job["id"] for job in group["jobs"]} if group else {local_id}
            return not self.dispatching.intersection(keys)

    def cancel_cluster(self, local_id):
        """Report cancellation only after the worker has waited and released all leases."""
        with self.lock:
            record = self.find_cluster(local_id)
            if record is None:
                return True
            if local_id in self.groups:
                keys = {job["id"] for job in record["jobs"]}
                if record["status"] in ("running", "queued"):
                    self.cancel_group(local_id)
            else:
                keys = {local_id}
                if record["status"] in ("running", "queued"):
                    self.cancel(local_id)
            return not self.dispatching.intersection(keys)

    def cancel_queued(self, local_id):
        return self.cancel_cluster(local_id)

    def submit(self, payload, *, job_id=None, cluster=None, pretrained_asset=None):
        with getattr(self.store, "registration", nullcontext)():
            return self._submit(payload, job_id=job_id, cluster=cluster, pretrained_asset=pretrained_asset)

    def _submit(self, payload, *, job_id=None, cluster=None, pretrained_asset=None):
        if cluster is None:
            require_web_start(payload)
            payload = with_new_request_gyro(payload)
        if job_id is not None or cluster is not None:
            if not isinstance(job_id, str) or not IDENTIFIER.fullmatch(job_id):
                raise ValueError("학습 요청 ID는 소문자 16진수 32자리여야 합니다.")
        if cluster is not None:
            with self.lock:
                existing = self.find_cluster(job_id)
                if existing is not None:
                    self._check_attempt(existing, cluster)
                    return existing
        with _source_for_submission(self.store, payload) as (source, _, _):
            params = _settings(payload, source, pretrained_asset=pretrained_asset)
        job = _job(params, source, job_id)
        if cluster is not None:
            job["cluster"] = dict(cluster)
        key = job["id"]
        with self.lock:
            if self.closing:
                raise ValueError("서버 종료 중에는 새 학습을 시작할 수 없습니다.")
            if cluster is None:
                (self.folder / key).mkdir()
                write_json(self.folder / key / "job.json", job)
            else:
                existing = self.find_cluster(key)
                if existing is not None:
                    self._check_attempt(existing, cluster)
                    return existing
                from .jobs import _publish_output
                with TemporaryDirectory(prefix=".submitting-", dir=self.folder) as temp:
                    staged = Path(temp) / key
                    staged.mkdir()
                    write_json(staged / "job.json", job)
                    _publish_output(staged, self.folder / key)
            self.records[key] = job
            inventory_changed(self.store, "training", key)
            if self.pool is not None:
                self.pool.submit(self._run, key)
        return job

    def cancel(self, key):
        with self.lock:
            if self.records[key]["status"] in ("queued", "running"):
                self._update(key, **self._cancel_changes(self.records[key]))
                if self.active and self.active[0] == key and self.active[1].poll() is None:
                    self.active[1].terminate()
            self._release_finished_inputs(self.records[key].get("group_id") or key)
        return self.get(key)

    def close(self):
        with self.lock:
            self.closing = True
            if self.stop_evaluation:
                self.stop_evaluation()
            elif self.active and self.active[1].poll() is None:
                self.active[1].terminate()
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
        with self.lock:
            while self.input_leases:
                _, lease = self.input_leases.popitem()
                lease.close()

    def _prepare_training(self, job, params, source, root, roots, leases):
        key, dependency = job["id"], job.get("depends_on")
        directory, out = self.folder / key, self.output / key
        request = {k: v for k, v in params.items() if k != "evaluate_valid"}
        worker = dict(source=_recorded_source(source), request=request, dataset=str(root), member_roots=roots,
                      output=str(out), result_path=str(directory / "result.json"))
        if job.get("cluster"):
            worker["record_checkpoint_sha256"] = True
        if dependency:
            worker["pretrained_path"] = str(self.output / dependency / "pretrain_selected.pt")
        elif job.get("cluster") and (params.get("pretrained") or "").startswith("asset:"):
            from .stage9_checkpoints import stage9_asset
            asset = leases.enter_context(stage9_asset(self.store, params["pretrained"][6:], params["pretrained_sha256"]))
            worker["pretrained_path"] = str(asset.path)
        elif params.get("pretrained"):
            from .stage9_checkpoints import get_stage9_run
            worker["pretrained_path"] = str(get_stage9_run(params["pretrained"], params["pretrained_sha256"]).path)
        write_json(directory / "worker.json", worker)

    def _train(self, key, params, env):
        directory = self.folder / key
        with (directory / "worker.log").open("wb") as log:
            with self.lock:
                if self.records[key]["status"] == "cancelled":
                    return
                if self.closing:
                    raise ValueError("서버가 종료되었습니다.")
                if getattr(self.store, "resources", None) is not None:
                    self._update(key, status="running", request=params)
                process = subprocess.Popen([sys.executable, "-B", "-m", "stage2_web.stage9_worker", str(directory)],
                                           cwd=PROJECT, env=env, stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=subprocess.STDOUT,
                                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                self.active = key, process
            try:
                code = process.wait()
            except BaseException:
                try:
                    if process.poll() is None:
                        process.terminate()
                finally:
                    process.wait()
                raise
        if code:
            raise WorkerFailure(directory, code)

    def _evaluate(self, job, params, source, root, roots, member_epochs, env, total):
        from .evaluation_process import evaluation_process
        key = job["id"]
        directory, out = self.folder / key, self.output / key
        if job.get("kind") == "evaluate_model":
            from .model_evaluation import model_folder
            out = model_folder(self, job["run_id"])
        model = "pretrain_selected.pt" if params["mode"] == "sensor" else "best.pt"
        resolver = getattr(self.store, "asset_resolver", None)
        agent = getattr(resolver, "agent", None)
        node_id = agent.store.read().get("node_id") if agent is not None else None
        settings = dict(dataset=str(root), member_roots=roots, member_epochs=member_epochs, model=str(out / model),
                        source=_recorded_source(source), run=str(out), output=str(self._evaluation_directory(key)), threads=params["threads"],
                        node_id=node_id)
        with ExitStack() as owned:
            with self.lock:
                if self.closing or self.records[key]["status"] != "running":
                    return
                (directory / "evaluation_progress.json").unlink(missing_ok=True)
                (directory / "evaluation_error.json").unlink(missing_ok=True)
                write_json(directory / "evaluation.json", settings)
                self._update(key, evaluation=dict(state="running", done=0, total=total))
                log = owned.enter_context((directory / "evaluation.log").open("wb"))
                process, stop = owned.enter_context(evaluation_process(
                    [sys.executable, "-B", "-m", "stage2_web.valid_evaluation_worker", str(directory)],
                    cwd=PROJECT, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)))
                self.active, self.stop_evaluation = (key, process), stop
            try:
                code = process.wait()
            finally:
                with self.lock:
                    self.stop_evaluation = None
        with self.lock:
            if self.closing or self.records[key]["status"] != "running":
                return
            summary = self._evaluation_summary(key)
            if summary and (summary["state"] == "failed" or not code):
                self._complete_evaluation(key, summary)
                return
            error = directory / "evaluation_error.json"
            reason = read_json(error).get("error") if error.is_file() else None
            self._end_evaluation(key, "failed", reason or "평가 프로세스가 정상적으로 끝나지 않았습니다.")

    def _node_test(self, key, leases):
        from hashlib import sha256
        from .cluster.artifacts import TEST_WINDOWS_MANIFEST
        from .evaluation_process import evaluation_process
        from .heldout_evaluation import _directory
        with self.lock:
            job = self.records[key]
            if (self.closing or job["status"] != "running"
                    or job.get("test_evaluation", {}).get("state") != "queued"):
                return
        resolver = self.store.asset_resolver
        test_windows = job["cluster"]["test_windows"]
        root, _, _ = leases.enter_context(resolver.lease_test_windows(test_windows))
        wire = resolver._read_manifest(test_windows, resolver.root_for("test_windows"))
        if sha256(wire).hexdigest() != test_windows:
            raise ValueError("TEST 창 자산 manifest의 SHA-256이 학습 작업과 다릅니다.")
        source = dict(job["source"], origin_local_id=job["cluster"]["origin"]["local_id"])
        source_root = None
        if source["kind"] == "collection":
            source_root, _, _ = leases.enter_context(resolver.lease(source["asset_id"], "collection", members=False))
        directory = self.folder / key
        checkpoint = job["result"]["checkpoint_sha256"]
        settings = dict(dataset=str(root), source=source, source_root=str(source_root) if source_root else None,
                        key=key, checkpoint_sha256=checkpoint, run=str(self.output / key), output=str(_directory(self.store)),
                        node_id=resolver.agent.store.read()["node_id"])
        with ExitStack() as owned:
            manifest_path = directory / TEST_WINDOWS_MANIFEST
            owned.callback(manifest_path.unlink, missing_ok=True)
            manifest_path.write_bytes(wire)
            del wire
            with self.lock:
                if self.closing or self.records[key]["status"] != "running":
                    return
                (directory / "test_evaluation_progress.json").unlink(missing_ok=True)
                (directory / "test_evaluation_error.json").unlink(missing_ok=True)
                write_json(directory / "test_evaluation.json", settings)
                self._update(key, test_evaluation=dict(job["test_evaluation"], state="running"))
                process, stop = owned.enter_context(evaluation_process(
                    [sys.executable, "-B", "-m", "stage2_web.test_evaluation_worker", str(directory)],
                    cwd=PROJECT, env=layout_for(self.store).worker_env(), stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)))
                self.active, self.stop_evaluation = (key, process), stop
            try:
                code = process.wait()
            finally:
                with self.lock:
                    self.stop_evaluation = None
        with self.lock:
            if self.closing or self.records[key]["status"] != "running":
                return
            summary = self._terminal_test(key, checkpoint) if not code else None
            if summary and summary["state"] == "complete":
                self._update(key, status="done", test_evaluation=summary)
            else:
                path = directory / "test_evaluation_error.json"
                reason = read_json(path).get("error") if path.is_file() else None
                self._update(key, **self._test_end(key, "failed", reason or "TEST 평가를 완료하지 못했습니다."))

    def _reserve_training(self, leases, key, params):
        resources = getattr(self.store, "resources", None)
        if resources is not None:
            from .cluster.resources import TRAINING_OVERHEAD_MIB
            def cancelled():
                return self.closing or self.records[key]["status"] in ("cancelled", "done")
            leases.enter_context(resources.reserve("training", key, params["threads"],
                params["cache_mib"] + TRAINING_OVERHEAD_MIB, cancelled=cancelled))

    def _run(self, key):
        directory = self.folder / key
        try:
            with self.lock:
                job = self.records[key]
                if self.closing or not self._waiting(job):
                    return
                resume_test = "test_evaluation" in job
                resume = "evaluation" in job or resume_test
                params = job["request"]
                dependency = job.get("depends_on")
                if dependency and not resume:
                    parent = self.records[dependency]
                    if parent["status"] != "done":
                        raise ValueError("공통 센서 사전학습이 완료되지 않았습니다.")
                    params = dict(params, pretrained=parent["run_id"], pretrained_sha256=parent["result"]["checkpoint_sha256"],
                                  pretrain_updates=None)
                resources = getattr(self.store, "resources", None)
                self.dispatching.add(key)
                standalone = job.get("kind") == "evaluate_model"
                if standalone:
                    self._update(key, status="running")
                if resources is None and not resume:
                    self._update(key, status="running", request=params)
            directory.mkdir(exist_ok=True)
            with ExitStack() as leases:
                if resume_test:
                    self._reserve_training(leases, key, params)
                    self._node_test(key, leases)
                    return
                if standalone:
                    from . import model_evaluation
                    selected = model_evaluation.pinned_model(self, job)
                    canonical = model_evaluation.model_folder(self, job["run_id"]) / "evaluation"
                    if not params["force"] and model_evaluation.matches(canonical, params):
                        with self.lock:
                            if not self.closing and self.records[key]["status"] == "running":
                                model_evaluation.copy_result(canonical, self._evaluation_directory(key), params)
                                self._update(key, status="done", evaluation=self._evaluation_summary(key))
                        return
                member_epochs = {}
                extra = {"member_epochs": member_epochs} if params.get("evaluate_valid") else {}
                if standalone:
                    extra["evaluation_fingerprint"] = params["fingerprint"]
                source, root, roots = leases.enter_context(training_source(
                    self.store, params["source_kind"], params["source_id"], stage=directory, **extra))
                changed = (source["fingerprint"] != params["fingerprint"] if standalone
                           else _recorded_source(source) != self.records[key]["source"])
                if changed:
                    raise ValueError("대기 중 학습 데이터가 바뀌었습니다. 원본을 확인하고 다시 시작하세요.")
                if standalone:
                    if (sha256_file(root / "manifest.json"), sha256_file(root / "split_lock.json")) != (
                            selected.manifest_sha256, selected.split_sha256):
                        raise ValueError("평가 입력과 학습 모델의 지문이 다릅니다.")
                    source = selected.training_source
                if not resume:
                    self._prepare_training(job, params, source, root, roots, leases)
                env = layout_for(self.store).worker_env()
                for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                    env[var] = str(params["threads"])
                self._reserve_training(leases, key, params)
                if not resume:
                    self._train(key, params, env)
                    if not params.get("evaluate_valid"):
                        self._finish(key)
                        if job.get("cluster", {}).get("test_windows"):
                            self._node_test(key, leases)
                        return
                try:
                    total = len(read_json(root / "split_lock.json")["valid"])
                except (ValueError, KeyError, OSError):
                    total = 0
                if not resume:
                    self._finish(key, total=total)
                try:
                    self._evaluate(job, params, source, root, roots, member_epochs, env, total)
                except Exception:
                    with self.lock:
                        if self.closing or self.records[key]["status"] != "running":
                            return
                        self._end_evaluation(key, "failed", "평가 입력 또는 결과를 확인할 수 없습니다.")
                if job.get("cluster", {}).get("test_windows"):
                    self._node_test(key, leases)
        except Exception as exc:
            with self.lock:
                if isinstance(exc, WorkerFailure) and exc.cause in IMPORT_CAUSES:
                    self.readiness.unavailable(exc.cause)
                status = self.records[key]["status"]
                if "test_evaluation" in self.records[key]:
                    from .cluster.resources import ReservationCancelled
                    if not self.closing and status == "running" and not isinstance(exc, ReservationCancelled):
                        self._update(key, **self._test_end(key, "failed", "TEST 평가 입력 또는 결과를 확인할 수 없습니다."))
                elif "evaluation" in self.records[key]:
                    from .cluster.resources import ReservationCancelled
                    # RunStore closes the resource ledger just before the training queue.
                    if not self.closing and status == "running" and not isinstance(exc, ReservationCancelled):
                        self._end_evaluation(key, "failed", "평가 입력 또는 결과를 확인할 수 없습니다.")
                        if self.records[key].get("test_evaluation", {}).get("state") == "queued":
                            self._update(key, **self._test_end(key, "failed", "TEST 평가 입력을 확인할 수 없습니다."))
                elif status != "cancelled" and not (self.closing and status == "queued"):
                    detail = _failure_record(exc, "cluster" in self.records[key])
                    self._update(key, status="failed", **detail)
        finally:
            with self.lock:
                self.dispatching.discard(key)
                self.active = None
                self._release_finished_inputs(self.records[key].get("group_id") or key)
