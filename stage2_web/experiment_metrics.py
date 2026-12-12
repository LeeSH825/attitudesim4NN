"""Paired attitude-filter comparisons on the recorded sensor samples of a frozen collection."""

from collections import Counter, defaultdict
from math import isfinite

import numpy as np

from srcs.datasets.collection_split import group_scenarios
from srcs.datasets.windows import profile_filename
from srcs.filters.acquisition import RAW60_SECONDS
from srcs.training.options import (RECORDED_STARTS, START_LABELS, initial_state_record,
                                   recorded_start_description)

from .filter_analysis import analyze_window
from .experiment_rule import RULE_LABEL, rule_eligible
from .filter_options import (DEFAULT_GYRO_SIGMA_RAD_S, DEFAULT_MAG_SIGMA_UT, FILM_CHECKPOINT,
                             filter_options, parse_filter_config)
from .stage9_checkpoints import get_stage9_run


# TEST 실험 비교에 넣는 보정 입력 모델의 자이로 방식.
TEST_GYRO_MODES = ("legacy_uncapped", "brossard")
CI_MIN_GROUPS = 10
CI_RESAMPLES = 2000
STRATIFY_FIELDS = ("spacecraft", "attitude_model", "window_s", "gyro_profile", "mag_profile")


def ci_group_reason(collection, split):
    """Check the saved bootstrap groups against the actual orbit intervals in this evaluation split."""
    groups = {dataset: g["id"] for g in collection["groups"] for dataset in g["dataset_ids"]}
    members = []
    for member in collection["members"]:
        if member["split"] != split or not member["windows"]:
            continue
        group = groups.get(member["id"])
        orbit_keys = []
        tag = member.get("spacecraft")
        if tag:
            orbit_keys.append(f"tag:{tag.casefold()}")
        norad = member.get("satellite_id")
        if norad is not None:
            orbit_keys.append(f"norad:{norad}")
        duration = member.get("duration_s")
        if not (group and orbit_keys and member.get("epoch_utc") and isinstance(duration, (float, int))
                and isfinite(duration) and duration > 0):
            return "위성·UTC 운용 구간 또는 그룹 기록이 없어 이 분할의 그룹 간 중첩을 검증할 수 없습니다."
        # Keep each saved group together, then apply the collection builder's orbit overlap rule.
        members.append({**member, "_origins": [group], "_orbit_keys": orbit_keys})
    try:
        joined, _ = group_scenarios(members, group_overlaps=True)
    except (ValueError, OverflowError, OSError):
        return "UTC 운용 구간 기록을 읽을 수 없어 이 분할의 그룹 간 중첩을 검증할 수 없습니다."
    for cluster in joined:
        if len({groups[dataset] for dataset in cluster["dataset_ids"]}) > 1:
            return "같은 위성의 UTC 운용 구간이 서로 다른 평가 그룹에 걸쳐 겹칩니다."
    return None


def build_matrix(options):
    """Hold learned sensor/gain weights fixed, including when the FiLM branch is bypassed."""
    gyro = options.get("gyro_profile")
    mag = options.get("mag_profile")
    for profile in (gyro, mag):
        if not isinstance(profile, str) or not profile:
            raise ValueError("자이로와 자력계의 입력 프로파일을 각각 선택하세요.")
        profile_filename(profile)
    weights = options.get("weights_set", "600s")
    if weights not in ("600s", "3600s"):
        raise ValueError("600초 또는 3600초 가중치를 선택하세요.")
    selections = {"raw": "보정 없음", "gyro": "Gyro 보정", "mag": "Mag 보정", "both": "양 센서 보정"}
    matrix = []
    for initial in ("direct", "raw60", "calibrated60"):
        for baseline, name in (("mekf", "MEKF"), ("split_kalmannet", "Split-KalmanNet")):
            for mode, correction in selections.items():
                if initial == "calibrated60" and mode == "raw":
                    continue
                config = {
                    "initial": initial, "baseline": baseline, "film": False,
                    "gyro_profile": gyro, "mag_profile": mag,
                    "gyro_model": FILM_CHECKPOINT if mode in ("gyro", "both") else "none",
                    "mag_model": FILM_CHECKPOINT if mode in ("mag", "both") else "none",
                    "gyro_weights_set": weights, "mag_weights_set": weights,
                }
                if baseline == "split_kalmannet":
                    config.update(split_gain="checkpoint", split_profile=gyro,
                                  split_weights_set=weights, split_model=FILM_CHECKPOINT)
                prefix = f"{baseline}-{initial}-{mode}"
                label = f"{name} · {initial} · {correction}"
                matrix.append({"id": prefix, "label": label, "config": config})
                if baseline == "split_kalmannet" and mode == "both":
                    matrix.append({"id": prefix + "-film", "label": label + " · FiLM",
                                   "config": {**config, "film": True}})
    return matrix


def _group_runs(group):
    runs = []
    for job in group["jobs"]:
        if job["method"] not in group["methods"]:
            continue
        digest = job.get("result", {}).get("checkpoint_sha256")
        if job["status"] != "done" or not digest:
            raise ValueError(f"{job['name']}의 학습이 완료되면 이 묶음을 비교할 수 있습니다.")
        runs.append(get_stage9_run(job["run_id"], digest).public())
    return runs


def describe_recorded_condition(condition, uses_covariance):
    """행 이름과 평가 기록에 실제 요청한 시작 상태를 같은 단위로 표시한다."""
    config = condition["config"]
    start = config.get("initial")
    if start in RECORDED_STARTS:
        state = config.get("initial_state")
        condition.update(initial_state_record(start, state, uses_covariance=uses_covariance))
        condition["config"] = {**config, "initial_state": condition["initial_state"]}
        description = recorded_start_description(start, state, uses_covariance=uses_covariance)
        if not condition["label"].endswith(description):
            condition["label"] += " · " + description
    return condition


def condition_scale_description(condition):
    from srcs.training.options import scale_description

    config = condition.get("config", {})
    run = condition.get("stage9", {})
    options = {**run.get("options", {}), **config}
    if run:
        cnn = (run.get("kind") == "sensor" or run.get("sensor_nn")) and options.get("gyro_nn") != "affine"
        gain = run.get("kind") == "split"
    else:
        cnn = config.get("gyro_model", "none") != "none" or config.get("method") == "sensor_nn_mekf"
        gain = config.get("baseline") == "split_kalmannet"
    return scale_description(options, uses_cnn=bool(cnn), uses_gain=gain)


def matrix_response(options, *, training_group=None, rule_plans=None):
    """선택한 센서 입력에서 비교할 학습 체크포인트와 초기화 조합을 덧붙인다."""
    conditions = build_matrix(options)
    test = options.get("split") == "TEST"
    if test:
        conditions = [c for c in conditions if c["id"] in ("mekf-direct-raw", "mekf-raw60-raw")]
    mode = options.get("sigma_mode")
    if mode is not None and mode not in ("common", "bundle"):
        raise ValueError("필터 잡음에 공통값 또는 묶음 값을 선택하세요.")
    comparison_sigmas = {} if mode == "bundle" else {
        "gyro_sigma_rad_s": DEFAULT_GYRO_SIGMA_RAD_S, "mag_sigma_uT": DEFAULT_MAG_SIGMA_UT}
    if mode == "common" and not test:
        for condition in conditions:
            condition["config"].update(comparison_sigmas)
    if training_group is not None:
        conditions = [c for c in conditions if c["id"] == "mekf-raw60-raw"]
        runs, warnings = _group_runs(training_group), []
    elif options.get("include_stage9") == "true":
        catalog = filter_options()
        runs, warnings = catalog["stage9_runs"], catalog["stage9_warnings"]
    else:
        return {"conditions": conditions}
    reasons = {}
    pending = False
    for run in runs:
        trained = run.get("options", {})
        if test:
            if run.get("features") or run.get("joint"):
                continue
            if run.get("sensor_nn") and (trained.get("gyro_nn") not in TEST_GYRO_MODES or trained.get("mag_nn", "legacy") != "legacy"):
                continue
            if trained.get("mag_gate", "none") != "none" and (
                    trained["mag_gate"] not in ("log_linear", "mlp") or trained.get("mag_gate_training") != "frozen"):
                continue
        start_digest = run.get("start_gate_sha256")
        run = {key: value for key, value in run.items() if key != "start_gate_sha256"}
        config = {"stage9_run": run["id"], "stage9_sha256": run["checkpoint_sha256"],
                  "gyro_profile": options["gyro_profile"], "mag_profile": options["mag_profile"],
                  **comparison_sigmas}
        trained = run.get("options", {})
        start = trained.get("start", "raw60")
        for initial in ("direct", "raw60", "calibrated60"):
            if initial == "calibrated60" and not run["sensor_nn"]:
                continue
            # 모든 조건이 같은 비교 잡음을 쓴다. 초기화 방식이 달라도 필터 잡음은 바꾸지 않는다.
            conditions.append({"id": f"stage9-{initial}-{run['id']}",
                               "label": f"{run['label']} · 학습 {run['profile']} · {initial}",
                               "config": {"initial": initial, **config}, "stage9": run})
        if start in RECORDED_STARTS:
            # 같은 체크포인트와 수치로 공칭 자세의 주 결과와 SCA 첫 값의 참고 행을 짝짓는다.
            for initial in RECORDED_STARTS:
                condition = {"id": f"stage9-{initial}-{run['id']}", "stage9": run,
                             "label": f"{run['label']} · 학습 {run['profile']}",
                             "config": {**config, "initial": initial, "initial_state": trained.get("initial_state")}}
                conditions.append(describe_recorded_condition(condition, run["kind"] != "split"))
                if test and not any(c["config"].get("baseline") == "mekf" and c["config"]["initial"] == initial
                                    and c["config"].get("initial_state") == trained.get("initial_state") for c in conditions):
                    raw = {"id": f"mekf-{initial}-raw-{run['id']}", "label": "원시 입력 MEKF",
                           "config": {"initial": initial, "baseline": "mekf", "initial_state": trained["initial_state"],
                                      "gyro_profile": options["gyro_profile"], "mag_profile": options["mag_profile"]}}
                    conditions.append(describe_recorded_condition(raw, True))
        if start_digest and run["kind"] == "split" and run["sensor_nn"] and not run["joint"]:
            conditions.append({"id": f"stage9-trusted60-{run['id']}", "stage9": run,
                               "label": f"{run['label']} · 평가 믿을 초 60개 시작",
                               "config": {**config, "initial": "trusted60", "start_gate_sha256": start_digest}})
        if test or rule_plans is None or not rule_eligible(run):
            continue
        if options.get("include_rule_gate") == "false":
            pending = True
            continue
        try:
            settings = rule_plans.settings(get_stage9_run(run["id"], run["checkpoint_sha256"]))
        except ValueError as exc:
            reasons[run["id"]] = str(exc)
            continue
        rule = {"id": f"rule-{start}-{run['id']}", "stage9": run,
                "label": f"{run['label']} · {RULE_LABEL}", "config": {**config, "initial": start, "rule_gate": settings}}
        if start in RECORDED_STARTS:
            rule["config"]["initial_state"] = trained["initial_state"]
            describe_recorded_condition(rule, False)
        else:
            rule["label"] += f" · 평가 {START_LABELS[start]}"
        if start == "trusted60":
            rule["config"]["start_gate_sha256"] = start_digest
        conditions.append(rule)
    return {"conditions": conditions, "stage9_profiles": sorted({run["profile"] for run in runs}),
            **({"rule_gate_pending": True} if pending else {}),
            **({"rule_gate_reasons": reasons} if reasons else {}),
            "stage9_warnings": warnings,
            "comparison_sigmas": {"gyro_rad_s": DEFAULT_GYRO_SIGMA_RAD_S,
                                  "mag_uT": DEFAULT_MAG_SIGMA_UT} if comparison_sigmas else None}


def _rms(errors):
    return float(np.sqrt(np.mean(np.square(errors)))) if errors.size else None


def evaluate_window(window_dir, manifest, config, common_start_s, *, prepared=None):
    """Score at native cadence and return NumPy traces for optional stored-window inspection."""
    config = parse_filter_config(config, manifest["window_s"], manifest=manifest)
    native_start = config.tracking_start_s
    if not isfinite(common_start_s) or common_start_s < native_start:
        raise ValueError("공통 추적 구간은 모든 필터의 초기화가 끝난 후에 시작해야 합니다.")
    series = analyze_window(window_dir, manifest, config=config, attitude_only=True, prepared=prepared)
    times, errors = series["time_s"], series["attitude_error_deg"]
    trusted = config.initial == "trusted60"
    if trusted:
        native_start = series.pop("tracking_start_s")
        start_info = dict(tracking_start_s=native_start, fallback_all=series.pop("fallback_all"),
                          trusted_count=series.pop("trusted_count"))
        if native_start > common_start_s:
            raise ValueError("공통 시작 시각은 창별 추적 시작 이후여야 합니다.")
    mag_hz = int(manifest.get("mag_rate_hz", 1))
    native_index = int(native_start * mag_hz)
    values = (x[native_index:] if trusted and k in ("q_est_wxyz", "attitude_error_deg") else x
              for k, x in series.items())
    if not all(np.isfinite(x).all() for x in values):
        raise ValueError("창의 자세 추정 또는 오차에 유한하지 않은 값이 있습니다.")
    if manifest.get("schema") == "bee-profile-data-v2" or "gyro_nominal_hz" in manifest:
        if prepared is not None:
            reference_times = prepared.inputs(window_dir, config)["mag_t_s"]
        else:
            with np.load(window_dir / "field_reference.npz", allow_pickle=False) as field:
                reference_times = field["time_s"]
        if not np.array_equal(times, reference_times):
            raise ValueError("기준장과 자세 추정의 자력계 관측 시각이 일치하지 않습니다.")
    elif not np.allclose(times, np.arange(1, len(times) + 1), rtol=0, atol=1e-8):
        raise ValueError("참값과 자세 추정의 1 Hz 시간축이 일치하지 않습니다.")
    # 시작 규칙의 길이는 창 안의 자력계 표본 수다.
    seconds = np.arange(1, len(times) + 1)
    common = errors[seconds > common_start_s * mag_hz]
    native = errors[seconds > native_index]
    metrics = {
        "common_samples": int(common.size), "common_rmse_deg": _rms(common),
        "window_rmse_deg": _rms(native) if trusted else _rms(errors),
        "common_p95_deg": float(np.percentile(common, 95)) if common.size else None,
        "common_max_deg": float(np.max(common)) if common.size else None,
        "error_at_60_deg": float(errors[RAW60_SECONDS * mag_hz - 1])
                           if not trusted and len(errors) >= RAW60_SECONDS * mag_hz else None,
        "final_error_deg": None if trusted and not native.size else float(errors[-1]),
        "native_samples": int(native.size), "native_rmse_deg": _rms(native),
        **(start_info if trusted else {}),
    }
    return metrics, series


def _mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def _cluster_interval(scenarios):
    # The estimand weights scenarios equally. A resampled group carries all its scenarios.
    grouped = defaultdict(list)
    for scenario in scenarios:
        grouped[scenario["group_id"]].append(scenario["delta_deg"])
    n = len(grouped)
    if n < CI_MIN_GROUPS:
        return None
    groups = [grouped[key] for key in sorted(grouped)]
    sums = np.array([sum(g) for g in groups])
    counts = np.array([len(g) for g in groups])
    draws = np.empty(CI_RESAMPLES)
    rng = np.random.default_rng(42)
    step = max(1, min(CI_RESAMPLES, 100_000 // n))
    for start in range(0, CI_RESAMPLES, step):
        stop = min(start + step, CI_RESAMPLES)
        indices = rng.integers(n, size=(stop - start, n))
        draws[start:stop] = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)
    return np.percentile(draws, (2.5, 97.5)).tolist()


def _scenario_scores(pairs, condition_id):
    grouped = defaultdict(list)
    for candidate, reference in pairs:
        grouped[(candidate["scenario_id"], candidate["group_id"])].append((candidate, reference))
    scores = []
    for (scenario, group), windows in grouped.items():
        rmse = [a["metrics"]["common_rmse_deg"] for a, _ in windows]
        deltas = [a["metrics"]["common_rmse_deg"] - b["metrics"]["common_rmse_deg"] for a, b in windows]
        scores.append({
            "condition_id": condition_id, "scenario_id": scenario, "group_id": group, "windows": len(windows),
            "rmse_deg": _mean(rmse), "delta_deg": _mean(deltas),
            "window_rmse_deg": _mean(a["metrics"].get("window_rmse_deg") for a, _ in windows),
            "p95_deg": _mean(a["metrics"]["common_p95_deg"] for a, _ in windows),
            "error_at_60_deg": _mean(a["metrics"]["error_at_60_deg"] for a, _ in windows),
            "final_deg": _mean(a["metrics"]["final_error_deg"] for a, _ in windows),
        })
    return scores


def summarize(rows, conditions, reference_id, *, ci_unavailable_reason=None):
    """Compare every condition on one common set of completed, scoreable dataset/window pairs."""
    by_condition = {c["id"]: {} for c in conditions}
    if reference_id not in by_condition:
        raise ValueError("실험에 포함된 기준 조건을 선택하세요.")
    attempts = defaultdict(Counter)
    for row in rows:
        cid = row["condition_id"]
        if cid not in by_condition:
            continue
        attempts[cid][row["status"]] += 1
        if row["status"] == "done":
            if row["metrics"].get("fallback_all"):
                attempts[cid]["fallback_all"] += 1
            if row["metrics"]["common_rmse_deg"] is None:
                attempts[cid]["no_tracking"] += 1
            else:
                key = (row["dataset_id"], row["window_id"])
                by_condition[cid][key] = row
    matched = sorted(set.intersection(*(set(completed) for completed in by_condition.values())))
    reference = by_condition[reference_id]
    summary, scenarios, strata = [], [], []
    for condition in conditions:
        cid = condition["id"]
        results = by_condition[cid]
        pairs = [(results[key], reference[key]) for key in matched]
        scores = _scenario_scores(pairs, cid)
        scenarios.extend(scores)
        counts = attempts[cid]
        entry = {
            **({"fallback_windows": counts["fallback_all"]} if condition.get("config", {}).get("initial") == "trusted60" else {}),
            "condition_id": cid, "label": condition["label"],
            "attempted": counts["done"] + counts["failed"], "successful": counts["done"],
            "failed": counts["failed"], "no_tracking": counts["no_tracking"],
            "common_windows": len(pairs), "scenario_count": len(scores),
            "group_count": len({s["group_id"] for s in scores}),
            "improved_fraction": _mean(s["delta_deg"] < 0 for s in scores),
            "ci95_deg": None if ci_unavailable_reason else _cluster_interval(scores),
        }
        for metric in ("rmse_deg", "window_rmse_deg", "delta_deg", "p95_deg", "error_at_60_deg", "final_deg"):
            entry[metric] = _mean(s[metric] for s in scores)
        summary.append(entry)
        for field in STRATIFY_FIELDS:
            grouped = defaultdict(list)
            for pair in pairs:
                grouped[pair[0].get(field)].append(pair)
            for value, subset in grouped.items():
                local_scores = scores if len(subset) == len(pairs) else _scenario_scores(subset, cid)
                strata.append({
                    "condition_id": cid, "field": field, "value": value, "windows": len(subset),
                    "scenarios": len(local_scores), "rmse_deg": _mean(s["rmse_deg"] for s in local_scores),
                    "delta_deg": _mean(s["delta_deg"] for s in local_scores),
                })
    return {"reference_id": reference_id, "common_windows": len(matched), "summary": summary,
            "scenarios": scenarios, "strata": strata, "ci_min_groups": CI_MIN_GROUPS, "ci_resamples": CI_RESAMPLES,
            "ci_unavailable_reason": ci_unavailable_reason}
