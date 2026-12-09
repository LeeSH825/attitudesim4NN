"""초별 평가 파일에서 시작 시각별로 짝지은 비교표를 만든다."""

import argparse
from collections import defaultdict
import json
import re
from pathlib import Path

import numpy as np

from checks.compare_options_segments import SEGMENTS, current_bounds, partner_ids, roll_lanes, segment_bounds, selection_digest
from srcs.datasets.collection_split import fingerprint
from srcs.datasets.metadata import sha256_file, write_json
from srcs.training.options import (FEATURE_FIELDS, RECORDED_STARTS, START_LABELS, initial_state_record, recorded_scales,
                                   recorded_start_description, resolve_options, validate_feature_options)


METRICS = {
    "gyro_integral_1s_deg": "자이로 1초 적분 RMS (°)", "gyro_integral_10s_deg": "자이로 10초 적분 RMS (°)",
    "gyro_integral_60s_deg": "자이로 60초 적분 RMS (°)", "gyro_error_norm": "평균 자이로 오차 벡터 크기 (°/s)",
    "gyro_error_along": "참 각속도 방향의 평균 자이로 오차 (°/s)", "cap_fraction": "자이로 상한 사용 비율",
    "mag_angle_deg": "자기장 방향 RMS (°)", "mag_size_rms": "자기장 크기 오차 RMS (µT)",
    "mag_size_mean": "자기장 크기 오차 평균 (µT)", "mekf_err_deg": "MEKF 자세 RMS (°)",
    "split_err_deg": "Split 자세 RMS (°)",
}
RAW = "원시 센서"
CENTER = "TRAIN 평균 자세"


def _condition(options, features):
    opts = resolve_options(options, features=bool(features))
    fields = ["특징 없음"] if features is False else []
    for key in ("gyro_nn", "mag_nn"):
        if features is None or opts[key] != "legacy":
            fields.append(f"{key}={opts[key]}")
    if "gyro_cnn_scale_deg_s" in opts:
        axes = " / ".join(str(float(value)) for value in opts["gyro_cnn_scale_deg_s"])
        fields.append(f"자이로 CNN 출력 크기 {axes} °/s")
    if "attitude_scale_deg" in opts:
        fields.append(f"자세 단위 D {float(opts['attitude_scale_deg'])}°")
    if opts["start"] in RECORDED_STARTS:
        fields.append(recorded_start_description(opts["start"], opts["initial_state"], uses_covariance=features is None))
    elif opts["start"] != "raw60":
        fields.append("start=" + opts["start"])
    if opts.get("mag_disturbance_loss") == "exclude":
        fields.append("mag_disturbance_loss=exclude")
    if features:
        fields.append("feature_sources=" + "+".join(opts["feature_sources"]))
        if opts["feature_control"] != "none":
            fields.append("feature_control=" + opts["feature_control"])
        if opts["feature_norm"] != "legacy":
            fields.append("feature_norm=" + opts["feature_norm"])
        if opts["injection"] != "film":
            fields.append("injection=" + opts["injection"])
    return ", ".join(fields)


def _run_condition(run):
    mode = run["method"]
    features = None if mode in ("sensor", "baseline") else "+" in mode
    return _condition(run["options"], features)


def _reference(value):
    if value and value.lstrip().startswith("{"):
        try:
            fields = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError("기준 조건에 올바른 JSON 객체를 입력하세요.") from exc
        if "seed" in fields or ("features" in fields and type(fields["features"]) is not bool):
            raise ValueError("기준 조건에서 시드는 제외하고 특징 사용 여부는 참 또는 거짓으로 지정하세요.")
        validate_feature_options({k: v for k, v in fields.items() if k != "features"},
                                 features=fields.get("features", True))
        return fields
    fields = {}
    for item in re.split(r",(?=\s*\w+\s*=)", value) if value else ():
        key, field = (v.strip() for v in item.split("=", 1))
        if key == "seed" or key in fields:
            raise ValueError("기준 조건에는 시드를 제외한 서로 다른 옵션을 지정하세요.")
        if key == "features":
            if field.lower() not in ("true", "false"):
                raise ValueError("기준 조건의 features는 true 또는 false여야 합니다.")
            fields[key] = field.lower() == "true"
        elif key in ("gyro_cnn_scale_deg_s", "attitude_scale_deg"):
            try:
                fields[key] = json.loads(field)
            except json.JSONDecodeError as exc:
                raise ValueError("기준 조건의 자이로 CNN 출력 크기는 세 수의 배열, 자세 단위 D는 수로 입력하세요.") from exc
        elif key == "feature_sources":
            fields[key] = field.split("+") if field else []
        else:
            fields[key] = field
    opts = {k: v for k, v in fields.items() if k != "features"}
    validate_feature_options(opts, features=fields.get("features", True))
    return fields


def _reference_name(reference, method, series):
    opts = {k: v for k, v in reference.items() if k != "features"}
    if method in ("baseline", "sensor"):
        return _condition(opts, None)
    if "features" in reference:
        return _condition(opts, reference["features"])
    if any(k in FEATURE_FIELDS for k in opts):
        return _condition(opts, True)
    disabled = _condition(opts, False)
    return disabled if disabled in series else _condition(opts, True)


def _average(values):
    return float(np.mean(values))


def _rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def _window_values(sensor, attitude, i, mask, segment):
    values = {}
    for name in ("split_err_deg", "mekf_err_deg", "train_mean_err_deg"):
        if name in attitude and (name != "train_mean_err_deg" or segment == "no_contact"):
            values[name] = _rms(attitude[name][i, mask])
    if sensor is None:
        return values
    bias = sensor["gyro_error_deg_s"][i, mask].mean(axis=0)
    rate = sensor["gyro_truth_deg_s"][i, mask].mean(axis=0)
    values["gyro_error_norm"] = float(np.linalg.norm(bias))
    if np.linalg.norm(rate) >= 0.01:
        values["gyro_error_along"] = float(bias @ rate / np.linalg.norm(rate))
    for duration in (1, 10, 60):
        key = f"gyro_integral_{duration}s_deg"
        observed = sensor[key][i, mask]
        observed = observed[np.isfinite(observed)]
        if observed.size:
            values[key] = _rms(observed)
    cap = sensor["cap_fraction"][i, mask]
    if np.isfinite(cap).all():
        values["cap_fraction"] = _average(cap)
    values["mag_angle_deg"] = _rms(sensor["mag_angle_deg"][i, mask])
    size = sensor["mag_size_uT"][i, mask]
    values.update(mag_size_rms=_rms(size), mag_size_mean=_average(size))
    return values


def _read_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


def _epochs(folder, record):
    input_dir = folder.parent / record["input"]
    bounds = json.loads((input_dir / "segments.json").read_bytes())
    metadata = {row["window_id"]: row for row in json.loads((input_dir / "windows.json").read_bytes())}
    files = ["attitude.npz"]
    if not record["method"].startswith("raw"):
        files.append("sensor.npz")
    if set(record["output_sha256"]) != set(files):
        raise ValueError("완료 표식의 초별 평가 파일 목록이 올바르지 않습니다.")
    for name in files:
        if sha256_file(folder / name) != record["output_sha256"][name]:
            raise ValueError(f"저장된 평가 파일 {name}의 SHA-256이 완료 표식과 다릅니다.")
    attitude = _read_npz(folder / "attitude.npz")
    sensor = _read_npz(folder / "sensor.npz") if "sensor.npz" in record["output_sha256"] else None
    ids = attitude["window_ids"].tolist()
    if ids != record["window_ids"] or (sensor and not all(np.array_equal(sensor[k], attitude[k])
                                                         for k in ("window_ids", "dataset_ids", "epochs"))):
        raise ValueError("저장된 평가 파일의 창 목록이 다릅니다.")
    primary = "err_deg" if "err_deg" in attitude else "split_err_deg" if "split_err_deg" in attitude else "mekf_err_deg"
    width = attitude[primary].shape[1]
    selected = [current_bounds(bounds[str(i)]) for i in ids]
    legacy = [{("sun" if k == "no_contact" else k): v for k, v in b.items()} for b in selected]
    if (record["segments_sha256"] not in (fingerprint(selected), fingerprint(legacy))
            or any(b != segment_bounds(metadata[i], width) for i, b in zip(ids, selected))):
        raise ValueError("구간 경계가 평가 당시 기록과 다릅니다.")
    if record["options"].get("feature_control") == "batch_roll":
        partners = record["partner_window_ids"]
        if attitude["partner_window_ids"].tolist() != partners or partners != partner_ids(ids, roll_lanes(ids, metadata)):
            raise ValueError("대조군 특징의 짝 창 기록이 다릅니다.")
    source = dict(kind=record["source_kind"], fingerprint=record["fingerprint"])
    if (selection_digest(ids, metadata, source) != record["selection_sha256"]
            or attitude["epochs"].tolist() != [metadata[i]["epoch_utc"] for i in ids]
            or attitude["dataset_ids"].tolist() != [metadata[i]["dataset_id"] for i in ids]):
        raise ValueError("자료의 VALID 창 목록이 평가 당시 기록과 다릅니다.")
    times = np.arange(1, width + 1)
    windows = defaultdict(lambda: defaultdict(list))
    contact_epochs = set()
    excluded = 0
    for i, window_id in enumerate(ids):
        row = metadata[window_id]
        epoch = str(attitude["epochs"][i])
        if len(row["intervals_s"]) > 1:
            excluded += 1
            continue
        if row["intervals_s"]:
            contact_epochs.add(epoch)
        for seg, (lo, hi) in selected[i].items():
            mask = (times >= lo) & (times < hi)
            if mask.any():
                for metric, value in _window_values(sensor, attitude, i, mask, seg).items():
                    windows[(metric, seg)][epoch].append(value)
    return ({key: {t: _average(v) for t, v in entries.items()} for key, entries in windows.items()},
            sorted(contact_epochs), excluded, fingerprint(selected))


def _bootstrap(differences):
    rng = np.random.default_rng(20261202)
    samples = rng.choice(np.asarray(differences), size=(2000, len(differences)), replace=True).mean(axis=1)
    return np.percentile(samples, (2.5, 97.5)).tolist()


def _epoch_means(by_seed):
    if not by_seed:
        return {}
    common = set.intersection(*(set(points) for points in by_seed.values()))
    return {t: _average([points[t] for points in by_seed.values()]) for t in sorted(common)}


def summarize(by_seed, reference, *, baseline=False):
    """시각별로 시드를 평균하고 공통 시각 차이의 백분위 구간을 구한다."""
    baseline_values = by_seed.get("baseline", {})
    if baseline and reference:
        by_seed = {s: baseline_values for s in reference}
    common_seeds = sorted(by_seed.keys() & reference.keys())
    shared = {s: by_seed[s] for s in common_seeds}
    included = shared if reference else by_seed
    epochs = _epoch_means(included)
    per_seed = {str(s): _average(list(v.values())) for s, v in included.items() if v}
    cell = dict(mean=_average(list(epochs.values())) if epochs else None, n_epochs=len(epochs),
                epoch_values=epochs, per_seed=per_seed, common_seeds=common_seeds,
                delta=None, ci95=None, n_paired_epochs=0, seed_deltas={}, seed_delta_sd=None)
    if not common_seeds:
        return cell
    ref = _epoch_means({s: reference[s] for s in common_seeds})
    paired = sorted(epochs.keys() & ref.keys())
    if not paired:
        return cell
    delta = [epochs[t] - ref[t] for t in paired]
    seed_deltas = {str(s): _average([by_seed[s][t] - reference[s][t] for t in paired]) for s in common_seeds}
    cell.update(delta=_average(delta), ci95=_bootstrap(delta), n_paired_epochs=len(paired),
                seed_deltas=seed_deltas, seed_delta_sd=(float(np.std(list(seed_deltas.values()), ddof=1))
                                                       if len(seed_deltas) > 1 else None))
    return cell


def _profile_table(group, baseline, method, reference):
    series = defaultdict(dict)
    conditions = {}
    for run in group:
        options = run["options"]
        condition = _run_condition(run)
        series[condition][options["seed"]] = run["values"]
        start = options.get("start", "raw60")
        conditions[condition] = dict(start=start, start_label=START_LABELS[start],
                                     gyro_nn=options.get("gyro_nn", "legacy"), **recorded_scales(options),
                                     **initial_state_record(start, options.get("initial_state"),
                                                            uses_covariance=method in ("sensor", "baseline")))
    reference_name = _reference_name(reference, method, series)
    ref = series.get(reference_name, {})
    methods = set(metric for run in group for metric, _ in run["values"])
    if baseline and not group:
        methods = {metric for metric, _ in baseline["values"]}
    if any("sensor.npz" in r["output_sha256"] for r in group) or (baseline and not group):
        methods.update(k for k in METRICS if k not in ("mekf_err_deg", "split_err_deg"))
    tables = {}
    notes = []
    for run in group:
        if run.get("agreement_skip_reason"):
            pairs = ", ".join(f"{i}←{j}" for i, j in zip(run["window_ids"], run["partner_window_ids"]))
            notes.append(f"{_run_condition(run)} (시드 {run['options']['seed']}) · 웹 경로 일치 확인 해당 없음. "
                         f"{run['agreement_skip_reason']} 특징을 받은 창←준 창 {pairs}.")
    contacts = sorted(set().union(*(set(r["contacts"]) for r in [*group, *([baseline] if baseline else [])])))
    for name, by_seed in series.items():
        if set(ref) != set(by_seed):
            notes.append(f"{name}의 시드 {sorted(by_seed)}, 기준 시드 {sorted(ref)}, 공통 시드 {sorted(ref.keys() & by_seed.keys())}.")
    if group and not ref:
        notes.append("기준 조건의 완료된 평가가 없어 조건 간 차이는 비워 두었습니다.")
    for metric in METRICS:
        if metric not in methods:
            continue
        rows = {}
        for condition, measure in series.items():
            rows[condition] = {}
            for seg in SEGMENTS:
                by_seed = {s: data.get((metric, seg), {}) for s, data in measure.items()}
                ref_seed = {s: data.get((metric, seg), {}) for s, data in ref.items()}
                rows[condition][seg] = summarize(by_seed, ref_seed)
        if baseline:
            aliases = {RAW: "mekf_err_deg" if metric == "split_err_deg" else metric}
            if metric in ("mekf_err_deg", "split_err_deg"):
                aliases = {"원시 입력 MEKF": "mekf_err_deg", CENTER: "train_mean_err_deg"}
            for label, source_metric in aliases.items():
                if label == CENTER:
                    conditions[label] = dict(start=None, start_label="해당 없음", gyro_nn=None)
                else:
                    conditions[label] = dict(start="raw60", start_label=START_LABELS["raw60"], gyro_nn=None)
                rows[label] = {}
                for seg in SEGMENTS:
                    points = baseline["values"].get((source_metric, seg), {})
                    ref_seed = {s: data.get((metric, seg), {}) for s, data in ref.items()}
                    rows[label][seg] = summarize({"baseline": points}, ref_seed, baseline=True)
        tables[metric] = rows
    return dict(method=method, reference=reference_name, conditions=conditions, tables=tables,
                notes=notes, contact_epochs=contacts)


def make_report(eval_root, reference):
    if isinstance(reference, str):
        reference = _reference(reference)
    report = dict(reference=reference, groups=[], omitted=[])
    cohorts = defaultdict(list)
    for folder in sorted(Path(eval_root).iterdir()):
        if not folder.is_dir() or folder.name == "sources":
            continue
        marker = folder / "result.json"
        if not marker.is_file():
            if (folder / "attitude.npz").exists() or (folder / "sensor.npz").exists():
                report["omitted"].append(dict(run=folder.name, reason="완료 표식 없음"))
            continue
        try:
            record = json.loads(marker.read_bytes())
            if record.get("state") != "complete":
                raise ValueError(record.get("error", record.get("state", "미완료")))
            values, contacts, excluded, segment_hash = _epochs(folder, record)
            group_key = tuple(record[k] for k in ("profile", "fingerprint", "manifest_sha256", "split_sha256",
                                                  "selection_sha256")) + (segment_hash,)
            cohorts[group_key].append(dict(record, folder=folder.name, values=values, contacts=contacts,
                                           excluded=excluded))
        except (OSError, ValueError, KeyError) as exc:
            report["omitted"].append(dict(run=folder.name, reason=str(exc)))
    for group_key, cohort in sorted(cohorts.items()):
        unique = defaultdict(list)
        for run in cohort:
            unique[(run["method"].partition("+")[0], _run_condition(run), run["options"].get("seed"))].append(run)
        methods = defaultdict(list)
        baseline = None
        for (method, _, _), runs in unique.items():
            if len(set(r["checkpoint_sha256"] for r in runs)) > 1:
                for r in runs:
                    report["omitted"].append(dict(run=r["folder"], reason="같은 방법·옵션·시드에 서로 다른 체크포인트"))
                continue
            if method == "baseline":
                baseline = runs[0]
            else:
                methods[method].append(runs[0])
        for method in sorted(methods or {"baseline": []}):
            if not methods.get(method) and baseline is None:
                continue
            table = _profile_table(methods.get(method, []), baseline, method, reference)
            report["groups"].append(dict(profile=group_key[0], fingerprint=group_key[1],
                                         manifest_sha256=group_key[2], split_sha256=group_key[3],
                                         selection_sha256=group_key[4], segments_sha256=group_key[5],
                                         multiple_contact_windows=cohort[0]["excluded"],
                                         missing_contact_windows=sum(i in cohort[0]["window_ids"]
                                             for i in cohort[0]["missing_contact_metadata"]), **table))
    return report


def _fmt(value):
    return "—" if value is None else f"{value:.5g}"


def _cell(cell):
    if cell["mean"] is None:
        return "—"
    lines = [f"{_fmt(cell['mean'])} (n={cell['n_epochs']})"]
    if cell["delta"] is not None:
        lo, hi = cell["ci95"]
        lines.append(f"Δ {_fmt(cell['delta'])} [{_fmt(lo)}, {_fmt(hi)}] (n={cell['n_paired_epochs']})")
    for seed, value in cell["per_seed"].items():
        diff = cell["seed_deltas"].get(seed)
        lines.append(f"{seed} {_fmt(value)}" + (f" (Δ {_fmt(diff)})" if diff is not None else ""))
    if cell["seed_delta_sd"] is not None:
        lines.append(f"시드 Δ SD {_fmt(cell['seed_delta_sd'])}")
    return "<br>".join(lines)


def markdown(report):
    lines = ["# 센서 보정 비교", "",
             "로컬 실행은 `<상태 폴더>/runs/web_stage9/<실행 ID>`에 있습니다. "
             "가져온 원격 실행은 `<상태 폴더>/runs/cluster/<asset_id 앞 32자리>`에 있습니다.", "",
             "n은 시작 시각 수입니다. 차이의 95% 구간은 시작 시각을 2,000회 복원 추출해 계산했습니다."]
    header = "| 조건 | 초기화 방식 | 자이로 보정 NN | " + " | ".join(SEGMENTS.values()) + " |"
    rule = "|" + "---|" * (3 + len(SEGMENTS))
    for group in report["groups"]:
        lines += ["", f"## {group['profile']} · {group['method']}", "",
                  f"기준 조건은 `{group['reference']}`입니다.", "",
                  f"자료 지문 `{group['fingerprint']}` · VALID 목록 `{group['selection_sha256'][:16]}`",
                  "", f"구간 표에서 제외한 다중 접촉 창 {group['multiple_contact_windows']}개. "
                  f"접촉 기록이 없어 무접촉으로 처리한 VALID 창 {group['missing_contact_windows']}개."]
        lines.extend(["", *group["notes"]])
        def columns(name):
            condition = group["conditions"][name]
            gyro = condition["gyro_nn"] if group["method"] != "raw" else None
            return [name, condition["start_label"], gyro or "미사용"]

        for metric, rows in group["tables"].items():
            lines += ["", "### " + METRICS[metric], "", header, rule]
            for name, cells in rows.items():
                lines.append("| " + " | ".join([*columns(name), *(_cell(cells[k]) for k in SEGMENTS)]) + " |")
            for epoch in group["contact_epochs"]:
                lines += ["", f"접촉 시작 시각 `{epoch}`", "", header, rule]
                for name, cells in rows.items():
                    vals = [_fmt(cells[k]["epoch_values"].get(epoch)) for k in SEGMENTS]
                    lines.append("| " + " | ".join([*columns(name), *vals]) + " |")
    lines += ["", "## 제외한 실행", ""]
    lines.extend(f"- {row['run']} — {row['reason']}" for row in report["omitted"])
    if not report["omitted"]:
        lines.append("없음")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--reference", default="", help="기준 조건의 옵션 목록 또는 초기 상태를 포함한 JSON 객체")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = make_report(args.eval, _reference(args.reference))
    out = args.out or args.eval
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "report.json", report)
    (out / "report.md").write_text(markdown(report), encoding="utf-8")


if __name__ == "__main__":
    main()
