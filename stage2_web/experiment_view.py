"""Display curves and CSV records for persisted, paired filter experiments."""

import csv
import json
from collections import defaultdict
from contextlib import contextmanager

import numpy as np

from srcs.attitude.quaternion import qnormalize
from srcs.datasets.windows import profile_filename
from srcs.sensors.timing import stored_window_timing, window_timing
from srcs.training.options import FIELDS, MAG_GATE_FIELDS, options_for_record, resolve_options
from .attitude_preview import attitude_rpy_deg
from .collections import get_collection, verified_input_file, verify_member
from .experiment_test import open_test_window
from .filter_data import open_dataset
from .gyro_euler import euler_rates_at_attitude
from .mag_frame import magnetic_frames


def attitude_curves(trace, *, full=False):
    times = np.asarray(trace["time_s"])
    truth = qnormalize(trace["q_true_wxyz"])
    if times.ndim != 1 or not len(times) or truth.shape != (len(times), 4):
        raise ValueError("자세 표본의 시각과 쿼터니언 개수가 일치하지 않습니다.")
    # Filter traces begin at t=1. Anchor both the t=0 truth plot and all
    # t=1 estimate plots to that shared sample before display subsampling.
    changes = np.einsum("ij,ij->i", truth[:-1], truth[1:]) < 0
    truth *= np.cumprod(np.r_[1, np.where(changes, -1, 1)])[:, None]
    anchor = truth[1] if len(times) > 1 and times[0] == 0 else truth[0]
    if anchor[np.argmax(np.abs(anchor))] < 0:
        truth *= -1
    indices = np.arange(len(times))
    if not full and len(times) > 4096:
        indices = np.unique(np.r_[np.linspace(0, len(times) - 1, 4092, dtype=int),
                                  np.flatnonzero((times == 60) | (times == 61))])
    result = {"time_s": times[indices].tolist(), "source_samples": len(times),
              "q_true_wxyz": truth[indices].tolist(), "truth_rpy_deg": attitude_rpy_deg(truth[indices]).tolist()}
    if "q_est_wxyz" in trace:
        estimate = np.full(truth.shape, np.nan)
        active = np.isfinite(trace["q_est_wxyz"]).all(axis=1)
        estimate[active] = qnormalize(trace["q_est_wxyz"][active])
        estimate *= np.where(np.einsum("ij,ij->i", truth, estimate) < 0, -1, 1)[:, None]
        poses = estimate[indices]
        angles = np.full((len(indices), 3), np.nan)
        selected = active[indices]
        if selected.any():
            angles[selected] = attitude_rpy_deg(poses[selected])
        errors = np.asarray(trace["attitude_error_deg"])[indices]
        result.update(q_est_wxyz=np.where(selected[:, None], poses, None).tolist(),
                      estimate_rpy_deg=np.where(selected[:, None], angles, None).tolist(),
                      attitude_error_deg=np.where(selected, errors, None).tolist())
    return result


def _view_row(store, experiment, collection, dataset_id, root, manifest, window_id):
    if experiment["split"] == "TEST":
        return open_test_window(store, experiment, collection, dataset_id, root, manifest, window_id)
    member = verify_member(collection, dataset_id, manifest, root, window_id, experiment["split"])
    return member, next(r for r in manifest["records"] if r["id"] == window_id)


def window_truth(store, experiment, dataset_id, window_id, *, full=False):
    collection = get_collection(store, experiment["collection_id"])
    with open_dataset(store, dataset_id) as (root, manifest, _):
        member, row = _view_row(store, experiment, collection, dataset_id, root, manifest, window_id)
        path = verified_input_file(root / "windows" / f"{window_id:04d}" / "truth.npz", row.get("truth_sha256"))
        with np.load(path, allow_pickle=False) as saved:
            truth = saved["q_true_wxyz"]
        if len(truth) != (row["end_s"] - row["start_s"]) * manifest.get("mag_rate_hz", 1) + 1:
            raise ValueError("저장된 참 자세의 길이가 선택한 시간창과 다릅니다.")
        times = np.arange(len(truth))
        if manifest.get("schema") == "bee-profile-data-v2" or "gyro_nominal_hz" in manifest:
            field_path = verified_input_file(path.with_name("field_reference.npz"), row["field_sha256"])
            with np.load(field_path, allow_pickle=False) as field:
                times = np.r_[0., field["time_s"]]
            if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
                raise ValueError("기준 자세의 자력계 관측 시각을 확인하세요.")
        return {**attitude_curves({"time_s": times, "q_true_wxyz": truth}, full=full),
                "dataset_id": dataset_id, "window_id": window_id, "scenario_id": member["scenario_id"],
                "truth_sha256": row["truth_sha256"], "epoch_utc": member["epoch_utc"], "start_s": row["start_s"]}


def _gyro_curves(time_key, times, attitude_times, attitudes, **vectors):
    """Keep the XYZ clock and project each vector at actual stored attitude endpoints."""
    body, rpy = {time_key: times.tolist()}, {time_key: []}
    for name, values in vectors.items():
        if values is None:
            body[name] = rpy[name] = None
            continue
        body[name] = values.tolist()
        joint_times, rates = euler_rates_at_attitude(times, values, attitude_times, attitudes)
        rpy[time_key] = joint_times.tolist()
        # Strict JSON has no NaN. Keep singular samples on the clock and mark their values missing.
        nullable = rates.astype(object)
        nullable[~np.isfinite(rates)] = None
        rpy[name] = nullable.tolist()
    return body, rpy


def gyro_estimate_curves(series):
    valid = np.isfinite(series["q_est_wxyz"]).all(axis=1)
    pose = (series["time_s"][valid], series["q_est_wxyz"][valid])
    rate, rpy_rate = _gyro_curves("gyro_time_s", series["gyro_time_s"], *pose, rate_est_rad_s=series["rate_est_rad_s"])
    bias, rpy_bias = _gyro_curves("bias_time_s", series["bias_time_s"], *pose, bias_est_rad_s=series["bias_est_rad_s"])
    return {**rate, **bias, "rpy": {**rpy_rate, **rpy_bias}}


def mag_estimate_curves(series):
    times, attitudes = series["time_s"], series["q_est_wxyz"]
    valid = np.isfinite(attitudes).all(axis=1)
    body, inertial = magnetic_frames(times[valid], attitudes[valid], "mag_time_s", times[valid],
                                     mag_used_uT=series["mag_used_uT"][valid])
    if not valid.all():
        body = {"mag_time_s": times.tolist(), "mag_used_uT": series["mag_used_uT"].tolist()}
    offsets, inertial_offsets = magnetic_frames(times, attitudes, "correction_time_s", series["correction_time_s"],
                                               mag_correction_uT=series["mag_correction_uT"])
    return {**body, **offsets, "inertial": {**inertial, **inertial_offsets}}


@contextmanager
def _window_sensor_data(store, experiment, dataset_id, window_id, kind, *, with_timing=False):
    collection = get_collection(store, experiment["collection_id"])
    profile = experiment[kind + "_profile"]
    raw_key, true_key = (("gyro_raw_rad_s", "gyro_true_rad_s") if kind == "gyro" else
                         ("mag_raw_uT", "mag_true_B_uT"))
    with open_dataset(store, dataset_id) as (root, manifest, _):
        _, row = _view_row(store, experiment, collection, dataset_id, root, manifest, window_id)
        folder = root / "windows" / f"{window_id:04d}"
        path = verified_input_file(folder / profile_filename(profile), row["profiles"][profile]["sha256"])
        width = row["end_s"] - row["start_s"]
        timing = None
        with np.load(path, allow_pickle=False) as sensor:
            raw = sensor[raw_key]
            if "gyro_nominal_hz" in manifest:
                field_path = verified_input_file(folder / "field_reference.npz", row["field_sha256"])
                clocks = {k: sensor[k] for k in ("gyro_start_s", "gyro_t_s", "gyro_arrival_s", "mag_t_s") if k in sensor}
                with np.load(field_path, allow_pickle=False) as field:
                    timing = stored_window_timing(clocks, field["time_s"], row["start_s"], width, manifest["gyro_nominal_hz"],
                                                  manifest.get("mag_rate_hz", 1))
                native_times = times = timing.end if kind == "gyro" else timing.mag
            else:
                times = sensor[kind + "_t_s"] - row["start_s"]
        path = verified_input_file(folder / "truth.npz", row["truth_sha256"])
        with np.load(path, allow_pickle=False) as saved:
            truth = saved[true_key]
            attitude = saved["q_true_wxyz"]
        if timing is None:
            hz, remainder = divmod(len(times), width)
            native_times = np.arange(1, len(times) + 1) / hz if hz else np.empty(0)
            if (not hz or remainder or (kind == "mag" and hz != 1)
                    or not np.allclose(times, native_times, atol=1e-8, rtol=0)):
                raise ValueError("저장한 센서 측정값과 참값의 표본 또는 시각이 일치하지 않습니다.")
            if with_timing and kind == "gyro":
                timing = window_timing({"gyro_t_s": native_times, "mag_t_s": np.arange(1, width + 1)}, hz, width)
        if (raw.shape != (len(times), 3) or truth.shape != raw.shape
                or not np.isfinite(raw).all() or not np.isfinite(truth).all()):
            raise ValueError("저장한 센서 측정값과 참값의 표본 또는 시각이 일치하지 않습니다.")
        if timing is not None and attitude.shape != (len(timing.mag) + 1, 4):
            raise ValueError("각 자력계 관측 시각과 창 시작에 기준 자세가 필요합니다.")
        if timing is None and attitude.shape != (width + 1, 4):
            raise ValueError("시간창의 정수 초마다 참 자세가 필요합니다.")
        result = (root, manifest, profile, native_times, raw, truth, attitude)
        yield (*result, timing) if with_timing else result


def window_gyro_reference(store, experiment, dataset_id, window_id):
    from .sensor_reference import gyro_bias_truth

    with _window_sensor_data(store, experiment, dataset_id, window_id, "gyro", with_timing=True) as data:
        root, manifest, profile, native_times, raw, truth, attitude, timing = data
        bias = gyro_bias_truth(root, manifest, profile, window_id, raw=raw, truth=truth)
        if bias is not None and (bias.shape != raw.shape or not np.isfinite(bias).all()):
            raise ValueError("자이로 바이어스 참값의 표본 수 또는 값이 올바르지 않습니다.")
        body, rpy = _gyro_curves("gyro_time_s", native_times, np.r_[0., timing.mag], attitude,
                                 gyro_raw_rad_s=raw, gyro_true_rad_s=truth, bias_true_rad_s=bias)
        return {**body, "rpy": rpy}


def window_mag_reference(store, experiment, dataset_id, window_id):
    from .sensor_reference import mag_bias_truth

    with _window_sensor_data(store, experiment, dataset_id, window_id, "mag") as data:
        root, manifest, profile, times, raw, truth, attitude = data
        bias = mag_bias_truth(root, manifest, profile, window_id, raw=raw, truth=truth)
        if bias is not None and (bias.shape != raw.shape or not np.isfinite(bias).all()):
            raise ValueError("자력계 바이어스 참값의 표본 수 또는 값이 올바르지 않습니다.")
        body, inertial = magnetic_frames(np.r_[0., times], attitude, "mag_time_s", times,
                                         mag_raw_uT=raw, mag_true_uT=truth, bias_true_uT=bias)
        return {**body, "inertial": inertial}


def _csv_value(value):
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


RULE_CSV_KEYS = ("d1_uT", "d3_uT", "HOLD", "GROW", "MAX_CLOSED", "ALPHA")


def write_experiment_csv(stream, experiment, rows, kind, reference_id):
    conditions = {c["id"]: c for c in experiment["conditions"]}
    has_rule = any("rule_gate" in c["config"] for c in conditions.values())
    identity = {"experiment_id": experiment["id"], "collection_id": experiment["collection_id"],
                "split": experiment["split"], "common_start_s": experiment["common_start_s"],
                "reference_id": reference_id, "gyro_profile": experiment["gyro_profile"],
                "mag_profile": experiment["mag_profile"]}
    fields = ["condition_id", "initial", "scenario_id", "group_id"]
    paired_reference = {}
    successes = defaultdict(set)
    if kind == "windows":
        fields.extend(("dataset_id", "window_id", "status", "error", "condition_config",
                       "common_samples", "common_rmse_deg", "delta_deg", "all_conditions_scored",
                       "common_p95_deg", "final_error_deg"))
        for row in rows:
            score = row.get("metrics", {}).get("common_rmse_deg")
            if row["status"] == "done" and score is not None:
                key = (row["dataset_id"], row["window_id"])
                successes[key].add(row["condition_id"])
                if row["condition_id"] == reference_id:
                    paired_reference[key] = score
    else:
        fields.append("delta_deg")

    def flat(row):
        item = {**row}
        condition = conditions[item["condition_id"]]
        item["initial"] = condition["config"].get("initial", "raw60")
        if "initial_state" in condition:
            item.update({k: condition[k] for k in ("initial_state", "initial_state_usage", "attitude_source", "label")})
        if "stage9" in condition:
            run = condition["stage9"]
            item.update(stage9_run=run["id"], stage9_label=run["label"], stage9_training_profile=run["profile"],
                        stage9_joint=run["joint"],
                        stage9_features=run["features"], stage9_warmup=run["warmup"],
                        stage9_pretrain_updates=run["pretrain_updates"], stage9_selected_step=run["selected_step"],
                        stage9_best_round=run["best_round"], stage9_checkpoint_sha256=run["checkpoint_sha256"])
            recorded = run.get("options", {})
            options = resolve_options({k: v for k, v in recorded.items() if k not in MAG_GATE_FIELDS},
                                      features=run["features"])
            options.update({k: recorded[k] for k in MAG_GATE_FIELDS if k in recorded})
            for key, value in options_for_record(options).items():
                item[f"stage9_{key}"] = "+".join(value) if key == "feature_sources" else value
        if kind == "windows":
            item.update(item.pop("metrics", None) or {})
            item["condition_config"] = condition["config"]
            key = (item["dataset_id"], item["window_id"])
            item["all_conditions_scored"] = len(successes[key]) == len(conditions)
            if key in paired_reference and item.get("common_rmse_deg") is not None:
                item["delta_deg"] = item["common_rmse_deg"] - paired_reference[key]
        return item

    columns = dict.fromkeys([*identity, *fields])
    for row in rows:
        columns.update(dict.fromkeys(flat(row)))
    columns.update(dict.fromkeys(f"stage9_{key}" for key in FIELDS if key not in ("mag_disturbance_loss", "gyro_dt_input", "initial_state")))
    if has_rule:
        columns["label"] = None
        columns.update(dict.fromkeys(f"rule_{key}" for key in RULE_CSV_KEYS))
    writer = csv.DictWriter(stream, fieldnames=list(columns))
    writer.writeheader()
    for row in rows:
        item = flat(row) | identity
        if experiment.get("window_common_start"):
            item["common_start_s"] = row.get("common_start_s")
        if has_rule:
            condition = conditions[row["condition_id"]]
            item["label"] = condition["label"]
            rule = condition["config"].get("rule_gate", {})
            item.update({f"rule_{key}": rule.get(key) for key in RULE_CSV_KEYS})
        writer.writerow({k: _csv_value(v) for k, v in item.items()})
