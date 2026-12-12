"""학습 입력 투영과 선택 가중치로 VALID 창의 자세와 센서 오차를 계산한다."""

from collections import defaultdict
from contextlib import contextmanager
from datetime import timedelta
from functools import partial
from hashlib import sha256
from io import BytesIO
import json
import multiprocessing
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from srcs.attitude.quaternion import qangle, qconj, qexp, qmul, qnormalize
from srcs.datasets.collection_split import fingerprint
from srcs.datasets.metadata import sha256_file, write_json
from srcs.datasets.split import as_utc
from srcs.filters.acquisition import DEFAULT_INITIAL_Q_WXYZ, RAW60_SECONDS
from srcs.filters.sensor_nn_mekf import corrected_arrays, run_sensor_nn_mekf
from srcs.filters.split_filter import run_split
from srcs.filters.split_gain import load_gain
from srcs.filters.tracking import run_mekf_window
from srcs.sensors.calibration import load_sensor
from srcs.sensors.gyro_nn import gyro_correction_parts
from srcs.sensors.timing import LEGACY_DT, LEGACY_GYRO_HZ, window_timing
from srcs.training.artifacts import code_sha256
from srcs.training.data import TrainingData, acquisition_for_start, make_batch, with_dt_input
from srcs.training.gain import lane_attitudes
from srcs.training.options import (DIAGNOSTIC_SOURCES, RECORDED_STARTS, checkpoint_options, diagnostic_reason,
                                   SCALE_FIELDS, initial_state_record, scale_description, options_for_record, validate_checkpoint_timing)
from srcs.training.sensors import sensor_outputs


class EvaluationError(ValueError):
    """입력 파일 경로나 원본 데이터를 포함하지 않는 평가 진단."""


def roll_lanes(ids, rows):
    """동일 시각의 실현을 한 개씩 순회하고 마지막 외톨이 창은 앞 묶음에 붙인다."""
    if len(ids) < 2:
        raise EvaluationError("batch_roll 평가에는 VALID 창이 두 개 이상 필요합니다.")
    by_epoch = defaultdict(list)
    for i in sorted(ids):
        by_epoch[rows[i]["epoch_utc"]].append(i)
    ordered = sorted((rank, epoch.removesuffix("Z"), i) for epoch, members in by_epoch.items()
                     for rank, i in enumerate(members))
    lanes = [[i for _, _, i in ordered[start:start + 4]] for start in range(0, len(ids), 4)]
    if len(lanes[-1]) == 1:
        last = lanes.pop()
        lanes[-1].extend(last)
    return lanes


def partner_ids(ids, lanes):
    donors = {i: lane[(j + 1) % len(lane)] for lane in lanes for j, i in enumerate(lane)}
    return [donors[i] for i in ids]


def selection_digest(ids, rows, source):
    # 고정 분할의 원격 ID와 로컬 폴더 이름은 같은 데이터에도 다를 수 있다.
    return fingerprint([[i, source["fingerprint"] if source["kind"] == "dataset" else rows[i]["dataset_id"],
                         rows[i]["epoch_utc"]] for i in ids])


def _web_data(window):
    timing = window_timing(window)
    return dict(window, gyro_t_s=timing.end, mag_t_s=timing.mag)


def _agreement(predicted, expected):
    angles = qangle(predicted, expected)
    if predicted.shape != expected.shape or not np.isfinite(angles).all() or angles.max() > 1e-9:
        raise EvaluationError(f"웹 추론 경로와 초별 자세가 다릅니다 (최대 {angles.max():.12g} rad).")
    return float(angles.max())


def _increment_errors(gyro, truth, timing, prefix_hold=None):
    if timing.legacy:
        steps = qexp(LEGACY_DT * gyro).reshape(-1, LEGACY_GYRO_HZ, 4)
        seconds = steps[:, 0].copy()
        for index in range(1, LEGACY_GYRO_HZ):
            seconds = qmul(seconds, steps[:, index])
    else:
        seconds = np.empty((len(timing.mag), 4))
        for k, pieces in enumerate(timing.groups):
            rotations = qexp(np.stack([p.angle(gyro, prefix_hold) for p in pieces]))
            rotation = rotations[0]
            for step in rotations[1:]:
                rotation = qmul(rotation, step)
            seconds[k] = rotation
    # 시간 순서를 유지하는 누적곱으로 모든 초의 시작·끝 자세를 구한다.
    stride = 1
    while stride < len(seconds):
        seconds[stride:] = qmul(seconds[:-stride], seconds[stride:])
        stride *= 2
    prefix = np.vstack(([1., 0., 0., 0.], qnormalize(seconds)))
    result = {}
    for duration in (1, 10, 60):
        error = np.full(len(seconds), np.nan)
        count = duration * timing.mag_rate_hz
        start = np.arange(RAW60_SECONDS * timing.mag_rate_hz, len(seconds) - count + 1)
        end = start + count
        if start.size:
            predicted = qmul(qconj(prefix[start]), prefix[end])
            reference = qmul(qconj(truth[start]), truth[end])
            error[end - 1] = np.rad2deg(qangle(predicted, reference))
        result[f"gyro_integral_{duration}s_deg"] = error
    return result


def sensor_metrics(window, gyro, mag, norm, *, prefix_hold=None):
    raw = window["gyro_raw_rad_s"]
    omega = window["gyro_true_rad_s"]
    field = window["mag_true_B_uT"]
    mode = norm.get("gyro_nn", "legacy") if norm is not None else "raw"
    timing = window_timing(dict(window, mag_raw_uT=mag))

    def mean_by_observation(values, axes):
        if timing.legacy:
            return values.reshape(-1, LEGACY_GYRO_HZ, 3).mean(axis=axes)
        axis = None if isinstance(axes, tuple) else 0
        empty = np.nan if axis is None else np.full(3, np.nan)
        return np.asarray([values[a:b].mean(axis=axis) if b > a else empty
                           for a, b in zip(np.maximum(timing.counts[:-1], timing.history_count), timing.counts[1:])])

    cap_fraction = np.full(len(mag), np.nan)
    if mode in ("legacy", "affine_cnn"):
        if mode == "legacy":
            base, cap = raw, norm["gyro_cap_rad_s"]
        else:
            base = (raw - norm["gyro_b"]) @ np.asarray(norm["gyro_S_inv"]).T
            cap = np.asarray(norm["gyro_u_cap"])
        cap_fraction = mean_by_observation(abs(gyro - base) >= 0.95 * cap, (1, 2))
    parts = {}
    if mode == "brossard":
        # 행렬 보정량 C̃·원시와 NN 보정량(나머지)을 자력계 관측 구간마다 평균한다.
        matrix, network = gyro_correction_parts(raw, gyro, norm["gyro_Rot"])
        parts = dict(gyro_matrix_correction_deg_s=np.rad2deg(mean_by_observation(matrix, 1)),
                     gyro_nn_correction_deg_s=np.rad2deg(mean_by_observation(network, 1)))
    angle = np.arctan2(np.linalg.norm(np.cross(mag, field), axis=-1), np.sum(mag * field, axis=-1))
    return dict(_increment_errors(gyro, window["q_true_wxyz"], timing, prefix_hold),
                gyro_error_deg_s=np.rad2deg(mean_by_observation(gyro - omega, 1)),
                gyro_truth_deg_s=np.rad2deg(mean_by_observation(omega, 1)),
                cap_fraction=cap_fraction, mag_angle_deg=np.rad2deg(angle),
                mag_size_uT=np.linalg.norm(mag, axis=-1) - np.linalg.norm(field, axis=-1), **parts)


GYRO_PARTS = ("gyro_matrix_correction_deg_s", "gyro_nn_correction_deg_s")


def correction_means(metrics):
    """창마다 저장한 두 보정량에서 축별 |값|의 평균(°/s)과 관측 수를 구한다."""
    rows = [np.concatenate(metrics[key]) for key in GYRO_PARTS]
    finite = np.isfinite(rows[0]).all(axis=1) & np.isfinite(rows[1]).all(axis=1)
    if not finite.any():
        return None
    return dict(matrix=np.abs(rows[0][finite]).mean(axis=0).tolist(),
                nn=np.abs(rows[1][finite]).mean(axis=0).tolist(), observations=int(finite.sum()))


def combine_correction_means(parts):
    """여러 자료의 보정량 평균을 관측 수로 가중해 합친다."""
    means = [p.get("gyro_correction_mean_abs_deg_s") for p in parts]
    if not means or any(m is None for m in means):
        return None
    total = sum(m["observations"] for m in means)
    return {name: (sum(np.asarray(m[name]) * m["observations"] for m in means) / total).tolist()
            for name in ("matrix", "nn")} | {"observations": total}


def _mean_attitude(ds, rows):
    moment = np.zeros((4, 4))
    for i in ds.ids("TRAIN"):
        if not rows[i]["intervals_s"]:
            step = 60 * getattr(ds, "mag_rate_hz", 1)
            q = qnormalize(ds.window(i)["q_true_wxyz"][step + 1::step])
            moment += q.T @ q
    return np.linalg.eigh(moment)[1][:, -1] if moment.any() else None


def _split_lane(ds, ids, gain, sensor, start, acquisition):
    chunks = lane_attitudes(gain, sensor, ds, ids, start=start, acquisition=acquisition)
    return np.concatenate([q.numpy() for q, _ in chunks], axis=1)


def _direct_mekf_state():
    # 웹 MEKF 워크벤치(filter_analysis.py)의 직접 시작 기본값을 쓴다.
    variances = [0.01**2] * 3 + [0.001**2] * 3
    return dict(q0=DEFAULT_INITIAL_Q_WXYZ, b0=np.zeros(3), P0=np.diag(variances))


def _correct_lane(ds, ids, sensor):
    windows = [ds.window(i) for i in ids]
    if any(not window_timing(w).legacy for w in windows):
        return tuple(zip(*(corrected_arrays(sensor, w["gyro_raw_rad_s"], w["mag_raw_uT"],
                                            start_s=0, timing=window_timing(w)) for w in windows)))
    gyro, mag = [], []
    for start in range(0, ds.window_s, 30):
        inputs, _ = make_batch(ds, ids, start, min(30, ds.window_s - start), sensor_only=True)
        corrected = sensor_outputs(sensor, inputs, return_hidden=False)
        gyro.append(corrected.gyro.numpy())
        mag.append(corrected.mag.numpy())
    return np.concatenate(gyro, axis=1), np.concatenate(mag, axis=1)



def _mekf(task, ds, norm, initial_state=None):
    i, corrected, initial, expected, selected, center = task
    data = _web_data(ds.window(i))
    g, m = corrected if corrected is not None else (data["gyro_raw_rad_s"], data["mag_raw_uT"])
    if corrected is not None and initial == "raw60":
        initial = ds.acquisition(i)
    result = run_mekf_window(dict(data, gyro_raw_rad_s=g, mag_raw_uT=m), ds.sigmas,
                             initial=initial, initial_state=initial_state)["qhat_wxyz"]
    diff = None if expected is None else _agreement(result, expected)
    attitude = {}
    metrics = {}
    if selected:
        truth = data["q_true_wxyz"][1:]
        attitude["mekf_err_deg"] = np.rad2deg(qangle(result, truth))
        held = initial.get("gyro_prefix_hold") if isinstance(initial, dict) else None
        metrics = sensor_metrics(data, g, m, norm, prefix_hold=held)
        if center is not None:
            attitude["train_mean_err_deg"] = np.rad2deg(qangle(center, truth))
    return i, attitude, metrics, diff


def _start_process(path, profile, roots, norm, initial_state):
    global _process_window
    torch.set_num_threads(1)
    data = TrainingData(path, profile, member_roots=roots, cache_mib=128)
    _process_window = partial(_mekf, ds=data, norm=norm, initial_state=initial_state)


def _one_window(task):
    return _process_window(task)


@contextmanager
def _single_thread_children():
    keys = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
    previous = {key: os.environ.get(key) for key in keys}
    try:
        os.environ.update(dict.fromkeys(keys, "1"))
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _measure_windows(tasks, ds, norm, processes, member_roots, initial_state):
    if processes is None:
        for task in tasks:
            yield _mekf(task, ds, norm, initial_state)
    elif tasks:
        with _single_thread_children():
            context = multiprocessing.get_context("spawn")
            with context.Pool(processes, _start_process, (ds.path, ds.profile, member_roots, norm, initial_state)) as pool:
                yield from pool.imap(_one_window, tasks)


def _save_arrays(folder, name, values, compact):
    target = folder / name
    temporary = target.with_suffix(".partial")
    with temporary.open("wb") as stream:
        save = np.savez_compressed if compact else np.savez
        save(stream, **values)
    temporary.replace(target)


@torch.no_grad()
def _measure(ds, ids, rows, *, gain, sensor, norm, folder, mekf_processes=None, member_roots=None,
             compact=False, progress=None, start="raw60", initial_state=None, agreement_ids=None):
    baseline = gain is None and sensor is None
    if sensor is not None and norm is not None and norm.get("gyro_nn") == "brossard":
        # 행렬 보정량을 나누어 계산하도록 학습된 C̃를 창별 계산에 넘긴다.
        norm = dict(norm, gyro_Rot=sensor.gyro.gyro_Rot.detach().cpu().numpy().tolist())
    recorded = initial_state_record(start, initial_state, uses_covariance=gain is None)
    if baseline and start not in RECORDED_STARTS and agreement_ids is None:
        start = "raw60"
    trusted = start == "trusted60"
    if trusted:
        acquisition = acquisition_for_start(ds, start, sensor, start_gate=gain.start_gate)
        mekf_start = acquisition_for_start(ds, "calibrated60", sensor)
    else:
        acquisition = acquisition_for_start(ds, start, sensor)
    rolled = gain is not None and gain.split.feature_control == "batch_roll" and not trusted
    oracle = gain is not None and bool(DIAGNOSTIC_SOURCES.intersection(gain.split.feature_sources))
    center = _mean_attitude(ds, rows) if baseline else None
    if agreement_ids is None and not baseline and not rolled and len(ds.ids("VALID")) < 2:
        raise EvaluationError("웹 추론과 비교할 VALID 창 두 개가 필요합니다.")
    # 한 창만 저장할 때에도 둘째 창에서 웹 추론 일치 여부를 확인한다.
    checked = [] if baseline or rolled else (ds.ids("VALID")[:2] if agreement_ids is None else agreement_ids)
    work = list(dict.fromkeys([*ids, *checked]))
    selected = set(ids)
    arrays, metrics = defaultdict(list), defaultdict(list)
    agreement = {}
    # 보정값 60초 평가는 작업대와 같은 단일 창 텐서로 계산해 배치 크기에 따른 반올림 차이를 없앤다.
    lane_size = 1 if start in ("calibrated60", "trusted60") else 4
    lanes = roll_lanes(ids, rows) if rolled else [work[off:off + lane_size] for off in range(0, len(work), lane_size)]
    tasks = []
    done = 0
    for lane in lanes:
        if gain is not None:
            split_q = _split_lane(ds, lane, gain, sensor, start, acquisition)
        if sensor is not None:
            gyro, mag = _correct_lane(ds, lane, sensor)
        for pos, i in enumerate(lane):
            data = _web_data(ds.window(i))
            truth = data["q_true_wxyz"][1:]
            initial = acquisition(i) if start in ("calibrated60", "trusted60") else start
            first = initial["T"] * getattr(ds, "mag_rate_hz", 1) if trusted else 0
            if gain is not None:
                if i in checked:
                    expected = run_split(data, ds.sigmas, gain, sensor, chunk_s=30, initial=initial, initial_state=initial_state,
                                         allow_diagnostic=oracle or trusted)
                    if trusted and not np.array_equal(split_q[pos], expected["qhat_wxyz"], equal_nan=True):
                        raise EvaluationError("믿을 초 시작의 단일 창 자세가 웹 추론과 다릅니다.")
                    diff = _agreement(split_q[pos, first:], expected["qhat_wxyz"][first:])
                    agreement["split"] = max(agreement.get("split", 0.), diff)
                if i in selected:
                    if trusted:
                        error = np.full(len(truth), np.nan)
                        error[first:] = np.rad2deg(qangle(split_q[pos, first:], truth[first:]))
                        arrays["split_err_deg"].append(error)
                        arrays["split_q_wxyz"].append(split_q[pos])
                    else:
                        arrays["split_err_deg"].append(np.rad2deg(qangle(split_q[pos], truth)))
            if sensor is not None or baseline:
                corrected = None if baseline else (gyro[pos], mag[pos])
                if trusted:
                    initial = mekf_start(i)
                if start == "direct":
                    initial = _direct_mekf_state()
                expected = None
                if sensor is not None and i in checked:
                    expected = run_sensor_nn_mekf(data, ds.sigmas, sensor, initial=initial,
                                                  initial_state=initial_state)["qhat_wxyz"]
                tasks.append((i, corrected, initial, expected, i in selected, center))
            elif i in selected and progress:
                done += 1
                progress(done, len(ids))
    for i, attitude, sensor_values, diff in _measure_windows(tasks, ds, norm, mekf_processes, member_roots, initial_state):
        if diff is not None:
            agreement["mekf"] = max(agreement.get("mekf", 0.), diff)
        if i in selected:
            for key, value in attitude.items():
                arrays[key].append(value)
            for key, value in sensor_values.items():
                if key != "gyro_truth_deg_s" or not compact:
                    metrics[key].append(value)
            if progress:
                done += 1
                progress(done, len(ids))
    identity = dict(window_ids=ids, dataset_ids=[rows[i]["dataset_id"] for i in ids],
                    epochs=[rows[i]["epoch_utc"] for i in ids])
    details = {}
    if trusted:
        starts = [acquisition(i) for i in ids]
        start_indices = [s["T"] * getattr(ds, "mag_rate_hz", 1) for s in starts]
        times = [window_timing(ds.window(i)) for i in ids]
        details = dict(tracking_start_s=[k if t.legacy else float(t.mag[k - 1])
                                        for t, k in zip(times, start_indices)],
                       fallback_all=[s["fallback_all"] for s in starts],
                       fallback_windows=sum(bool(s["fallback_all"]) for s in starts))
        if any(not t.legacy for t in times):
            details["tracking_start_index"] = start_indices
    if rolled:
        # 실행 순서와 무관하게 저장한 모든 배열은 원래 VALID 목록과 같은 순서다.
        positions = {i: k for k, i in enumerate(i for lane in lanes for i in lane)}
        for dataset in (arrays, metrics):
            for key, values in dataset.items():
                dataset[key] = [values[positions[i]] for i in ids]
        details = dict(partner_window_ids=partner_ids(ids, lanes),
                       agreement_skip_reason="batch_roll은 다른 창의 특징이 필요해 창 하나의 웹 추론에 해당하지 않습니다.")
    method = "split" if gain is not None else "raw_mekf" if baseline else "sensor_mekf"
    primary = np.stack(arrays["split_err_deg" if gain is not None else "mekf_err_deg"])
    if not all(np.isfinite(v[start_indices[i]:] if trusted and k in ("split_err_deg", "split_q_wxyz") else v).all()
               for k, values in arrays.items() for i, v in enumerate(values)):
        raise FloatingPointError("유한하지 않은 자세 오차가 있습니다.")
    maximum = None if rolled else max(agreement.values(), default=0.)
    packed = dict(**identity, **arrays, method=method,
                  agreement_max_rad=np.nan if rolled else maximum, **details)
    if not compact:
        packed["err_deg"] = primary
    _save_arrays(folder, "attitude.npz", packed, compact)
    if metrics:
        _save_arrays(folder, "sensor.npz", dict(**identity, **metrics), compact)
    if trusted:
        window_rms = [np.sqrt(np.square(errors[first:]).mean())
                      for errors, first in zip(primary, start_indices, strict=True)]
        rms = float(np.mean(window_rms))
    else:
        rms = float(np.sqrt(np.square(primary).mean(axis=1)).mean())
    summary = dict(getattr(ds, "sample_rates", {}))
    if all(key in metrics for key in GYRO_PARTS):
        summary["gyro_correction_mean_abs_deg_s"] = correction_means(metrics)
    if compact:
        for name in ("split", "mekf"):
            key = f"{name}_err_deg"
            if key in arrays:
                if trusted and name == "split":
                    summary["split_rms_deg"] = rms
                else:
                    summary[f"{name}_rms_deg"] = float(np.sqrt(np.square(arrays[key]).mean(axis=1)).mean())
    if recorded and gain is not None and sensor is not None:
        recorded["mekf_initial_state_usage"] = initial_state_record(start, initial_state, uses_covariance=True)["initial_state_usage"]
    return dict(**summary, **recorded, rms_deg=rms,
                agreement_max_rad=maximum, agreement_by_method_rad=agreement, agreement_window_ids=checked,
                train_mean_wxyz=None if center is None else center.tolist(), **details)


def _method(cfg):
    if "sensor_nn" not in cfg:
        return "sensor"
    name = "raw" if not cfg["sensor_nn"] else "joint" if cfg["joint"] else "frozen"
    if not cfg["features"]:
        return name
    injection = cfg.get("injection", "film")
    return name + "+" + ("FiLM" if injection == "film" else injection)


def _identity(root, member_epochs, source, recorded=None):
    records = json.loads((root / "manifest.json").read_bytes())["records"]
    lock = json.loads((root / "split_lock.json").read_bytes())
    epochs = dict(member_epochs)
    if recorded and (recorded.get("kind"), recorded.get("fingerprint")) != (source["kind"], source["fingerprint"]):
        raise ValueError("평가 입력과 학습한 자료의 지문이 다릅니다.")
    if source["kind"] == "dataset":
        dataset_id = (recorded or source)["id"]
        epochs[dataset_id] = lock["epoch_utc"]
    rows = {}
    for record in records:
        if record["split"] not in ("TRAIN", "VAL"):
            continue
        key = record["source_dataset"] if source["kind"] == "collection" else dataset_id
        epoch = as_utc(epochs[key]) + timedelta(seconds=record["start_s"])
        rows[record["id"]] = dict(dataset_id=key, epoch_utc=epoch.isoformat().replace("+00:00", "Z"))
    return rows


def _validation_ids(dataset, limit):
    ids = dataset.ids("VALID")
    # GRACE-FO 원본과 그 투영에서는 기능 시험 인자를 받더라도 전체 VAL을 평가한다.
    return ids if getattr(dataset, "requires_filter_scales", False) else ids[:limit]


def evaluate_job(job):
    from stage2_web.cluster.capabilities import _version

    started = monotonic()
    settings = json.loads((job / "evaluation.json").read_bytes())
    root = Path(settings["dataset"])
    run = Path(settings["run"])
    folder = Path(settings["output"])
    folder.mkdir(exist_ok=True, parents=True)
    marker = folder / "result.json"
    write_json(marker, dict(state="running"))
    for orphan in folder.glob(".result.json.*.tmp"):
        orphan.unlink(missing_ok=True)
    for name in ("attitude.npz", "sensor.npz", "attitude.partial", "sensor.partial"):
        (folder / name).unlink(missing_ok=True)
    payload = Path(settings["model"]).read_bytes()
    digest = sha256(payload).hexdigest()
    config = json.loads((run / "config.json").read_bytes())
    threads = settings["threads"]
    processes = settings.get("mekf_processes", threads)
    if not 1 <= processes <= threads:
        raise EvaluationError("MEKF 프로세스 수는 작업 스레드 수 이하여야 합니다.")
    torch.set_num_threads(threads)
    saved = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
    options = checkpoint_options(saved, config=config)
    method = _method(config)
    gain = None if method == "sensor" else load_gain(BytesIO(payload), allow_mag_gate=True,
                                                     allow_diagnostic=bool(diagnostic_reason(options)))
    sensor = None if method.startswith("raw") else load_sensor(BytesIO(payload))
    norm = None if sensor is None else saved["norm"]
    source = settings["source"]
    roots = settings["member_roots"] or None
    profile = config["dataset"]["profile"]
    ds = TrainingData(root, profile, member_roots=roots, cache_mib=128)
    validate_checkpoint_timing(saved, ds.gyro_nominal_hz, config.get("gyro_dt_input"))
    ds = with_dt_input(ds, config.get("gyro_dt_input"))
    if (ds.manifest_sha256, ds.split_sha256) != (config["dataset"]["manifest_sha256"], config["dataset"]["split_sha256"]):
        raise EvaluationError("평가 입력과 학습한 자료의 지문이 다릅니다.")
    rows = _identity(root, settings.get("member_epochs", {}), source, config.get("training_source"))
    ids = _validation_ids(ds, settings.get("max_windows"))
    if not ids:
        raise EvaluationError("입력 투영에 평가할 VALID 창이 필요합니다.")

    def progress(done, total):
        write_json(job / "evaluation_progress.json", dict(done=done, total=total))

    progress(0, len(ids))
    # 단일 스레드로 시작한 작업자는 자체 MEKF를 실행할 수 있다.
    # 여러 스레드로 추론한 작업자는 MEKF 한 개를 요청해도 단일 스레드 자식을 사용한다.
    pool_size = processes if threads > 1 else None
    stats = _measure(ds, ids, rows, gain=gain, sensor=sensor, norm=norm, folder=folder, compact=True,
                     mekf_processes=pool_size, member_roots=roots, progress=progress, start=options["start"],
                     initial_state=options.get("initial_state"))
    files = ["attitude.npz"] + (["sensor.npz"] if sensor is not None else [])
    recorded_options = options_for_record(options, config=config)
    if "mag_gate" in saved:
        info = saved["mag_gate"]
        recorded_options.update(mag_gate=info["form"], mag_gate_training=info["training"])
    result = dict(state="complete", profile=profile, method=method, options=recorded_options,
                  checkpoint_sha256=digest, fingerprint=source["fingerprint"], source_kind=source["kind"],
                  manifest_sha256=ds.manifest_sha256, split_sha256=ds.split_sha256, window_ids=ids,
                  dataset_ids=[rows[i]["dataset_id"] for i in ids], epochs=[rows[i]["epoch_utc"] for i in ids],
                  windows=len(ids), selection_sha256=selection_digest(ids, rows, source),
                  training_code_sha256=config.get("code_sha256"), inference_code_sha256=code_sha256(),
                  evaluator_sha256=sha256_file(Path(__file__)), output_sha256={f: sha256_file(folder / f) for f in files},
                  evaluated_by=dict(node_id=settings["node_id"], app_version=_version(), numpy=np.__version__,
                                    torch=str(torch.__version__), threads=threads,
                                    mekf_processes=processes if sensor is not None else 0, seconds=monotonic() - started),
                  **stats)
    if any(k in recorded_options for k in SCALE_FIELDS):
        result["scale_description"] = scale_description(recorded_options,
            uses_cnn=sensor is not None and options.get("gyro_nn") != "affine", uses_gain=gain is not None)
    write_json(marker, result)
    return result
