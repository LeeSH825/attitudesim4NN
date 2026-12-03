"""학습 실행의 VALID 창을 평가하고 초별 자세·센서 오차를 저장한다."""

import argparse
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for name in ("eval", "baseline"):
        sub = subs.add_parser(name)
        sub.add_argument("--runtime", required=True, type=Path)
        sub.add_argument("--out", required=True, type=Path)
        sub.add_argument("--collection")
        sub.add_argument("--dataset", type=Path)
        sub.add_argument("--max-windows", type=int)
        sub.add_argument("--threads", default=1, type=int)
        if name == "eval":
            sub.add_argument("runs", nargs="+", type=Path)
        else:
            sub.add_argument("--profile", required=True)
    args = parser.parse_args()
    if args.threads < 1 or (args.max_windows is not None and args.max_windows < 1):
        parser.error("스레드 수와 창 수는 양수여야 합니다.")
    return args


if __name__ == "__main__":
    args = _arguments()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = str(args.threads)

import numpy as np
import torch

from checks.compare_options_segments import partner_ids, prepare_segments, roll_lanes, selection_digest
from srcs.attitude.quaternion import qangle, qconj, qexp, qmul, qnormalize
from srcs.datasets.collection_split import fingerprint
from srcs.datasets.metadata import sha256_file, write_json
from srcs.filters.acquisition import RAW60_SECONDS
from srcs.filters.sensor_nn_mekf import run_sensor_nn_mekf
from srcs.filters.split_filter import run_split
from srcs.filters.split_gain import load_gain
from srcs.filters.tracking import run_mekf_window
from srcs.sensors.calibration import load_sensor
from srcs.training.artifacts import code_sha256
from srcs.training.data import TrainingData, make_batch
from srcs.training.gain import _advance, _sensor_outputs
from srcs.training.options import DIAGNOSTIC_SOURCES, checkpoint_options, diagnostic_reason
from srcs.training.sensors import sensor_outputs


def _digest(record):
    return sha256(json.dumps(record, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def _web_data(window):
    width = len(window["mag_raw_uT"])
    return dict(window, gyro_t_s=np.arange(1, width * 10 + 1) / 10,
                mag_t_s=np.arange(1, width + 1, dtype=np.float64))


def _agreement(predicted, expected):
    angles = qangle(predicted, expected)
    if predicted.shape != expected.shape or not np.isfinite(angles).all() or angles.max() > 1e-9:
        raise ValueError(f"웹 추론 경로와 초별 자세가 다릅니다 (최대 {angles.max():.12g} rad).")
    return float(angles.max())


def _increment_errors(gyro, truth):
    steps = qexp(0.1 * gyro).reshape(-1, 10, 4)
    seconds = steps[:, 0].copy()
    for index in range(1, 10):
        seconds = qmul(seconds, steps[:, index])
    # 시간 순서를 유지하는 누적곱으로 모든 초의 시작·끝 자세를 구한다.
    stride = 1
    while stride < len(seconds):
        seconds[stride:] = qmul(seconds[:-stride], seconds[stride:])
        stride *= 2
    prefix = np.vstack(([1., 0., 0., 0.], qnormalize(seconds)))
    result = {}
    for duration in (1, 10, 60):
        error = np.full(len(seconds), np.nan)
        start = np.arange(RAW60_SECONDS, len(seconds) - duration + 1)
        end = start + duration
        if start.size:
            predicted = qmul(qconj(prefix[start]), prefix[end])
            reference = qmul(qconj(truth[start]), truth[end])
            error[end - 1] = np.rad2deg(qangle(predicted, reference))
        result[f"gyro_integral_{duration}s_deg"] = error
    return result


def sensor_metrics(window, gyro, mag, norm):
    raw = window["gyro_raw_rad_s"]
    omega = window["gyro_true_rad_s"]
    field = window["mag_true_B_uT"]
    mode = norm.get("gyro_nn", "legacy") if norm is not None else "raw"
    cap_fraction = np.full(len(mag), np.nan)
    if mode in ("legacy", "affine_cnn"):
        if mode == "legacy":
            base, cap = raw, norm["gyro_cap_rad_s"]
        else:
            base = (raw - norm["gyro_b"]) @ np.asarray(norm["gyro_S_inv"]).T
            cap = np.asarray(norm["gyro_u_cap"])
        cap_fraction = (abs(gyro - base) >= 0.95 * cap).reshape(-1, 10, 3).mean(axis=(1, 2))
    angle = np.arctan2(np.linalg.norm(np.cross(mag, field), axis=-1), np.sum(mag * field, axis=-1))
    return dict(_increment_errors(gyro, window["q_true_wxyz"]),
                gyro_error_deg_s=np.rad2deg((gyro - omega).reshape(-1, 10, 3).mean(axis=1)),
                gyro_truth_deg_s=np.rad2deg(omega.reshape(-1, 10, 3).mean(axis=1)),
                cap_fraction=cap_fraction, mag_angle_deg=np.rad2deg(angle),
                mag_size_uT=np.linalg.norm(mag, axis=-1) - np.linalg.norm(field, axis=-1))


def _mean_attitude(ds, rows):
    moment = np.zeros((4, 4))
    for i in ds.ids("TRAIN"):
        if not rows[i]["intervals_s"]:
            q = qnormalize(ds.window(i)["q_true_wxyz"][61::60])
            moment += q.T @ q
    return np.linalg.eigh(moment)[1][:, -1] if moment.any() else None


def _split_lane(ds, ids, gain, sensor):
    prefix = np.stack([ds.acquisition(i)["q_prefix"] for i in ids])
    parts = [prefix]
    state = gain.initial_state(torch.as_tensor(prefix[:, -1]).to(gain.mag_scale_uT))
    for start in range(RAW60_SECONDS, ds.window_s, 30):
        inputs, labels = make_batch(ds, ids, start, min(30, ds.window_s - start), include_qinit=False)
        outputs = _sensor_outputs(gain, sensor, inputs)
        state, posterior = _advance(gain, state, inputs, outputs, labels=labels)
        parts.append(posterior.numpy())
    return np.concatenate(parts, axis=1)


def _correct_lane(ds, ids, sensor):
    gyro, mag = [], []
    for start in range(0, ds.window_s, 30):
        inputs, _ = make_batch(ds, ids, start, min(30, ds.window_s - start), sensor_only=True)
        corrected = sensor_outputs(sensor, inputs, return_hidden=False)
        gyro.append(corrected.gyro.numpy())
        mag.append(corrected.mag.numpy())
    return np.concatenate(gyro, axis=1), np.concatenate(mag, axis=1)


@torch.no_grad()
def _measure(ds, ids, rows, *, gain, sensor, norm, folder):
    baseline = gain is None and sensor is None
    rolled = gain is not None and gain.split.feature_control == "batch_roll"
    oracle = gain is not None and bool(DIAGNOSTIC_SOURCES.intersection(gain.split.feature_sources))
    center = _mean_attitude(ds, rows) if baseline else None
    if not baseline and not rolled and len(ds.ids("VALID")) < 2:
        raise ValueError("웹 추론과 비교할 VALID 창 두 개가 필요합니다.")
    # 한 창만 저장할 때에도 둘째 창에서 웹 추론 일치 여부를 확인한다.
    checked = [] if baseline or rolled else ds.ids("VALID")[:2]
    work = list(dict.fromkeys([*ids, *checked]))
    selected = set(ids)
    arrays, metrics = defaultdict(list), defaultdict(list)
    agreement = {}
    lanes = roll_lanes(ids, rows) if rolled else [work[start:start + 4] for start in range(0, len(work), 4)]
    for lane in lanes:
        if gain is not None:
            split_q = _split_lane(ds, lane, gain, sensor)
        if sensor is not None:
            gyro, mag = _correct_lane(ds, lane, sensor)
        for pos, i in enumerate(lane):
            data = _web_data(ds.window(i))
            truth = data["q_true_wxyz"][1:]
            if gain is not None:
                if i in checked:
                    expected = run_split(data, ds.sigmas, gain, sensor, chunk_s=30, initial="raw60",
                                         allow_diagnostic=oracle)
                    diff = _agreement(split_q[pos], expected["qhat_wxyz"])
                    agreement["split"] = max(agreement.get("split", 0.), diff)
                if i in selected:
                    arrays["split_err_deg"].append(np.rad2deg(qangle(split_q[pos], truth)))
            if sensor is not None or baseline:
                g, m = (data["gyro_raw_rad_s"], data["mag_raw_uT"]) if baseline else (gyro[pos], mag[pos])
                corrected = dict(data, gyro_raw_rad_s=g, mag_raw_uT=m)
                initial = "raw60" if baseline else ds.acquisition(i)
                result = run_mekf_window(corrected, ds.sigmas, initial=initial)["qhat_wxyz"]
                if sensor is not None and i in checked:
                    expected = run_sensor_nn_mekf(data, ds.sigmas, sensor, initial="raw60")
                    diff = _agreement(result, expected["qhat_wxyz"])
                    agreement["mekf"] = max(agreement.get("mekf", 0.), diff)
                if i in selected:
                    arrays["mekf_err_deg"].append(np.rad2deg(qangle(result, truth)))
                    for key, value in sensor_metrics(data, g, m, norm).items():
                        metrics[key].append(value)
                    if center is not None:
                        arrays["train_mean_err_deg"].append(np.rad2deg(qangle(center, truth)))
    identity = dict(window_ids=ids, dataset_ids=[rows[i]["dataset_id"] for i in ids],
                    epochs=[rows[i]["epoch_utc"] for i in ids])
    details = {}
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
    if not all(np.isfinite(values).all() for values in arrays.values()):
        raise FloatingPointError("유한하지 않은 자세 오차가 있습니다.")
    maximum = None if rolled else max(agreement.values(), default=0.)
    np.savez(folder / "attitude.npz", **identity, **arrays, method=method, err_deg=primary,
             agreement_max_rad=np.nan if rolled else maximum, **details)
    if metrics:
        np.savez(folder / "sensor.npz", **identity, **metrics)
    return dict(rms_deg=float(np.sqrt(np.square(primary).mean(axis=1)).mean()),
                agreement_max_rad=maximum, agreement_by_method_rad=agreement, agreement_window_ids=checked,
                train_mean_wxyz=None if center is None else center.tolist(), **details)


def _source_id(config, args):
    if config is None:
        return _digest([args.collection, str(args.dataset), str(args.runtime.resolve())])
    source = config.get("training_source") or {}
    return _digest([source.get("fingerprint"), source.get("id") if source.get("kind") == "dataset" else None,
                    config["dataset"]["manifest_sha256"], config["dataset"]["split_sha256"]])


def _method(cfg):
    if "sensor_nn" not in cfg:
        return "sensor"
    name = "raw" if not cfg["sensor_nn"] else "joint" if cfg["joint"] else "frozen"
    if not cfg["features"]:
        return name
    injection = cfg.get("injection", "film")
    return name + "+" + ("FiLM" if injection == "film" else injection)


def _incomplete(out, run):
    return out / (run.name + "-" + _digest(str(run.resolve()))[:12] + "-incomplete") / "result.json"


def _evaluate(args, run, layout=None):
    from checks.compare_options_source import check_destination, comparison_layout, evaluation_source

    layout = layout or comparison_layout(args.runtime)
    out = check_destination(args.out, layout.runtime, layout.generation, args.dataset, run)
    if run is None:
        config = None
        digest, path = None, None
        key = f"baseline-{_digest([args.profile, _source_id(None, args)])[:16]}"
    else:
        run = run.resolve()
        try:
            if run.parent.name == "web_stage9" and not (run / "web_result.json").is_file():
                raise ValueError("웹 학습의 완료 표식이 없습니다.")
            config = json.loads((run / "config.json").read_bytes())
            if not isinstance(config, dict):
                raise ValueError("학습 설정은 JSON 객체여야 합니다.")
            path = run / ("best.pt" if "sensor_nn" in config else "pretrain_selected.pt")
            payload = path.read_bytes()
            digest = sha256(payload).hexdigest()
        except Exception as exc:
            failure = _incomplete(out, run)
            failure.parent.mkdir(parents=True, exist_ok=True)
            write_json(failure, dict(state="failed", run_path=str(run), error=str(exc)))
            raise
        _incomplete(out, run).unlink(missing_ok=True)
        key = f"{run.name}-{digest[:12]}"
    folder = out / key
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / "result.json"
    metadata = dict(checkpoint_sha256=digest, run_path=str(run) if run else None,
                    evaluator_sha256=_digest([sha256_file(Path(__file__).with_name(name)) for name in
                                              ("compare_options_eval.py", "compare_options_segments.py",
                                               "compare_options_source.py")]),
                    inference_code_sha256=code_sha256(), training_code_sha256=(config or {}).get("code_sha256"))
    try:
        gain = sensor = norm = None
        if config is not None:
            saved = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
            options = checkpoint_options(saved, config=config)
            profile = config["dataset"]["profile"]
            method = _method(config)
            if method != "sensor":
                gain = load_gain(BytesIO(payload), allow_diagnostic=bool(diagnostic_reason(options)))
            if not method.startswith("raw"):
                sensor = load_sensor(BytesIO(payload))
                norm = saved["norm"]
        else:
            profile, method, options = args.profile, "baseline", {}
        source_folder = out / "sources" / _source_id(config, args)
        root, members, windows, source = evaluation_source(
            layout, source_folder, config=config, collection=args.collection, dataset=args.dataset)
        input_dir = source_folder / "input"
        segments = prepare_segments(input_dir)
        ds = TrainingData(root, profile, member_roots=members, cache_mib=128)
        rows = {row["window_id"]: row for row in windows}
        ids = ds.ids("VALID")[:args.max_windows]
        if not ids or any(rows[i]["split"] != "VALID" for i in ids):
            raise ValueError("입력 투영에 평가할 VALID 창이 필요합니다.")
        source_fingerprint = source["fingerprint"]
        metadata.update(profile=profile, method=method, options=options, fingerprint=source_fingerprint,
                        source_kind=source["kind"],
                        input=str(input_dir.relative_to(out)), manifest_sha256=ds.manifest_sha256,
                        split_sha256=ds.split_sha256, window_ids=ids,
                        selection_sha256=selection_digest(ids, rows, source),
                        segments_sha256=fingerprint([segments[str(i)] for i in ids]),
                        missing_contact_metadata=[i for i in rows if not rows[i]["contact_recorded"]])
        if marker.is_file():
            old = json.loads(marker.read_bytes())
            files = {"attitude.npz", "sensor.npz"} if sensor is not None or config is None else {"attitude.npz"}
            hashes = old.get("output_sha256")
            if (old.get("state") == "complete" and all(old.get(k) == v for k, v in metadata.items())
                    and isinstance(hashes, dict) and hashes.keys() == files
                    and all((folder / k).is_file() and sha256_file(folder / k) == v for k, v in hashes.items())):
                print(f"완료된 평가를 건너뜁니다. {folder}")
                return old
        write_json(marker, dict(metadata, state="running"))
        stats = _measure(ds, ids, rows, gain=gain, sensor=sensor, norm=norm, folder=folder)
        files = ["attitude.npz"]
        if sensor is not None or config is None:
            files.append("sensor.npz")
        result = dict(metadata, **stats, state="complete", output_sha256={k: sha256_file(folder / k) for k in files})
        write_json(marker, result)
        delta = stats["agreement_max_rad"]
        agreement = "웹 경로 일치 확인 해당 없음" if delta is None else f"웹 경로 최대 차이 {delta:.3g} rad"
        print(f"{folder.name}  VALID RMS {stats['rms_deg']:.7g}°  {agreement}")
        return result
    except Exception as exc:
        write_json(marker, dict(metadata, state="failed", error=str(exc)))
        raise


def main(args):
    from checks.compare_options_source import check_destination, comparison_layout

    layout = comparison_layout(args.runtime)
    check_destination(args.out, layout.runtime, layout.generation, args.dataset, *getattr(args, "runs", []))
    torch.set_num_threads(args.threads)
    failures = 0
    for run in getattr(args, "runs", [None]):
        try:
            _evaluate(args, run, layout)
        except Exception as exc:
            failures += 1
            print(f"평가 실패 ({run or args.collection}): {exc}", flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main(args))
