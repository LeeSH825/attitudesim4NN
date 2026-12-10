"""교란을 선택한 데이터셋을 쓴다.

datasets.writer.write_dataset의 검증·원자적 공개, _write_windows의 창 순회,
datasets.stage2.write_stage2_dataset의 입력 읽기 및 검사를 원본과 같은 순서로 수행한다.
프로파일, 분할, 해시, 영수증 및 manifest는 원래의 함수를 공유한다.
"""

from collections import Counter
import json
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..configs import stage3
from ..datasets.metadata import sha256_file, write_json, write_manifest, write_receipt, write_split_lock
from ..datasets.split import as_utc, scenario_windows, split_windows
from ..datasets.stage2 import _truth_chunks
from ..datasets.windows import TruthWindowSource, profile_filename, window_arrays
from ..datasets.writer import _profile_channels, _profile_settings, _publish, _receipt_source
from ..sensors import measurements, simulation
from ..sensors.profiles import SENSOR_MODEL_SCHEMA
from . import WindowState, realize
from .field_stream import FieldStream


def _write_windows(root, records, truth_window, profiles, channels, model, env, seed, width, noise_scale,
                   sigmas, history, torquer_term):
    get_truth = truth_window if callable(truth_window) else TruthWindowSource(truth_window)
    state = WindowState(history)
    streams = {}
    if model:
        before_response = history.get("field_injection") == "before_response"
        for name, kinds in channels.items():
            options = dict(config=profiles, seed=seed, window_s=width, noise_scale=noise_scale, channels=kinds,
                           torquer_term=torquer_term)
            if before_response and "mag" in kinds:
                streams[name] = FieldStream(env, name, state=state, **options)
            else:
                streams[name] = simulation.SensorStream(env, name, **options)
    receipts = []
    (root / "windows").mkdir()
    # 꼬리에도 적용된 표본 수를 세되, 파일과 영수증은 완전한 저장 창에만 만든다.
    end = records[-1]["end_s"]
    duration = int(history["mission_duration_s"])
    if end < duration and history["disturbances"]:
        records = [*records, dict(id=records[-1]["id"] + 1, start_s=end, end_s=duration, split="TAIL")]
    for row in records:
        truth = get_truth(row["start_s"], row["end_s"])
        save = row["split"] not in ("GUARD", "TAIL")
        raw = {name: stream.sample(truth, include_gyro_bias=save, include_mag_bias=save)
               for name, stream in streams.items()}
        if not save and not history["disturbances"]:
            continue
        folder = root / "windows" / f"{row['id']:04d}"
        if save:
            folder.mkdir()
            truth_npz, field_npz = window_arrays(truth, row["start_s"], row["end_s"])
            np.savez_compressed(folder / "truth.npz", **truth_npz)
            np.savez_compressed(folder / "field_reference.npz", **field_npz)
        files, window_ids = {}, set()
        for name, kinds in channels.items():
            profile = profiles["profiles"][name]
            if model:
                arrays = raw[name]
            else:
                rngs = measurements.sensor_rngs(seed, profile["rng_id"], row["id"])
                arrays = measurements.sensor_output(truth, profile, *rngs, noise_scale, channels=kinds)
            baseline = getattr(streams.get(name), "baseline_mag", None)
            ids, components = state.apply(name, profile["rng_id"], row["id"], arrays, sigmas[name],
                                          baseline_mag=baseline, saved=save)
            if save:
                np.savez_compressed(folder / profile_filename(name), **arrays)
                if ids:
                    path = folder / ("disturbance_" + profile_filename(name))
                    np.savez_compressed(path, **components)
                    files[name] = {"path": path.relative_to(root).as_posix(), "sha256": sha256_file(path)}
                    window_ids.update(ids)
        if save:
            ids = sorted(window_ids)
            history["windows"][str(row["id"])] = ids
            receipt = write_receipt(root, row, channels)
            receipt["disturbance"] = {"ids": ids, "files": files}
            write_json(folder / "receipt.json", receipt)
            receipts.append(receipt)
    return receipts


def write_history(root, history):
    """창별 적용을 마친 교란 기록을 쓰고 manifest에 넣을 요약을 반환한다."""
    write_json(root / "disturbances.json", history)
    summary = {
        "schema": history["schema"], "file": "disturbances.json",
        "sha256": sha256_file(root / "disturbances.json"), "count": len(history["disturbances"]),
        "by_kind": dict(Counter(event["kind"] for event in history["disturbances"])),
        "windows": sum(bool(ids) for ids in history["windows"].values()),
        "ids_encoding": history["ids_encoding"], "init_window": history["init_window"],
    }
    if "field_injection" in history:
        summary["field_injection"] = history["field_injection"]
    return summary


def write_dataset(out_dir, truth_window, duration_s, receipt_s=None, profiles=None, window_s=stage3.WINDOW_S,
                  seed=stage3.SEED, *, epoch_utc, env=None, timestamps_path=None, noise_scale=stage3.NOISE_SCALE,
                  physical_parent_id=None, source_manifest_sha256=None, sensor_profiles=None,
                  window_policy="beacon", disturbances, torquer_term=None):
    """교란 설정과 같은 시드로 실현한 측정값 및 창 영수증을 한꺼번에 공개한다."""
    dest = Path(out_dir).expanduser().absolute()
    if dest.is_symlink() or (dest.exists() and (not dest.is_dir() or any(dest.iterdir()))):
        raise FileExistsError(f"새 데이터셋 폴더 또는 빈 폴더를 지정하세요: {dest}")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("난수 시드는 0 이상의 정수여야 합니다.")
    stage3.validate_sensor_settings()
    epoch = as_utc(epoch_utc)
    if window_policy == "scenario_group":
        if receipt_s is not None:
            raise ValueError("시나리오 단위 분할과 비콘 수신 시각을 함께 지정할 수 없습니다.")
        split = scenario_windows(duration_s, window_s)
        timestamp_sha = None
    elif window_policy == "beacon":
        offsets, timestamp_sha = _receipt_source(receipt_s, timestamps_path, epoch)
        split = split_windows(offsets, duration_s, window_s)
    else:
        raise ValueError(f"알 수 없는 데이터 창 배정 방식입니다: {window_policy}")
    if not split["records"]:
        raise ValueError("데이터셋 기간에 완전한 창이 한 개 이상 있어야 합니다.")
    duration, width, seed = int(duration_s), split["window_s"], int(seed)
    config, model, available_sigmas = _profile_settings(profiles, noise_scale)
    channels = _profile_channels(available_sigmas, sensor_profiles, native=model)
    if sensor_profiles is not None:
        config = {**config, "profiles": {name: config["profiles"][name] for name in channels}}
    sigmas = {}
    for name, kinds in channels.items():
        keys = [stage3.SENSOR_TYPES[kind]["sigma_key"] for kind in kinds]
        sigmas[name] = {key: available_sigmas[name][key] for key in keys}
    if model and env is None:
        raise ValueError("그림자와 느린 바이어스를 계산하려면 같은 임무의 궤도·환경 env가 필요합니다.")

    starts = [row["start_s"] for row in split["records"] if row["split"] != "GUARD"]
    history = realize(disturbances, seed, duration, channels, saved_starts=starts, window_s=width, native=model)
    dest.parent.mkdir(parents=True, exist_ok=True)
    # 같은 파일시스템에서 완성본만 공개한다. 예외 발생 시 임시 출력만 정리되어 재실행할 수 있다.
    with TemporaryDirectory(prefix=".stage3-", dir=dest.parent) as temporary:
        root = Path(temporary) / "dataset"
        root.mkdir()
        write_json(root / "profiles.json", config)
        write_split_lock(root, split, epoch_utc=epoch, duration_s=duration, window_s=width,
                         receipt_rows=split["receipt_rows"], timestamp_file_sha256=timestamp_sha,
                         physical_parent_id=physical_parent_id)
        records = _write_windows(root, split["records"], truth_window, config, channels,
                                 model, env, seed, width, noise_scale, sigmas, history, torquer_term)
        manifest = write_manifest(
            root, records, sigmas, seed=seed, window_s=width, duration_s=duration,
            sensor_dir=Path(simulation.__file__).parent, prepare_path=__file__,
            model=SENSOR_MODEL_SCHEMA if model else "noise_only", noise_scale=noise_scale,
            source_manifest_sha256=source_manifest_sha256, sensor_profiles=sensor_profiles, torquer_term=torquer_term,
        )
        manifest["disturbances"] = write_history(root, history)
        write_json(root / "manifest.json", manifest)
        if dest.is_dir():
            dest.rmdir()  # 비어 있는 기존 폴더만 교체할 수 있다.
        _publish(root, dest)
    return manifest


def write_stage2_dataset(source_dir, out_dir, *, window_s=stage3.WINDOW_S, seed=stage3.SEED,
                         noise_scale=stage3.NOISE_SCALE, profiles=stage3.SENSOR_MODEL_PATH, timestamps_path=stage3.RECEIPTS_PATH, sensor_profiles=None,
                         window_policy="beacon", disturbances, torquer_term=None):
    """데이터 생성 결과 ZIP을 푼 폴더 또는 웹 작업 폴더로부터 센서 창을 저장한다.

    source_dir 안의 manifest.json 및 environment/run.json에서 기간과 UTC epoch를
    복원한다. 환경은 일조 판정에 쓰는 시각·위성 위치·태양 위치만 메모리에 보관한다.
    profiles는 기본 센서 설정을 바꿀 때 쓰는 설정 딕셔너리 또는 파일 경로다.
    sensor_profiles는 센서 종류별로 실제 생성할 장치 이름 목록이다.
    """
    stage3.validate_sensor_settings()
    root = Path(source_dir).expanduser()
    if not root.is_dir():
        raise NotADirectoryError(f"데이터 생성 결과 폴더 또는 results.zip을 푼 폴더를 지정해야 합니다: {root}")
    if not (root / "manifest.json").is_file() and (root / "data" / "manifest.json").is_file():
        root = root / "data"
    manifest_path = root / "manifest.json"
    run_path = root / "environment" / "run.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    run = json.loads(run_path.read_text(encoding="utf-8"))
    if manifest.get("format_version") != 1 or run.get("format_version") != 1:
        raise ValueError("manifest.json과 environment/run.json의 format_version은 1이어야 합니다.")

    counts = manifest["counts"]
    duration = counts["duration_s"]
    config = run["config"]
    if type(duration) is not int or duration < 0 or config["duration_s"] != duration:
        raise ValueError("manifest.json과 environment/run.json의 duration_s가 일치해야 합니다.")
    if (counts["gyro_samples"] != stage3.GYRO_HZ * duration or counts["mag_samples"] != stage3.MAG_HZ * duration
            or counts["environment_samples"] != duration + 1):
        raise ValueError(f"센서 데이터셋 설정과 일치하는 자이로 {stage3.GYRO_HZ} Hz, 자력계 {stage3.MAG_HZ} Hz, 환경 1 Hz 참값이 필요합니다.")
    first, last = manifest["truth"]["first_index"], manifest["truth"]["last_index"]
    if (type(first) is not int or type(last) is not int or first < 1 or last < first
            or counts["truth_chunks"] != last - first + 1):
        raise ValueError("참값 청크의 인덱스 범위와 개수를 확인해야 합니다.")

    env_path = root / "environment" / "environment.npz"
    # run.json은 초기 상태·실행 설정 및 환경 NPZ의 원래 해시를 함께 기록한다.
    if sha256_file(env_path) != run["environment_npz_sha256"]:
        raise ValueError(f"환경 데이터의 SHA-256이 {run_path}의 기록과 다릅니다.")
    with np.load(env_path, allow_pickle=False) as data:
        env = {key: data[key] for key in ("t_s", "r_I_m", "sun_I_m")}
    if (env["t_s"].shape != (duration + 1,) or env["r_I_m"].shape != (duration + 1, 3)
            or env["sun_I_m"].shape != (duration + 1, 3)):
        raise ValueError("환경 시각과 위치 배열의 크기가 실행 기간과 일치하지 않습니다.")

    return write_dataset(
        out_dir, _truth_chunks(root, first, last), duration, profiles=profiles, disturbances=disturbances,
        window_s=window_s, seed=seed, noise_scale=noise_scale, env=env, epoch_utc=config["epoch_utc_iso"],
        timestamps_path=timestamps_path, physical_parent_id=f"stage2-run-sha256:{sha256_file(run_path)}",
        source_manifest_sha256=sha256_file(manifest_path), sensor_profiles=sensor_profiles, window_policy=window_policy,
        torquer_term=torquer_term,
    )
