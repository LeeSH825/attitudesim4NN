"""참값과 센서 출력을 같은 전역 창에 맞춰 센서 데이터셋으로 저장한다."""

from collections.abc import Mapping
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

import numpy as np

from .metadata import sha256_file, write_json, write_manifest, write_receipt, write_split_lock
from .split import as_utc, read_receipt_seconds, scenario_windows, split_windows
from .windows import TruthWindowSource, profile_filename, window_arrays, window_sensor_times

if "." in __package__:
    from ..configs import stage3
    from ..sensors import measurements, simulation
    from ..sensors.profiles import (SENSOR_MODEL_SCHEMA, load_sensor_config, profile_enabled,
                                    profile_sigmas, validate_profiles)
else:
    from configs import stage3
    from sensors import measurements, simulation
    from sensors.profiles import (SENSOR_MODEL_SCHEMA, load_sensor_config, profile_enabled,
                                  profile_sigmas, validate_profiles)


def _profile_settings(profiles, noise_scale, *, gyro_hz):
    """파일·메모리 설정에 같은 검사를 적용하고 저장할 파일명과 표본 잡음 크기를 정한다."""
    if isinstance(profiles, Mapping):
        profiles = validate_profiles(profiles)
    else:
        profiles = load_sensor_config(stage3.SENSOR_MODEL_PATH if profiles is None else profiles)
    model = profiles.get("schema") == SENSOR_MODEL_SCHEMA
    active = {}
    filenames = set()
    for name, profile in profiles["profiles"].items():
        if not profile_enabled(profile, require_flag=model, name=name):
            continue
        filename = profile_filename(name).casefold()
        if filename in filenames:
            raise ValueError(f"프로파일 출력 파일명이 중복됩니다: {name}")
        filenames.add(filename)
        sg, sm = profile_sigmas(profile, noise_scale, gyro_hz=gyro_hz)
        active[name] = {"gyro_rad_s": float(sg), "mag_uT": float(sm)}
    if not active:
        raise ValueError("저장할 센서 프로파일을 하나 이상 활성화하세요.")
    return profiles, model, active


def _receipt_source(receipt_s, timestamps_path, epoch):
    """CSV를 지정한 경우 분할에 실제 사용한 수신 행과 파일 해시가 일치하게 한다."""
    if timestamps_path is None and receipt_s is not None:
        return receipt_s, None
    path = stage3.RECEIPTS_PATH if timestamps_path is None else Path(timestamps_path)
    digest = sha256_file(path)
    offsets = read_receipt_seconds(path, epoch)
    if digest != sha256_file(path):
        raise ValueError("수신 시각 CSV를 읽는 도중 파일 내용이 바뀌었습니다.")
    if receipt_s is not None and sorted(receipt_s) != sorted(offsets):
        raise ValueError("지정한 epoch에서 receipt_s와 수신 시각 CSV의 행이 일치하지 않습니다.")
    return offsets, digest


def _profile_channels(active, sensor_profiles, *, native):
    """센서별 선택을 장치 파일별 채널 목록으로 바꾼다. 과거 호출은 각 장치의 두 채널을 쓴다."""
    kinds = stage3.sensor_types_for_model(native=native)
    if sensor_profiles is None:
        return {name: list(kinds) for name in active}
    if not isinstance(sensor_profiles, Mapping) or not sensor_profiles or sensor_profiles.keys() - kinds.keys():
        raise ValueError("지원하는 센서 종류를 하나 이상 골라 생성할 프로파일 목록을 지정하세요.")
    by_profile = {}
    for kind, names in sensor_profiles.items():
        if not isinstance(names, list) or not names:
            raise ValueError(f"{kind}에 사용할 프로파일을 하나 이상 선택하세요.")
        for name in names:
            if not isinstance(name, str) or name not in active:
                raise ValueError(f"{kind}에 활성 프로파일을 지정하세요: {name!r}")
            channels = by_profile.setdefault(name, [])
            if kind in channels:
                raise ValueError(f"{kind} 프로파일 선택이 중복됩니다: {name}")
            channels.append(kind)
    return by_profile


def _window_source(source, duration, width):
    if callable(source):
        chunks = (source(left, min(duration, left + width)) for left in range(0, duration, width))
    else:
        chunks = source
    return TruthWindowSource(chunks)


def _write_windows(root, records, truth_window, profiles, channels, model, env, seed, width, noise_scale, torquer_term):
    sampling = truth_window.rates
    streams = {}
    if model:
        streams = {name: simulation.SensorStream(env, name, config=profiles, seed=seed, window_s=width,
                                                 noise_scale=noise_scale, channels=kinds, torquer_term=torquer_term, sampling=sampling)
                   for name, kinds in channels.items()}
    receipts = []
    (root / "windows").mkdir()
    for row in records:
        truth = truth_window(row["start_s"], row["end_s"])
        # GUARD에도 같은 참값을 공급해야 다음 저장 창의 온도와 느린 바이어스가 이어진다.
        save_bias = row["split"] != "GUARD"
        raw = {name: stream.sample(truth, include_gyro_bias=save_bias, include_mag_bias=save_bias)
               for name, stream in streams.items()}
        if row["split"] == "GUARD":
            continue
        folder = root / "windows" / f"{row['id']:04d}"
        folder.mkdir()
        truth_npz, field_npz = window_arrays(truth, row["start_s"], row["end_s"], sampling)
        np.savez_compressed(folder / "truth.npz", **truth_npz)
        np.savez_compressed(folder / "field_reference.npz", **field_npz)
        for name, kinds in channels.items():
            if model:
                arrays = raw[name]
            else:
                # 잡음만 쓰는 프로파일은 각 창의 번호만으로 같은 난수열을 재생할 수 있다.
                profile = profiles["profiles"][name]
                rngs = measurements.sensor_rngs(seed, profile["rng_id"], row["id"])
                arrays = measurements.sensor_output(truth, profile, *rngs, noise_scale, channels=kinds, gyro_hz=sampling.gyro)
            window_sensor_times(arrays, truth, row["start_s"], sampling)
            np.savez_compressed(folder / profile_filename(name), **arrays)
        receipts.append(write_receipt(root, row, channels))
    return receipts


def _publish(root, dest):
    """완성된 임시 폴더를 dest로 옮긴다.

    Windows에서는 다른 프로세스(실시간 검사 등)가 방금 쓴 파일을 잠시 열어 두는 동안
    폴더 이름 변경이 WinError 5/32/33으로 거부된다. 대상이 아직 없을 때만 약 10초까지 다시 시도한다.
    """
    for delay in (0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 4.0):
        try:
            root.rename(dest)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33) or dest.exists():
                raise
            sleep(delay)
    root.rename(dest)


def write_dataset(out_dir, truth_window, duration_s, receipt_s=None, profiles=None, window_s=stage3.WINDOW_S,
                  seed=stage3.SEED, *, epoch_utc, env=None, timestamps_path=None, noise_scale=stage3.NOISE_SCALE,
                  physical_parent_id=None, source_manifest_sha256=None, sensor_profiles=None,
                  window_policy="beacon", torquer_term=None):
    """참값에서 창별 NPZ와 분할·출처 목록을 저장하고 완성된 manifest를 반환한다.

    truth_window는 iter_truth_chunks의 출력, 0초부터의 참값 dict 또는
    (left, right) -> 참값 dict 함수다. 기본 확장 모델에는 같은 임무의 1 Hz env가 필요하다.
    epoch_utc에 이 참값의 임무 시작 UTC를 지정한다. 저장된 데이터 생성 결과는 write_stage2_dataset이 읽는다.
    sensor_profiles={"gyro": [장치명]}을 주면 자이로만 생성한다. 자력계만 선택하거나 함께 넣을 수도 있다.
    생략하면 모든 활성 프로파일의 자이로와 자력계를 함께 저장한다.
    receipt_s를 생략하면 timestamps_path(기본값은 고정 비콘 CSV)에서 수신 시각을 읽는다.
    window_s보다 짧은 마지막 구간은 split_lock.json에 기록한다.
    out_dir는 새 폴더 또는 빈 폴더여야 한다.
    """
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
    truth_window = _window_source(truth_window, duration, width)
    config, model, available_sigmas = _profile_settings(profiles, noise_scale, gyro_hz=truth_window.rates.gyro)
    channels = _profile_channels(available_sigmas, sensor_profiles, native=model)
    if sensor_profiles is not None:
        config = {**config, "profiles": {name: config["profiles"][name] for name in channels}}
    sigmas = {}
    for name, kinds in channels.items():
        keys = [stage3.SENSOR_TYPES[kind]["sigma_key"] for kind in kinds]
        sigmas[name] = {key: available_sigmas[name][key] for key in keys}
    if model and env is None:
        raise ValueError("그림자와 느린 바이어스를 계산하려면 같은 임무의 궤도·환경 env가 필요합니다.")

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
                                 model, env, seed, width, noise_scale, torquer_term)
        manifest = write_manifest(
            root, records, sigmas, seed=seed, window_s=width, duration_s=duration,
            sensor_dir=Path(simulation.__file__).parent, prepare_path=__file__,
            model=SENSOR_MODEL_SCHEMA if model else "noise_only", noise_scale=noise_scale,
            source_manifest_sha256=source_manifest_sha256, sensor_profiles=sensor_profiles, torquer_term=torquer_term,
            sampling=truth_window.rates,
        )
        if dest.is_dir():
            dest.rmdir()  # 비어 있는 기존 폴더만 교체할 수 있다.
        _publish(root, dest)
    return manifest
