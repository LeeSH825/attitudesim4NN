"""저장된 궤도·자세 참값을 읽어 센서 데이터셋으로 연결한다."""

import json
from pathlib import Path

import numpy as np

from .metadata import sha256_file

if "." in __package__:
    from ..configs.truth import LEGACY_RATES, SamplingRates
    from ..configs.stage3 import (NOISE_SCALE, RECEIPTS_PATH, SEED,
                                  SENSOR_MODEL_PATH, WINDOW_S, validate_sensor_settings)
else:
    from configs.truth import LEGACY_RATES, SamplingRates
    from configs.stage3 import (NOISE_SCALE, RECEIPTS_PATH, SEED,
                                SENSOR_MODEL_PATH, WINDOW_S, validate_sensor_settings)


_TRUTH_KEYS = (
    "t_gyro_edges_s", "q_true_wxyz", "omega_true_BI_B", "t_mag_s",
    "mag_true_B_uT", "B_I_uT", "r_I_m",
)


def _truth_chunks(root, first, last, sampling):
    """참값 청크 파일을 저장 순서로 한 개씩 연다. 인접 경계의 자세는 창 판독기가 연결한다."""
    from .windows import truth_rates

    for index in range(first, last + 1):
        with np.load(root / "truth" / f"chunk-{index:05d}.npz", allow_pickle=False) as data:
            chunk = {key: data[key] for key in _TRUTH_KEYS}
        edges = chunk["t_gyro_edges_s"]
        if len(edges) < 2 or truth_rates(chunk, int(edges[-1] - edges[0])) != sampling:
            raise ValueError("저장된 참값 표본 수와 실행 설정의 주파수가 일치하지 않습니다.")
        yield chunk
        del chunk


def write_stage2_dataset(source_dir, out_dir, *, window_s=WINDOW_S, seed=SEED, noise_scale=NOISE_SCALE,
                         profiles=SENSOR_MODEL_PATH, timestamps_path=RECEIPTS_PATH, sensor_profiles=None,
                         window_policy="beacon", torquer_term=None, disturbances=None):
    """데이터 생성 결과 ZIP을 푼 폴더 또는 웹 작업 폴더로부터 센서 창을 저장한다.

    source_dir 안의 manifest.json 및 environment/run.json에서 기간과 UTC epoch를
    복원한다. 환경은 일조 판정에 쓰는 시각·위성 위치·태양 위치만 메모리에 보관한다.
    profiles는 기본 센서 설정을 바꿀 때 쓰는 설정 딕셔너리 또는 파일 경로다.
    sensor_profiles는 센서 종류별로 실제 생성할 장치 이름 목록이다.
    """
    from .writer import write_dataset

    validate_sensor_settings()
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
    stored = config.get("truth", {})
    if "gyro_rate_hz" in stored or "mag_rate_hz" in stored:
        rates = SamplingRates.checked(stored.get("gyro_rate_hz"), stored.get("mag_rate_hz"))
    else:
        rates = LEGACY_RATES
    if (counts["gyro_samples"] != rates.gyro * duration or counts["mag_samples"] != rates.mag * duration
            or counts["environment_samples"] != duration + 1):
        raise ValueError(f"센서 데이터셋 설정과 일치하는 자이로 {rates.gyro} Hz, 자력계 {rates.mag} Hz, 환경 1 Hz 참값이 필요합니다.")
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

    extra = {}
    if disturbances is not None:
        if "." in __package__:
            from ..disturbances.dataset import write_dataset
            from ..disturbances.settings import uses_attitude_rates
        else:
            from disturbances.dataset import write_dataset
            from disturbances.settings import uses_attitude_rates
        if uses_attitude_rates(disturbances):
            # 자세 구간별 발생률을 쓸 때만 참값 기록에서 구간표를 구해 설정과 함께 넘긴다.
            if "." in __package__:
                from ..disturbances.attitude_segments import SOURCE, truth_segments
                from ..disturbances.events import SegmentedSettings
            else:
                from disturbances.attitude_segments import SOURCE, truth_segments
                from disturbances.events import SegmentedSettings
            disturbances = SegmentedSettings(disturbances, truth_segments(manifest, config, duration), SOURCE)
        extra["disturbances"] = disturbances
    return write_dataset(
        out_dir, _truth_chunks(root, first, last, rates), duration, profiles=profiles,
        window_s=window_s, seed=seed, noise_scale=noise_scale, env=env, epoch_utc=config["epoch_utc_iso"],
        timestamps_path=timestamps_path, physical_parent_id=f"stage2-run-sha256:{sha256_file(run_path)}",
        source_manifest_sha256=sha256_file(manifest_path), sensor_profiles=sensor_profiles, window_policy=window_policy,
        torquer_term=torquer_term, **extra,
    )
