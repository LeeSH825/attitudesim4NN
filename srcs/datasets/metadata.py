"""센서 데이터셋의 분할 기록, 창별 파일 경로와 SHA-256, 최종 목록을 기록한다."""

import json
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep

import numpy as np

from .generation_source import equivalent_grid_hash
from .split import as_utc

if "." in __package__:
    from ..configs import stage3, truth as truth_config
else:
    from configs import stage3, truth as truth_config


def sha256_file(path):
    """파일의 실제 바이트를 읽어 SHA-256을 64자리 16진수로 돌려준다."""
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def sensor_source_hashes(sensor_dir):
    """파일명 순서로 센서 모듈의 내용과 이름을 함께 해시한다. 재현에 필요한 개별 해시도 반환한다."""
    files = {f"srcs/sensors/{path.name}": sha256_file(path)
             for path in sorted(Path(sensor_dir).glob("*.py"), key=lambda path: path.name)}
    if not files:
        raise ValueError(f"센서 생성기의 Python 소스 파일을 찾을 수 없습니다: {sensor_dir}")
    return _sensor_digest(files), files


def _sensor_digest(files):
    inventory = "".join(f"{digest}  {name}\n" for name, digest in files.items())
    return sha256(inventory.encode("utf-8")).hexdigest()


def _json_number_or_array(value):
    """계수나 표본 번호에 사용한 NumPy 형식을 JSON의 수와 목록으로 바꾼다."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"{type(value).__name__} 형식은 데이터셋 JSON에 저장할 수 없습니다.")


def write_json(path, value):
    """UTF-8, LF, 두 칸 들여쓰기로 JSON을 쓰고 완성된 임시 파일로 교체한다."""
    path = Path(path)
    temp = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp",
                                delete=False, mode="w", encoding="utf-8", newline="\n") as stream:
            temp = Path(stream.name)
            # 사용자 식별자의 유니코드는 JSON 이스케이프로 보존해 CP949 환경에서도 읽을 수 있게 한다.
            json.dump(value, stream, default=_json_number_or_array, ensure_ascii=True,
                      indent=2, allow_nan=False)
            stream.write("\n")
        # Windows에서는 다른 프로세스(실시간 검사 등)가 방금 만든 대상 파일을 잠시 열어 두는 동안
        # 교체가 WinError 5/32/33으로 거부된다. 그 경우에만 약 10초까지 다시 시도한다.
        for delay in (0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 3.2):
            try:
                temp.replace(path)
                break
            except PermissionError as exc:
                if getattr(exc, "winerror", None) not in (5, 32, 33):
                    raise
                sleep(delay)
        else:
            temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def write_receipt(root, record, profile_names):
    """저장된 창의 npz를 해시하고 manifest에도 넣을 창 레코드를 돌려준다."""
    if record["split"] == "GUARD":
        raise ValueError("GUARD 창에는 데이터 파일이나 저장 영수증이 없습니다.")
    root = Path(root)
    folder = Path("windows") / f"{record['id']:04d}"

    def file_entry(name):
        relative = folder / name
        return {"path": relative.as_posix(), "sha256": sha256_file(root / relative)}

    truth, field = file_entry("truth.npz"), file_entry("field_reference.npz")
    receipt = {
        **record, "truth": truth["path"], "truth_sha256": truth["sha256"],
        "field": field["path"], "field_sha256": field["sha256"],
        "profiles": {name: file_entry(f"{name}.npz") for name in profile_names},
    }
    write_json(root / folder / "receipt.json", receipt)
    return receipt


def write_split_lock(root, split, *, epoch_utc, duration_s, window_s, receipt_rows,
                     timestamp_file_sha256=None, physical_parent_id=None):
    """분할 기준의 시각·수신 행 수·원본 파일 해시와 GUARD를 포함한 전체 창을 고정한다."""
    epoch_text = as_utc(epoch_utc).isoformat().replace("+00:00", "Z")
    if split.get("window_policy") == "scenario_group":
        lock = {
            **split, "schema": "scenario-group-windows-v1", "epoch_utc": epoch_text, "duration_s": duration_s,
            "physical_parent_id": physical_parent_id or f"mission:{epoch_text}:{duration_s}s",
            "independent_parent_count": 1,
            "rule": "Save all complete windows. Read TRAIN, VALID or TEST from the saved collection version.",
        }
        write_json(Path(root) / "split_lock.json", lock)
        return lock
    lock = {
        "schema": "bee-profile-split-v1",
        "epoch_utc": epoch_text,
        "duration_s": duration_s,
        "window_s": window_s,
        "physical_parent_id": physical_parent_id if physical_parent_id is not None
                              else f"mission:{epoch_text}:{duration_s}s",
        "independent_parent_count": 1,
        "rule": ("A receipt in [start_s, end_s) marks a TEST window. Reserve guard_windows "
                 "neighbors on either side, keeping other TEST windows. Of the N remaining "
                 "windows in time order, assign the first floor(train_fraction * N) to TRAIN "
                 "and the rest to VAL. When guard_train_val_boundary is true and both groups "
                 "exist, move the last TRAIN window to GUARD. Discard the final incomplete window."),
        "timestamp_field_used": "received_utc" if timestamp_file_sha256 is not None else "receipt_s",
        "timestamp_file_sha256": timestamp_file_sha256,
        "receipt_rows": receipt_rows,
    }
    for key in ("train_fraction", "guard_windows", "guard_train_val_boundary",
                "test", "train", "valid", "guard", "validation_selection_ids", "tail_policy", "records"):
        lock[key] = split[key]
    write_json(Path(root) / "split_lock.json", lock)
    return lock


def write_manifest(root, records, profile_sigmas, *, seed, window_s, duration_s,
                   sensor_dir, prepare_path, model, noise_scale, source_manifest_sha256=None, sensor_profiles=None,
                   torquer_term=None, sampling):
    """분할·창 목록을 대조한 뒤 재현 설정과 READY manifest를 차례로 쓴다.

    profile_sigmas에는 실제 생성한 프로파일별 백색 잡음 표준편차(rad/s, µT)가 들어간다.
    sensor_dir 안의 모든 Python 파일과 창 저장 코드 prepare_path를 기록한다.
    저장된 데이터 생성 결과를 입력으로 사용했다면 source_manifest_sha256에 해당 목록의 해시를 기록한다.
    """
    root = Path(root)
    split_path = root / "split_lock.json"
    with split_path.open(encoding="utf-8") as stream:
        lock = json.load(stream)
    # 전체 분할과 같은 시간순이어야 하며, 저장 대상 누락은 READY 발행 전에 잡는다.
    expected = [row for row in lock["records"] if row["split"] != "GUARD"]
    if (len(records) != len(expected)
            or any(any(record.get(k) != v for k, v in row.items())
                   for row, record in zip(expected, records))):
        raise ValueError("manifest 창 목록과 순서가 split_lock의 저장 대상과 일치해야 합니다.")
    if any(record["profiles"].keys() != profile_sigmas.keys() for record in records):
        raise ValueError("각 창의 프로파일 목록이 manifest의 profile_sigmas와 일치해야 합니다.")

    rng_rule = ("White noise uses PCG64 with SeedSequence([seed, rng_id, window_id, sensor_id]) "
                f"and (N, 3) standard normal draws. Gyro sensor_id={stage3.GYRO_WHITE_ID}, "
                f"mag sensor_id={stage3.MAG_WHITE_ID}.")
    if model != "noise_only":
        rng_rule += (" Slow bias uses independent mission-long PCG64 streams with "
                     f"SeedSequence([seed, rng_id, bias_id]). Gyro bias_id={stage3.GYRO_BIAS_ID}, "
                     f"mag bias_id={stage3.MAG_BIAS_ID}. Each stream draws an initial (3,) standard "
                     "normal vector and (N, 3) standard normal innovations in time order. "
                     "Bias state continues through GUARD windows.")
    protocol = {
        "physical_parent_id": lock["physical_parent_id"],
        "duration_s": duration_s, "window_s": window_s,
        "seed": seed, "sensor_model": model, "noise_scale": noise_scale,
        "gyro_rate_hz": sampling.gyro, "mag_rate_hz": sampling.mag,
        "rng_rule": rng_rule,
    }
    if lock.get("window_policy") == "scenario_group":
        protocol.update(window_policy="scenario_group", counts={"unassigned": len(records)})
    else:
        protocol.update(counts={key: len(lock[key]) for key in ("test", "train", "valid", "guard")},
                        validation_selection_ids=lock["validation_selection_ids"])
    if model != "noise_only":
        protocol["earth_radius_m"] = stage3.EARTH_RADIUS_M
        protocol["nonlinear_reference_uT"] = stage3.NONLINEAR_REFERENCE_UT
    if sensor_profiles is not None:
        protocol["sensor_profiles"] = sensor_profiles
    write_json(root / "protocol.json", protocol)
    generator_sha, generator_files = sensor_source_hashes(sensor_dir)
    configs = {f"srcs/configs/{p.name}": sha256_file(p) for p in (Path(stage3.__file__), Path(truth_config.__file__))}
    prepare_path = Path(prepare_path)
    prepare_name = f"srcs/{prepare_path.parent.name}/{prepare_path.name}"
    prepare_sha = sha256_file(prepare_path)
    if sampling == truth_config.LEGACY_RATES:
        # 기존 격자의 수치 지문과 이번 생성에 사용한 실제 소스 이력을 함께 보관한다.
        write_json(root / "generation_source.json", {
            "gyro_rate_hz": sampling.gyro, "mag_rate_hz": sampling.mag,
            "files_sha256": {**generator_files, **configs, prepare_name: prepare_sha},
        })
        generator_files = {k: equivalent_grid_hash(k, v) for k, v in generator_files.items()}
        generator_sha = _sensor_digest(generator_files)
        configs = {k: equivalent_grid_hash(k, v) for k, v in configs.items()}
        prepare_sha = equivalent_grid_hash(prepare_name, prepare_sha)
    manifest = {
        "schema": "bee-profile-data-v1", "status": "READY",
        "duration_s": duration_s, "window_s": window_s, "seed": seed,
        "sensor_model": model, "noise_scale": noise_scale,
        "split_sha256": sha256_file(split_path),
        "protocol_sha256": sha256_file(root / "protocol.json"),
        "source_parent_id": lock["physical_parent_id"],
        "source_manifest_sha256": source_manifest_sha256,
        "source_profiles_sha256": sha256_file(root / "profiles.json"),
        "source_generator": "srcs/sensors/*.py", "generator_sha256": generator_sha,
        "generator_files_sha256": generator_files,
        "generator_hash_format": "SHA-256 of UTF-8 lines '<file_sha256>  <path>\\n', sorted by filename",
        "config_files_sha256": configs,
        "source_prepare": prepare_path.name, "prepare_sha256": prepare_sha,
        "profile_sigmas": profile_sigmas, "records": records,
    }
    if sampling != truth_config.LEGACY_RATES:
        manifest.update(gyro_nominal_hz=sampling.gyro, mag_rate_hz=sampling.mag)
    if lock.get("window_policy") == "scenario_group":
        manifest["window_policy"] = lock["window_policy"]
    if sensor_profiles is not None:
        manifest["sensor_profiles"] = sensor_profiles
    if torquer_term is not None:
        manifest["torquer_term"] = torquer_term
    write_json(root / "manifest.json", manifest)
    return manifest
