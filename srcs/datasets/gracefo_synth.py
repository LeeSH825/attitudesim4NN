"""실측 GRACE-FO 묶음과 같은 시각·궤도·기준 자세로 센서 관측을 다시 만든다."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .collection_split import fingerprint
from .gracefo_import import FIELD_KEYS, GYRO_NOMINAL_HZ, ROW_KEYS, SPLIT_KEYS, TRUTH_KEYS, check_window_arrays, preparation_item
from .metadata import sensor_source_hashes, sha256_file, write_json, write_receipt
from .windows import profile_filename
from .writer import _publish

if "." in __package__:
    from ..filters.mekf import sensor_variances
    from ..sensors.gracefo_replay import gyro_white_sigma, replay_window, temperature_terms_status
    from ..sensors.profiles import GRACEFO_SATELLITES, GRACEFO_SENSOR_MODEL_PATH, load_sensor_config
else:
    from filters.mekf import sensor_variances
    from sensors.gracefo_replay import gyro_white_sigma, replay_window, temperature_terms_status
    from sensors.profiles import GRACEFO_SATELLITES, GRACEFO_SENSOR_MODEL_PATH, load_sensor_config


OTHER_PROFILES = ("BNO086_RAW_REFERENCE", "MTI2_COMMON_SPEC")
TIME_KEYS = ("gyro_start_s", "gyro_t_s", "gyro_arrival_s", "mag_t_s")


def _profile_and_noise(name, satellite, measured_noise):
    sensor_variances(measured_noise)
    if any(not isinstance(measured_noise.get(k), str) or not measured_noise[k].strip()
           for k in ("gyro_source", "mag_source")):
        raise ValueError("합성을 만들려면 실측 묶음에 자이로와 자력계 각각의 필터 잡음 출처가 있어야 합니다.")
    if name in GRACEFO_SATELLITES:
        if GRACEFO_SATELLITES[name] != satellite:
            raise ValueError("실측 위성과 GRACE-FO 센서 프로파일의 위성 번호가 다릅니다.")
        return load_sensor_config(GRACEFO_SENSOR_MODEL_PATH)["profiles"][name], measured_noise.copy()
    if name not in OTHER_PROFILES:
        raise ValueError("재생에는 GRACE-FO 1·2, BNO086 또는 MTi-2 프로파일을 선택하세요.")
    profile = load_sensor_config()["profiles"][name]
    asd = profile["gyro"]["noise_asd_deg_s_sqrt_hz"]
    source = "프로파일 백색 잡음(같은 구간 재생, 8 Hz)"
    return profile, dict(gyro_rad_s=np.deg2rad(asd) * np.sqrt(GYRO_NOMINAL_HZ / 2),
                         mag_uT=profile["mag"]["noise_rms_uT"], gyro_source=source, mag_source=source)


def _checked_bytes(source, relative, digest):
    path = (source / relative).resolve()
    if not path.is_relative_to(source):
        raise ValueError("실측 묶음의 파일 경로가 묶음 폴더를 벗어났습니다.")
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != digest:
        raise ValueError(f"실측 묶음의 파일 내용과 SHA-256이 다릅니다. {relative}")
    return payload


def _locked_records(manifest, lock):
    rows = {row["id"]: row for row in manifest["records"]}
    ids = [item["id"] for item in lock["records"]]
    if (not ids or any(type(i) is not int or i < 1 for i in ids)
            or len(ids) != len(set(ids)) or set(ids) != rows.keys() or len(rows) != len(manifest["records"])):
        raise ValueError("실측 창 번호와 고정 분할의 창 번호를 확인하세요.")
    if (lock["guard"] or lock["validation_selection_ids"] != lock["valid"]
            or lock["physical_parent_id"] != manifest["source_parent_id"]
            or lock["window_s"] != manifest["window_s"]):
        raise ValueError("실측 묶음의 원본 식별자, 창 길이 및 전체 VALID 선택을 확인하세요.")
    for item in lock["records"]:
        row = rows[item["id"]]
        if (row["split"] not in SPLIT_KEYS or row["end_s"] - row["start_s"] != manifest["window_s"]
                or any(row[key] != item[key] for key in ROW_KEYS)):
            raise ValueError("실측 창의 이름·시각·분할이 고정 분할 기록과 다릅니다.")
    for split, key in SPLIT_KEYS.items():
        if len(lock[key]) != len(set(lock[key])) or set(lock[key]) != {i for i in ids if rows[i]["split"] == split}:
            raise ValueError("실측 창과 고정 분할의 소속이 다릅니다.")
    return [rows[i] for i in ids]


def _replay_arrays(row, archive, keys):
    values = {}
    for key in keys:
        with preparation_item(row, key):
            value = archive[key]
            if row["split"] == "TEST" and value.dtype != np.float64:
                raise ValueError("실수 배열 형식을 확인하세요.")
            values[key] = value
    return values


def replay_sample_times(source, rows, measured_profile, parent, init_window, *, check_cancelled=None):
    """창에 속한 표본과 초기 자이로 이력을 분리하여 임무 시각으로 모은다."""
    from srcs.disturbances import SampleTimeline

    samples = {"gyro": [], "mag": []}
    histories = []
    for row in sorted(rows, key=lambda item: item["start_s"]):
        if check_cancelled is not None:
            check_cancelled()
        entry = row["profiles"][measured_profile]
        with preparation_item(row, "센서 표본 시각"):
            payload = _checked_bytes(source, entry["path"], entry["sha256"])
            with np.load(BytesIO(payload), allow_pickle=False) as archive:
                times = _replay_arrays(row, archive, ("gyro_t_s", "mag_t_s"))
            for kind in samples:
                local = times[kind + "_t_s"]
                if local.ndim != 1 or not np.isfinite(local).all() or np.any(np.diff(local) <= 0):
                    raise ValueError("창 안의 센서 시각은 증가하는 유한한 수여야 합니다.")
                mission = row["start_s"] + local
                samples[kind].append(mission[(local > 0) & (mission <= row["end_s"])])
                if kind == "gyro":
                    histories.append(mission[local <= 0])
    return SampleTimeline({k: np.concatenate(v) for k, v in samples.items()}, {"gyro": np.concatenate(histories)},
                          saved_starts=[r["start_s"] for r in rows], window_s=parent["window_s"],
                          duration_s=parent["duration_s"], init_window=init_window)


def replay_disturbance_record(settings, seed, realization, name, parent, rows, timeline):
    from srcs.disturbances import realize

    record = realize(settings, seed, parent["duration_s"], {name: ["gyro", "mag"]},
                     saved_starts=[row["start_s"] for row in rows], window_s=parent["window_s"],
                     native=True, sample_times=timeline, realization=realization)
    record["window_starts_s"] = {str(row["id"]): row["start_s"] for row in rows}
    return record


def _write_window(source, output, row, measured_profile, name, profile, seed, realization, no_temperature_terms,
                  state=None):
    reference = _checked_bytes(source, row["field"], row["field_sha256"])
    truth = _checked_bytes(source, row["truth"], row["truth_sha256"])
    entry = row["profiles"][measured_profile]
    measured = _checked_bytes(source, entry["path"], entry["sha256"])
    with (np.load(BytesIO(measured), allow_pickle=False) as obs,
          np.load(BytesIO(truth), allow_pickle=False) as targets,
          np.load(BytesIO(reference), allow_pickle=False) as field):
        if not (set(TIME_KEYS) <= set(obs.files) and set(TRUTH_KEYS) <= set(targets.files)
                and {"time_s", *FIELD_KEYS} <= set(field.files)):
            raise ValueError("실측 창에 재생에 필요한 시각, 기준값 또는 토커 전류 배열이 없습니다.")
        times = _replay_arrays(row, obs, TIME_KEYS)
        references = _replay_arrays(row, targets, TRUTH_KEYS)
        fields = _replay_arrays(row, field, FIELD_KEYS)
        if not np.array_equal(field["time_s"], times["mag_t_s"]):
            raise ValueError("자력계 시각과 기준장 시각이 다릅니다.")
        delta = None
        if state is not None:
            mission = {k: row["start_s"] + times[k] for k in ("gyro_t_s", "mag_t_s")}
            if state.record.get("field_injection") == "before_response":
                delta = state.field_vector(name, mission["mag_t_s"])
        raw = replay_window(profile, times, references, fields, seed=seed, window_id=row["id"],
                            realization=realization, no_temperature_terms=no_temperature_terms, field_delta_uT=delta)
        if state is not None:
            dt = times["gyro_t_s"] - times["gyro_start_s"]
            sigmas = {"gyro_rad_s": gyro_white_sigma(profile, dt)[:, None], "mag_uT": profile["mag"]["noise_rms_uT"]}
            baseline = raw.pop("mag_baseline_uT", None)
            ids, components = state.apply(name, profile["rng_id"], row["id"], {**raw, **mission}, sigmas,
                                          baseline_mag=baseline)
        check_window_arrays({**times, **raw, **references, **fields}, row["end_s"] - row["start_s"], row["id"])
    folder = output / "windows" / f"{row['id']:04d}"
    folder.mkdir()
    (folder / "truth.npz").write_bytes(truth)
    (folder / "field_reference.npz").write_bytes(reference)
    np.savez_compressed(folder / f"{name}.npz", **times, **raw)
    metadata = {key: row[key] for key in ROW_KEYS}
    metadata.update(gyro_samples=len(times["gyro_t_s"]), extraction_record_sha256=row["extraction_record_sha256"])
    if state is not None:
        files = {}
        if ids:
            path = folder / ("disturbance_" + profile_filename(name))
            np.savez_compressed(path, **components)
            files[name] = {"path": path.relative_to(output).as_posix(), "sha256": sha256_file(path)}
        metadata["disturbance"] = {"ids": ids, "files": files}
        state.record["windows"][str(row["id"])] = ids
    return write_receipt(output, metadata, [name])


def synthesize_gracefo(source, destination, *, profile, seed, realization, no_temperature_terms, progress=None,
                       disturbances=None, check_cancelled=None):
    """선택한 실현의 전체 창을 임시 폴더에 만든 뒤 완성된 v2 묶음을 발행한다."""
    if any(type(n) is not int or n < 0 for n in (seed, realization)):
        raise ValueError("시드와 실현 번호에는 0 이상의 정수를 입력하세요.")
    source, dest = Path(source).resolve(), Path(destination).absolute()
    if dest.exists() or dest.is_symlink() or dest.resolve().is_relative_to(source):
        raise ValueError("실측 묶음 밖에 합성 자료를 쓸 새 폴더를 지정하세요.")
    payload = (source / "manifest.json").read_bytes()
    parent = json.loads(payload)
    if (parent.get("schema") != "bee-profile-data-v2" or parent.get("status") != "READY"
            or parent.get("data_kind") != "실측" or parent.get("satellite") not in ("GF1", "GF2")
            or parent.get("gyro_nominal_hz") != GYRO_NOMINAL_HZ):
        raise ValueError("공칭 8 Hz의 준비 완료된 GF1 또는 GF2 실측 v2 묶음을 지정하세요.")
    satellite = parent["satellite"]
    measured_profile = f"GRACE-FO-{satellite}"
    sensor, sigmas = _profile_and_noise(profile, satellite, parent["profile_sigmas"][measured_profile])
    temperature = temperature_terms_status(sensor, no_temperature_terms=no_temperature_terms)
    locked = _checked_bytes(source, "split_lock.json", parent["split_sha256"])
    lock = json.loads(locked)
    rows = _locked_records(parent, lock)
    protocol = json.loads(_checked_bytes(source, "protocol.json", parent["protocol_sha256"]))
    channels = {"gyro": [profile], "mag": [profile]}
    protocol["sensor_profiles"] = channels
    state = None
    if disturbances is not None and disturbances != "none":
        from srcs.disturbances import WindowState
        from srcs.disturbances.settings import canonical

        choice = canonical(disturbances, parent["duration_s"], {profile: ["gyro", "mag"]}, native=True)
        timeline = replay_sample_times(source, rows, measured_profile, parent, choice["init_window"],
                                       check_cancelled=check_cancelled)
        state = WindowState(replay_disturbance_record(choice, seed, realization, profile, parent, rows, timeline))
        del timeline
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".gracefo-", dir=dest.parent) as temporary:
        root = Path(temporary) / "dataset"
        (root / "windows").mkdir(parents=True)
        records = []
        for row in rows:
            with preparation_item(row, "합성 센서 배열"):
                records.append(_write_window(source, root, row, measured_profile, profile, sensor, seed, realization,
                                             no_temperature_terms, state))
            if progress is not None:
                progress(len(records), len(rows))
        (root / "split_lock.json").write_bytes(locked)
        write_json(root / "protocol.json", protocol)
        generator_sha, generator_files = sensor_source_hashes(Path(__file__).resolve().parents[1] / "sensors")
        manifest = dict(parent, data_kind="합성", records=records, sensor_profiles=channels,
                        name=f"GRACE-FO 합성 {satellite} · {profile} · seed {seed} · 실현 {realization} "
                             f"({lock['epoch_utc'][:7]}, {parent['window_s']:,g} s)",
                        source_manifest_sha256=sha256(payload).hexdigest(),
                        profile_name=profile, profile=sensor, profile_sha256=fingerprint(sensor),
                        seed=seed, realization=realization, no_temperature_terms=no_temperature_terms,
                        temperature_terms_status=temperature, profile_sigmas={profile: sigmas},
                        rng_rule="창마다 (시드, 프로파일 난수 번호, 창 번호, 실현 번호, 채널 번호)로 독립 PCG64 생성",
                        slow_bias_rule="창마다 첫 표본은 정상분포에서 새로 뽑고 실제 이웃 시각 차이로 전파",
                        gyro_sigma_rule="각 구간 ASD[rad/s/√Hz] × √(1/(2·dt)), dt = 구간 끝 − 시작 [s]",
                        extraction_files_sha256=parent["generator_files_sha256"],
                        source_generator="srcs/sensors/*.py", generator_sha256=generator_sha,
                        generator_files_sha256=generator_files,
                        protocol_sha256=sha256_file(root / "protocol.json"),
                        source_prepare=Path(__file__).name, prepare_sha256=sha256_file(__file__))
        if disturbances is not None:
            manifest["disturbance_selection"] = state.record["settings"] if state else "none"
        if state is not None:
            from srcs.disturbances.dataset import write_history

            manifest["disturbances"] = write_history(root, state.record)
        write_json(root / "manifest.json", manifest)
        _publish(root, dest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, exit_on_error=False)
    parser.add_argument("source", type=Path, help="원본 실측 v2 묶음")
    parser.add_argument("destination", type=Path, help="합성 묶음을 쓸 새 폴더")
    parser.add_argument("--profile", required=True, help="GRACE-FO, BNO086 또는 MTi-2 프로파일 이름")
    parser.add_argument("--seed", type=int, required=True, help="난수 시드")
    parser.add_argument("--realization", type=int, required=True, help="실현 번호")
    parser.add_argument("--no-temperature-terms", action="store_true", help="온도·태양전지·히터 항 끔(기준 온도로 고정)")
    try:
        synthesize_gracefo(**vars(parser.parse_args()))
    except argparse.ArgumentError:
        parser.exit(2, "실측 폴더와 새 폴더, --profile 이름, --seed 정수, --realization 정수를 지정하세요. "
                       "온도·태양전지·히터 항을 끄려면 --no-temperature-terms를 추가하세요.\n")
    except KeyError as exc:
        parser.exit(1, f"실측 묶음에서 재생에 필요한 항목을 찾을 수 없습니다. {exc}\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"합성 묶음을 만들지 못했습니다. {exc}\n")


if __name__ == "__main__":
    main()
