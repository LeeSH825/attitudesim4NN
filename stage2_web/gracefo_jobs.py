"""고정 분할을 유지하며 실측 묶음을 등록하고 생성 큐에서 합성 실현을 발행한다."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np

from srcs.configs.paths import RUNTIME_DIR
from srcs.datasets.gracefo_import import GYRO_NOMINAL_HZ, _sigmas, check_window_arrays, preparation_item
from srcs.datasets.gracefo_synth import (OTHER_PROFILES, _checked_bytes, _locked_records, _profile_and_noise,
                                         replay_disturbance_record, replay_sample_times, synthesize_gracefo)
from srcs.datasets.metadata import sha256_file
from srcs.disturbances.attitude_segments import USUAL_ONLY
from srcs.disturbances.settings import canonical, lock_attitudes
from srcs.sensors.gracefo_replay import temperature_terms_status
from srcs.sensors.profiles import GRACEFO_SATELLITES, GRACEFO_SENSOR_MODEL_PATH, load_sensor_config

from .filter_data import open_dataset, saved_file
from .jobs import _archive_files, _publish_output
from .runs import IDENTIFIER, own_storage, read_json, write_json


def _measured(doc):
    if (doc.get("schema") != "bee-profile-data-v2" or doc.get("status") != "READY"
            or doc.get("data_kind") != "실측" or doc.get("satellite") not in ("GF1", "GF2")
            or doc.get("gyro_nominal_hz") != GYRO_NOMINAL_HZ):
        raise ValueError("공칭 8 Hz의 준비 완료된 GF1 또는 GF2 실측 v2 묶음을 선택하세요.")
    return doc["satellite"]


def replay_profiles(satellite):
    profiles = load_sensor_config()["profiles"]
    grace = load_sensor_config(GRACEFO_SENSOR_MODEL_PATH)["profiles"]
    names = [name for name, sat in GRACEFO_SATELLITES.items() if sat == satellite]
    return [{"name": name, "label": {"BNO086_RAW_REFERENCE": "BNO086", "MTI2_COMMON_SPEC": "MTi-2"}.get(name, name),
             "requires_temperature_off": temperature_terms_status((grace if name in grace else profiles)[name],
                                          no_temperature_terms=True) == "적용"} for name in [*names, *OTHER_PROFILES]]


def _settings(manifest, lock):
    return {"duration_s": manifest["duration_s"], "epoch_utc_iso": lock["epoch_utc"], "orbit_source": "GNI1B",
            "spacecraft": {"model_tag": manifest["satellite"]}, "attitude": {"model": "SCA1B"}}


def replay_choice(payload):
    if "disturbances" not in payload:
        raise ValueError("센서 교란 넣기에서 넣지 않음 또는 넣음을 고르세요")
    return payload["disturbances"]


def _preview_replay(root, manifest, rows, name, seed, count, choice):
    if choice == "none":
        raise ValueError("센서 교란을 켜고 교란을 하나 이상 넣으세요.")
    timeline = replay_sample_times(root, rows, f"GRACE-FO-{manifest['satellite']}", manifest, choice["init_window"])
    runs, counts, warnings = [], [], []
    for index in range(count):
        record = replay_disturbance_record(choice, seed, index + 1, name, manifest, rows, timeline)
        counts.append(len(record["disturbances"]))
        if index in (0, count - 1):
            for event in record["disturbances"]:
                event["samples"][name] = event["saved_samples"][name] = timeline.count_samples(event)
                event["affected"][name] = None
            runs.append({"index": index, **record})
            warnings.extend(f"{index + 1}번째 실행 · {w}" for w in record["warnings"])
    return {"runs": runs, "warnings": warnings, "disturbance_counts": counts}


def replay_plan(store, payload, *, preview=False):
    choice = replay_choice(payload)
    key, name = payload.get("source_id"), payload.get("profile")
    seed, count, off = (payload.get(k) for k in ("seed", "realizations", "no_temperature_terms"))
    if not isinstance(key, str) or not IDENTIFIER.fullmatch(key):
        raise ValueError("앱에 등록된 실측 묶음을 선택하세요.")
    if type(seed) is not int or seed < 0 or type(count) is not int or count < 1:
        raise ValueError("시드는 0 이상의 정수, 실현 수는 1 이상의 정수로 입력하세요.")
    if type(off) is not bool or not isinstance(name, str):
        raise ValueError("센서 프로파일과 온도 항 선택을 확인하세요.")
    with open_dataset(store, key) as (root, manifest, _):
        sat = _measured(manifest)
        profile, _ = _profile_and_noise(name, sat, manifest["profile_sigmas"][f"GRACE-FO-{sat}"])
        temperature_terms_status(profile, no_temperature_terms=off)
        locked = json.loads(_checked_bytes(root, "split_lock.json", manifest["split_sha256"]))
        rows = _locked_records(manifest, locked)
        if choice != "none":
            # 측정 자세를 그대로 쓰므로 회전·지상국 지향 구간이 없다. «평소 자세 중» 칸만 열린다.
            choice = canonical(lock_attitudes(choice, USUAL_ONLY), manifest["duration_s"], {name: ["gyro", "mag"]},
                               native=True)
        if preview:
            return _preview_replay(root, manifest, rows, name, seed, count, choice)
        size = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
        return {"gracefo_replay": True, "name": f"GRACE-FO 합성 {sat} · {name} · seed {seed}",
                "count": 1, "replicas": count, "total_runs": count, "sensor_seed": seed, "source_id": key,
                "profile": name, "no_temperature_terms": off, "disturbances": choice,
                "source_manifest_sha256": sha256_file(root / "manifest.json"),
                "configuration": _settings(manifest, locked), "duration_s": manifest["duration_s"],
                "window_s": manifest["window_s"], "estimated_split_groups": 1, "estimated_bytes": 2 * size * count,
                "can_create": True}


def _archive(directory, manifest, settings_dir, check=None):
    data = directory / "data"
    summary = {"name": manifest["name"], "duration_s": manifest["duration_s"],
               "stage3": {"window_s": manifest["window_s"], "saved_windows": len(manifest["records"]),
                          "profiles": list(manifest["profile_sigmas"])}}
    if "disturbances" in manifest:
        details = manifest["disturbances"]
        keys = ("count", "by_kind", "windows", "init_window", "field_injection")
        summary["stage3"]["disturbances"] = {k: details[k] for k in keys if k in details}
    write_json(data / "manifest.json", {"stage3": {"manifest": "stage3/manifest.json"}, "counts": summary})
    files = _archive_files(data, data / "manifest.json", True)
    files.extend((settings_dir / name, name) for name in ("request.json", "configuration.json"))
    with ZipFile(directory / "results.zip", "x") as archive:
        for path, name in files:
            if check:
                check()
            archive.write(path, name, compress_type=ZIP_DEFLATED if path.suffix == ".json" else ZIP_STORED)
    summary["archive_bytes"] = (directory / "results.zip").stat().st_size
    return summary


def run_replay(directory, request, report):
    if not IDENTIFIER.fullmatch(request["source_id"]):
        raise ValueError("등록된 원본 실측 묶음 식별자를 확인하세요.")
    source = directory.parent / request["source_id"] / "data" / "stage3"
    if sha256_file(saved_file(source / "manifest.json")) != request["source_manifest_sha256"]:
        raise ValueError("작업을 등록한 뒤 원본 실측 묶음이 바뀌었습니다.")

    def check():
        if (directory / "cancel-replay").exists():
            raise ValueError("요청에 따라 합성 생성을 취소했습니다.")

    def progress(completed, total):
        check()
        report("sensors", 100 * completed / (total + 1))

    with TemporaryDirectory(prefix=".replay-", dir=directory) as temp:
        staged = Path(temp)
        check()
        manifest = synthesize_gracefo(source, staged / "data/stage3", progress=progress, check_cancelled=check,
                                      disturbances=request.get("disturbances"),
                                      **{k: request[k] for k in ("profile", "seed", "realization", "no_temperature_terms")})
        report("archive", 100 * len(manifest["records"]) / (len(manifest["records"]) + 1))
        summary = _archive(staged, manifest, directory, check)
        check()
        _publish_output(staged / "results.zip", directory / "results.zip")
        try:
            _publish_output(staged / "data", directory / "data")
        except OSError:
            _publish_output(directory / "results.zip", staged / "results.zip")
            raise
    return summary


def register_measured(source, layout, *, check=None):
    """창 영수증·해시·분할을 대조하고 일반 실행과 같은 디렉터리에 원자적으로 등록한다."""
    source = Path(source).resolve()
    if layout.jobs.resolve() != layout.jobs:
        raise ValueError("앱의 생성 폴더 경로를 확인하세요.")
    layout.jobs.mkdir(parents=True, exist_ok=True)
    if layout.jobs.resolve().is_relative_to(source):
        raise ValueError("등록할 실측 묶음은 앱의 생성 폴더와 분리된 폴더로 지정하세요.")
    key = uuid4().hex
    with TemporaryDirectory(prefix=".register-", dir=layout.jobs) as temp:
        staged = Path(temp) / key
        dest = staged / "data/stage3"
        dest.mkdir(parents=True)
        payload = saved_file(source / "manifest.json").read_bytes()
        doc = json.loads(payload)
        sat = _measured(doc)
        profile = f"GRACE-FO-{sat}"
        channels = {"gyro": [profile], "mag": [profile]}
        if doc["sensor_profiles"] != channels or set(doc["profile_sigmas"]) != {profile}:
            raise ValueError("실측 위성과 기록된 센서 프로파일이 다릅니다.")
        noise = doc["profile_sigmas"][profile]
        if noise != _sigmas(None):
            _sigmas(noise)
        (dest / "manifest.json").write_bytes(payload)
        for filename, digest in (("split_lock.json", doc["split_sha256"]), ("protocol.json", doc["protocol_sha256"])):
            (dest / filename).write_bytes(_checked_bytes(source, filename, digest))
        lock = read_json(dest / "split_lock.json")
        protocol = read_json(dest / "protocol.json")
        if (protocol["sensor_profiles"] != channels or protocol["physical_parent_id"] != doc["source_parent_id"]
                or protocol["validation_selection_ids"] != lock["validation_selection_ids"]
                or any(protocol[k] != doc[k] or lock[k] != doc[k] for k in ("duration_s", "window_s"))):
            raise ValueError("실측 묶음의 생성 기록과 고정 분할이 다릅니다.")
        for row in _locked_records(doc, lock):
            if check:
                check()
            relative = Path("windows") / f"{row['id']:04d}"
            (dest / relative).mkdir(parents=True)
            with preparation_item(row, "receipt.json"):
                receipt = saved_file(source / relative / "receipt.json").read_bytes()
                if json.loads(receipt) != row or set(row["profiles"]) != {profile}:
                    raise ValueError("실측 창의 영수증과 목록이 다릅니다.")
                (dest / relative / "receipt.json").write_bytes(receipt)
            entry = row["profiles"][profile]
            arrays = {}
            for filename, path, digest in (("truth.npz", row["truth"], row["truth_sha256"]),
                                            ("field_reference.npz", row["field"], row["field_sha256"]),
                                            (f"{profile}.npz", entry["path"], entry["sha256"])):
                with preparation_item(row, filename):
                    if path != (relative / filename).as_posix():
                        raise ValueError("실측 창의 파일 이름 또는 폴더가 올바르지 않습니다.")
                    content = _checked_bytes(source, path, digest)
                    (dest / path).write_bytes(content)
                if row["split"] != "TEST":
                    with np.load(BytesIO(content), allow_pickle=False) as series:
                        arrays.update({k: series[k] for k in series.files})
            if arrays:
                if not np.array_equal(arrays["time_s"], arrays["mag_t_s"]):
                    raise ValueError("자력계 시각과 기준장 시각이 다릅니다.")
                check_window_arrays(arrays, doc["window_s"], row["id"])
        settings = _settings(doc, lock)
        write_json(staged / "configuration.json", settings)
        write_json(staged / "request.json", {"name": doc["name"], "source_manifest_sha256": sha256_file(dest / "manifest.json")})
        write_json(staged / "summary.json", _archive(staged, doc, staged, check))
        write_json(staged / "job.json", {"id": key, "name": doc["name"], "created_at": datetime.now(timezone.utc).isoformat(),
                   "epoch_utc_iso": settings["epoch_utc_iso"], "orbit_source": settings["orbit_source"],
                   "attitude_model": "SCA1B", "duration_s": doc["duration_s"], "status": "done", "stage": "done", "progress": 100})
        _publish_output(staged, layout.jobs / key)
    return key


def main():
    from .storage import StorageSettings

    parser = argparse.ArgumentParser(description="앱을 종료한 뒤 준비된 GRACE-FO 실측 묶음을 등록합니다.")
    parser.add_argument("source", type=Path, help="등록할 실측 v2 묶음 폴더")
    parser.add_argument("--data-dir", type=Path, default=RUNTIME_DIR, help="앱의 실행 상태 폴더")
    args = parser.parse_args()
    try:
        with ExitStack() as stack:
            stack.enter_context(own_storage(args.data_dir))
            storage = StorageSettings(args.data_dir.resolve())
            stack.callback(storage.close)
            layout = storage.start()
            print(layout.jobs / register_measured(args.source, layout) / "data/stage3")
    except (KeyError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"실측 묶음을 등록하지 못했습니다. {exc}\n")


if __name__ == "__main__":
    main()
