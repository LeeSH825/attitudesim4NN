"""결정적 합성 창과 읽기 전용 묶음 시험 자료를 만든다."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import numpy as np

from srcs.attitude.quaternion import body, qexp, qmul, qnormalize
from srcs.datasets.collection_store import publish_version
from srcs.datasets.metadata import sha256_file, write_json, write_receipt


PROFILE = "MTI2_COMMON_SPEC"
GYRO_S = np.array([[1.01, -0.003, 0.004], [0.002, 0.996, -0.007], [0.001, 0.005, 1.02]])
GYRO_B = np.array([0.001, -0.002, 0.0005])


def _dataset(root, duration, splits, rotating, first=0):
    root = Path(root)
    epoch = datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(hours=first)
    records = []
    for i, split in enumerate(splits):
        n = i + first
        rng = np.random.default_rng(1000 + n)
        t = np.arange(1, duration * 10 + 1) / 10
        w = np.column_stack((np.sin(t / 9 + n), np.cos(t / 13), np.sin(t / 5 - n))) * 0.02
        if not rotating or n % 5 == 0:
            w[:] = 0
        q = np.empty((duration + 1, 4))
        q[0] = qexp(np.array([0.03, -0.01, 0.02]) * n)
        increments = qexp(w * 0.1).reshape(duration, 10, 4)
        per_second = increments[:, 0]
        for k in range(1, 10):
            per_second = qmul(per_second, increments[:, k])
        for j in range(duration):
            q[j + 1] = qnormalize(qmul(q[j], per_second[j]))
        secs = np.arange(1, duration + 1)
        field = np.column_stack((30 + 4 * np.cos(secs / 30), 12 + 7 * np.sin(secs / 27),
                                 -18 + 6 * np.cos(secs / 17 + n)))
        mag = body(q[1:], field)
        g = w @ GYRO_S.T + GYRO_B + rng.normal(scale=1e-6, size=w.shape)
        folder = root / "windows" / f"{i:04d}"
        folder.mkdir(parents=True)
        np.savez(folder / "truth.npz", gyro_true_rad_s=w, q_true_wxyz=q, mag_true_B_uT=mag)
        np.savez(folder / "field_reference.npz", time_s=i * duration + secs, B_I_uT=field)
        np.savez(folder / f"{PROFILE}.npz", gyro_t_s=i * duration + t, mag_t_s=i * duration + secs,
                 gyro_raw_rad_s=g, mag_raw_uT=mag + 0.3 + rng.normal(scale=0.1, size=mag.shape))
        records.append(write_receipt(root, dict(id=i, split=split, start_s=i * duration,
                                                end_s=(i + 1) * duration), [PROFILE]))
    valid = [i for i, sp in enumerate(splits) if sp == "VAL"]
    lock = dict(train=[i for i, sp in enumerate(splits) if sp == "TRAIN"], valid=valid,
                test=[i for i, sp in enumerate(splits) if sp == "TEST"], guard=[],
                validation_selection_ids=valid, epoch_utc=epoch.isoformat(), window_s=duration)
    write_json(root / "split_lock.json", lock)
    manifest = dict(schema="bee-profile-data-v1", status="READY", window_s=duration, records=records,
                    duration_s=duration * len(splits), profile_sigmas={PROFILE: dict(gyro_rad_s=1e-5, mag_uT=0.1)},
                    split_sha256=sha256_file(root / "split_lock.json"))
    write_json(root / "manifest.json", manifest)
    return epoch.isoformat(), records


def make_dataset(root, *, rotating=True, duration=120):
    """알려진 자이로 오차가 있는 TRAIN 네 창, VALID 두 창, TEST 한 창을 만든다."""
    _dataset(root, duration, ["TRAIN"] * 4 + ["VAL"] * 2 + ["TEST"], rotating)
    return Path(root)


def make_runtime(root, *, duration=120):
    """서로 독립된 세 시나리오를 TRAIN·VALID·TEST에 한 번씩 배정한다."""
    root = Path(root)
    members, groups = [], []
    for i, (split, count) in enumerate((("TRAIN", 3), ("VALID", 2), ("TEST", 1))):
        key = "f" * 32 if split == "TEST" else f"{i + 1:032x}"
        job = root / "jobs" / key
        directory = job / "data" / "stage3"
        epoch, rows = _dataset(directory, duration, ["UNASSIGNED"] * count, True, i * 3)
        intervals = [[duration + 71, duration + 103]] if i else []
        write_json(job / "job.json", dict(id=key, status="done", name=key))
        write_json(job / "summary.json", dict(station_visibility=dict(intervals_s=intervals,
                                                                       skipped_intervals_s=[], slew_s=7)))
        refs = [dict(id=r["id"], start_s=r["start_s"], end_s=r["end_s"], source_split="UNASSIGNED")
                for r in rows]
        members.append(dict(id=key, label=key, split=split, windows=refs, window_s=duration, epoch_utc=epoch,
                            manifest_sha256=sha256_file(directory / "manifest.json")))
        groups.append(dict(id=f"group-{i}", split=split, dataset_ids=[key]))
    counts = {m["split"]: dict(groups=1, datasets=1, windows=len(m["windows"])) for m in members}
    preview = dict(name="합성 묶음", preview_token="a" * 64, members=members, groups=groups, counts=counts)
    return publish_version(root, preview)["id"]


def legacy_run_settings(config, test_count):
    """이 고정 자료로 학습한 실행에서 기존 설정에 추가되는 기록을 대조한다."""
    return dict(mag_nn="legacy", seed=config["seed"], validation_windows=config["selected_validation_windows"],
                test_windows=test_count, gyro_rad_s=1e-5, mag_uT=0.1,
                gyro_source="데이터셋 profile_sigmas", mag_source="데이터셋 profile_sigmas")


def compare_recorded_artifact(reference, current, test_count):
    """추가 기록을 독립적으로 검증하고 기존 배열·설정은 같은 값인지 비교한다."""
    from checks.compare_default_training import compare_values
    from srcs.training.artifacts import load_checkpoint

    if reference.suffix == ".pt":
        before, after = (load_checkpoint(p) for p in (reference, current))
        if "config" not in before:
            compare_values(before, after, reference.name)
            if reference.read_bytes() != current.read_bytes():
                raise AssertionError(f"{reference.name} 바이트가 다릅니다.")
            return
        config = after["config"]
    else:
        before, after = (json.loads(p.read_bytes()) for p in (reference, current))
        config = after
    compare_values(legacy_run_settings(config, test_count), config.pop("run_settings"), "실행 설정 기록")
    compare_values(before, after, reference.name)
