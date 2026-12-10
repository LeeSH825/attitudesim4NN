"""원시 입력 MEKF의 실행별 잡음과 TRAIN 잔차 참고값."""
from math import isfinite, sqrt

import numpy as np

from srcs.datasets.metadata import sha256_file
from srcs.datasets.windows import profile_filename
from .runs import read_json
from .filter_data import open_dataset, saved_file, validate_input_profiles


def resolve_noise(selection, profile_sigmas, gyro_profile, mag_profile):
    if not isinstance(selection, dict) or set(selection) != {"gyro", "mag"}:
        raise ValueError("원시 입력 MEKF의 자이로와 자력계 잡음을 각각 선택하세요.")
    result = {}
    for sensor, unit, profile in (("gyro", "rad_s", gyro_profile), ("mag", "uT", mag_profile)):
        key = f"{sensor}_{unit}"
        choice = selection[sensor]
        if choice == {"mode": "dataset"}:
            recorded = profile_sigmas[profile]
            value = recorded.get(key)
            origin = recorded.get(sensor + "_source") or recorded.get("source") or "데이터셋 값"
        elif isinstance(choice, dict) and set(choice) == {"mode", "value"} and choice["mode"] == "manual":
            value = choice["value"]
            origin = "직접 입력"
        else:
            raise ValueError("필터 잡음은 데이터셋 값 또는 직접 입력 중 하나를 고르세요.")
        if type(value) not in (int, float) or not isfinite(value) or value <= 0:
            raise ValueError("필터 잡음 표준편차는 0보다 큰 유한한 수여야 합니다.")
        result[key] = value
        result[sensor + "_source"] = origin
    return result


def train_rms(root, manifest, gyro_profile, mag_profile, ids=None):
    """TRAIN 안에 있는 구간의 표본과 세 축 전체의 제곱평균제곱근."""
    selected = None if ids is None else set(ids)
    lock_path = saved_file(root / "split_lock.json")
    digest = manifest.get("split_sha256")
    if digest and sha256_file(lock_path) != digest:
        raise ValueError("데이터셋의 분할 기록이 바뀌어 TRAIN 참고값을 계산할 수 없습니다.")
    lock = read_json(lock_path)
    heldout = set(lock.get("test", ())) | set(lock.get("guard", ()))
    sums = {"gyro_rad_s": 0., "mag_uT": 0.}
    counts = dict.fromkeys(sums, 0)
    for row in manifest["records"]:
        if selected is None and row["split"] != "TRAIN" or selected is not None and row["id"] not in selected:
            continue
        if (row["id"] in heldout or row["split"] in ("TEST", "GUARD")
                or manifest.get("schema") == "bee-profile-data-v2" and row["split"] != "TRAIN"):
            raise ValueError("보정 전 참고값에는 TRAIN 창만 사용할 수 있습니다.")
        folder = root / "windows" / f"{row['id']:04d}"
        with np.load(saved_file(folder / "truth.npz"), allow_pickle=False) as truth:
            for sensor, unit, profile, target in (("gyro", "rad_s", gyro_profile, "gyro_true_rad_s"),
                                                  ("mag", "uT", mag_profile, "mag_true_B_uT")):
                key = f"{sensor}_{unit}"
                with np.load(saved_file(folder / profile_filename(profile)), allow_pickle=False) as raw:
                    residual = raw[f"{sensor}_raw_{unit}"] - truth[target]
                    if sensor == "gyro" and "gyro_start_s" in raw:
                        residual = residual[raw["gyro_start_s"] >= 0]
                    counts[key] += residual.size
                    sums[key] += float(np.sum(np.square(residual), dtype=np.float64))
    return {k: sqrt(v / counts[k]) for k, v in sums.items()} if all(counts.values()) else None


def noise_reference(store, params):
    from .collections import get_collection, verify_member
    kind, key = params.get("source_kind"), params.get("source_id")
    gyro, mag = params.get("gyro_profile"), params.get("mag_profile")
    if kind == "collection":
        collection = get_collection(store, key)
        members = [m for m in collection["members"] if m["split"] == "TRAIN"]
        # 고정 분할 묶음은 TEST 멤버의 원본에도 별도의 TRAIN 분할이 있다.
        if not members:
            members = [m for m in collection["members"] if m["split"] == "TEST"]
    elif kind == "dataset":
        members = [dict(id=key)]
    else:
        raise ValueError("참고값을 계산할 데이터셋 또는 묶음을 선택하세요.")
    rows = []
    for member in members:
        with open_dataset(store, member["id"]) as (root, manifest, info):
            if gyro not in manifest["profile_sigmas"] or mag not in manifest["profile_sigmas"]:
                continue
            validate_input_profiles(manifest, gyro, mag)
            ids = None
            if kind == "collection":
                verify_member(collection, member["id"], manifest, root, split=member["split"])
                if member["split"] == "TRAIN":
                    ids = [r["id"] for r in member["windows"]]
                else:
                    # 원본 TRAIN 창이라도 이 컬렉션의 TEST에 배정되면 참고값에서 제외한다.
                    assigned = {r["id"] for r in member["windows"]}
                    ids = [r["id"] for r in manifest["records"] if r["split"] == "TRAIN" and r["id"] not in assigned]
                    if not ids or manifest.get("window_policy") == "scenario_group":
                        continue
            values = train_rms(root, manifest, gyro, mag, ids)
            if values:
                rows.append(dict(dataset_id=member["id"], label=manifest.get("satellite") or info["label"], **values))
    return {"references": rows}
