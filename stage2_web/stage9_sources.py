"""고정 데이터셋 또는 저장한 묶음 버전의 TRAIN·VALID를 학습기에 연결한다."""

from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np

from srcs.configs.stage3 import VALIDATION_SELECTION_LIMIT
from srcs.datasets.split import archived_validation_indices, collection_validation_indices
from srcs.datasets.collection_split import fingerprint
from srcs.datasets.metadata import sha256_file, write_json
from srcs.filters.mekf import sensor_variances
from .collections import CollectionConflictError, list_collections, read_collection, verify_member
from .filter_data import gracefo_metadata, list_datasets, open_dataset, recorded_sensor_profiles, recorded_start_metadata, saved_file
from .runs import read_json


def training_sources(store):
    return ([dict(kind="collection", id=x["id"], label=f"{x['name']} · v{x['version']}")
             for x in list_collections(store)]
            + [dict(kind="dataset", id=x["id"], label=x["label"]) for x in list_datasets(store)])


def _profiles(manifest, *, describe=False):
    channels = recorded_sensor_profiles(manifest)
    if manifest.get("schema") == "bee-profile-data-v2":
        for sigmas in manifest["profile_sigmas"].values():
            if describe and (sigmas["gyro_rad_s"] is None or sigmas["mag_uT"] is None):
                continue
            sensor_variances(sigmas)
    return {name: sigmas for name, sigmas in manifest["profile_sigmas"].items()
            if name in channels.get("gyro", ()) and name in channels.get("mag", ())}


def common_profile_sigmas(previous, incoming):
    """공통 잡음 설정을 찾는다. 출처가 모두 같으면 출처 문구도 함께 보존한다."""
    if previous is None:
        return incoming
    common = {}
    for name, sigmas in previous.items():
        if name not in incoming:
            continue
        other = incoming[name]
        if sigmas == other:
            common[name] = sigmas
        else:
            sources = {"source", "gyro_source", "mag_source"}
            settings = {k: v for k, v in sigmas.items() if k not in sources}
            if settings == {k: v for k, v in other.items() if k not in sources}:
                common[name] = {k: v for k, v in sigmas.items() if k not in sources or other.get(k) == v}
    return common


def manifest_rates(manifest):
    """기존 저장 자료는 자이로 10 Hz와 자력계 1 Hz 격자였다."""
    return manifest.get("gyro_nominal_hz", 10), manifest.get("mag_rate_hz", 1)


def observation_count(root, manifest, ids, *, member_split=None):
    """선택한 창의 기준장 시각으로 학습·검증 일정에 쓸 자력계 표본 수를 구한다."""
    rows = {r["id"]: r for r in manifest["records"]}
    ids = tuple(ids)
    if any(rows[i]["split"] in ("TEST", "GUARD") for i in ids):
        raise PermissionError("학습 중 고정 TEST 또는 GUARD 창을 읽을 수 없습니다.")
    if "gyro_nominal_hz" not in manifest:
        return manifest["window_s"]
    if manifest.get("schema") == "bee-profile-data-v2":
        expected = member_split
        for i in ids:
            role = "VALID" if rows[i]["split"] == "VAL" else rows[i]["split"]
            if expected is not None and role != expected:
                raise ValueError("실측 창의 고정 분할을 다른 묶음에서 바꿀 수 없습니다.")
    counts = set()
    for i in ids:
        path = saved_file(root / rows[i]["field"])
        if not path.is_relative_to(root):
            raise ValueError("기준장 시각 파일은 자료 폴더 안에 있어야 합니다.")
        with np.load(path, allow_pickle=False) as field:
            counts.add(len(field["time_s"]))
        if len(counts) > 1:
            raise ValueError("같은 학습 일정에 쓰는 모든 창의 자력계 표본 수가 같아야 합니다.")
    return counts.pop() if counts else manifest["window_s"] * manifest_rates(manifest)[1]


def _gate_classes(windows, profile, width, mag_hz, threshold=2):
    from srcs.datasets.mag_disturbance import mag_disturbance_size

    for split in windows:
        clean = disturbed = False
        for root, row in split:
            sizes = mag_disturbance_size(row, root, profile, width)[60 * mag_hz + 1:]
            clean |= bool(np.any(sizes == 0))
            disturbed |= bool(np.any(sizes >= threshold))
            if clean and disturbed:
                break
        yield clean, disturbed


def _gate_class_check(windows, profile, width, mag_hz, threshold=2):
    from srcs.datasets.mag_disturbance import validate_gate_classes

    for clean, disturbed in _gate_classes(windows, profile, width, mag_hz, threshold):
        validate_gate_classes(clean, disturbed, threshold)


def gate_class_summary(windows, profiles, width, mag_hz=1):
    missing_closed, missing_open = [], []
    windows = list(windows)
    recorded = [recorded_disturbance_profiles(row for _, row in split) for split in windows]
    for profile in sorted(profiles):
        if any(profile not in split for split in recorded):
            missing_closed.append(profile)
            continue
        for clean, disturbed in _gate_classes(windows, profile, width, mag_hz):
            if not disturbed or not clean:
                (missing_open if disturbed else missing_closed).append(profile)
                break
    summary = dict(mag_gate_no_disturbance_profiles=missing_closed)
    if missing_open:
        summary["mag_gate_no_clean_profiles"] = missing_open
    return summary


def recorded_disturbance_profiles(rows):
    return {profile for row in rows for profile in row.get("disturbance", {}).get("files", {})}


def selection_identity(identity, selected, *, changed):
    if changed:
        return [*identity, {"validation_selection_ids": selected}]
    return identity


def collection_identity(collection, selected):
    return selection_identity([collection["id"], collection["preview_token"]], selected,
                              changed=len(selected) > VALIDATION_SELECTION_LIMIT)


def matches_collection_fingerprint(store, collection, expected):
    def member_schema(member):
        with open_dataset(store, member["id"]) as (_, manifest, _):
            return manifest.get("schema")

    return matches_collection_metadata(collection, expected, member_schema)


def matches_collection_metadata(collection, expected, member_schema, *, current_from_counts=False):
    if fingerprint([collection["id"], collection["preview_token"]]) == expected:
        return True
    members = [m for m in collection["members"] if m["split"] == "VALID"]
    if sum(len(m["windows"]) for m in members) <= VALIDATION_SELECTION_LIMIT:
        return False
    if current_from_counts:
        # 현재 선정 규칙은 모든 VALID 창을 순서대로 사용한다.
        indices = collection_validation_indices([(False, len(m["windows"])) for m in members])
        if fingerprint(collection_identity(collection, indices)) == expected:
            return True
    try:
        sizes = [(member_schema(m) == "bee-profile-data-v2", len(m["windows"])) for m in members]
    except FileNotFoundError:
        # TEST 신원 파일만 받은 PC에서는 이전 VALID 선정을 재현할 자료가 없을 수 있다.
        return None if current_from_counts else False
    except KeyError:
        return False
    return any(fingerprint(collection_identity(collection, indices(sizes))) == expected
               for indices in (collection_validation_indices, archived_validation_indices))


@contextmanager
def training_source(store, kind, key, *, stage=None, member_epochs=None, gate_metadata=False, gate_profile=None,
                    describe=False, evaluation_fingerprint=None, gate_threshold=2):
    """작업 중 원본 읽기 잠금을 유지한다. stage를 주면 묶음의 메타데이터만 투영한다."""
    with ExitStack() as stack:
        roots = {}
        timing_fields = {}
        start_manifests = []
        gate_windows = [[], []] if gate_metadata or gate_profile is not None else None
        if kind == "dataset":
            root, manifest, info = stack.enter_context(open_dataset(store, key))
            lock_path = saved_file(root / "split_lock.json")
            lock = read_json(lock_path)
            if lock.get("window_policy") == "scenario_group":
                raise ValueError("이 데이터는 데이터셋 관리에서 TRAIN·VALID로 분할한 묶음 버전을 선택하세요.")
            selection = lock["valid"]
            test = len(lock["test"])
            train, valid = len(lock["train"]), len(selection)
            width = observation_count(root, manifest, [*lock["train"], *lock.get("valid", lock["validation_selection_ids"])])
            gyro_hz, mag_hz = manifest_rates(manifest)
            start_manifests.append(manifest)
            profiles, label = _profiles(manifest, describe=describe), info["label"]
            if "gyro_nominal_hz" in manifest:
                timing_fields["gyro_nominal_hz"] = manifest["gyro_nominal_hz"]
            identity = [sha256_file(root / "manifest.json"), sha256_file(lock_path)]
            if evaluation_fingerprint is not None and evaluation_fingerprint == fingerprint(identity):
                selection = lock["validation_selection_ids"]
                valid = len(selection)
            identity = selection_identity(identity, selection, changed=selection != lock.get("validation_selection_ids"))
            if gate_windows is not None:
                rows = {row["id"]: row for row in manifest["records"]}
                for split, ids in zip(gate_windows, (lock["train"], selection)):
                    split.extend((root, rows[i]) for i in ids)
        elif kind == "collection":
            dependencies = None
            if isinstance(key, str) and key.startswith("asset:"):
                resolver = getattr(store, "asset_resolver", None)
                if resolver is None:
                    raise FileNotFoundError
                from .cluster.cache_validation import collection_document
                directory, info, dependencies = stack.enter_context(resolver.lease(key[6:], "collection"))
                local_id = info.get("origin", {}).get("local_id") or (
                    info["id"] if info["source"] == "cluster_origin" else None)
                collection = collection_document(directory, local_id)
                for member in collection["members"]:
                    if member["split"] in ("TRAIN", "VALID") and member.get("split_sha256") is not None:
                        directory, _, _ = stack.enter_context(resolver.lease(dependencies[member["id"]], "dataset"))
                        lock_path = saved_file(directory / "split_lock.json")
                        if not lock_path.is_file() or sha256_file(lock_path) != member["split_sha256"]:
                            raise CollectionConflictError(f"split_mismatch · {member['id']}")
            else:
                collection = stack.enter_context(read_collection(store, key))
            label = f"{collection['name']} · v{collection['version']}"
            members = [m for m in collection["members"] if m["split"] in ("TRAIN", "VALID")]
            test = sum(len(m["windows"]) for m in collection["members"] if m["split"] == "TEST")
            if member_epochs is not None:
                member_epochs.update({m["id"]: m["epoch_utc"] for m in members})
            widths = {m["window_s"] for m in members}
            if len(widths) != 1:
                raise ValueError("같은 창 길이의 TRAIN·VALID가 있는 묶음을 선택하세요.")
            duration = widths.pop()
            sample_counts = set()
            train = sum(len(m["windows"]) for m in members if m["split"] == "TRAIN")
            valid_members = []
            frequencies = set()
            profiles = None
            records = []
            splits = {"train": [], "valid": [], "test": [], "guard": []}
            for member in members:
                dataset = member["id"]
                member_key = "asset:" + dependencies[dataset] if dependencies is not None else dataset
                directory, manifest, _ = stack.enter_context(open_dataset(store, member_key))
                verify_member(collection, dataset, manifest, directory, split=member["split"])
                if member["split"] == "VALID":
                    valid_members.append((manifest.get("schema") == "bee-profile-data-v2", len(member["windows"])))
                gyro_hz, mag_hz = manifest_rates(manifest)
                frequencies.add((gyro_hz, mag_hz))
                if len(frequencies) > 1:
                    raise ValueError("한 묶음의 TRAIN과 VALID에는 같은 공칭 자이로 주파수와 같은 자력계 주파수가 필요합니다.")
                if "gyro_nominal_hz" in manifest:
                    timing_fields["gyro_nominal_hz"] = manifest["gyro_nominal_hz"]
                if "mag_rate_hz" in manifest:
                    timing_fields["mag_rate_hz"] = mag_hz
                start_manifests.append(manifest)
                current = _profiles(manifest, describe=describe)
                sample_counts.add(observation_count(directory, manifest, (ref["id"] for ref in member["windows"]),
                                                    member_split=member["split"]))
                if len(sample_counts) > 1:
                    raise ValueError("한 묶음의 TRAIN과 VALID에는 같은 자력계 표본 수가 필요합니다.")
                profiles = common_profile_sigmas(profiles, current)
                if gate_windows is not None:
                    rows = {row["id"]: row for row in manifest["records"]}
                    split_windows = gate_windows[0 if member["split"] == "TRAIN" else 1]
                    split_windows.extend((directory, rows[ref["id"]]) for ref in member["windows"])
                if stage is None:
                    continue
                roots[dataset] = str(directory)
                by_id = {row["id"]: row for row in manifest["records"]}
                split = member["split"]
                for ref in member["windows"]:
                    row = by_id[ref["id"]]
                    if row["split"] == "GUARD" or (ref["start_s"], ref["end_s"]) != (row["start_s"], row["end_s"]):
                        raise ValueError("저장한 묶음과 원본 창 경계가 다릅니다.")
                    idx = len(records)
                    records.append(dict(row, id=idx, split="VAL" if split == "VALID" else "TRAIN",
                                        source_dataset=dataset, source_window_id=ref["id"]))
                    splits[split.lower()].append(idx)
            root = None
            width = sample_counts.pop()
            selection = collection_validation_indices(valid_members)
            identity = collection_identity(collection, selection)
            if len(identity) > 2 and evaluation_fingerprint == fingerprint(identity[:2]):
                # 이 모델을 선택했던 분할 파일을 복원한다. 독립 평가는 lock의 valid 전체를 읽는다.
                selection = archived_validation_indices([(False, sum(count for _, count in valid_members))])
                identity = identity[:2]
            elif evaluation_fingerprint and evaluation_fingerprint != fingerprint(identity):
                archived = archived_validation_indices(valid_members)
                earlier = collection_identity(collection, archived)
                if evaluation_fingerprint == fingerprint(earlier):
                    selection, identity = archived, earlier
            valid = len(selection)
            if gate_windows is not None:
                gate_windows[1] = [gate_windows[1][i] for i in selection]
            if stage is not None:
                root = Path(stage) / "input"
                root.mkdir(exist_ok=True)
                chosen = [splits["valid"][i] for i in selection]
                write_json(root / "split_lock.json", dict(splits, window_s=duration, validation_selection_ids=chosen,
                                                           collection_id=collection["id"], preview_token=collection["preview_token"]))
                recorded = gracefo_metadata(start_manifests)
                if recorded:
                    timing_fields["gracefo"] = True
                write_json(root / "manifest.json", dict(window_s=duration, profile_sigmas=profiles, records=records, **timing_fields,
                           split_sha256=sha256_file(root / "split_lock.json"),
                           source_manifests={m["id"]: m["manifest_sha256"] for m in members}))
        else:
            raise ValueError("학습 데이터의 종류를 선택하세요.")
        if not train or not valid:
            raise ValueError("학습에는 TRAIN 창과 선택된 VALID 창이 각각 하나 이상 필요합니다.")
        if width < 70 * mag_hz or (width - 60 * mag_hz) % (10 * mag_hz):
            raise ValueError("학습에는 70초 이상이고 처음 60초 뒤에 10초씩 묶이는 자력계 자료가 필요합니다.")
        if not profiles:
            raise ValueError("TRAIN·VALID에 공통인 자이로·자력계 프로파일과 같은 표본 잡음 설정이 필요합니다.")
        summary = dict(kind=kind, id=key, label=label, window_s=width // mag_hz, train_windows=train, validation_windows=valid,
                       profiles=sorted(profiles), fingerprint=fingerprint(identity), test_windows=test)
        summary.update(recorded_start_metadata(start_manifests))
        summary.update(gracefo_metadata(start_manifests))
        if describe and any(m.get("schema") == "bee-profile-data-v2" and
                            any(v["gyro_rad_s"] is None or v["mag_uT"] is None for v in m["profile_sigmas"].values())
                            for m in start_manifests):
            summary["unavailable_reason"] = "이 실측 묶음의 필터 잡음(Q·R)이 아직 정해지지 않았습니다."
        if not test:
            summary["unavailable_reason"] = "이 데이터에는 TEST 창이 없어 최종 평가를 할 수 없습니다."
        summary.update(gyro_nominal_hz=gyro_hz, mag_rate_hz=mag_hz)
        if gate_profile in profiles:
            _gate_class_check(gate_windows, gate_profile, width, mag_hz, gate_threshold)
        if gate_metadata:
            summary.update(gate_class_summary(gate_windows, profiles, width, mag_hz))
        if isinstance(key, str) and key.startswith("asset:"):
            summary["asset_id"] = key[6:]
        if kind == "dataset":
            summary.update(manifest_sha256=identity[0], split_sha256=identity[1])
        yield summary, root, roots
