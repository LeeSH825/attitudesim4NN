"""고정 데이터셋 또는 저장한 묶음 버전의 TRAIN·VALID를 학습기에 연결한다."""

from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np

from srcs.configs.stage3 import VALIDATION_SELECTION_LIMIT
from srcs.datasets.collection_split import fingerprint
from srcs.datasets.metadata import sha256_file, write_json
from .collections import CollectionConflictError, list_collections, read_collection, verify_member
from .filter_data import list_datasets, open_dataset, recorded_sensor_profiles, saved_file
from .runs import read_json


def training_sources(store):
    return ([dict(kind="collection", id=x["id"], label=f"{x['name']} · v{x['version']}")
             for x in list_collections(store)]
            + [dict(kind="dataset", id=x["id"], label=x["label"]) for x in list_datasets(store)])


def _profiles(manifest):
    channels = recorded_sensor_profiles(manifest)
    return {name: sigmas for name, sigmas in manifest["profile_sigmas"].items()
            if name in channels.get("gyro", ()) and name in channels.get("mag", ())}


def _gate_classes(windows, profile, width):
    from srcs.datasets.mag_disturbance import mag_disturbance_size

    for split in windows:
        clean = disturbed = False
        for root, row in split:
            sizes = mag_disturbance_size(row, root, profile, width)[61:]
            clean |= bool(np.any(sizes == 0))
            disturbed |= bool(np.any(sizes >= 2))
            if clean and disturbed:
                break
        yield clean, disturbed


def _gate_class_check(windows, profile, width):
    from srcs.datasets.mag_disturbance import validate_gate_classes

    for clean, disturbed in _gate_classes(windows, profile, width):
        validate_gate_classes(clean, disturbed)


def gate_class_summary(windows, profiles, width):
    missing_closed, missing_open = [], []
    windows = list(windows)
    recorded = [recorded_disturbance_profiles(row for _, row in split) for split in windows]
    for profile in sorted(profiles):
        if any(profile not in split for split in recorded):
            missing_closed.append(profile)
            continue
        for clean, disturbed in _gate_classes(windows, profile, width):
            if not disturbed or not clean:
                (missing_open if disturbed else missing_closed).append(profile)
                break
    summary = dict(mag_gate_no_disturbance_profiles=missing_closed)
    if missing_open:
        summary["mag_gate_no_clean_profiles"] = missing_open
    return summary


def recorded_disturbance_profiles(rows):
    return {profile for row in rows for profile in row.get("disturbance", {}).get("files", {})}


@contextmanager
def training_source(store, kind, key, *, stage=None, member_epochs=None, gate_metadata=False, gate_profile=None):
    """작업 중 원본 읽기 잠금을 유지한다. stage를 주면 묶음의 메타데이터만 투영한다."""
    with ExitStack() as stack:
        roots = {}
        gate_windows = [[], []] if gate_metadata or gate_profile is not None else None
        if kind == "dataset":
            root, manifest, info = stack.enter_context(open_dataset(store, key))
            lock_path = saved_file(root / "split_lock.json")
            lock = read_json(lock_path)
            if lock.get("window_policy") == "scenario_group":
                raise ValueError("이 데이터는 데이터셋 관리에서 TRAIN·VALID로 분할한 묶음 버전을 선택하세요.")
            train, valid = len(lock["train"]), len(lock["validation_selection_ids"])
            width, profiles, label = manifest["window_s"], _profiles(manifest), info["label"]
            identity = [sha256_file(root / "manifest.json"), sha256_file(lock_path)]
            if gate_windows is not None:
                rows = {row["id"]: row for row in manifest["records"]}
                for split, ids in zip(gate_windows, (lock["train"], lock["validation_selection_ids"])):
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
                    if member.get("split_sha256") is not None:
                        directory, _, _ = stack.enter_context(resolver.lease(dependencies[member["id"]], "dataset"))
                        lock_path = saved_file(directory / "split_lock.json")
                        if not lock_path.is_file() or sha256_file(lock_path) != member["split_sha256"]:
                            raise CollectionConflictError(f"split_mismatch · {member['id']}")
            else:
                collection = stack.enter_context(read_collection(store, key))
            label = f"{collection['name']} · v{collection['version']}"
            members = [m for m in collection["members"] if m["split"] in ("TRAIN", "VALID")]
            if member_epochs is not None:
                member_epochs.update({m["id"]: m["epoch_utc"] for m in members})
            widths = {m["window_s"] for m in members}
            if len(widths) != 1:
                raise ValueError("같은 창 길이의 TRAIN·VALID가 있는 묶음을 선택하세요.")
            width = widths.pop()
            train = sum(len(m["windows"]) for m in members if m["split"] == "TRAIN")
            valid = min(VALIDATION_SELECTION_LIMIT, sum(len(m["windows"]) for m in members if m["split"] == "VALID"))
            identity = [collection["id"], collection["preview_token"]]
            profiles = None
            records = []
            splits = {"train": [], "valid": [], "test": [], "guard": []}
            for member in members:
                dataset = member["id"]
                member_key = "asset:" + dependencies[dataset] if dependencies is not None else dataset
                directory, manifest, _ = stack.enter_context(open_dataset(store, member_key))
                verify_member(collection, dataset, manifest, directory, split=member["split"])
                current = _profiles(manifest)
                profiles = current if profiles is None else {
                    name: sigmas for name, sigmas in profiles.items() if current.get(name) == sigmas}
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
            if gate_windows is not None:
                selection = np.linspace(0, len(gate_windows[1]) - 1, valid, dtype=int)
                gate_windows[1] = [gate_windows[1][i] for i in selection]
            if stage is not None:
                root = Path(stage) / "input"
                root.mkdir(exist_ok=True)
                chosen = [splits["valid"][i] for i in np.linspace(0, len(splits["valid"]) - 1, valid, dtype=int)]
                write_json(root / "split_lock.json", dict(splits, window_s=width, validation_selection_ids=chosen,
                                                           collection_id=collection["id"], preview_token=collection["preview_token"]))
                write_json(root / "manifest.json", dict(window_s=width, profile_sigmas=profiles, records=records,
                           split_sha256=sha256_file(root / "split_lock.json"),
                           source_manifests={m["id"]: m["manifest_sha256"] for m in members}))
        else:
            raise ValueError("학습 데이터의 종류를 선택하세요.")
        if not train or not valid:
            raise ValueError("학습에는 TRAIN 창과 선택된 VALID 창이 각각 하나 이상 필요합니다.")
        if width < 70 or (width - 60) % 10:
            raise ValueError("학습에는 raw60 뒤에 10초 단위 구간이 있는 70초 이상의 창이 필요합니다.")
        if not profiles:
            raise ValueError("TRAIN·VALID에 공통인 자이로·자력계 프로파일과 같은 표본 잡음 설정이 필요합니다.")
        summary = dict(kind=kind, id=key, label=label, window_s=width, train_windows=train, validation_windows=valid,
                       profiles=sorted(profiles), fingerprint=fingerprint(identity))
        if gate_profile in profiles:
            _gate_class_check(gate_windows, gate_profile, width)
        if gate_metadata:
            summary.update(gate_class_summary(gate_windows, profiles, width))
        if isinstance(key, str) and key.startswith("asset:"):
            summary["asset_id"] = key[6:]
        if kind == "dataset":
            summary.update(manifest_sha256=identity[0], split_sha256=identity[1])
        yield summary, root, roots
