"""저장된 분할 지문을 확인하고 읽기 전용 학습 자료를 평가 폴더에 연결한다."""

from datetime import timedelta
import json
import os
from pathlib import Path

import numpy as np

from srcs.configs.paths import RUNTIME_DIR, STATE_ROOT, StorageLayout, current_layout, layout_for, storage_layout
from srcs.configs.stage3 import VALIDATION_SELECTION_LIMIT
from srcs.datasets.collection_split import fingerprint
from srcs.datasets.metadata import sha256_file, write_json
from srcs.datasets.split import as_utc
from stage2_web.collections import get_collection
from stage2_web.experiments import _OfflineSources
from stage2_web.filter_data import open_dataset
from stage2_web.stage9_sources import matches_collection_fingerprint, selection_identity, training_source
from stage2_web.storage import validate_active


def _read(path):
    return json.loads(path.read_bytes())


def check_destination(output, *sources):
    output = Path(output).resolve()
    for source in sources:
        if source is None:
            continue
        source = Path(source).resolve()
        if output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError(f"원본과 겹치지 않는 출력 폴더가 필요합니다: {source}")
    return output


def comparison_layout(runtime):
    runtime = Path(runtime).resolve()
    if os.environ.get("ORBIT_STUDIO_WORKER_LAYOUT"):
        inherited = current_layout()
        if inherited.runtime == runtime:
            return inherited
        return storage_layout(runtime, state=inherited.state)
    if runtime == RUNTIME_DIR:
        return validate_active(STATE_ROOT, runtime)
    if runtime == runtime.parent / "runtime" and (runtime.parent / "settings" / "storage.json").is_file():
        return validate_active(runtime.parent, runtime)
    return storage_layout(runtime)


def _local_collection(store, key, digest):
    if key is None and not digest:
        raise ValueError("묶음 ID 또는 실행에 기록된 묶음 지문이 필요합니다.")
    if key is not None:
        doc = get_collection(store, key)
        if digest and not matches_collection_fingerprint(store, doc, digest):
            raise ValueError("선택한 묶음과 실행의 학습 데이터 지문이 다릅니다.")
        return doc
    for path in sorted(layout_for(store).collections.glob("*/manifest.json")):
        try:
            doc = get_collection(store, path.parent.name)
        except FileNotFoundError:
            continue
        if matches_collection_fingerprint(store, doc, digest):
            return doc
    raise ValueError(f"이 runtime에서 학습 데이터 지문에 맞는 묶음을 찾을 수 없습니다: {digest}")


def _window_info(row, member, group, visibility):
    left, right = row["start_s"], row["end_s"]
    epoch = as_utc(member["epoch_utc"]) + timedelta(seconds=left)

    def clipped(key):
        return [[max(a, left) - left, min(b, right) - left]
                for a, b in visibility.get(key, []) if max(a, left) < min(b, right)]

    return dict(window_id=row["id"], split="VALID" if row["split"] == "VAL" else "TRAIN",
                dataset_id=member["id"], source_window_id=row.get("source_window_id", row["id"]),
                epoch_utc=epoch.isoformat().replace("+00:00", "Z"), group_id=group,
                intervals_s=clipped("intervals_s"), skipped_intervals_s=clipped("skipped_intervals_s"),
                slew_s=float(visibility.get("slew_s", 0)), contact_recorded="intervals_s" in visibility)


def _contacts(store, key):
    # 묶음 구성원 중 TRAIN·VALID 작업의 요약만 읽는다.
    if not key.isalnum():
        return {}
    path = store.jobs / key / "summary.json"
    if not path.is_file():
        return {}
    return _read(path).get("station_visibility") or {}


def _reduce(folder, rows, source, limit):
    train, valid = ([w for w in rows if w["split"] == s] for s in ("TRAIN", "VALID"))
    nt, nv = limit["train_windows"], limit["valid_windows"]
    if any(type(n) is not int or n < 1 for n in (nt, nv)):
        raise ValueError("실행 확인에 사용할 TRAIN·VALID 창 수는 양의 정수여야 합니다.")
    chosen = valid[:nv]
    contact = next((w for w in valid if w["intervals_s"]), None)
    if contact is None:
        raise ValueError("실행 확인에 포함할 접촉 구간이 기록된 VALID 창이 없습니다.")
    if not any(w["intervals_s"] for w in chosen):
        chosen[-1] = contact
    ids = {w["window_id"] for w in train[:nt] + chosen}
    rows = [w for w in rows if w["window_id"] in ids]
    lock = _read(folder / "split_lock.json")
    for key in ("train", "valid"):
        lock[key] = [i for i in lock[key] if i in ids]
    n_select = min(len(lock["valid"]), VALIDATION_SELECTION_LIMIT)
    lock["validation_selection_ids"] = [
        lock["valid"][i] for i in np.linspace(0, len(lock["valid"]) - 1, n_select, dtype=int)
    ]
    write_json(folder / "split_lock.json", lock)
    manifest = _read(folder / "manifest.json")
    manifest["records"] = [r for r in manifest["records"] if r["id"] in ids]
    manifest["split_sha256"] = sha256_file(folder / "split_lock.json")
    write_json(folder / "manifest.json", manifest)
    return rows, dict(source, train_windows=len(lock["train"]), validation_windows=len(lock["validation_selection_ids"]),
                      smoke_subset=limit)


def _check_hashes(dataset, expected):
    for file, key in (("manifest.json", "manifest_sha256"), ("split_lock.json", "split_sha256")):
        if sha256_file(dataset / file) != expected[key]:
            raise ValueError(f"학습 실행과 {file}의 SHA-256이 다릅니다.")


def evaluation_source(runtime, output, *, config=None, collection=None, dataset=None, smoke_subset=None):
    """자료 폴더, 구성원 경로, TRAIN·VALID 창 메타데이터와 출처를 반환한다."""
    config = config or {}
    recorded = config.get("training_source") or {}
    if recorded and (not isinstance(recorded, dict) or recorded.get("kind") not in ("dataset", "collection")):
        raise ValueError("학습 실행의 데이터 종류는 dataset 또는 collection이어야 합니다.")
    layout = runtime if isinstance(runtime, StorageLayout) else comparison_layout(runtime)
    output = check_destination(output, layout.runtime, layout.generation, dataset)
    output.mkdir(parents=True, exist_ok=True)
    folder = output / "input"
    if dataset is not None:
        if collection or recorded.get("kind") not in (None, "dataset") or smoke_subset:
            raise ValueError("고정 분할 데이터셋과 묶음 입력이 함께 지정되었습니다.")
        root = Path(dataset).resolve()
        if config:
            _check_hashes(root, config["dataset"])
        if recorded:
            _check_hashes(root, recorded)
        lock, manifest = (_read(root / name) for name in ("split_lock.json", "manifest.json"))
        hashes = [sha256_file(root / name) for name in ("manifest.json", "split_lock.json")]
        if manifest.get("schema") == "bee-profile-data-v2" and recorded.get("fingerprint") != fingerprint(hashes):
            hashes = selection_identity(hashes, lock["valid"], changed=lock["valid"] != lock.get("validation_selection_ids"))
        source = dict(recorded or dict(kind="dataset", id=root.name), fingerprint=fingerprint(hashes))
        if recorded.get("fingerprint", source["fingerprint"]) != source["fingerprint"]:
            raise ValueError("고정 분할 데이터셋 지문이 실행과 다릅니다.")
        allowed = {i: split for k, split in (("train", "TRAIN"), ("valid", "VAL")) for i in lock[k]}
        member = dict(id=source["id"], epoch_utc=lock["epoch_utc"])
        rows = []
        for row in manifest["records"]:
            if row["id"] in allowed:
                if row["split"] != allowed[row["id"]]:
                    raise ValueError("고정 분할과 창 목록의 분할이 다릅니다.")
                rows.append(_window_info(row, member, member["id"], {}))
        folder.mkdir(exist_ok=True)
        projection = dict(lock, test=[], guard=[])
        if "records" in lock:
            projection["records"] = [r for r in lock["records"] if r["id"] in allowed]
        write_json(folder / "split_lock.json", projection)
        write_json(folder / "manifest.json", dict(manifest, records=[r for r in manifest["records"] if r["id"] in allowed],
                                                    split_sha256=sha256_file(folder / "split_lock.json")))
        roots = None
    else:
        if recorded.get("kind") == "dataset" or (config and not recorded):
            raise ValueError("고정 분할 학습 실행에는 --dataset으로 원본 폴더를 지정하세요.")
        store = _OfflineSources(layout.runtime, layout)
        doc = _local_collection(store, collection, recorded.get("fingerprint"))
        members = {m["id"]: m for m in doc["members"] if m["split"] in ("TRAIN", "VALID")}
        groups = {key: g["id"] for g in doc["groups"] for key in g["dataset_ids"]}
        for m in members.values():
            if any(w.get("source_split") in ("TEST", "GUARD") for w in m["windows"]):
                raise ValueError("TRAIN·VALID 투영에 원본 TEST 또는 GUARD 창이 포함되어 있습니다.")
            with open_dataset(store, m["id"]) as (path, original_manifest, _):
                refs = {w["id"] for w in m["windows"]}
                original_lock = path / "split_lock.json"
                if original_lock.is_file():
                    original = _read(original_lock)
                    if refs.intersection(original.get("test", [])) or refs.intersection(original.get("guard", [])):
                        raise ValueError("원본 고정 분할에서 제외된 TEST 또는 GUARD 창입니다.")
                if any(r["id"] in refs and r["split"] in ("TEST", "GUARD")
                       for r in original_manifest["records"]):
                    raise ValueError("원본의 TEST 또는 GUARD 창을 평가에 사용할 수 없습니다.")
        with training_source(store, "collection", doc["id"], stage=output,
                             evaluation_fingerprint=recorded.get("fingerprint")) as (source, root, roots):
            projected = _read(root / "manifest.json")["records"]
            visibility = {key: _contacts(store, key) for key in members}
            rows = [_window_info(row, members[row["source_dataset"]], groups[row["source_dataset"]],
                                 visibility[row["source_dataset"]]) for row in projected]
        limit = smoke_subset or recorded.get("smoke_subset")
        if limit:
            rows, source = _reduce(folder, rows, source, limit)
        if config:
            _check_hashes(root, config["dataset"])
    write_json(folder / "source.json", source)
    write_json(folder / "member_roots.json", roots or {})
    write_json(folder / "windows.json", rows)
    return root, roots, rows, source

