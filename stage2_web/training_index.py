"""고정한 묶음에서 학습·검증·시험 창과 로컬 NPZ 경로를 CSV로 내보낸다."""

import csv
import json
import os
from pathlib import Path

from srcs.datasets.windows import profile_filename
from srcs.configs.paths import PROJECT_ROOT, layout_for

from .collections import CollectionConflictError, verify_member
from .filter_data import open_dataset, saved_file


def write_training_index(stream, store, collection):
    writer = csv.writer(stream)
    writer.writerow(("collection_id", "split", "group_id", "dataset_id", "window_id", "epoch_utc",
                     "start_s", "end_s", "sensor_seed", "path_root", "truth_npz", "field_npz",
                     "gyro_npz_by_profile", "mag_npz_by_profile",
                     "truth_sha256", "field_sha256", "sensor_sha256_by_profile"))
    group_ids = {dataset: group["id"] for group in collection["groups"] for dataset in group["dataset_ids"]}
    for member in collection["members"]:
        dataset = member["id"]
        with open_dataset(store, dataset) as (root, manifest, info):
            verify_member(collection, dataset, manifest, root, split=member["split"])
            workbench = info["source"] == "workbench"
            layout = layout_for(store)
            base = layout.runtime if workbench else layout.state
            path_root = "runtime" if workbench else ("project" if layout.state == PROJECT_ROOT else "state")
            if layout.generation and (workbench or info["source"] == "cluster_cache" and root.is_relative_to(layout.generation)):
                base, path_root = layout.generation, "generation"
            records = {row["id"]: row for row in manifest["records"]}
            for window in member["windows"]:
                folder = root / "windows" / f"{window['id']:04d}"

                def relative_file(name):
                    path = saved_file(folder / name)
                    if not path.is_file():
                        raise FileNotFoundError(f"데이터셋 {dataset}의 창 {window['id']}에서 {name} 파일을 찾을 수 없습니다.")
                    if info["source"] == "cluster_cache" and layout.cache_override and not path.is_relative_to(base):
                        # An explicit cache override can live outside the state drive.
                        try:
                            return Path(os.path.relpath(path, base)).as_posix()
                        except ValueError:
                            return path.as_posix()
                    return path.relative_to(base).as_posix()

                profiles = member["sensor_profiles"]
                names = sorted({name for channel in profiles.values() for name in channel})
                paths = {name: relative_file(profile_filename(name)) for name in names}
                channels = [json.dumps({name: paths[name] for name in profiles.get(kind, ())}, ensure_ascii=False)
                            for kind in ("gyro", "mag")]
                row = records[window["id"]]
                digests = {name: row["profiles"][name].get("sha256") for name in names}
                if not all((row.get("truth_sha256"), row.get("field_sha256"), *digests.values())):
                    raise CollectionConflictError(f"데이터셋 {dataset}의 창 {window['id']}에 원본 해시가 누락되었습니다.")
                writer.writerow((collection["id"], member["split"], group_ids[dataset], dataset, window["id"],
                                 member["epoch_utc"], window["start_s"], window["end_s"], manifest.get("seed"),
                                 path_root, relative_file("truth.npz"), relative_file("field_reference.npz"), *channels,
                                 row["truth_sha256"], row["field_sha256"], json.dumps(digests, ensure_ascii=False)))
