"""생성이 완료된 센서 데이터셋에서 시나리오 분할을 미리보고 고정 버전을 발행한다."""

from contextlib import ExitStack, contextmanager, nullcontext
from datetime import timedelta
from math import isfinite
import re
from threading import Lock
from zipfile import BadZipFile, ZipFile

from srcs.configs.paths import layout_for
from srcs.datasets.collection_split import SPLITS, assign_splits, fingerprint, group_scenarios, split_options
from srcs.datasets.collection_store import publish_version, read_version
from srcs.datasets.metadata import sha256_file
from srcs.datasets.split import as_utc
from srcs.datasets.windows import profile_filename

from .filter_data import (dataset_candidates, open_dataset, recorded_sensor_profiles, require_analysis_window,
                          saved_file, validate_input_profiles)
from .runs import inventory_changed, read_json, saved_settings


_VERSION_ID = re.compile(r"[0-9a-f]{32}")
_PUBLISH_LOCK = Lock()


class CollectionConflictError(ValueError):
    """확정 또는 분석 시점의 원본이 선택한 버전과 다르다."""


def _positive_number(value):
    return type(value) in (int, float) and isfinite(value) and value > 0


def _window_refs(manifest):
    windows = []
    seen = set()
    labels = {"UNASSIGNED"} if manifest.get("window_policy") == "scenario_group" else {"TRAIN", "VAL", "VALID", "TEST"}
    for row in manifest.get("records", []):
        if row["split"] == "GUARD":
            continue
        window_id, start, end = row["id"], row["start_s"], row["end_s"]
        if (row["split"] not in labels or type(window_id) is not int
                or window_id < 0 or window_id in seen or type(start) not in (int, float)
                or not _positive_number(end) or not 0 <= start < end <= manifest["duration_s"]):
            raise ValueError("원본 센서 데이터의 창 번호·구간·분할 기록을 확인하세요.")
        seen.add(window_id)
        windows.append({"id": window_id, "start_s": start, "end_s": end, "source_split": row["split"]})
    if not windows:
        raise ValueError("원본 센서 데이터에 사용할 수 있는 창이 없습니다.")
    return windows


def _run_physics(root):
    env_path = saved_file(root.parent / "environment" / "run.json")
    config, output = {}, None
    if env_path.is_file():
        env = read_json(env_path)
        config = env.get("config") or {}
        env_hash = env.get("environment_npz_sha256")
        attitude = saved_file(root.parent / "attitude.npz")
        if env_hash and attitude.is_file():
            # NPZ 헤더에서 자세 시계열의 이름·길이·CRC를 읽는다. 압축 시각과 센서 설정은 제외한다.
            try:
                with ZipFile(attitude) as archive:
                    arrays = sorted((entry.filename, entry.file_size, entry.CRC) for entry in archive.infolist())
            except BadZipFile as exc:
                raise ValueError("원본 자세 시계열 파일을 읽을 수 없습니다.") from exc
            output = f"output:{fingerprint([config.get('epoch_utc_iso'), env_hash, arrays])}"
    if not config:
        config = saved_settings(root.parent.parent)["configuration"] or {}
    return config, output


def member_origin_fields(root, manifest, lock, source, *, asset_id=None):
    """Read the grouping evidence used by both collection previews and portable provenance."""
    if source == "cluster_cache":
        from .cluster.artifacts import provenance_member_fields, read_provenance
        try:
            prov = read_provenance(saved_file(root / "orbit_export/provenance.json").read_bytes())
            if not prov["restrictions"]:
                return provenance_member_fields(prov)
            reason = prov["restrictions"][0]
        except (OSError, ValueError, KeyError, TypeError, OverflowError):
            reason = "provenance_missing"
        raise ValueError(f"새 묶음 구성 제한 · {reason} · {asset_id}")
    config, output = _run_physics(root) if source == "workbench" else ({}, None)
    spacecraft = (config.get("spacecraft") or {}).get("model_tag")
    satellite = (config.get("tle") or {}).get("satellite_id") if config.get("orbit_source") == "tle" else None
    orbit_keys = ([f"tag:{spacecraft.casefold()}"] if spacecraft else [])
    if satellite is not None:
        orbit_keys.append(f"norad:{satellite}")
    epoch = lock.get("epoch_utc") or config.get("epoch_utc_iso")
    duration = manifest["duration_s"]
    end = None
    if epoch:
        start = as_utc(epoch)
        epoch = start.isoformat().replace("+00:00", "Z")
        end = (start + timedelta(seconds=duration)).isoformat().replace("+00:00", "Z")
    parent = manifest.get("source_parent_id") or lock.get("physical_parent_id")
    if manifest.get("source_parent_id") and lock.get("physical_parent_id") not in (None, parent):
        raise CollectionConflictError("센서 데이터와 분할 기록의 물리 시나리오가 다릅니다.")
    origins = ([f"parent:{parent}"] if parent else []) + ([output] if output else [])
    return {
        "source_parent_id": parent, "output_fingerprint": output, "scenario_id": output or (origins or [None])[0],
        "spacecraft": spacecraft, "satellite_id": satellite, "epoch_utc": epoch, "end_utc": end,
        "duration_s": duration, "_origins": origins, "_orbit_keys": orbit_keys,
        "orbit_source": config.get("orbit_source"), "attitude_model": (config.get("attitude") or {}).get("model"),
        "magnetic_model": (config.get("magnetic_field") or {}).get("model"),
    }


def _read_member(root, manifest, info):
    if not _positive_number(manifest.get("duration_s")) or not _positive_number(manifest.get("window_s")):
        raise ValueError("원본 센서 데이터의 운용 기간과 창 길이를 확인하세요.")
    windows = _window_refs(manifest)
    lock_path = saved_file(root / "split_lock.json")
    lock, lock_hash = {}, None
    if lock_path.is_file():
        lock = read_json(lock_path)
        lock_hash = sha256_file(lock_path)
    if manifest.get("split_sha256") and manifest["split_sha256"] != lock_hash:
        raise CollectionConflictError("원본의 분할 기록이 센서 데이터 생성 후 변경되었습니다.")
    protocol = saved_file(root / "protocol.json")
    protocol_hash = sha256_file(protocol) if protocol.is_file() else None
    if manifest.get("protocol_sha256") and protocol_hash != manifest["protocol_sha256"]:
        raise CollectionConflictError("센서 생성 프로토콜이 원본 기록과 다릅니다.")

    identity = member_origin_fields(root, manifest, lock, info["source"], asset_id=info.get("asset_id"))
    origins, epoch = identity["_origins"], identity["epoch_utc"]
    if not origins:
        raise ValueError("궤도·자세 참값 원본을 식별할 수 없어 이 데이터셋을 분할할 수 없습니다.")
    # 개별 창의 동일한 참값과 자기장도 연결한다. 서로 다른 출처 표기를 한 복사본을 포함한다.
    for row in manifest["records"]:
        if epoch and row["split"] != "GUARD" and row.get("truth_sha256") and row.get("field_sha256"):
            origins.append(("window", epoch, row["start_s"], row["end_s"], row["truth_sha256"], row["field_sha256"]))

    channels = recorded_sensor_profiles(manifest)
    if not isinstance(channels, dict) or not any(channels.get(kind) for kind in ("gyro", "mag")):
        raise ValueError("이 데이터셋에는 저장된 센서 프로필이 없습니다.")
    return {
        **info, **{key: identity[key] for key in ("source_parent_id", "scenario_id", "spacecraft", "satellite_id",
                                                  "epoch_utc", "end_utc", "duration_s", "attitude_model")},
        "window_s": manifest["window_s"],
        "sensor_profiles": channels, "window_count": len(windows), "windows": windows,
        "manifest_sha256": sha256_file(saved_file(root / "manifest.json")), "split_sha256": lock_hash,
        "protocol_sha256": protocol_hash,
        "_origins": origins, "_orbit_keys": identity["_orbit_keys"],
    }


def list_sources(store):
    # Background size measurement of batches waits while this list reads every run.
    with getattr(store, "source_listing", nullcontext)():
        return _sources(store)


def _sources(store):
    # Read the sources one by one. Concurrent readers only help where opening a file is slow;
    # on fast disks threads competing for the interpreter made the list slower than this loop.
    batch_members = store.batches.source_members() if hasattr(store, "batches") else {}
    sources = []
    for _, candidate, batch_id in dataset_candidates(store):
        try:
            with open_dataset(store, candidate["id"]) as opened:
                member = _read_member(*opened)
                if opened[1].get("schema") == "bee-profile-data-v2":
                    from .filter_data import gracefo_metadata
                    member.update(gracefo_metadata([opened[1]]))
                    if "gracefo" in member:
                        from .heldout_evaluation import opened_history
                        member["gracefo"]["test_openings"] = opened_history(store, opened[0], member["manifest_sha256"])
                    if opened[1].get("data_kind") == "실측":
                        from .gracefo_jobs import replay_profiles
                        member["replay_profiles"] = replay_profiles(opened[1]["satellite"])
                if opened[1].get("disturbances"):
                    member["disturbance_windows"] = opened[1]["disturbances"]["windows"]
        except (OSError, KeyError, ValueError):
            # 하나의 이전/불완전한 실행 때문에 나머지 완료된 실행까지 목록에서 사라지면 안 된다.
            continue
        row = {key: value for key, value in member.items() if not key.startswith("_") and key != "windows"}
        if batch_id in batch_members:
            name, indices = batch_members[batch_id]
            row.update(batch_id=batch_id, batch_name=name, batch_index=indices.get(candidate["id"]))
        sources.append(row)
    return sources


def _preview(store, payload, stack, disturbance_counts=None, check_member=None):
    if not isinstance(payload, dict):
        raise ValueError("데이터셋 묶음 설정을 확인하세요.")
    name = payload.get("name", "")
    if not isinstance(name, str) or len(name.strip()) > 100:
        raise ValueError("묶음 이름은 100자 이내로 지정하세요.")
    dataset_ids = payload.get("dataset_ids")
    if (not isinstance(dataset_ids, list) or not dataset_ids or
            any(not isinstance(item, str) or not item for item in dataset_ids)):
        raise ValueError("데이터셋을 하나 이상 선택하세요.")
    if len(set(dataset_ids)) != len(dataset_ids):
        raise ValueError("같은 데이터셋이 두 번 포함되어 있습니다.")
    ratios, seed, overlaps = split_options(payload)
    members = []
    fixed = set()
    for key in sorted(dataset_ids):
        opened = stack.enter_context(open_dataset(store, key))
        members.append(_read_member(*opened))
        if check_member is not None:
            check_member(members[-1], opened[1])
        if opened[1].get("schema") == "bee-profile-data-v2":
            fixed.add(key)
        if disturbance_counts is not None and opened[1].get("disturbances"):
            disturbance_counts[key] = opened[1]["disturbances"]["windows"]
    # The grouping algorithm uses IDs to order equal UTC intervals and warning pairs.
    # Preserve the origin's ordering when reading the same members from a cache.
    aliases = {(m.get("origin") or {}).get("local_id") or m["id"]: m["id"] for m in members}
    if any(m["source"] == "cluster_cache" for m in members) and len(aliases) == len(members):
        originals = {m["id"]: m for m in members}
        grouped = [dict(originals[aliases[k]], id=k) for k in sorted(aliases)]
        groups, warnings = group_scenarios(grouped, overlaps)
        for group in groups:
            group["dataset_ids"] = [aliases[k] for k in group["dataset_ids"]]
    else:
        groups, warnings = group_scenarios(members, overlaps)
    split_order = payload.get("split_order", "seeded")
    groups, can_save = assign_splits(groups, ratios, seed, split_order=split_order)
    counts = {split: {"groups": 0, "datasets": 0, "windows": 0} for split in SPLITS}
    assignments = {}
    for group in groups:
        counts[group["split"]]["groups"] += 1
        assignments.update(dict.fromkeys(group["dataset_ids"], group["split"]))
    for member in members:
        member.pop("_origins")
        member.pop("_orbit_keys")
        member["split"] = assignments[member["id"]]
        if member["id"] in fixed:
            member["windows"] = [w for w in member["windows"] if _split_role(w["source_split"]) == member["split"]]
            member["window_count"] = len(member["windows"])
        elif member["split"] in ("TRAIN", "VALID"):
            member["windows"] = [w for w in member["windows"] if w["source_split"] != "TEST"]
            member["window_count"] = len(member["windows"])
        tally = counts[member["split"]]
        tally["datasets"] += 1
        tally["windows"] += member["window_count"]
    if not can_save:
        warnings.append("비율이 0보다 큰 각 분할에 물리 시나리오 그룹이 하나 이상 필요합니다. "
                        "독립 시나리오를 추가하거나 비율을 조정하세요.")
    elif any(not m["window_count"] for m in members):
        can_save = False
        warnings.append("배정된 분할에 해당하는 원본 창이 없습니다. 분할 비율을 확인하세요.")
    if fixed:
        warnings.insert(0, "GRACE-FO 묶음은 배정된 분할과 원래 분할이 같은 창만 포함합니다.")
    result = {
        "ratios": ratios, "seed": seed, "group_overlaps": overlaps, "counts": counts, "groups": groups,
        "assignments": assignments, "members": members, "can_save": can_save, "warnings": warnings,
        "split_order": split_order,
        "split_rule": "physical-scenario-chronological-v1" if split_order == "chronological" else "physical-scenario-v1",
    }
    return {**result, "name": name.strip(), "preview_token": fingerprint(result)}


def preview_collection(store, payload, *, display=False, check_member=None):
    with getattr(store, "registration", nullcontext)(), ExitStack() as stack:
        counts = {} if display else None
        version = _preview(store, payload, stack, counts, check_member)
        return collection_display(store, version, counts) if display else version


def create_collection(store, payload, *, source_batch_id=None, display=False, check_member=None,
                      publication_id=None, check_version=None):
    with getattr(store, "registration", nullcontext)(), ExitStack() as stack:
        counts = {} if display else None
        preview = _preview(store, payload, stack, counts, check_member)
        if not preview["name"]:
            raise ValueError("확정할 데이터셋 묶음의 이름을 입력하세요.")
        if "preview_token" in payload and payload["preview_token"] != preview["preview_token"]:
            raise CollectionConflictError("원본 데이터 또는 분할 설정이 바뀌었습니다. 다시 미리보세요.")
        if not preview["can_save"]:
            raise ValueError(preview["warnings"][-1])
        layout = layout_for(store)
        if getattr(store, "deleting_versions", None):
            with store._lock:
                reserved = tuple(store.deleting_versions)
            for key in reserved:
                # The publisher can reuse a name/version as soon as its directory has been renamed.
                # Keep that name reserved until recovery no longer owns its ID.
                for dirname in (key, ".deleting-" + key):
                    path = saved_file(layout.collections / dirname / "manifest.json")
                    try:
                        old = read_json(path)
                    except FileNotFoundError:
                        continue
                    if old.get("name") == preview["name"]:
                        raise CollectionConflictError("삭제 중인 묶음입니다")
        if publication_id is not None:
            preview = dict(preview, publication_id=publication_id)
        with _PUBLISH_LOCK:
            if check_version is not None:
                check_version(preview)
            version = publish_version(layout, preview, source_batch_id=source_batch_id)
    inventory_changed(store, "collection", version["id"])
    return collection_display(store, version, counts) if display else version


_LISTED = {}
_LISTED_LOCK = Lock()


def collection_display(store, version, counts=None):
    """Add live display fields to a response without changing the saved split or its digest."""
    from .filter_data import gracefo_metadata

    publication = version.get("publication_id")
    if (isinstance(publication, str) and _VERSION_ID.fullmatch(publication)
            and (layout_for(store).collections / ".requests" / publication).is_file()):
        version = dict(version, remote=True)

    members = []
    by_split = {}
    for entry in version["members"]:
        if counts is None:
            try:
                with open_dataset(store, entry["id"]) as (_, manifest, _):
                    count = (manifest.get("disturbances") or {}).get("windows")
                    entry = {**entry, **gracefo_metadata([manifest])}
            except (OSError, KeyError, ValueError):
                count = None
        else:
            count = counts.get(entry["id"])
        if count is not None:
            entry = dict(entry, disturbance_windows=count)
            split = entry["split"]
            by_split[split] = by_split.get(split, 0) + count
        members.append(entry)
    if not by_split:
        return {**version, "members": members}
    return dict(version, members=members, disturbance_windows=sum(by_split.values()),
                disturbance_windows_by_split=by_split)


def experiment_list_display(store, items):
    if not items:
        return items
    splits = {v["id"]: v.get("disturbance_windows_by_split", {}) for v in list_collections(store)}
    for item in items:
        count = splits.get(item["collection_id"], {}).get(item["split"])
        if count is not None:
            item["disturbance_windows"] = count
    return items


def list_collections(store):
    """List saved versions, reading a manifest again only when its file changed.

    A manifest grows with its member count, and the list is requested on every page view.
    """
    layout = layout_for(store)
    folder = layout.collections
    if not folder.is_dir():
        return []
    items = []
    for path in folder.iterdir():
        manifest = path / "manifest.json"
        if not _VERSION_ID.fullmatch(path.name) or not manifest.is_file():
            continue
        try:
            with collection_lease(store, path.name):
                stat = manifest.stat()
                signature = (stat.st_mtime_ns, stat.st_size)
                with _LISTED_LOCK:
                    cached = _LISTED.get(manifest)
                if cached is None or cached[0] != signature:
                    version = collection_display(store, read_version(layout, path.name))
                    item = {key: version[key] for key in ("id", "name", "version", "created_at", "counts")}
                    if "disturbance_windows" in version:
                        item.update(disturbance_windows=version["disturbance_windows"],
                                    disturbance_windows_by_split=version["disturbance_windows_by_split"])
                    item["source_batch_id"] = version.get("source_batch_id")
                    if version.get("remote"):
                        item["remote"] = True
                    cached = signature, item
                    with _LISTED_LOCK:
                        _LISTED[manifest] = cached
                items.append(cached[1])
        except (FileNotFoundError, CollectionConflictError):
            continue
    return sorted(items, key=lambda item: item["created_at"], reverse=True)


@contextmanager
def collection_lease(store, collection_id):
    readers = getattr(store, "_collection_readers", None)
    if readers is None or not isinstance(collection_id, str):
        yield
        return
    with store._lock:
        if collection_id in store.deleting_versions:
            raise CollectionConflictError("삭제 중인 묶음입니다")
        readers[collection_id] += 1
    try:
        yield
    finally:
        with store._lock:
            readers[collection_id] -= 1
            if not readers[collection_id]:
                del readers[collection_id]


@contextmanager
def read_collection(store, collection_id):
    with collection_lease(store, collection_id):
        yield read_version(layout_for(store), collection_id)


def get_collection(store, collection_id):
    with read_collection(store, collection_id) as version:
        return version


def _split_role(source_split):
    return "VALID" if source_split == "VAL" else source_split


def verify_member(collection, dataset_id, manifest, root, window_id=None, split=None):
    member = next((item for item in collection["members"] if item["id"] == dataset_id), None)
    if member is None or (split is not None and member["split"] != split):
        raise ValueError("이 데이터셋은 선택한 묶음 버전·분할에 포함되지 않습니다.")
    if member["manifest_sha256"] != sha256_file(saved_file(root / "manifest.json")):
        raise CollectionConflictError("원본 센서 데이터 기록이 묶음 확정 후 바뀌었습니다.")
    # 이전 예제는 protocol.json이 있어도 원본 manifest에 해시가 없어 묶음 확정 시점에 고정한다.
    protocol = saved_file(root / "protocol.json")
    current_protocol = sha256_file(protocol) if protocol.is_file() else None
    if current_protocol != member.get("protocol_sha256", manifest.get("protocol_sha256")):
        raise CollectionConflictError("센서 생성 프로토콜이 묶음 확정 후 바뀌었습니다.")
    if manifest.get("schema") == "bee-profile-data-v2":
        rows = {row["id"]: row for row in manifest["records"]}
        for selected in member["windows"]:
            row = rows.get(selected["id"])
            if row is None or _split_role(row["split"]) != member["split"]:
                if row is not None:
                    require_analysis_window(manifest, row)
                raise CollectionConflictError("GRACE-FO 창의 고정 분할을 다른 묶음에서 바꿀 수 없습니다.")
    if window_id is not None:
        if type(window_id) is not int or not any(row["id"] == window_id for row in member["windows"]):
            raise ValueError("이 창은 선택한 묶음 버전에 포함되지 않습니다.")
        if manifest.get("schema") == "bee-profile-data-v2":
            row = next((r for r in manifest["records"] if r["id"] == window_id), None)
            if row is None:
                raise ValueError("선택한 창이 원본 데이터에 없습니다.")
            require_analysis_window(manifest, row)
    return member


def verify_window_inputs(root, manifest, window_id, gyro_profile, mag_profile):
    """실제 평가에 읽는 배열·프로토콜을 확정된 원본 manifest의 SHA-256과 대조한다."""
    validate_input_profiles(manifest, gyro_profile, mag_profile)
    if type(window_id) is not int:
        raise ValueError("저장된 창 번호를 선택하세요.")
    row = next((item for item in manifest["records"] if item["id"] == window_id), None)
    if row is None or row["split"] == "GUARD":
        raise ValueError("이 창에는 저장된 평가 데이터가 없습니다.")
    require_analysis_window(manifest, row)
    _verify_input_files(root, manifest, row, gyro_profile, mag_profile)


def _verify_input_files(root, manifest, row, gyro_profile, mag_profile):
    folder = root / "windows" / f"{row['id']:04d}"
    files = {folder / "truth.npz": row.get("truth_sha256"),
             folder / "field_reference.npz": row.get("field_sha256")}
    for name in (gyro_profile, mag_profile):
        filename = profile_filename(name)
        profile = (row.get("profiles") or {}).get(name, {})
        files[folder / filename] = profile.get("sha256")
    protocol = saved_file(root / "protocol.json")
    # 원본에 해시가 없는 프로토콜은 verify_member에서 묶음에 기록한 해시와 대조한다.
    if manifest.get("protocol_sha256"):
        files[protocol] = manifest.get("protocol_sha256")
    for path, expected in files.items():
        verified_input_file(path, expected)


def verified_input_file(path, expected):
    if not expected:
        raise CollectionConflictError(f"원본 기록에 {path.name}의 SHA-256이 없어 고정 입력을 검증할 수 없습니다.")
    try:
        digest = sha256_file(saved_file(path))
    except FileNotFoundError as exc:
        raise CollectionConflictError(f"확정한 데이터셋에서 {path.name} 파일을 찾을 수 없습니다.") from exc
    if digest != expected:
        raise CollectionConflictError(f"{path.name} 파일이 센서 데이터 생성 후 변경되었습니다.")
    return path
