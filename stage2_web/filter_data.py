"""워크벤치의 완료된 센서 데이터와 예제에서 자세 필터의 입력 창을 고른다."""

from contextlib import ExitStack, contextmanager
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np

from srcs.datasets.windows import profile_filename
from srcs.configs.paths import current_layout
from srcs.filters.mekf import sensor_variances

from .cluster.artifacts import SCHEMAS
from .runs import IDENTIFIER, read_json, saved_settings


def local_datasets(store=None):
    state = (getattr(store, "layout", None) or current_layout()).state
    data = state / "data"
    return {**{f"project-{width}s": data / f"sensor_{width}s" for width in (600, 3600)},
            **{f"sample-{width}s": data / "stage3_sample" / f"window_{width}s" for width in (600, 3600)}}


def __getattr__(name):
    prefixes = {"PROJECT_DATASETS": "project-", "SAMPLES": "sample-"}
    if name in prefixes:
        return {k: v for k, v in local_datasets().items() if k.startswith(prefixes[name])}
    raise AttributeError(name)


def _local_dataset_info(dataset_id):
    source, width = dataset_id.split("-")
    label = "프로젝트" if source == "project" else "예제"
    return {"id": dataset_id, "label": f"{label} · {width.removesuffix('s')}초 창", "source": source}


def saved_file(path):
    if path.resolve() != path:
        raise ValueError("선택한 데이터셋의 파일 경로를 확인하세요.")
    return path


def _readable_manifest(root):
    try:
        with (root / "manifest.json").open("rb"):
            return True
    except (FileNotFoundError, PermissionError):
        return False


@lru_cache(maxsize=256)
def _split_source(path, _mtime_ns, _size):
    # 기록 전체는 버리고, 파일이 갱신될 때까지 원본 환경 식별 정보 두 개만 보관한다.
    lock = read_json(path)
    if not isinstance(lock, dict):
        return None, None
    return lock.get("physical_parent_id"), lock.get("epoch_utc")


def _recorded_source(root):
    try:
        path = saved_file(root / "split_lock.json")
        stat = path.stat()
        return _split_source(path, stat.st_mtime_ns, stat.st_size)
    except (OSError, ValueError):
        return None, None


def _scenario(root, dataset):
    parent, epoch = _recorded_source(root)
    if not isinstance(parent, str) or not parent.strip():
        label = f"{dataset['label']} · {dataset['id'][:10]}"
        return {"id": dataset["id"], "label": f"{epoch} · {label}" if epoch else label}
    prefix = "stage2-run-sha256:"
    tag = parent[len(prefix):] if parent.startswith(prefix) else sha256(parent.encode()).hexdigest()
    return {"id": f"parent:{parent}", "label": f"{epoch or '생성 환경'} · {tag[:10]}"}


def dataset_candidates(store):
    """Snapshot finished runs without opening every result or reading live progress."""
    if hasattr(store, "_records"):
        with store._lock:
            rows = sorted((r for r in store._records.values()
                           if r["status"] == "done" and r["id"] not in store.deleting_runs),
                          key=lambda r: r["created_at"], reverse=True)
    else:
        rows = [r for r in store.list() if r["status"] == "done"]
    for job in rows:
        info = {"id": job["id"], "label": job["name"], "source": "workbench"}
        yield store.jobs / job["id"] / "data" / "stage3", info, job.get("batch_id")
    for key, root in local_datasets(store).items():
        yield root, _local_dataset_info(key), None


def list_datasets(store):
    datasets = []
    for root, dataset, _ in dataset_candidates(store):
        if _readable_manifest(root):
            datasets.append({**dataset, "scenario": _scenario(root, dataset)})
    return datasets


@contextmanager
def open_dataset(store, dataset_id):
    """계산 중 원본 실행이 삭제되지 않도록 읽기 잠금을 같은 구간에 유지한다."""
    with ExitStack() as stack:
        available = local_datasets(store)
        if isinstance(dataset_id, str) and dataset_id.startswith("asset:"):
            resolver = getattr(store, "asset_resolver", None)
            if resolver is None:
                raise FileNotFoundError
            root, resolved_info, _ = stack.enter_context(resolver.lease(dataset_id[6:], "dataset"))
            if resolved_info["source"] == "cluster_origin":
                yield stack.enter_context(open_dataset(store, resolved_info["id"]))
                return
            info = {k: resolved_info[k] for k in ("id", "label", "source", "asset_id", "origin")}
        elif dataset_id in available:
            root = available[dataset_id]
            info = _local_dataset_info(dataset_id)
        elif isinstance(dataset_id, str) and IDENTIFIER.fullmatch(dataset_id):
            try:
                job = stack.enter_context(store.read_record(dataset_id))
            except KeyError:
                raise FileNotFoundError from None
            if job["status"] != "done":
                raise ValueError("센서 데이터 생성이 끝난 실행을 선택하세요.")
            root = store.jobs / dataset_id / "data" / "stage3"
            info = {"id": dataset_id, "label": job["name"], "source": "workbench"}
        else:
            raise FileNotFoundError
        manifest = read_json(saved_file(root / "manifest.json"))
        if manifest.get("status") != "READY" or manifest.get("schema") not in SCHEMAS["dataset"]:
            raise ValueError("선택한 센서 데이터셋이 준비되지 않았습니다.")
        yield root, manifest, info


def _dataset_environment(info, root):
    config = {}
    if root is not None and info["source"] == "workbench":
        # 작업 폴더는 <실행 ID>/data/stage3이며 생성 설정은 해당 실행에 귀속된다.
        config = saved_settings(root.parent.parent)["configuration"] or {}
    epoch = config.get("epoch_utc_iso")
    if root is not None and not epoch:
        _, epoch = _recorded_source(root)
    return {
        "epoch_utc": epoch,
        "orbit_source": config.get("orbit_source"),
        "magnetic_model": (config.get("magnetic_field") or {}).get("model"),
        "spacecraft": (config.get("spacecraft") or {}).get("model_tag"),
        "field_reference": "field_reference.npz · B_I_uT (J2000, µT)",
    }


def recorded_start_metadata(manifests):
    """v2에서 보장하는 두 자세와 실측 GRACE-FO 참고 문구의 적용 범위다."""
    from srcs.training.options import RECORDED_STARTS

    if not manifests or any(m.get("schema") != "bee-profile-data-v2" for m in manifests):
        return {}
    gracefo = all(m.get("data_kind") == "실측" and m.get("satellite") in ("GF1", "GF2") for m in manifests)
    return {"recorded_starts": list(RECORDED_STARTS), "gracefo_measured": gracefo}


def gracefo_metadata(manifests):
    """화면에 필요한 묶음 기록만 전달한다. 창의 센서 파일은 열지 않는다."""
    members = []
    for m in manifests:
        if (m.get("schema") != "bee-profile-data-v2" or m.get("satellite") not in ("GF1", "GF2")
                or m.get("data_kind") not in ("실측", "합성")):
            continue
        info = {key: m[key] for key in ("name", "satellite", "data_kind", "gyro_nominal_hz", "gyro_history_s",
                "gyro_arrival", "profile_sigmas", "source_manifest_sha256", "seed", "realization",
                "temperature_terms_status") if key in m}
        info.update(reference=m.get("reference", {}).get("label"), field_model=m.get("field_model", {}).get("name"))
        if info not in members:
            members.append(info)
    if not members:
        return {}
    return {"gracefo": members[0] if len(members) == 1 else {"members": members}}


def require_recorded_start(start, allowed):
    from srcs.training.options import NOMINAL_UNAVAILABLE, REFERENCE_UNAVAILABLE

    if start == "nominal" and start not in allowed:
        raise ValueError(NOMINAL_UNAVAILABLE)
    if start == "reference_first" and start not in allowed:
        raise ValueError(REFERENCE_UNAVAILABLE)


def dataset_details(info, manifest, root=None):
    windows = []
    channels = recorded_sensor_profiles(manifest)
    for row in manifest["records"]:
        label = f"{row['id']:04d} · {row['start_s']:,}–{row['end_s']:,}초 · {row['split']}"
        windows.append({key: row[key] for key in ("id", "start_s", "end_s", "split")} | {"label": label})
    return {**info, **recorded_start_metadata([manifest]), **gracefo_metadata([manifest]), "window_s": manifest["window_s"], "duration_s": manifest["duration_s"],
            "environment": _dataset_environment(info, Path(root) if root is not None else None),
            "profiles": list(manifest["profile_sigmas"]), "sensor_profiles": channels,
            "mekf_input_reason": _mekf_input_reason(channels),
            "windows": windows}


def recorded_sensor_profiles(manifest):
    """기존 묶음 파일에는 모든 프로파일의 자이로와 자력계가 함께 저장되어 있다."""
    if "sensor_profiles" in manifest:
        return manifest["sensor_profiles"]
    names = list(manifest["profile_sigmas"])
    return {"gyro": names, "mag": names}


def _mekf_input_reason(channels):
    missing = [label for kind, label in (("gyro", "자이로"), ("mag", "자력계")) if not channels.get(kind)]
    if missing:
        return f"이 데이터셋에는 {'·'.join(missing)} 측정값이 없습니다. MEKF와 Split KalmanNet에는 두 센서의 측정값이 모두 필요합니다."
    return ""


def validate_input_profiles(manifest, gyro_profile, mag_profile):
    """선택한 자이로와 자력계의 측정 채널이 저장되어 있는지 확인한다."""
    channels = recorded_sensor_profiles(manifest)
    reason = _mekf_input_reason(channels)
    if reason:
        raise ValueError(reason)
    for kind, name in (("gyro", gyro_profile), ("mag", mag_profile)):
        if not isinstance(name, str) or name not in channels.get(kind, ()):
            raise ValueError(f"선택한 데이터셋에서 생성한 {kind} 프로파일을 선택하세요.")
        profile_filename(name)
    if manifest.get("schema") == "bee-profile-data-v2":
        sigmas = manifest["profile_sigmas"]
        sensor_variances({"gyro_rad_s": sigmas[gyro_profile]["gyro_rad_s"],
                          "mag_uT": sigmas[mag_profile]["mag_uT"]})


class MeasuredTestLocked(PermissionError):
    """실측 TEST 창은 센서와 기준값을 읽기 전에 잠근다."""


def require_analysis_window(manifest, row):
    if manifest.get("schema") == "bee-profile-data-v2" and row["split"] == "TEST":
        raise MeasuredTestLocked("실측 TEST 창은 필터 실행이나 분석에 쓸 수 없습니다.")


def prepare_window(root, manifest, profile, window_id=None, *, mag_profile=None):
    mag_profile = profile if mag_profile is None else mag_profile
    validate_input_profiles(manifest, profile, mag_profile)
    rows = manifest["records"]
    if not rows:
        raise ValueError("선택한 데이터셋에 저장된 창이 없습니다.")
    if window_id is None:
        row = rows[0]
    else:
        if type(window_id) is not int:
            raise ValueError("저장된 창 번호를 선택하세요.")
        row = next((row for row in rows if row["id"] == window_id), None)
        if row is None:
            raise ValueError("선택한 창이 데이터셋에 없습니다.")
    require_analysis_window(manifest, row)
    return _prepare_input_files(root, manifest, profile, mag_profile, row)


def _prepare_input_files(root, manifest, profile, mag_profile, row):
    folder = root / "windows" / f"{row['id']:04d}"
    gyro_file = saved_file(folder / profile_filename(profile))
    mag_file = saved_file(folder / profile_filename(mag_profile))
    saved_file(folder / "truth.npz")
    saved_file(folder / "field_reference.npz")
    protocol_file = saved_file(root / "protocol.json")
    protocol = read_json(protocol_file) if protocol_file.is_file() else {}
    if "gyro_nominal_hz" in manifest:
        gyro_hz = manifest["gyro_nominal_hz"]
        mag_hz = manifest.get("mag_rate_hz", protocol.get("mag_rate_hz", 1))
    elif "gyro_rate_hz" in protocol and "mag_rate_hz" in protocol:
        gyro_hz, mag_hz = protocol["gyro_rate_hz"], protocol["mag_rate_hz"]
    else:
        # 예전 생성본에는 표본율 기록이 없다. 해당 창의 실제 표본 수와 길이를 사용한다.
        width = row["end_s"] - row["start_s"]
        with np.load(gyro_file, allow_pickle=False) as gyro_samples, np.load(mag_file, allow_pickle=False) as mag_samples:
            gyro_hz = len(gyro_samples["gyro_t_s"]) / width
            mag_hz = len(mag_samples["mag_t_s"]) / width
    return folder, {**manifest, "gyro_rate_hz": gyro_hz, "mag_rate_hz": mag_hz}
