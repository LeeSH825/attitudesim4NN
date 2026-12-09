"""Replay recorded filter conditions and cache verified observations under the analysis directory."""

from contextlib import nullcontext
from dataclasses import asdict
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

from srcs.configs.paths import current_layout, layout_for
from srcs.datasets.collection_split import fingerprint
from .cluster.resources import REPLAY_CPU, REPLAY_MEMORY_MIB, REPLAY_TIMEOUT_S
from .collections import CollectionConflictError, get_collection, verify_member, verify_window_inputs
from .experiments import _weights
from .filter_data import open_dataset, prepare_window
from .filter_options import parse_filter_config
from .runs import IDENTIFIER


_MISMATCH = "저장된 결과와 다시 계산한 결과가 달라 내부 값을 보일 수 없습니다."
_PRIVATE = {"time_s", "attitude_time_s", "q_est_wxyz", "dataset_id", "window_id", "condition_id"}


def _replay(folder, manifest, config, hidden, layout):
    env = layout.worker_env()
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    request = dict(folder=str(folder), manifest={k: v for k, v in manifest.items() if k != "records"},
                   config=asdict(config), hidden=hidden)
    worker = subprocess.run([sys.executable, "-B", "-m", "stage2_web.filter_internals_worker"],
                            cwd=Path(__file__).resolve().parent.parent, env=env,
                            input=json.dumps(request, allow_nan=False).encode(), stdout=subprocess.PIPE,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if worker.returncode or not worker.stdout:
        raise ValueError("필터 내부 값 계산 프로세스가 종료되었습니다.")
    if not worker.stdout.startswith(b"OK\n"):
        raise ValueError(json.loads(worker.stdout)["error"])
    with np.load(BytesIO(worker.stdout[3:]), allow_pickle=False) as bundle:
        return dict(bundle)


def _response(arrays, config, difference):
    return dict(time_s=arrays["time_s"].tolist(), max_difference_rad=difference,
                series={k: a.tolist() for k, a in arrays.items() if k not in _PRIVATE and not k.startswith("hidden_")},
                hidden_available=config.baseline == "split_kalmannet" and bool(len(arrays["time_s"])),
                hidden_time_s=arrays.get("hidden_time_s", np.empty(0)).tolist(),
                hidden={k.removeprefix("hidden_"): a.tolist() for k, a in arrays.items()
                        if k.startswith("hidden_") and k != "hidden_time_s"})


def _replay_slot(store, identifier):
    ledger = getattr(store, "resources", None)
    if ledger is None:
        return nullcontext()
    return ledger.reserve("sensor_replay", identifier, REPLAY_CPU, REPLAY_MEMORY_MIB, timeout=REPLAY_TIMEOUT_S)


def workbench_internals(folder, manifest, config, *, hidden=False, store=None):
    layout = layout_for(store) if store is not None else current_layout()
    with _replay_slot(store, "workbench"):
        arrays = _replay(folder, manifest, config, hidden, layout)
    return _response(arrays, config, None)


def _verify_attitude(arrays, saved, trusted=False):
    q, previous = arrays["q_est_wxyz"], saved["q_est_wxyz"]
    if (q.shape != previous.shape or q.shape != (len(saved["time_s"]), 4)
            or not np.array_equal(arrays["attitude_time_s"], saved["time_s"])):
        raise CollectionConflictError(_MISMATCH)
    if trusted:
        # 첫 갱신 직전까지는 두 결과에 모두 추정 자세가 없다.
        first = int(np.searchsorted(arrays["attitude_time_s"], arrays["time_s"][0])) if len(arrays["time_s"]) else len(q)
        if not (np.isnan(q[:first]).all() and np.isnan(previous[:first]).all()):
            raise CollectionConflictError(_MISMATCH)
        q, previous = q[first:], previous[first:]
    norms = np.linalg.norm(q, axis=1, keepdims=True)
    old_norms = np.linalg.norm(previous, axis=1, keepdims=True)
    if not (np.isfinite(norms).all() and np.isfinite(old_norms).all() and norms.all() and old_norms.all()):
        raise CollectionConflictError(_MISMATCH)
    q, previous = q / norms, previous / old_norms
    q = q * np.where(np.einsum("ij,ij->i", q, previous) < 0, -1, 1)[:, None]
    # The chord formula retains small angular differences even when the dot product rounds to one.
    angles = 4 * np.arctan2(np.linalg.norm(q - previous, axis=1), np.linalg.norm(q + previous, axis=1))
    maximum = float(angles.max(initial=0))
    if not np.isfinite(maximum) or maximum > 1e-8:
        raise CollectionConflictError(_MISMATCH)
    return maximum


def _cache_folder(store, identifier):
    if not isinstance(identifier, str) or not IDENTIFIER.fullmatch(identifier):
        raise ValueError("필터 실험 ID를 확인하세요.")
    path = layout_for(store).experiments.parent / "internals" / identifier
    if path != path.resolve():
        raise ValueError("필터 내부 값 캐시 경로를 확인하세요.")
    return path


def delete_internals(store, identifier):
    folder = _cache_folder(store, identifier)
    if folder.is_dir():
        shutil.rmtree(folder)


def _save_cache(path, arrays, dataset_id, window_id, condition_id):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        with temp.open("wb") as f:
            np.savez_compressed(f, dataset_id=dataset_id, window_id=window_id, condition_id=condition_id,
                                **{k: a for k, a in arrays.items() if not k.startswith("hidden_")})
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _cached(manager, path, config, saved):
    with manager.lock:
        try:
            with np.load(path, allow_pickle=False) as previous:
                arrays = dict(previous)
        except (OSError, ValueError, BadZipFile, EOFError):
            return None
    if not _PRIVATE.issubset(arrays):
        return None
    return _response(arrays, config, _verify_attitude(arrays, saved, config.initial == "trusted60"))


def experiment_internals(manager, identifier, dataset_id, window_id, condition_id, *, hidden=False):
    spec = manager.get(identifier)
    row = manager._trace_row(identifier, dataset_id, window_id, condition_id)
    result = json.loads(row["row_json"])
    condition = next(c for c in spec["conditions"] if c["id"] == condition_id)
    try:
        config = parse_filter_config(condition["config"], result["window_s"])
    except ValueError as exc:
        if condition["config"].get("stage9_sha256"):
            raise CollectionConflictError(f"{_MISMATCH} {exc}") from exc
        raise
    if _weights(config) != result["checkpoint_sha256"]:
        raise CollectionConflictError(_MISMATCH + " 평가 당시의 체크포인트와 다릅니다.")
    key = fingerprint([dataset_id, window_id, condition_id, row["cache_key"]])
    path = _cache_folder(manager.store, identifier) / f"{int(window_id)}-{key}.npz"
    with np.load(BytesIO(row["trace"]), allow_pickle=False) as saved:
        if not hidden:
            cached = _cached(manager, path, config, saved)
            if cached is not None:
                return cached
        with _replay_slot(manager.store, identifier):
            if not hidden:
                cached = _cached(manager, path, config, saved)
                if cached is not None:
                    return cached

            collection = get_collection(manager.store, spec["collection_id"])
            with open_dataset(manager.store, dataset_id) as (root, manifest, _):
                verify_member(collection, dataset_id, manifest, root, window_id, spec["split"])
                gyro, mag = config.gyro.profile, config.mag.profile
                verify_window_inputs(root, manifest, window_id, gyro, mag)
                folder, manifest = prepare_window(root, manifest, gyro, window_id, mag_profile=mag)
                if manifest.get("schema") == "bee-profile-data-v2":
                    config = parse_filter_config(condition["config"], manifest["window_s"], manifest=manifest)
                arrays = _replay(folder, manifest, config, hidden, layout_for(manager.store))
            difference = _verify_attitude(arrays, saved, config.initial == "trusted60")
            if "bias_deg_h" in arrays and "bias_est_rad_s" in saved and "bias_time_s" in saved:
                if not np.array_equal(arrays["time_s"], saved["bias_time_s"]):
                    raise CollectionConflictError(_MISMATCH)
                arrays["bias_deg_h"] = np.rad2deg(saved["bias_est_rad_s"]) * 3600
            if _weights(config) != result["checkpoint_sha256"]:
                raise CollectionConflictError(_MISMATCH + " 계산 중 체크포인트가 변경되었습니다.")
            with manager.lock:
                current = manager.get(identifier)
                if (spec["created_at"] != current["created_at"]
                        or manager._trace_row(identifier, dataset_id, window_id, condition_id)["cache_key"] != row["cache_key"]):
                    raise CollectionConflictError("계산 중 실험이 변경되었습니다. 창을 다시 선택하세요.")
                _save_cache(path, arrays, dataset_id, window_id, condition_id)
            return _response(arrays, config, difference)
