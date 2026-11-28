"""로컬 작업 소유자와 파일 존재 여부에서 heartbeat에 허용한 값만 읽는다."""

from importlib.util import find_spec
import json
import os
from pathlib import Path
import re
import shutil
import sys

from srcs.configs.paths import STATE_ROOT


def _reference_data():
    from srcs.configs.orbit import BEE1012_TLE_PATH
    from srcs.configs.stage3 import RECEIPTS_PATH

    missing = [label for label, path in (("TLE", BEE1012_TLE_PATH), ("비콘", RECEIPTS_PATH))
               if not path.is_file()]
    if missing:
        return {"state": "missing", "reason": ", ".join(missing) + " 파일이 없습니다."}
    required = ("EphemerisData/de430.bsp", "EphemerisData/naif0012.tls",
                "EphemerisData/de-403-masses.tpc", "EphemerisData/pck00010.tpc",
                "LocalGravData/GGM03S-J2-only.txt", "MagneticField/WMM2025.COF")
    spec = find_spec("Basilisk")
    if not spec or not spec.origin:
        return {"state": "missing", "reason": "Basilisk 패키지가 없습니다."}
    roots = [p / "supportData" for p in list(Path(spec.origin).parents)[:5]]
    cache = os.environ.get("BSK_SUPPORT_DATA_CACHE")
    if cache:
        roots.append(Path(cache) / "supportData")
    elif os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        # Basilisk's wheel uses pooch.os_cache("bsk_support_data").
        roots.append(Path(os.environ["LOCALAPPDATA"]) / "bsk_support_data/bsk_support_data/Cache/supportData")
    elif sys.platform == "darwin":
        roots.append(Path.home() / "Library/Caches/bsk_support_data/supportData")
    elif os.name == "posix":
        base = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
        roots.append(base / "bsk_support_data/supportData")
    if all(any((root / file).is_file() for root in roots) for file in required):
        return {"state": "ready", "reason": ""}
    if not cache and os.name not in ("nt", "posix"):
        return {"state": "unknown", "reason": "Basilisk 기본 캐시의 지원 자료 위치를 확인할 수 없습니다."}
    return {"state": "missing", "reason": "Basilisk 중력장·자기장 또는 천체력 파일이 없습니다."}


def _version():
    root = os.environ.get("ORBIT_STUDIO_INSTALL_ROOT")
    if not root:
        return "source"
    try:
        tag = json.loads((Path(root) / "current.json").read_bytes())["tag"]
        if isinstance(tag, str) and re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", tag):
            return tag
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return "unknown"


def _evaluation(manager):
    import psutil
    from stage2_web.experiment_limits import worker_limits

    with manager.lock:
        reserved = int(manager.sensor_replay_lock.locked())
        if manager.active_id:
            try:
                spec = manager.get(manager.active_id)
            except FileNotFoundError:
                spec = None  # The operator may have deleted a running experiment.
            if spec:
                limits = worker_limits()
                reserved += min(spec.get("workers", limits["default_workers"]), spec["window_count"], limits["max_workers"])
        if not reserved and not manager.active_id:
            return {"used": 0, "reserved": 0}
    used = 0
    for child in psutil.Process().children():
        try:
            if child.cmdline()[-2:] == ["-m", "stage2_web.experiment_worker"]:
                used += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return {"used": used, "reserved": reserved}


def collect(store, training):
    import psutil

    with store._lock:
        generating = any(r["status"] == "running" for r in store._records.values())
    with training.lock:
        training_now = any(r["status"] == "running" for r in training.records.values())
    volume = next(p for p in (STATE_ROOT, *STATE_ROOT.parents) if p.exists())
    return {
        "protocol_version": 1, "app_version": _version(),
        "job_kinds": ["generate", "train_single", "train_group"],
        "slots": {"generate": {"total": 1, "used": int(generating)}, "train": {"total": 1, "used": int(training_now)}},
        "evaluation": _evaluation(store.experiments),
        "cpu_count": psutil.cpu_count() or 1, "cpu_percent": psutil.cpu_percent(),
        "memory_available": psutil.virtual_memory().available,
        "disk_free": shutil.disk_usage(volume).free, "reference_data": _reference_data(),
    }
