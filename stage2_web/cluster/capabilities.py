"""로컬 작업 소유자와 파일 존재 여부에서 heartbeat에 허용한 값만 읽는다."""

from functools import lru_cache
from importlib.util import find_spec
import json
import os
from pathlib import Path
import re
import shutil
import sys

from srcs.configs.paths import layout_for

from ..training_readiness import node_readiness
from .jobs import GENERATION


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
    unavailable = [Path(file).name for file in required if not any((root / file).is_file() for root in roots)]
    if not unavailable:
        return {"state": "ready", "reason": ""}
    if not cache and os.name not in ("nt", "posix"):
        return {"state": "unknown", "reason": "Basilisk 기본 캐시의 지원 자료 위치를 확인할 수 없습니다."}
    return {"state": "missing", "reason": "Basilisk 지원 파일 누락: " + ", ".join(unavailable)}


@lru_cache(maxsize=1)
def _source_revision():
    # Blocked startup must not launch any child process, even to report a version.
    root = Path(__file__).resolve().parents[2]
    metadata = root / ".git"
    if not metadata.exists():
        from .archive_build import archive_commit
        commit = archive_commit(root)
        return "source-" + commit[:12] if commit else "source"
    try:
        if metadata.is_file():
            gitfile = metadata.read_text(encoding="utf8").strip()
            if not gitfile.startswith("gitdir: "):
                return "source"
            metadata = root / gitfile[8:]
        head = (metadata / "HEAD").read_text(encoding="ascii").strip()
        if head.startswith("ref: "):
            ref = head[5:]
            if not ref.startswith("refs/") or ".." in ref or "\\" in ref:
                return "source"
            common_file = metadata / "commondir"
            common = metadata / common_file.read_text(encoding="utf8").strip() if common_file.is_file() else metadata
            loose = common / ref
            if loose.is_file():
                head = loose.read_text(encoding="ascii").strip()
            else:
                with (common / "packed-refs").open(encoding="utf8") as refs:
                    head = next((line.split()[0] for line in refs if line.rstrip().endswith(" " + ref)), "")
        if re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", head):
            return "source-" + head[:12]
    except (OSError, UnicodeError):
        pass
    return "source"


def _version():
    root = os.environ.get("ORBIT_STUDIO_INSTALL_ROOT")
    if not root:
        return _source_revision()
    try:
        tag = json.loads((Path(root) / "current.json").read_bytes())["tag"]
        if isinstance(tag, str) and re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", tag):
            return tag
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return "unknown"


def _evaluation(manager):
    import psutil
    from stage2_web.experiments import evaluation_reservation

    resources = getattr(getattr(manager, "store", None), "resources", None)
    if resources is None:
        reserved, active = evaluation_reservation(manager)
    else:
        reserved, active = resources.evaluation_workers(), False
    if not reserved and not active:
        return {"used": 0, "reserved": 0}
    used = 0
    for child in psutil.Process().children():
        try:
            if child.cmdline()[-2:] == ["-m", "stage2_web.experiment_worker"]:
                used += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return {"used": used, "reserved": reserved}


ADVERTISED = ("generate", "generate_batch", "train_single", "train_group", "evaluate_valid", "evaluate_model", "evaluate_test")


def job_kinds(readiness):
    # Evaluation loads PyTorch as well, so a node that cannot load it offers generation only.
    return list(GENERATION if readiness["state"] == "unavailable" else ADVERTISED)


def collect(store, training, *, start=True):
    import psutil

    readiness = node_readiness(store, training, start=start)
    generating = store.generation_busy()
    busy = getattr(training, "training_busy", None)
    training_now = busy() if busy else any(r["status"] in ("queued", "running") for r in training.list())
    layout = layout_for(store)
    volumes = {next(p for p in (root, *root.parents) if p.exists())
               for root in (layout.jobs, layout.runs)}
    free = min(shutil.disk_usage(volume).free for volume in volumes)
    return {
        "protocol_version": 1, "app_version": _version(),
        "job_kinds": job_kinds(readiness),
        **({"training": {"state": "unavailable", "reason": readiness["cause"]}}
           if readiness["state"] == "unavailable" else {}),
        "slots": {"generate": {"total": 1, "used": int(generating)}, "train": {"total": 1, "used": int(training_now)}},
        "evaluation": _evaluation(store.experiments),
        **({"resources": store.resources.heartbeat()} if getattr(store, "resources", None) else {}),
        "cpu_count": psutil.cpu_count() or 1, "cpu_percent": psutil.cpu_percent(),
        "memory_available": psutil.virtual_memory().available,
        "disk_free": free, "reference_data": _reference_data(),
    }
