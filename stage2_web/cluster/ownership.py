"""Identify previous local workers, wait for them, then activate recovered queues."""

from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
from threading import Event, RLock, Thread
import time

from . import job_object
from .errors import ClusterError, MESSAGES
from .membership import in_network


if sys.platform == "linux":
    from . import service_unit as protection
else:
    protection = job_object

PROTECTION_ERROR = {reason: MESSAGES[reason] for reason in ("job_object_unavailable", "service_unit_unavailable")}
_MODULES = {"stage2_web.runs": "generate", "stage2_web.stage9_worker": "train",
            "stage2_web.valid_evaluation_worker": "train", "stage2_web.test_evaluation_worker": "train",
            "stage2_web.experiment_worker": "experiment"}


def installation_binding(folder):
    if sys.platform == "linux":
        machine = Path("/etc/machine-id").read_bytes().strip()
        if not re.fullmatch(b"[a-f0-9]{32}", machine):
            raise OSError("Invalid /etc/machine-id")
        guid = machine.decode("ascii")
    else:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography",
                            access=winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as key:
            guid = winreg.QueryValueEx(key, "MachineGuid")[0]
    path = os.path.normcase(str(Path(folder).resolve()))
    return {"machine_guid_sha256": sha256(guid.strip().lower().encode()).hexdigest(),
            "state_root_sha256": sha256(path.encode()).hexdigest()}


def _worker(process, store, user, *, protected=True):
    import psutil
    from ..runs import PROJECT
    if process.pid == os.getpid() or not re.fullmatch(r"python(?:w?\.exe|3(?:\.[0-9]+)?)?", process.name().lower()):
        return None
    if process.username().casefold() != user:
        return None
    result = {"pid": process.pid, "kind": None, "record_id": None, "ownership": "unknown"}
    try:
        arguments = process.cmdline()
        if arguments[1:3] != ["-B", "-m"] or len(arguments) < 4 or arguments[3] not in _MODULES:
            return None
        kind = result["kind"] = _MODULES[arguments[3]]
        if protected and protection.contains(process.pid):
            return None
        if Path(process.cwd()).resolve() != PROJECT:
            return result
        if kind == "experiment" and len(arguments) == 4:
            state = process.environ().get("ORBIT_STUDIO_STATE_DIR")
            state_root = Path(state).resolve() if state else None
            matches = state_root is not None and store.folder in (state_root, state_root / "runtime")
            if not matches:
                from srcs.configs.paths import layout_for
                analysis = layout_for(store).analysis
                roots = (store.folder, analysis) if analysis else (store.folder,)
                matches = any(Path(f.path).resolve().is_relative_to(root)
                              for f in process.open_files() for root in roots)
        elif kind in ("train", "generate") and len(arguments) == 5:
            directory = Path(arguments[4]).resolve()
            if kind == "train":
                with store.training.lock:
                    matches = directory.parent == store.training.folder and directory.name in store.training.records
            else:
                matches = directory.parent == store.jobs and directory.name in store.batch_job_states([directory.name])
            if matches:
                result["record_id"] = directory.name
        else:
            matches = False
        if matches:
            result["ownership"] = "owned_previous"
        return result
    except (psutil.AccessDenied, OSError):
        return result


def previous_workers(store, *, protected=True):
    import psutil
    user = psutil.Process().username().casefold()
    workers = {}
    for process in psutil.process_iter():
        try:
            row = _worker(process, store, user, protected=protected)
            if row is not None:
                workers[process.pid] = (process, row)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return workers


def _storage_worker(process, layout):
    """Identify a live writer using its launch arguments and original managed paths."""
    args = process.cmdline()
    if len(args) < 4 or args[1:3] != ["-B", "-m"]:
        return None
    kind = _MODULES.get(args[3])
    if kind in ("generate", "train") and len(args) == 5:
        directory = Path(args[4])
        parent = layout.jobs if kind == "generate" else layout.training_jobs
        if (directory.parent == parent and re.fullmatch("[a-f0-9]{32}", directory.name)
                and (directory / "job.json").is_file()):
            return kind
    elif kind == "experiment" and len(args) == 4:
        # New workers inherit the exact runtime even when --data-dir was supplied.
        env = process.environ()
        inherited = env.get("ORBIT_STUDIO_WORKER_LAYOUT")
        if inherited:
            try:
                runtime = json.loads(inherited)["runtime"]
                return kind if Path(runtime) == layout.runtime else None
            except (ValueError, KeyError, TypeError):
                return None
        # Older installed workers inherit the state root. Source workers have no
        # state override, so use the checkout's default runtime or an open file.
        state = env.get("ORBIT_STUDIO_STATE_DIR")
        if state and Path(state).resolve() / "runtime" == layout.runtime:
            return kind
        if not state and Path(process.cwd()).resolve() / "stage2_web/runtime" == layout.runtime:
            return kind
        roots = {layout.runtime, layout.jobs, layout.training_jobs}
        if layout.analysis:
            roots.add(layout.analysis)
        if any(Path(file.path).is_relative_to(root) for file in process.open_files() for root in roots):
            return kind
    return None


def storage_workers(layout):
    import psutil
    user = psutil.Process().username().casefold()
    kinds = set()
    for process in psutil.process_iter(["name"]):
        if not re.fullmatch(r"python(?:w?\.exe|3(?:\.[0-9]+)?)?", (process.info["name"] or "").lower()):
            continue
        try:
            if process.pid != os.getpid() and process.username().casefold() == user:
                kinds.add(_storage_worker(process, layout))
        except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            continue
    labels = {"generate": "이전 생성 작업자", "train": "이전 학습 작업자", "experiment": "이전 필터 분석 작업자"}
    return [label for kind, label in labels.items() if kind in kinds]


class Startup:
    def __init__(self):
        self.job = protection.attach()
        self.steps = {"job_object": time.time()}
        self.lock = RLock()
        self.workers = {}
        self.network_at_start = True  # Unknown storage must fail closed.
        self.warning_reason = None
        self.reason = None if self.job["ok"] else (
            "job_object_unavailable" if protection is job_object else "service_unit_unavailable")
        self.state = "reconciling" if self.job["ok"] else "blocked"
        self.stop = Event()
        self.thread = None

    def check_storage(self, data_dir, *, keys_available=True):
        self.network_at_start = in_network(data_dir)
        if self.network_at_start and not keys_available:
            from .config import SOURCE_KEY_ERROR
            raise ValueError(SOURCE_KEY_ERROR)
        if not self.job["ok"]:
            self._protection_failed(self.network_at_start)

    def _protection_failed(self, member):
        kind = "job_object" if protection is job_object else "service_unit"
        if member:
            self.reason, self.state = kind + "_unavailable", "blocked"
        else:
            self.reason, self.state = None, "reconciling"
            self.warning_reason = kind + "_warning"
            print(MESSAGES[self.warning_reason], flush=True)

    def require_protection(self):
        if not self.job["ok"]:
            raise ClusterError("protection_unavailable", 409)

    def mark(self, key):
        with self.lock:
            self.steps[key] = time.time()

    def start(self, store, runtime):
        self.store = store
        if self.state == "blocked":
            return
        self.thread = Thread(target=self._start, args=(runtime,), name="cluster-reconcile", daemon=True)
        self.thread.start()

    def _start(self, runtime):
        try:
            self.store.classify()
            if runtime:
                runtime.classify()
            self.mark("reconcile")
            self.mark("previous_workers")
            while not self.stop.is_set():
                current = previous_workers(self.store, protected=self.job["ok"])
                with self.lock:
                    self.workers = current
                    waiting = any(row["ownership"] == "owned_previous" for _, row in current.values())
                    self.state = "waiting_previous_workers" if waiting else "reconciling"
                if not waiting:
                    break
                self.stop.wait(.4)
            if self.stop.is_set():
                return
            self.store.reconcile()
            if runtime:
                runtime.reconcile()
            self.mark("final_reconcile")
            if self.stop.is_set():
                return
            with self.lock:
                cluster_ids = runtime.registered_ids() if runtime else set()
                if self.job["ok"] and protection is not job_object:
                    self.job = protection.recheck(self.job)
                    if not self.job["ok"]:
                        member = self.network_at_start or (runtime and runtime.in_network())
                        self._protection_failed(member)
                        if member:
                            return
                self.store.open_queues(cluster_ids=cluster_ids)
                self.mark("queues_open")
                self.state = "open"
            if runtime:
                runtime.wake.set()
        except Exception:
            with self.lock:
                self.state, self.reason = "blocked", "recovery_failed"

    def terminate(self, body):
        import psutil
        from .errors import ClusterError
        pid = body.get("pid")
        if set(body) - {"pid"} or ("pid" in body and (type(pid) is not int or pid <= 0)):
            raise ClusterError("invalid_request")
        with self.lock:
            candidates = [p for p, row in self.workers.values() if row["ownership"] == "owned_previous"
                          and (pid is None or p.pid == pid)]
        ended = []
        user = psutil.Process().username().casefold()
        for p in candidates:
            try:
                if not p.is_running():
                    continue
                row = _worker(p, self.store, user, protected=self.job["ok"])
                if row and row["ownership"] == "owned_previous":
                    p.terminate()  # psutil rechecks the process creation time against PID reuse.
                    ended.append(p.pid)
            except (psutil.AccessDenied, psutil.NoSuchProcess):
                continue
        return {"terminated": ended}

    def status(self):
        with self.lock:
            error = PROTECTION_ERROR.get(self.reason, "작업 기록 대조에 실패했습니다." if self.reason else None)
            return {"state": self.state, "reason": self.reason, "error": error, "job_object": dict(self.job),
                    "protection_warning": MESSAGES.get(self.warning_reason), "protection_warning_reason": self.warning_reason,
                    "steps": dict(self.steps), "previous_workers": [row.copy() for _, row in self.workers.values()]}

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join()
