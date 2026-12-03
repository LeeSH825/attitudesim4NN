"""별도 학습 프로세스에서 의존성을 불러올 수 있는지 한 번 확인한다."""

from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from threading import Lock, Thread


PROJECT = Path(__file__).resolve().parent.parent
IMPORT_CAUSES = ("torch_missing", "torch_dll_failed", "torch_import_failed")


def worker_environment(threads):
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[name] = str(threads)
    return env


def load_training():
    from srcs.training import TrainingData, pretrain, train
    from srcs.training.options import option_fields

    return TrainingData, pretrain, train, option_fields


def import_cause(exc):
    if isinstance(exc, OSError) and (getattr(exc, "winerror", None) in (126, 1114)
            or re.search(r"DLL load failed|WinError (?:126|1114)\b", str(exc), re.I)):
        return "torch_dll_failed"
    if isinstance(exc, ModuleNotFoundError) and (exc.name == "torch" or (exc.name or "").startswith("torch.")):
        return "torch_missing"
    return "torch_import_failed"


def _probe():
    try:
        with redirect_stdout(sys.stderr):
            load_training()
    except Exception as exc:
        return dict(ok=False, cause=import_cause(exc), exception=type(exc).__name__)
    return dict(ok=True)


class TrainingReadiness:
    def __init__(self, timeout=180):
        self.timeout = timeout
        self._lock = Lock()
        self._status = dict(state="unchecked")

    def snapshot(self):
        with self._lock:
            return self._status.copy()

    def ensure(self):
        with self._lock:
            if self._status["state"] == "unchecked":
                self._status = dict(state="checking")
                try:
                    Thread(target=self._check, name="training-readiness", daemon=True).start()
                except RuntimeError:
                    self._status = dict(state="unavailable", cause="check_failed")
            return self._status.copy()

    def unavailable(self, cause):
        with self._lock:
            self._status = dict(state="unavailable", cause=cause)

    def _check(self):
        state = dict(state="unavailable", cause="check_failed")
        try:
            child = subprocess.run([sys.executable, "-B", "-m", "stage2_web.training_readiness"],
                                   cwd=PROJECT, env=worker_environment(1), stdin=subprocess.DEVNULL,
                                   capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                                   timeout=self.timeout)
            result = json.loads(child.stdout)
            if isinstance(result, dict) and child.returncode == 0:
                if result.get("ok") is True:
                    state = dict(state="ready")
                elif result.get("ok") is False and result.get("cause") in IMPORT_CAUSES:
                    state["cause"] = result["cause"]
        except subprocess.TimeoutExpired:
            state["cause"] = "check_timeout"
        except (OSError, ValueError):
            pass
        with self._lock:
            if self._status["state"] == "checking":
                self._status = state


def node_readiness(store, training, *, start=True):
    readiness = getattr(training, "readiness", None)
    if readiness is None:
        return dict(state="ready")
    startup = getattr(store, "startup", None)
    if start and (startup is None or startup.state == "open"):
        return readiness.ensure()
    return readiness.snapshot()


if __name__ == "__main__":
    print(json.dumps(_probe()))
