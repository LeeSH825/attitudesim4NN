"""실험 비교에서 학습 원본과 고정 체크포인트로 규칙 임계값을 정한다."""

from functools import lru_cache
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock

from srcs.configs.paths import current_layout
from srcs.datasets.metadata import sha256_file
from .cluster.errors import ClusterError
from .filter_data import dataset_candidates
from .stage9_sources import training_source


RULE_LABEL = "규칙 배율 (크기·변화 검사)"
MISSING = "규칙 배율: 이 PC에 학습 데이터가 없거나 열 수 없어 임계값을 구할 수 없습니다."


class RuleUnavailable(ValueError):
    """조건 목록에 표시할 제외 사유."""


def rule_eligible(run):
    options = run.get("options", {})
    return (run.get("kind") == "split" and run["sensor_nn"] and not run["joint"]
            and options.get("mag_gate", "none") == "none" and options.get("injection") != "gain_sigmoid")


@lru_cache(maxsize=256)
def _digest(path, signature):
    return sha256_file(path)


def _source_key(store, run):
    recorded = run.training_source
    if recorded and recorded.get("id"):
        return recorded["kind"], recorded["id"]
    # 원본 이름이 없는 학습 기록은 manifest와 분할이 모두 같은 데이터로만 연다.
    for root, info, _ in dataset_candidates(store):
        try:
            if all(_file_digest(root / name) == digest for name, digest in (
                    ("manifest.json", run.manifest_sha256), ("split_lock.json", run.split_sha256))):
                return "dataset", info["id"]
        except OSError:
            continue
    raise FileNotFoundError


def _file_digest(path):
    stat = path.stat()
    return _digest(path, (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))


def _fit_in_process(run, root, roots):
    request = dict(checkpoint=str(run.path), sha=run.checkpoint_sha256, features=run.features,
                   profile=run.profile, root=str(root), roots=roots)
    env = current_layout().worker_env()
    env.update(dict.fromkeys(("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"), "1"))
    result = subprocess.run([sys.executable, "-B", "-m", "stage2_web.experiment_rule"],
                            cwd=Path(__file__).resolve().parents[1], env=env, input=json.dumps(request).encode(),
                            stdout=subprocess.PIPE, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode:
        raise RuleUnavailable("규칙 배율: 임계값 계산을 마치지 못했습니다.")
    return json.loads(result.stdout)


class RuleGatePlans:
    def __init__(self, store):
        self.store = store
        self._fits = {}
        self._lock = Lock()

    def settings(self, run):
        try:
            kind, key = _source_key(self.store, run)
            with TemporaryDirectory(prefix="rule-fit-") as stage, training_source(
                    self.store, kind, key, stage=stage) as (source, root, roots):
                identity = source["fingerprint"]
                recorded = (run.training_source or {}).get("fingerprint")
                if ((recorded and recorded != identity) or run.profile not in source["profiles"]
                        or _file_digest(root / "manifest.json") != run.manifest_sha256
                        or _file_digest(root / "split_lock.json") != run.split_sha256):
                    raise RuleUnavailable("규칙 배율: 이 PC의 데이터가 학습 때의 원본과 달라 임계값을 구할 수 없습니다.")
                cache_key = run.checkpoint_sha256, identity
                with self._lock:
                    if cache_key not in self._fits:
                        result = _fit_in_process(run, root, roots)
                        if result.get("unavailable"):
                            raise RuleUnavailable(MISSING)
                        self._fits[cache_key] = result
                    result = self._fits[cache_key]
                if "reason" in result:
                    raise RuleUnavailable(result["reason"])
                return {**result["settings"], "training_fingerprint": identity}
        except RuleUnavailable:
            raise
        except (OSError, KeyError, TypeError, ValueError, ClusterError) as exc:
            raise RuleUnavailable(MISSING) from exc


def _worker():
    import torch
    from srcs.training.data import TrainingData
    from srcs.training.rule_gate import TooFewCleanWindows, fit_rule
    from .stage9_checkpoints import _models

    torch.set_num_threads(1)
    request = json.load(sys.stdin.buffer)
    try:
        ds = TrainingData(request["root"], request["profile"], member_roots=request["roots"] or None, cache_mib=128)
        sensor, gain = _models(Path(request["checkpoint"]), request["sha"], "split", request["features"], True, True)
        response = {"settings": fit_rule(gain, sensor, ds)}
    except TooFewCleanWindows as exc:
        response = {"reason": str(exc)}
    except (OSError, ValueError, KeyError):
        response = {"unavailable": True}
    sys.stdout.buffer.write(json.dumps(response, allow_nan=False).encode("utf-8"))


if __name__ == "__main__":
    _worker()
