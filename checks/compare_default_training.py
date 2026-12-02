"""두 코드 사본에서 같은 고정 분할로 학습한 가중치와 기록을 비교한다."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic


PROJECT = Path(__file__).resolve().parents[1]
LANES = ("raw", "pretrain", "frozen", "frozen_film", "joint_film")


def train_copy(dataset, profile, output, shared, explicit_defaults=False):
    from srcs.training import TrainingData, pretrain, train

    ds = TrainingData(dataset, profile)
    common = dict(threads=1, batch=4, rounds=6, validate_every=3)
    train(ds, output / "raw", **common)
    pretrain(ds, output / "pretrain", threads=1, batch=4, pretrain_updates=3)
    for name, features, joint in (("frozen", False, False), ("frozen_film", True, False),
                                 ("joint_film", True, True)):
        train(ds, output / name, True, features, joint, **common, warmup=0, pretrained=shared)
    if explicit_defaults:
        train(ds, output / "explicit_frozen_film", True, True, False, **common, warmup=0, pretrained=shared,
              options={"feature_sources": ["hidden"], "feature_control": "none", "feature_norm": "legacy",
                       "injection": "film"})


def compare_values(left, right, name):
    import torch

    if type(left) is not type(right):
        raise AssertionError(f"{name} 자료형 불일치")
    if isinstance(left, torch.Tensor):
        if left.dtype != right.dtype or left.shape != right.shape or not torch.equal(
                left.contiguous().reshape(-1).view(torch.uint8), right.contiguous().reshape(-1).view(torch.uint8)):
            raise AssertionError(f"{name} 텐서 불일치")
    elif isinstance(left, dict):
        if left.keys() != right.keys():
            raise AssertionError(f"{name} 키 불일치")
        for key in left:
            compare_values(left[key], right[key], f"{name}.{key}")
    elif isinstance(left, (tuple, list)):
        if len(left) != len(right):
            raise AssertionError(f"{name} 길이 불일치")
        for index, (a, b) in enumerate(zip(left, right, strict=True)):
            compare_values(a, b, f"{name}[{index}]")
    elif left != right:
        raise AssertionError(f"{name} 값 불일치")


def compare_outputs(base, current):
    import torch

    checked = {"checkpoints": 0, "logs": 0, "configs": 0, "best_sha256": {}, "differences": []}
    for lane in (*LANES, "explicit_frozen_film"):
        a, b = base / ("frozen_film" if lane == "explicit_frozen_film" else lane), current / lane
        expected = {"config.json", "pretrain_selected.pt", "pretrain.jsonl"} if lane == "pretrain" else {
            "config.json", "best.pt", "resume.pt", "joint_initial.pt", "training.jsonl", "validation.jsonl"}
        for folder in (a, b):
            found = {p.name for p in folder.iterdir() if p.suffix in (".json", ".jsonl", ".pt")}
            if found != expected:
                checked["differences"].append(f"{folder}: {sorted(found ^ expected)}")
        for name in sorted(expected):
            left, right = a / name, b / name
            try:
                if name.endswith(".jsonl"):
                    if left.read_bytes() != right.read_bytes():
                        raise AssertionError("로그 바이트 불일치")
                    checked["logs"] += 1
                elif name == "config.json":
                    x, y = (json.loads(p.read_bytes()) for p in (left, right))
                    for config in (x, y):
                        del config["code_sha256"]
                    compare_values(x, y, name)
                    checked["configs"] += 1
                else:
                    x, y = (torch.load(p, weights_only=True, map_location="cpu") for p in (left, right))
                    if "config" in x and "config" in y:
                        for checkpoint in (x, y):
                            del checkpoint["config"]["code_sha256"]
                    compare_values(x, y, name)
                    if name == "best.pt":
                        digests = [sha256(p.read_bytes()).hexdigest() for p in (left, right)]
                        if digests[0] != digests[1]:
                            raise AssertionError(f"파일 SHA-256 불일치 {digests}")
                        checked["best_sha256"][lane] = digests[0]
                    checked["checkpoints"] += 1
            except (AssertionError, KeyError, OSError, RuntimeError) as exc:
                checked["differences"].append(f"{lane}/{name}: {exc}")
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    start = monotonic()
    base, out, dataset = args.base.resolve(), args.out.resolve(), args.dataset.resolve()
    if base == PROJECT or not (base / "srcs/training/runner.py").is_file():
        parser.error("현재 작업 트리와 구별되는 기준 코드 폴더가 필요합니다.")
    if any(out.is_relative_to(p) or p.is_relative_to(out) for p in (base, dataset)):
        parser.error("출력은 기준 코드 및 원본 자료와 겹치지 않는 폴더여야 합니다.")
    # 원본을 열 수 없을 때에는 같은 출력 경로로 다시 시도할 수 있게 한다.
    for name in ("manifest.json", "split_lock.json"):
        with (dataset / name).open("rb"):
            pass
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error("기본값 동등 검사에는 빈 출력 폴더가 필요합니다.")
    temp = out / "temp"
    temp.mkdir()
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "PYTHONPATH": "", "PYTHONDONTWRITEBYTECODE": "1", "TMP": str(temp), "TEMP": str(temp),
           "TMPDIR": str(temp), "ORBIT_STUDIO_STATE_DIR": str(temp / "state")}
    # 두 이득 학습에 같은 센서 파일을 주어 입력 SHA-256까지 고정한다.
    shared = out / "base/pretrain/pretrain_selected.pt"
    script = ("import runpy,sys; from pathlib import Path; "
              "runpy.run_path(sys.argv[1])['train_copy'](Path(sys.argv[2]), sys.argv[3], "
              "Path(sys.argv[4]), Path(sys.argv[5]), sys.argv[6] == 'current')")
    for root, label in ((base, "base"), (PROJECT, "current")):
        subprocess.run([sys.executable, "-B", "-c", script, str(Path(__file__).resolve()), str(dataset),
                        args.profile, str(out / label), str(shared), label], cwd=root, env=env, check=True)
    import torch
    torch.set_num_threads(1)
    result = compare_outputs(out / "base", out / "current")
    result["seconds"] = round(monotonic() - start, 2)
    message = json.dumps(result, ensure_ascii=False, indent=2)
    (out / "comparison.json").write_text(message + "\n", encoding="utf-8")
    print(message)
    return int(bool(result["differences"]))


if __name__ == "__main__":
    sys.exit(main())
