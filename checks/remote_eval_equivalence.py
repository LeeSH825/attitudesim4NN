"""기준 평가 도구, 학습 노드 작업자와 현재 평가 도구의 VALID 배열을 비교한다."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from checks.compare_options_assemble import dataset_path, read_arrays
from checks.compare_options_source import _local_collection, check_destination, comparison_layout
from srcs.datasets.metadata import sha256_file, write_json
from stage2_web.experiments import _OfflineSources
from stage2_web.filter_data import local_datasets
from stage2_web.stage9_sources import training_source


PROJECT = Path(__file__).resolve().parents[1]
REDUNDANT = {"err_deg", "gyro_truth_deg_s"}


def compare(left_folder, right_folder, *, prefix=False):
    def load(folder):
        record = json.loads((folder / "result.json").read_bytes())
        return record, read_arrays(folder, record)

    left_record, left = load(left_folder)
    right_record, right = load(right_folder)
    ids = left_record["window_ids"]
    right_ids = right_record["window_ids"]
    if prefix:
        right_ids = right_ids[:len(ids)]
    identities = ids == right_ids
    equal = left.keys() == right.keys()
    differences = {}
    for name in sorted(left.keys() & right.keys()):
        a, b = left[name], right[name]
        equal &= not bool((a.keys() ^ b.keys()) - REDUNDANT)
        for key in sorted(a.keys() & b.keys()):
            x, y = a[key], b[key]
            if prefix and x.ndim and y.ndim:
                y = y[:len(ids)]
            same = x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes()
            equal &= same
            if key in ("window_ids", "epochs", "dataset_ids"):
                identities &= same
            difference = None
            if x.shape == y.shape and x.dtype.kind in "fiu" and y.dtype.kind in "fiu":
                finite = np.isfinite(x) & np.isfinite(y)
                difference = float(np.max(np.abs(x[finite] - y[finite]), initial=0))
            differences[f"{name}/{key}"] = dict(bit_identical=same, max_abs_difference=difference)
    return dict(bit_identical=bool(equal and identities), window_identifiers_identical=bool(identities),
                arrays=differences)


def _child(project, args, env):
    result = subprocess.run([sys.executable, "-B", "-m", *map(str, args)], cwd=project,
                            env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode:
        raise RuntimeError(f"{args[0]} 실행 실패 ({result.returncode}) · {result.stdout.strip() or result.stderr.strip()}")


def _matching(folder, digest):
    for path in [folder / "result.json", *sorted(folder.glob("*/result.json"))]:
        if path.is_file():
            record = json.loads(path.read_bytes())
            if record.get("state") == "complete" and record.get("checkpoint_sha256") == digest:
                return path.parent
    raise ValueError("같은 체크포인트의 완료된 평가가 없습니다.")


def run_equivalence(args):
    if args.threads < 1 or not 1 <= args.mekf_processes <= args.threads or args.max_windows < 1:
        raise ValueError("창 수, 스레드 수와 MEKF 프로세스 수를 확인하세요.")
    scratch = PROJECT / ".tmp"
    layout = comparison_layout(args.runtime)
    out = check_destination(args.out, args.runtime, layout.generation, layout.training, layout.analysis,
                            layout.state / "data", layout.runs, args.base, args.compare, *args.runs,
                            scratch / "bsk-support", scratch / "http-sample", *scratch.glob("base-*"))
    if scratch.resolve() != scratch or scratch not in out.parents:
        raise ValueError("출력은 이 작업 트리의 .tmp 아래에 있어야 합니다.")
    if out.exists() and any(out.iterdir()):
        raise ValueError("출력에는 비어 있는 새 폴더가 필요합니다.")
    if not (args.base / "checks" / "compare_options_eval.py").is_file():
        raise ValueError("기준 사본의 평가 도구를 찾을 수 없습니다.")
    store = _OfflineSources(layout.runtime, layout)
    tmp = out / "temp"
    tmp.mkdir(parents=True)
    env = dict(layout.worker_env(), TEMP=str(tmp), TMP=str(tmp), TMPDIR=str(tmp), PYTHONDONTWRITEBYTECODE="1",
               PYTHONUTF8="1", ORBIT_STUDIO_STATE_DIR=str(out / "state"), MPLCONFIGDIR=str(tmp / "matplotlib"),
               TORCH_HOME=str(tmp / "torch"), XDG_CACHE_HOME=str(tmp / "cache"), TORCHINDUCTOR_CACHE_DIR=str(tmp / "inductor"))
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONSAFEPATH", None)
    env.update({key: str(args.threads) for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")})
    answers = {}
    for index, original in enumerate(args.runs):
        run = original.resolve()
        config = json.loads((run / "config.json").read_bytes())
        source = config["training_source"]
        model = run / ("best.pt" if "sensor_nn" in config else "pretrain_selected.pt")
        digest = sha256_file(model)
        job = out / str(index) / "job"
        job.mkdir(parents=True)
        dataset = dataset_path(layout, config)
        if dataset is None:
            key = _local_collection(store, None, source["fingerprint"])["id"]
        else:
            check_destination(out, dataset)
            key = next((k for k, path in local_datasets(store).items() if path == dataset),
                       dataset.parent.parent.name)
        common = ["checks.compare_options_eval", "eval", "--runtime", layout.runtime,
                  "--threads", args.threads, "--max-windows", args.max_windows]
        if dataset is not None:
            common += ["--dataset", dataset]
        destinations = [job.parent / n for n in ("base", "current")]
        _child(args.base, [*common, "--out", destinations[0], run], env)
        node = job.parent / "node"
        epochs = {}
        with training_source(store, source["kind"], key, stage=job, member_epochs=epochs) as (summary, root, roots):
            for member_path in (roots or {}).values():
                check_destination(out, member_path)
            # 고정 분할은 원격 학습 당시 기록된 ID로 표시한다.
            summary = dict(summary, id=source["id"])
            write_json(job / "evaluation.json", dict(dataset=str(root), member_roots=roots, member_epochs=epochs,
                       source=summary, run=str(run), model=str(model), output=str(node), node_id=None,
                       threads=args.threads, mekf_processes=args.mekf_processes, max_windows=args.max_windows))
            _child(PROJECT, ["stage2_web.valid_evaluation_worker", job], env)
        _child(PROJECT, [*common, "--out", destinations[1], run], env)
        baseline, current = (_matching(d, digest) for d in destinations)
        comparisons = dict(node_vs_base=compare(node, baseline), tool_vs_base=compare(current, baseline),
                           node_vs_tool=compare(node, current))
        if args.compare:
            comparisons["node_vs_existing"] = compare(node, _matching(args.compare, digest), prefix=True)
        answers[f"{run.name}-{digest[:12]}"] = comparisons
    return answers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runtime", "out", "base"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--max-windows", default=8, type=int)
    parser.add_argument("--threads", default=1, type=int)
    parser.add_argument("--mekf-processes", type=int)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    if args.mekf_processes is None:
        args.mekf_processes = args.threads
    with redirect_stdout(sys.stderr):
        report = run_equivalence(args)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
    return int(any(not c["bit_identical"] for run in report.values() for c in run.values()))


if __name__ == "__main__":
    raise SystemExit(main())
