"""Compare TEST arrays with python -B -m checks.remote_test_equivalence DATASET RUN OUTPUT."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import mkdtemp
from types import SimpleNamespace
from unittest.mock import patch
from uuid import UUID


REPO = Path(__file__).resolve().parents[1]
KEY = "a" * 32
DATASET = "project-600s"
NODE = str(UUID(int=1234))


def compare(dataset, run_dir, output):
    from srcs.configs.paths import StorageLayout
    from srcs.datasets.metadata import sha256_file
    from stage2_web import filter_data, heldout_evaluation as heldout
    from stage2_web.cluster import artifacts
    from stage2_web.cluster.cache_validation import confined, test_window_entries
    from stage2_web.runs import read_json, write_json
    from stage2_web.stage9_checkpoints import inspect_checkpoint
    import numpy as np

    root, model, output = (Path(path).resolve() for path in (dataset, run_dir, output))
    if output.is_relative_to(root) or output.is_relative_to(model):
        raise ValueError("출력 폴더는 원본 데이터와 실행 폴더 밖에 지정하세요.")
    output.mkdir(parents=True, exist_ok=True)
    workspace = Path(mkdtemp(dir=output, prefix="comparison-"))
    layout = StorageLayout(workspace / "origin/runtime", workspace / "origin")
    web = (model / "web_result.json").is_file()
    selected = inspect_checkpoint(model, identifier="web_stage9/" + KEY, web=web)
    heldout.require_final_checkpoint(selected)
    source = dict(kind="dataset", origin_local_id=DATASET, manifest_sha256=selected.manifest_sha256,
                  split_sha256=selected.split_sha256)
    cache = workspace / "test_windows"
    cache.mkdir()
    manifest = read_json(confined(root, "manifest.json"))
    entries = test_window_entries(manifest, None, lambda name: read_json(confined(root, name)),
                                  lambda name: confined(root, name).is_file())
    files = []
    for name, digest in entries.items():
        target = cache / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(confined(root, name), target)
        actual = sha256_file(target)
        if digest and actual != digest:
            raise ValueError("원본 TEST 파일이 manifest와 다릅니다.")
        files.append(dict(path=name, bytes=target.stat().st_size, sha256=actual))

    local_run = layout.runs / "web_stage9" / KEY
    node_run = workspace / "node/run"
    for folder in (local_run, node_run):
        folder.mkdir(parents=True)
        for name in (selected.filename, "config.json", "web_result.json", "validation.jsonl"):
            if (model / name).is_file():
                shutil.copyfile(model / name, folder / name)
        if not web:
            # 위에서 마지막 VALID 선정까지 확인한 명령줄 모델의 작업 사본.
            write_json(folder / "web_result.json", dict(name=selected.label))
    manager = SimpleNamespace(records={}, output=local_run.parent,
                              store=SimpleNamespace(layout=layout, list=lambda: []))
    with patch.object(filter_data, "local_datasets", return_value={DATASET: root}):
        local = heldout.evaluate_run(manager, selected.id, selected.checkpoint_sha256)
    job = workspace / "node/job"
    job.mkdir()
    (job / artifacts.TEST_WINDOWS_MANIFEST).write_bytes(
        artifacts.asset_manifest("test_windows", artifacts.TEST_DATASET, files))
    node = StorageLayout(workspace / "node/runtime", workspace / "node")
    write_json(job / "test_evaluation.json", dict(run=str(node_run), key=KEY,
               checkpoint_sha256=selected.checkpoint_sha256, source=source, dataset=str(cache),
               source_root=None, output=str(node.runtime / "test-evaluations"), node_id=NODE))
    env = {**node.worker_env(), "PYTHONDONTWRITEBYTECODE": "1", "ORBIT_STUDIO_STATE_DIR": str(node.state)}
    subprocess.run([sys.executable, "-B", "-m", "stage2_web.test_evaluation_worker", str(job)],
                   cwd=REPO, env=env, check=True)
    remote = read_json(node_run / "test-evaluation.json")
    left = Path(local["result_path"]).parent
    # 원격 노드의 결과 기록에는 그 노드의 절대 경로가 없다.
    if "result_path" in remote:
        raise AssertionError("원격 노드의 TEST 결과 기록에 절대 경로가 있습니다.")
    right = node.runtime / "test-evaluations" / remote["id"]
    files = sorted(p.name for p in left.glob("*.npz"))
    if files != sorted(p.name for p in right.glob("*.npz")) or "attitude.npz" not in files:
        raise AssertionError("두 결과의 npz 파일 목록이 다릅니다.")
    arrays = 0
    for name in files:
        with np.load(left / name, allow_pickle=False) as a, np.load(right / name, allow_pickle=False) as b:
            if set(a.files) != set(b.files):
                raise AssertionError(f"{name}의 배열 이름 집합이 다릅니다.")
            for field in a.files:
                x, y = a[field], b[field]
                equal = np.array_equal(x, y, equal_nan=True) if x.dtype.kind in "fc" else np.array_equal(x, y)
                if not equal or x.dtype != y.dtype or x.tobytes() != y.tobytes():
                    raise AssertionError(f"{name}의 {field} 배열이 다릅니다.")
                arrays += 1
    return dict(local_result=local["result_path"], node_result=str(right / "result.json"), files=files, arrays=arrays,
                windows=remote["windows"], max_difference=0,
                result_bytes=sum((right / p).stat().st_size for p in ("result.json", *files)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "run", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(REPO))
    print(json.dumps(compare(args.dataset, args.run, args.output), ensure_ascii=False, indent=2))
