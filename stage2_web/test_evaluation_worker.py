"""학습에서 선택한 체크포인트로 공유된 TEST 창 전체를 평가한다."""

from pathlib import Path
import sys

from srcs.datasets.metadata import sha256_file
from .runs import read_json, write_json


def evaluate_job(job):
    from .cluster.capabilities import _version
    from .heldout_evaluation import _calculate, _cpu_budget, cached_source, require_final_checkpoint
    from .stage9_checkpoints import inspect_checkpoint

    settings = read_json(job / "test_evaluation.json")
    folder = Path(settings["run"])
    run = inspect_checkpoint(folder, identifier="web_stage9/" + settings["key"], web=True,
                             expected_sha256=settings["checkpoint_sha256"])
    require_final_checkpoint(run)
    source = settings["source"]
    source_root = Path(settings["source_root"]) if settings.get("source_root") else None
    digest = sha256_file(source_root / "manifest.json") if source["kind"] == "collection" else source["manifest_sha256"]
    bundle = cached_source(Path(settings["dataset"]), source, source_root=source_root)

    def progress(done, total):
        write_json(job / "test_evaluation_progress.json", dict(done=done, total=total))

    with _cpu_budget():
        return _calculate({}, run, source["kind"], source["origin_local_id"], digest, source=bundle,
                          directory=Path(settings["output"]), marker=folder / "test-evaluation.json",
                          progress=progress, evaluated_by=dict(node_id=settings["node_id"], app_version=_version()))


def main(job):
    try:
        evaluate_job(job)
    except Exception as exc:
        message = {
            FileNotFoundError: "TEST 평가에 필요한 파일을 찾을 수 없습니다.",
            PermissionError: "TEST 평가 파일을 읽거나 쓸 권한이 없습니다.",
            ValueError: "TEST 입력 또는 선택 체크포인트를 확인할 수 없습니다.",
            FloatingPointError: "TEST 창의 자세 오차가 유한하지 않습니다.",
        }.get(type(exc), "TEST 창을 평가하는 중 오류가 발생했습니다.")
        write_json(job / "test_evaluation_error.json", dict(error=message))
        return 1
    return 0


if __name__ == "__main__":
    from .evaluation_process import watch_owner
    watch_owner()
    raise SystemExit(main(Path(sys.argv[1])))
