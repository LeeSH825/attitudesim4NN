"""학습이 끝난 모델의 VALID 창 전체를 별도 프로세스에서 평가한다."""

import json
from pathlib import Path
import sys

from srcs.datasets.metadata import write_json


def main(job):
    from .valid_evaluation import EvaluationError, evaluate_job
    try:
        evaluate_job(job)
    except Exception as exc:
        error = {
            FileNotFoundError: "평가에 필요한 입력 파일을 찾을 수 없습니다.",
            PermissionError: "평가 파일을 읽거나 쓸 권한이 없습니다.",
            FloatingPointError: "유한하지 않은 자세 오차가 있습니다.",
            ValueError: "평가 입력이나 모델 검증에 실패했습니다.",
        }.get(type(exc), "VALID 창을 평가하는 중 오류가 발생했습니다.")
        if isinstance(exc, EvaluationError):
            error = str(exc).replace("batch_roll", "다른 창 특징 대조군")
        write_json(job / "evaluation_error.json", {"error": error})
        settings = json.loads((job / "evaluation.json").read_bytes())
        folder = Path(settings["output"])
        folder.mkdir(exist_ok=True, parents=True)
        write_json(folder / "result.json", dict(state="failed", error=error))
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    from .evaluation_process import watch_owner
    watch_owner()
    raise SystemExit(main(Path(sys.argv[1])))
