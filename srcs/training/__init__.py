"""3b 센서 데이터셋의 9단계 학습. 명령행 사용법은 python -m srcs.training --help."""

__all__ = ["TrainingData", "fit_norm", "make_batch", "train", "pretrain", "resume_training"]


def __getattr__(name):
    # 명령행에서 스레드 환경을 설정한 뒤 NumPy와 PyTorch를 불러온다.
    if name in ("TrainingData", "fit_norm", "make_batch"):
        from . import data
        return getattr(data, name)
    if name in ("train", "pretrain", "resume_training"):
        from . import runner
        return getattr(runner, name)
    raise AttributeError(name)
