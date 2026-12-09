"""학습 설정, 추론 가중치, 이어 학습할 상태와 라운드별 기록을 저장한다."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

if "." in __package__:
    from ..datasets.metadata import sha256_file, write_json
else:
    from datasets.metadata import sha256_file, write_json


def code_sha256():
    root = Path(__file__).resolve().parents[1]
    paths = [*root.joinpath("training").glob("*.py"), *root.joinpath("filters").glob("*.py")]
    paths += [root / name for name in (
        "datasets/mag_disturbance.py",
        "sensors/timing.py", "sensors/gyro_nn.py", "sensors/mag_nn.py", "sensors/calibration.py",
        "attitude/quaternion.py", "configs/stage3.py", "configs/truth.py",
    )]
    digest = sha256()
    for path in sorted(paths):
        digest.update(f"{sha256_file(path)}  {path.relative_to(root).as_posix()}\n".encode())
    return digest.hexdigest()


def start_run(out_dir, config):
    """기존 실행과 섞이지 않게 새 폴더 또는 빈 폴더를 확보한다."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"새 실행에는 빈 출력 폴더가 필요합니다: {out}")
    (out / "config.json").touch(exist_ok=False)
    write_json(out / "config.json", config)
    return out


def save_checkpoint(path, value):
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
            temporary = Path(stream.name)
            torch.save(value, stream)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def log_record(stream, record):
    line = json.dumps(record, ensure_ascii=False, allow_nan=False)
    stream.write((line + "\n").encode("utf-8"))
    stream.flush()


def restore_log(stream, size):
    """마지막 체크포인트 뒤에서 끊긴 기록은 해당 round를 다시 돌릴 때 새로 쓴다."""
    stream.seek(0, 2)
    if stream.tell() < size:
        raise ValueError(f"체크포인트에 필요한 학습 기록이 잘렸습니다: {stream.name}")
    stream.truncate(size)
    stream.seek(size)
