"""확인된 교란 파일에서 자력계 배율 학습에 쓸 초별 크기를 읽는다."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np


def mag_disturbance_size(row, root, profile, width):
    entry = row.get("disturbance", {}).get("files", {}).get(profile)
    if entry is None:
        return np.zeros(width, dtype=np.float64)
    path = Path(root) / entry["path"]
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != entry["sha256"]:
        raise ValueError(f"창 파일 SHA-256 불일치: {path}")
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        delta = np.asarray(archive["mag_disturbance_uT"], dtype=np.float64)
    if delta.shape != (width, 3) or not np.isfinite(delta).all():
        raise ValueError(f"창 {row['id']}의 자력계 교란은 매초 유한한 3축 성분이어야 합니다.")
    return np.linalg.norm(delta, axis=1)


def validate_gate_classes(has_open, has_closed, threshold=2):
    if not has_closed:
        raise ValueError(f"이 데이터에는 {threshold:g} µT 이상 교란 초가 없어 방법 B·C를 쓸 수 없습니다.")
    if not has_open:
        raise ValueError("이 데이터에는 교란 없는 초가 없어 방법 B·C를 쓸 수 없습니다.")
