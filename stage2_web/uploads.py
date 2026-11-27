"""Read a prescribed 1 Hz J2000 trajectory from a browser CSV upload."""

from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np


CSV_COLUMNS = ("t_s", "x_m", "y_m", "z_m", "vx_m_s", "vy_m_s", "vz_m_s")
MAX_UPLOAD_BYTES = 512 * 1024 * 1024


def store_csv(stream, length: int, folder: Path) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as temporary:
        csv_path = Path(temporary) / "states.csv"
        with csv_path.open("wb") as output:
            remaining = length
            while remaining:
                block = stream.read(min(1024 * 1024, remaining))
                if not block:
                    raise ValueError("CSV 전송이 완료되지 않았습니다.")
                output.write(block)
                remaining -= len(block)

        with csv_path.open(encoding="utf-8-sig") as source:
            columns = tuple(name.strip() for name in source.readline(4096).split(","))
            if columns != CSV_COLUMNS:
                raise ValueError("CSV 첫 줄의 열 이름과 순서를 확인하세요. " + ",".join(CSV_COLUMNS))
            try:
                data = np.loadtxt(source, delimiter=",", comments=None, ndmin=2)
            except ValueError as exc:
                raise ValueError("CSV의 각 행에는 쉼표로 구분된 숫자 7개가 필요합니다.") from exc
        if data.shape[1] != 7 or len(data) < 2 or not np.isfinite(data).all():
            raise ValueError("CSV에 유한한 숫자로 구성된 상태 표본을 2개 이상 입력하세요.")
        if not np.array_equal(data[:, 0], np.arange(len(data))):
            raise ValueError("t_s는 0초부터 1초 간격으로 증가해야 합니다.")
        if np.any(np.all(data[:, 1:4] == 0, axis=1)):
            raise ValueError("지구 중심의 위치 벡터 (0, 0, 0)는 사용할 수 없습니다.")

        upload_id = uuid4().hex
        saved = Path(temporary) / "states.npy"
        np.save(saved, data[:, 1:], allow_pickle=False)
        saved.replace(folder / (upload_id + ".npy"))
    return {"id": upload_id, "samples": len(data), "duration_s": len(data) - 1}
