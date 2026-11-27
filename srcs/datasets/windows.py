"""2c의 연속 참값을 창별로 자르고 학습·필터 입력의 배열 형식으로 변환한다."""

from collections.abc import Mapping
from contextlib import ExitStack
from math import isfinite
from numbers import Real
from pathlib import Path

import numpy as np

if "." in __package__:
    from ..configs.stage3 import GYRO_HZ, MAG_HZ
    from ..sensors.common import on_grid, truth_arrays
else:
    from configs.stage3 import GYRO_HZ, MAG_HZ
    from sensors.common import on_grid, truth_arrays


def _second(value):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not isfinite(value) or value < 0 or int(value) != value):
        raise ValueError("창 경계는 임무 시작 이후의 정수 초여야 합니다.")
    return int(value)


def _rows(values, shape, key):
    array = np.asarray(values, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{key} 배열은 크기가 {shape}이고 모든 값이 유한해야 합니다.")
    return array


def _checked_truth(truth, left, right):
    """요청한 구간의 전역 시계와 2c 좌표계별 행 수를 확인한다."""
    edges, rates, times, fields = truth_arrays(truth)
    duration = right - left
    if duration < 0 or len(times) != MAG_HZ * duration or len(rates) != GYRO_HZ * duration:
        raise ValueError(f"[{left}, {right}]초의 참값은 자이로 {GYRO_HZ} Hz, 자력계 {MAG_HZ} Hz여야 합니다.")
    if (not on_grid(edges, np.arange(GYRO_HZ * left, GYRO_HZ * right + 1, dtype=np.int64) / GYRO_HZ)
            or not on_grid(times, np.arange(left + 1, right + 1))):
        raise ValueError(f"참값 시각이 [{left}, {right}]초의 표본 격자와 일치하지 않습니다.")
    return {
        "t_gyro_edges_s": edges,
        "q_true_wxyz": _rows(truth["q_true_wxyz"], (len(edges), 4), "q_true_wxyz"),
        "omega_true_BI_B": rates,
        "t_mag_s": times,
        "mag_true_B_uT": fields,
        "B_I_uT": _rows(truth["B_I_uT"], (len(times), 3), "B_I_uT"),
        "r_I_m": _rows(truth["r_I_m"], (len(times), 3), "r_I_m"),
    }


class TruthWindowSource:
    """2c 참값 딕셔너리 또는 0초부터의 iter_truth_chunks 출력을 순방향으로 읽는다.

    source(left, right)는 [left, right]의 자세 경계와 (left, right]의 센서 표본을
    반환한다. 창 사이 구간을 건너뛸 수 있다. 메모리에는 현재 입력 청크와 요청한
    창 크기의 배열만 유지하며, 한 창이 여러 청크를 걸쳐도 읽을 수 있다.
    """

    def __init__(self, chunks):
        self._chunks = iter((chunks,)) if isinstance(chunks, Mapping) else iter(chunks)
        self._current = None
        self._left = self._right = self._last_request_end = 0

    def _advance(self):
        try:
            chunk = next(self._chunks)
        except StopIteration:
            raise ValueError(f"참값이 임무 시각 {self._right}초에서 끝났습니다.") from None
        left = self._right
        right = left + len(chunk["t_mag_s"])
        arrays = _checked_truth(chunk, left, right)
        if self._current is not None:
            # 2c가 경계에서 넘긴 쿼터니언 부호를 보존한다. 따로 만든 청크의 부호 반전을 검출한다.
            if not np.allclose(self._current["q_true_wxyz"][-1], arrays["q_true_wxyz"][0],
                               rtol=0, atol=1e-12):
                raise ValueError(f"{left}초 청크 경계에서 q_true_wxyz의 자세 또는 부호가 이어지지 않습니다.")
        self._current, self._left, self._right = arrays, left, right

    def __call__(self, left, right):
        left, right = _second(left), _second(right)
        if left < self._last_request_end or right <= left:
            raise ValueError("길이가 양수인 창을 시간순으로 겹치지 않게 요청해야 합니다.")
        cursor = left
        parts = []
        while cursor < right:
            while cursor >= self._right:
                self._advance()
            stop = min(right, self._right)
            a, b = cursor - self._left, stop - self._left
            gyro_rows = slice(GYRO_HZ * a, GYRO_HZ * b)
            # 자세·경계 시각에만 공통 끝점이 있다. 두 번째 조각부터 첫 경계를 한 번 뺀다.
            skip_shared_edge = 1 if parts else 0
            edge_rows = slice(GYRO_HZ * a + skip_shared_edge, GYRO_HZ * b + 1)
            mag_rows = slice(a, b)
            arrays = self._current
            parts.append({
                "t_gyro_edges_s": arrays["t_gyro_edges_s"][edge_rows].copy(),
                "q_true_wxyz": arrays["q_true_wxyz"][edge_rows].copy(),
                "omega_true_BI_B": arrays["omega_true_BI_B"][gyro_rows].copy(),
                "t_mag_s": arrays["t_mag_s"][mag_rows].copy(),
                "mag_true_B_uT": arrays["mag_true_B_uT"][mag_rows].copy(),
                "B_I_uT": arrays["B_I_uT"][mag_rows].copy(),
                "r_I_m": arrays["r_I_m"][mag_rows].copy(),
            })
            cursor = stop
        self._last_request_end = right
        if len(parts) == 1:
            return parts[0]
        return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}


def window_arrays(truth, left, right):
    """창의 2c 참값을 (truth.npz 배열, field_reference.npz 배열)로 변환한다."""
    arrays = _checked_truth(truth, _second(left), _second(right))
    truth_npz = {
        # 자이로 자세 경계에서 정수 초만 선택한다. 시작과 끝 자세를 모두 저장한다.
        "q_true_wxyz": arrays["q_true_wxyz"][::GYRO_HZ],
        "gyro_true_rad_s": arrays["omega_true_BI_B"],
        "mag_true_B_uT": arrays["mag_true_B_uT"],
    }
    field_npz = {
        "B_I_uT": arrays["B_I_uT"],
        "r_I_m": arrays["r_I_m"],
        "time_s": arrays["t_mag_s"],
    }
    return truth_npz, field_npz


def profile_filename(name):
    """프로파일을 한 창 안에서 Windows·POSIX 양쪽에서 쓸 수 있는 npz 파일명으로 바꾼다."""
    if not isinstance(name, str) or not name or name.endswith((" ", ".")):
        raise ValueError("프로파일 이름은 비어 있거나 공백 또는 마침표로 끝날 수 없습니다.")
    if any(char in '<>:"/\\|?*' or ord(char) < 32 for char in name):
        raise ValueError(f"프로파일 이름 {name!r}에 파일명으로 쓸 수 없는 문자가 있습니다.")
    # Windows는 확장자가 붙어도 NUL, COM1 등을 파일이 아닌 장치로 취급한다.
    device = name.partition(".")[0].rstrip(" ").upper()
    if (device in {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
            or (len(device) == 4 and device[:3] in {"COM", "LPT"} and device[3] in "123456789¹²³")):
        raise ValueError(f"프로파일 이름 {name!r}은 Windows 장치 예약어입니다.")
    if name.casefold() in {"truth", "field_reference"}:
        raise ValueError(f"프로파일 이름 {name!r}이 창의 참값 파일 이름과 겹칩니다.")
    return f"{name}.npz"


def to_run_input(window_dir, profile, *, mag_profile=None):
    """저장된 창 한 개를 필터 run의 다섯 입력 배열로 읽는다.

    측정값과 관성계 자기장은 저장값을 사용한다. v1 창은 정수 초마다 자력계 표본이
    하나 있으므로, 저장된 자이로 표본 수와 창 길이로 당시의 자이로 Hz를 구한다.
    시각은 각 센서의 첫 표본 간격부터 시작하는 창 기준 초로 돌려준다.
    mag_profile을 지정하면 해당 프로파일 파일에서 자력계 측정과 시각을 읽는다.
    """
    root = Path(window_dir)
    with ExitStack() as files:
        gyro_file = files.enter_context(np.load(root / profile_filename(profile), allow_pickle=False))
        mag_file = gyro_file
        if mag_profile is not None and mag_profile != profile:
            mag_file = files.enter_context(np.load(root / profile_filename(mag_profile), allow_pickle=False))
        mag_t = mag_file["mag_t_s"]
        if mag_t.ndim != 1 or not mag_t.size or not np.isfinite(mag_t[0]):
            raise ValueError("mag_t_s는 표본이 하나 이상인 1 Hz 시각 배열이어야 합니다.")
        width = len(mag_t)
        left = _second(round(float(mag_t[0])) - 1)
        right = left + width
        gyro_t = gyro_file["gyro_t_s"]
        if gyro_t.ndim != 1:
            raise ValueError("gyro_t_s는 1차원 시각 배열이어야 합니다.")
        saved_gyro_hz, remainder = divmod(gyro_t.size, width)
        if saved_gyro_hz == 0 or remainder:
            raise ValueError("저장된 자이로 표본 수를 창 길이로 나누면 양의 정수 Hz가 되어야 합니다.")
        gyro_ticks = np.arange(left * saved_gyro_hz + 1, right * saved_gyro_hz + 1, dtype=np.int64)
        if (not on_grid(mag_t, np.arange(left + 1, right + 1))
                or not on_grid(gyro_t, gyro_ticks / saved_gyro_hz)):
            raise ValueError("저장된 자이로와 자력계 시각이 같은 창의 표본 격자와 일치해야 합니다.")
        gyro = _rows(gyro_file["gyro_raw_rad_s"], (gyro_t.size, 3), "gyro_raw_rad_s")
        mag = _rows(mag_file["mag_raw_uT"], (width, 3), "mag_raw_uT")
    with np.load(root / "field_reference.npz", allow_pickle=False) as field:
        if not on_grid(field["time_s"], mag_t):
            raise ValueError("참조 자기장과 자력계 표본의 시각이 일치해야 합니다.")
        field_I = _rows(field["B_I_uT"], (width, 3), "B_I_uT")
    return {
        "gyro_t_s": np.arange(1, gyro_t.size + 1, dtype=np.int64) / saved_gyro_hz,
        "gyro_raw_rad_s": gyro,
        "mag_t_s": np.arange(1, width + 1, dtype=np.float64),
        "mag_raw_uT": mag,
        "B_I_uT": field_I,
    }
