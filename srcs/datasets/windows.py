"""연속 참값을 창별로 자르고 학습·필터 입력의 배열 형식으로 변환한다."""

from collections.abc import Mapping
from contextlib import ExitStack
import json
from math import isfinite
from numbers import Real
from pathlib import Path

import numpy as np

if "." in __package__:
    from ..configs.truth import LEGACY_RATES, SamplingRates
    from ..sensors.common import on_grid, truth_arrays
    from ..sensors.timing import recorded_integer_hz, stored_window_timing
    from ..training.options import NOMINAL_UNAVAILABLE, RECORDED_STARTS, REFERENCE_UNAVAILABLE
else:
    from configs.truth import LEGACY_RATES, SamplingRates
    from sensors.common import on_grid, truth_arrays
    from sensors.timing import recorded_integer_hz, stored_window_timing
    from training.options import NOMINAL_UNAVAILABLE, RECORDED_STARTS, REFERENCE_UNAVAILABLE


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


def truth_rates(truth, duration):
    """주어진 참값 구간에서 초당 표본 수를 정확히 복원한다."""
    if duration <= 0:
        raise ValueError("표본 주파수를 확인하려면 양의 길이인 참값 구간이 필요합니다.")
    gyro, rest_g = divmod(len(truth["t_gyro_edges_s"]) - 1, duration)
    mag, rest_m = divmod(len(truth["t_mag_s"]), duration)
    if rest_g or rest_m:
        raise ValueError("참값 행 수가 정수 초 구간의 정수 Hz 표본 수와 다릅니다.")
    return SamplingRates.checked(gyro, mag)


def _checked_truth(truth, left, right, sampling):
    """요청한 구간의 전역 시계와 참값의 좌표계별 행 수를 확인한다."""
    edges, rates, times, fields = truth_arrays(truth)
    gyro_hz, mag_hz = sampling
    duration = right - left
    if duration < 0 or len(times) != mag_hz * duration or len(rates) != gyro_hz * duration:
        raise ValueError(f"[{left}, {right}]초의 참값은 자이로 {gyro_hz} Hz, 자력계 {mag_hz} Hz여야 합니다.")
    if (not on_grid(edges, np.arange(gyro_hz * left, gyro_hz * right + 1, dtype=np.int64) / gyro_hz)
            or not on_grid(times, np.arange(mag_hz * left + 1, mag_hz * right + 1) / mag_hz)):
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
    """참값 딕셔너리 또는 0초부터의 iter_truth_chunks 출력을 순방향으로 읽는다.

    source(left, right)는 [left, right]의 자세 경계와 (left, right]의 센서 표본을
    반환한다. 창 사이 구간을 건너뛸 수 있다. 메모리에는 현재 입력 청크와 요청한
    창 크기의 배열만 유지하며, 한 창이 여러 청크를 걸쳐도 읽을 수 있다.
    """

    def __init__(self, chunks):
        self._chunks = iter((chunks,)) if isinstance(chunks, Mapping) else iter(chunks)
        self._current = None
        self._left = self._right = self._last_request_end = 0
        self.rates = None
        self._advance()

    def _advance(self):
        try:
            chunk = next(self._chunks)
        except StopIteration:
            raise ValueError(f"참값이 임무 시각 {self._right}초에서 끝났습니다.") from None
        left = self._right
        right = _second(chunk["t_gyro_edges_s"][-1])
        if self.rates is None:
            self.rates = truth_rates(chunk, right - left)
        arrays = _checked_truth(chunk, left, right, self.rates)
        if self._current is not None:
            # 참값 청크가 경계에서 넘긴 쿼터니언 부호를 보존한다. 따로 만든 청크의 부호 반전을 검출한다.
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
            gyro_rows = slice(self.rates.gyro * a, self.rates.gyro * b)
            # 자세·경계 시각에만 공통 끝점이 있다. 두 번째 조각부터 첫 경계를 한 번 뺀다.
            skip_shared_edge = 1 if parts else 0
            edge_rows = slice(self.rates.gyro * a + skip_shared_edge, self.rates.gyro * b + 1)
            mag_rows = slice(self.rates.mag * a, self.rates.mag * b)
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


def window_arrays(truth, left, right, sampling=None):
    """창의 참값을 (truth.npz 배열, field_reference.npz 배열)로 변환한다."""
    sampling = sampling or truth_rates(truth, right - left)
    arrays = _checked_truth(truth, _second(left), _second(right), sampling)
    truth_npz = {
        # 창 시작과 각 자력계 표본 시각의 자세를 선택한다.
        "q_true_wxyz": arrays["q_true_wxyz"][::sampling.gyro // sampling.mag],
        "gyro_true_rad_s": arrays["omega_true_BI_B"],
        "mag_true_B_uT": arrays["mag_true_B_uT"],
    }
    field_npz = {
        "B_I_uT": arrays["B_I_uT"],
        "r_I_m": arrays["r_I_m"],
        "time_s": arrays["t_mag_s"] if sampling == LEGACY_RATES else arrays["t_mag_s"] - left,
    }
    return truth_npz, field_npz


def window_sensor_times(arrays, truth, left, sampling):
    """기존 격자는 원래 임무 시각을 보존하고 일반 창은 창 기준 시각을 저장한다."""
    if sampling != LEGACY_RATES:
        if "gyro_t_s" in arrays:
            edges = np.asarray(truth["t_gyro_edges_s"]) - left
            arrays.update(gyro_t_s=edges[1:], gyro_start_s=edges[:-1], gyro_arrival_s=edges[1:])
        if "mag_t_s" in arrays:
            arrays["mag_t_s"] = arrays["mag_t_s"] - left
    return arrays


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


def to_run_input(window_dir, profile, *, mag_profile=None, start=None):
    """저장한 관측값과 기준장을 필터에 쓸 창 기준 시각으로 읽는다."""
    root = Path(window_dir)
    manifest = {}
    if root.parent.name == "windows":
        manifest_path = root.parent.parent / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if start in RECORDED_STARTS:
        if manifest.get("schema") != "bee-profile-data-v2":
            raise ValueError(NOMINAL_UNAVAILABLE)
        row = next((row for row in manifest["records"] if f"{row['id']:04d}" == root.name), None)
        if row is None or row["split"] not in ("TRAIN", "VAL"):
            raise PermissionError("기록된 시작 자세는 TRAIN·VAL 창에서만 읽을 수 있습니다.")
    with ExitStack() as files:
        gyro_file = files.enter_context(np.load(root / profile_filename(profile), allow_pickle=False))
        mag_file = gyro_file
        if mag_profile is not None and mag_profile != profile:
            mag_file = files.enter_context(np.load(root / profile_filename(mag_profile), allow_pickle=False))
        raw = {key: gyro_file[key] for key in ("gyro_t_s", "gyro_start_s", "gyro_arrival_s") if key in gyro_file}
        raw["mag_t_s"] = mag_t = mag_file["mag_t_s"]
        if raw["gyro_t_s"].ndim != 1:
            raise ValueError("자이로 끝 시각은 1차원 배열이어야 합니다.")
        if mag_t.ndim != 1 or not len(mag_t) or not np.isfinite(mag_t[0]):
            raise ValueError("자력계 시각은 유한한 표본이 하나 이상인 1차원 배열이어야 합니다.")
        gyro = _rows(gyro_file["gyro_raw_rad_s"], (len(raw["gyro_t_s"]), 3), "gyro_raw_rad_s")
        mag = _rows(mag_file["mag_raw_uT"], (len(mag_t), 3), "mag_raw_uT")
    # v1은 창 폴더만 내보내도 첫 자력계 시각과 두 센서의 표본 수로 복원할 수 있다.
    left, width = round(float(mag_t[0])) - 1, len(mag_t)
    grid_hz = recorded_integer_hz(raw["gyro_t_s"], mag_t, left)
    if grid_hz is not None:
        left = _second(left)
        nominal_hz = grid_hz
    else:
        nominal_hz = manifest.get("gyro_nominal_hz")
        left, width = 0, manifest.get("window_s", width)
        receipt_path = root / "receipt.json"
        if receipt_path.is_file():
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            left, width = receipt["start_s"], receipt["end_s"] - receipt["start_s"]
    with np.load(root / "field_reference.npz", allow_pickle=False) as field:
        timing = stored_window_timing(raw, field["time_s"], left, width, nominal_hz,
                                      mag_rate_hz=manifest.get("mag_rate_hz", 1))
        field_I = _rows(field["B_I_uT"], (len(mag_t), 3), "B_I_uT")
        extra = {}
        if "q_nominal_start_wxyz" in field:
            extra["q_nominal_start_wxyz"] = _rows(field["q_nominal_start_wxyz"], (4,), "q_nominal_start_wxyz")
            extra["r_I_m"] = _rows(field["r_I_m"], (len(mag_t), 3), "r_I_m")
        elif start in RECORDED_STARTS:
            raise ValueError(NOMINAL_UNAVAILABLE)
        if "mag_torquer_current_mA" in field:
            extra["mag_torquer_current_mA"] = _rows(field["mag_torquer_current_mA"], (len(mag_t), 6), "토커 전류")
        elif manifest.get("schema") == "bee-profile-data-v2":
            raise ValueError("실측 창의 기준장 파일에 토커 전류가 없습니다.")
    if start == "reference_first":
        with np.load(root / "truth.npz", allow_pickle=False) as truth:
            if "q_true_wxyz" not in truth:
                raise ValueError(REFERENCE_UNAVAILABLE)
            series = truth["q_true_wxyz"]
            if series.shape != (len(mag_t) + 1, 4):
                raise ValueError("기준 자세(SCA1B)는 창 시작과 각 자력계 시각마다 하나씩 필요합니다.")
            extra["q_reference_first_wxyz"] = _rows(series[0], (4,), "기준 자세 첫 값").copy()
    result = {
        "gyro_t_s": timing.end.copy(), "gyro_raw_rad_s": gyro,
        "mag_t_s": timing.mag.copy(), "mag_raw_uT": mag, "B_I_uT": field_I, **extra,
    }
    if not timing.legacy:
        result["gyro_nominal_hz"] = timing.nominal_hz
        if manifest.get("mag_rate_hz", 1) != 1:
            result["mag_rate_hz"] = manifest["mag_rate_hz"]
        if grid_hz is None or "gyro_start_s" in raw:
            result["gyro_start_s"] = timing.start.copy()
        if grid_hz is None or "gyro_arrival_s" in raw:
            result["gyro_arrival_s"] = timing.arrival.copy()
    return result
