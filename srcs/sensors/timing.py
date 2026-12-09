"""자력계 갱신 사이에서 도착한 자이로만 써서 구간 평균 각속도를 적분한다."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .common import on_grid


LEGACY_GYRO_HZ = 10
LEGACY_DT = 1 / LEGACY_GYRO_HZ
FULL, HOLD, REMAINDER = range(3)


@dataclass(frozen=True, slots=True)
class Piece:
    """index는 원래 구간, hold_index는 앞부분에 사용한 값(-1이면 영벡터)이다."""

    index: int
    kind: int
    dt: float
    hold_index: int = -1
    full_dt: float = 0.
    held_dt: float = 0.

    def rate(self, gyro, prefix_hold=None):
        if self.kind == FULL:
            return gyro[self.index]
        if prefix_hold is not None and prefix_hold[0] == self.hold_index:
            hold = prefix_hold[1]
        else:
            hold = gyro[self.hold_index] if self.hold_index >= 0 else np.zeros(3)
        if self.kind == HOLD:
            return hold
        return (gyro[self.index] * self.full_dt - hold * self.held_dt) / self.dt


@dataclass(frozen=True)
class Timing:
    start: np.ndarray
    end: np.ndarray
    arrival: np.ndarray
    mag: np.ndarray
    nominal_hz: float
    legacy: bool

    @cached_property
    def counts(self):
        """counts[k]는 앞 k개 자력계 관측을 처리할 때까지 도착한 자이로 수다."""
        return np.r_[0, np.searchsorted(self.arrival, self.mag, side="right")]

    def prefix_hold(self, count, gyro):
        """초기화가 자이로 구간 안에서 끝났으면 이미 적분한 유지값을 보관한다."""
        if not 0 < count <= len(self.mag):
            return None
        following = self.counts[count]
        if 0 < following < len(self.end) and self.start[following] < self.mag[count - 1]:
            index = int(following - 1)
            return index, np.asarray(gyro[index], dtype=np.float64).copy()
        return None

    @cached_property
    def _pieces(self):
        groups = [[] for _ in self.mag]
        tail = []
        k = 0
        for i, (s, e) in enumerate(zip(self.start, self.end, strict=True)):
            last = s
            held_index = -1
            while k < len(self.mag) and self.mag[k] < e:
                t = self.mag[k]
                held_index = self.counts[k + 1] - 1
                groups[k].append(Piece(i, HOLD, t - last, held_index))
                k += 1
                last = t
            group = groups[k] if k < len(groups) else tail
            if last == s:
                group.append(Piece(i, FULL, e - s))
            else:
                group.append(Piece(i, REMAINDER, e - last, held_index, e - s, last - s))
            if k < len(self.mag) and self.mag[k] == e and self.counts[k + 1] > i:
                k += 1
        return groups, tail

    @property
    def groups(self):
        return self._pieces[0]

    @property
    def tail(self):
        return self._pieces[1]


def _times(values, name):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError(f"{name} 시각에는 유한한 1차원 배열이 필요합니다.")
    return values


def window_timing(window, gyro_nominal_hz=None, window_s=None, *, origin=0., restore_grid=False):
    """창 시작 기준 시각을 검사한다. 시각 없는 기존 메모리 입력은 10 Hz 격자를 쓴다."""
    cached = window.get("_timing")
    hz = window.get("gyro_nominal_hz", gyro_nominal_hz)
    if "gyro_nominal_hz" in window and gyro_nominal_hz is not None and hz != gyro_nominal_hz:
        raise ValueError("창과 자료의 공칭 자이로 주파수가 다릅니다.")
    if (isinstance(cached, Timing) and origin == 0 and not restore_grid and hz == cached.nominal_hz
            and type(hz) is not bool and not isinstance(hz, np.bool_)
            and all(window.get(name) is axis and not axis.flags.writeable for name, axis in (
                ("gyro_start_s", cached.start), ("gyro_t_s", cached.end),
                ("gyro_arrival_s", cached.arrival), ("mag_t_s", cached.mag)))
            and (window_s is None or not len(cached.mag) or cached.mag[-1] <= window_s)
            and ("time_s" not in window or np.array_equal(window["time_s"], cached.mag))):
        return cached
    if "gyro_t_s" in window and "mag_t_s" in window:
        end = _times(window["gyro_t_s"], "자이로 끝")
        mag = _times(window["mag_t_s"], "자력계")
    elif "gyro_t_s" not in window and "mag_t_s" not in window:
        n = len(window["mag_raw_uT"])
        if len(window["gyro_raw_rad_s"]) != n * LEGACY_GYRO_HZ:
            raise ValueError("10 Hz 격자 이외의 자료에는 자이로와 자력계의 시각이 필요합니다.")
        end = np.arange(1, n * LEGACY_GYRO_HZ + 1) / LEGACY_GYRO_HZ
        mag = np.arange(1, n + 1, dtype=np.float64)
    else:
        raise ValueError("자이로와 자력계 시각을 함께 넣어 주세요.")
    default_start = np.r_[origin, end[:-1]] if end.size else end
    start = _times(window.get("gyro_start_s", default_start), "자이로 시작")
    arrival = _times(window.get("gyro_arrival_s", end), "자이로 도착")
    if not np.array_equal(start, default_start) or np.any(end <= start):
        raise ValueError("자이로 구간은 0초부터 빈틈없이 이어지고 길이가 양수여야 합니다.")
    if not np.array_equal(arrival, end):
        raise ValueError("이번 판은 자이로 값이 측정 구간 끝에 도착한 자료만 받습니다")
    if "time_s" in window and not np.array_equal(window["time_s"], mag):
        raise ValueError("기준장 시각은 자력계 측정 시각과 같아야 합니다.")
    stored_grid_hz = recorded_integer_hz(end, mag, origin) if restore_grid else None
    if origin:
        start, end, arrival, mag = (axis - origin for axis in (start, end, arrival, mag))
    if stored_grid_hz is not None:
        # 같은 표본 번호로 기록된 v1 시각을 각 배열에서 창 기준 초로 복원한다.
        start, end, arrival = (np.rint(axis * stored_grid_hz) / stored_grid_hz for axis in (start, end, arrival))
        mag = np.rint(mag)
    if (np.any(mag <= 0) or (mag.size and (not end.size or mag[-1] > end[-1]))
            or (window_s is not None and np.any(mag > window_s))):
        raise ValueError("자력계 시각은 창 시작보다 뒤이며 자이로 측정 범위 안에 있어야 합니다.")
    delta = np.diff(mag)
    if np.any(delta <= 0) or np.any(mag[1:] < mag[:-1] + .999) or np.any(mag[1:] > mag[:-1] + 1.001):
        raise ValueError("자력계 측정은 1초마다 있어야 하며 허용 오차는 1밀리초입니다.")
    legacy = (len(end) == len(mag) * LEGACY_GYRO_HZ
              and np.array_equal(end, np.arange(1, len(end) + 1) / LEGACY_GYRO_HZ)
              and np.array_equal(mag, np.arange(1, len(mag) + 1)))
    if hz is None:
        if not legacy:
            raise ValueError("이 자료에는 manifest에 공칭 자이로 주파수(gyro_nominal_hz)가 필요합니다.")
        hz = LEGACY_GYRO_HZ
    if isinstance(hz, (bool, np.bool_)) or not isinstance(hz, (int, float, np.number)) or not np.isfinite(hz) or hz <= 0:
        raise ValueError("공칭 자이로 주파수는 양수여야 합니다.")
    if legacy and hz != LEGACY_GYRO_HZ:
        raise ValueError("기존 10 Hz 격자의 공칭 자이로 주파수는 10이어야 합니다.")
    # 입력 배열을 나중에 바꾸더라도 캐시된 조각과 도착 순번이 달라지지 않게 한다.
    start, end, arrival, mag = (axis.copy() for axis in (start, end, arrival, mag))
    for axis in (start, end, arrival, mag):
        axis.setflags(write=False)
    return Timing(start, end, arrival, mag, float(hz), legacy)


def recorded_integer_hz(end, mag, origin):
    """v1 정수 주파수 격자면 원래 주파수를, 그 밖에는 None을 돌려준다."""
    if not len(mag):
        return None
    rate, remainder = divmod(len(end), len(mag))
    if not rate or remainder or not np.array_equal(end[rate - 1::rate], mag):
        return None
    ticks = np.arange(1, len(end) + 1, dtype=np.int64)
    if (on_grid(end, (origin * rate + ticks) / rate)
            and on_grid(mag, origin + np.arange(1, len(mag) + 1))):
        return rate
    return None


def recorded_legacy_grid(end, mag, origin):
    return recorded_integer_hz(end, mag, origin) == LEGACY_GYRO_HZ


def stored_window_timing(raw, field_times, left, window_s, gyro_nominal_hz=None):
    """v1 파일의 임무 시각 또는 창 기준 시각을 동일한 창 기준으로 옮긴다."""
    mag = _times(raw["mag_t_s"], "자력계")
    # v1의 임무 시각은 receipt의 창 시작 뒤에 기록된다.
    origin = left if len(mag) and mag[-1] > window_s else 0.
    return window_timing({**raw, "time_s": field_times}, gyro_nominal_hz, window_s,
                         origin=origin, restore_grid=True)


def pack_pieces(timings, off_s, length_s, gyro_starts=None, *, prefix_holds=None):
    """행마다 입력 자이로의 첫 순번을 빼고, 남는 조각은 길이 0·거짓 마스크로 채운다."""
    if gyro_starts is None:
        gyro_starts = [0] * len(timings)
    offsets = np.broadcast_to(off_s, (len(timings),))
    groups = [t.groups[off:off + length_s] for t, off in zip(timings, offsets, strict=True)]
    size = max(len(group) for row in groups for group in row)
    shape = (len(groups), length_s, size)
    packed = {key: np.zeros(shape, dtype=dtype) for key, dtype in (
        ("index", np.int64), ("hold_index", np.int64), ("kind", np.int64),
        ("dt", np.float64), ("full_dt", np.float64), ("held_dt", np.float64), ("mask", bool))}
    packed["hold_index"].fill(-1)
    packed["first_index"] = np.empty(shape[:2], dtype=np.int64)
    packed["last_index"] = np.empty(shape[:2], dtype=np.int64)
    for b, (timing, row, start, off) in enumerate(zip(timings, groups, gyro_starts, offsets, strict=True)):
        for k, group in enumerate(row):
            packed["first_index"][b, k] = timing.counts[off + k] - start
            packed["last_index"][b, k] = timing.counts[off + k + 1] - 1 - start
            for j, piece in enumerate(group):
                at = b, k, j
                # 유지 조각에는 아직 도착하지 않은 index가 있으므로 읽을 순번을 보관하지 않는다.
                packed["index"][at] = piece.index - start if piece.kind != HOLD else 0
                packed["hold_index"][at] = piece.hold_index - start if piece.hold_index >= 0 else -1
                packed["kind"][at] = piece.kind
                packed["dt"][at] = LEGACY_DT if timing.legacy else piece.dt
                packed["full_dt"][at] = piece.full_dt
                packed["held_dt"][at] = piece.held_dt
                packed["mask"][at] = True
    if prefix_holds is not None:
        for b, old in enumerate(prefix_holds):
            if old is None:
                continue
            index = old[0] - gyro_starts[b]
            if index < 0:
                continue
            use = (packed["hold_index"][b] == index) & packed["mask"][b]
            if np.any(use):
                if "prefix_mask" not in packed:
                    packed["prefix_mask"] = np.zeros(shape, dtype=bool)
                    packed["prefix_rate"] = np.zeros((*shape[:2], 1, 3))
                packed["prefix_mask"][b] = use
                packed["prefix_rate"][b] = old[1]
    return packed


def piece_rates(gyro, pieces):
    """보정한 자이로에서 각 조각의 각속도를 꺼낸다. gyro는 (묶음, 표본, 3)이다."""
    import torch

    if not gyro.shape[1]:
        return gyro.new_zeros((*pieces["dt"].shape, 3))
    batch = torch.arange(len(gyro), device=gyro.device)[:, None, None]
    measured = gyro[batch, pieces["index"].clamp_min(0)]
    hi = pieces["hold_index"]
    hold = torch.where(hi[..., None] >= 0, gyro[batch, hi.clamp_min(0)], 0.)
    if "prefix_mask" in pieces:
        hold = torch.where(pieces["prefix_mask"][..., None], pieces["prefix_rate"], hold)
    kind = pieces["kind"][..., None]
    remainder_dt = torch.where(kind == REMAINDER, pieces["dt"][..., None], 1.)
    remainder = (measured * pieces["full_dt"][..., None] - hold * pieces["held_dt"][..., None]) / remainder_dt
    rate = torch.where(kind == FULL, measured, torch.where(kind == HOLD, hold, remainder))
    return torch.where(pieces["mask"][..., None], rate, 0.)
