"""자력계 갱신 사이에서 도착한 자이로만 써서 구간 평균 각속도를 적분한다."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .common import on_grid


LEGACY_GYRO_HZ = 10
LEGACY_DT = 1 / LEGACY_GYRO_HZ
FULL, HOLD, REMAINDER, CORRECTION = range(4)


@dataclass(frozen=True, slots=True)
class Piece:
    """index는 원래 구간, hold_index는 앞부분에 사용한 값(-1이면 영벡터)이다."""

    index: int
    kind: int
    dt: float
    hold_index: int = -1
    full_dt: float = 0.
    held_dt: float = 0.
    hold_group: int = -1
    earlier_holds: tuple = ()

    def _hold(self, gyro, index, group, prefix):
        if prefix is not None:
            if len(prefix) == 2 and prefix[0] == index:
                return prefix[1]
            if len(prefix) > 2 and group in prefix[2]:
                return prefix[2][group]
        return gyro[index] if index >= 0 else np.zeros(3)

    def _remaining_angle(self, gyro, prefix):
        hold = self._hold(gyro, self.hold_index, self.hold_group, prefix)
        angle = gyro[self.index] * self.full_dt - hold * self.held_dt
        for group, index, duration in self.earlier_holds:
            angle -= self._hold(gyro, index, group, prefix) * duration
        return angle

    def rate(self, gyro, prefix_hold=None):
        if self.kind == FULL:
            return gyro[self.index]
        if self.kind == HOLD:
            return self._hold(gyro, self.hold_index, self.hold_group, prefix_hold)
        if self.kind == CORRECTION:
            raise ValueError("길이가 0인 보정 조각은 회전각으로 적용해야 합니다.")
        return self._remaining_angle(gyro, prefix_hold) / self.dt

    def angle(self, gyro, prefix_hold=None):
        if self.kind == CORRECTION:
            return self._remaining_angle(gyro, prefix_hold)
        return self.rate(gyro, prefix_hold) * self.dt


@dataclass(frozen=True)
class Timing:
    start: np.ndarray
    end: np.ndarray
    arrival: np.ndarray
    mag: np.ndarray
    nominal_hz: float
    legacy: bool
    mag_rate_hz: int = 1

    @cached_property
    def extended(self):
        return bool(self.start.size and self.start[0] < 0 or not np.array_equal(self.arrival, self.end))

    @cached_property
    def counts(self):
        """counts[k]는 앞 k개 자력계 관측을 처리할 때까지 도착한 자이로 수다."""
        return np.searchsorted(self.arrival, np.r_[0., self.mag], side="right")

    @cached_property
    def history_count(self):
        """0초까지 측정을 끝낸 과거 구간의 수다. 아직 도착하지 않은 값도 포함한다."""
        return int(np.searchsorted(self.end, 0., side="right"))

    @cached_property
    def _group_starts(self):
        starts = np.maximum(0, self.counts[:-1] - 1)
        for k, group in enumerate(self.groups):
            for p in group:
                for index in (p.index if p.kind != HOLD else -1, p.hold_index,
                              *(i for _, i, _ in p.earlier_holds)):
                    if index >= 0 and index < starts[k]:
                        starts[k] = index
        return starts

    def gyro_slice_start(self, offset, length):
        """조각과 마지막 도착 표본의 특징을 계산할 때 필요한 첫 자이로 순번이다."""
        if self.legacy:
            return int(self.counts[offset])
        if not self.extended or not length:
            return max(0, int(self.counts[offset]) - 1)
        return int(self._group_starts[offset:offset + length].min())

    def prefix_hold(self, count, gyro):
        """초기화가 자이로 구간 안에서 끝났으면 이미 적분한 유지값을 보관한다."""
        if not 0 < count <= len(self.mag):
            return None
        following = self.counts[count]
        if 0 < following < len(self.end) and self.start[following] < self.mag[count - 1]:
            index = int(following - 1)
            raw = np.asarray(gyro[index], dtype=np.float64).copy()
            if not self.extended:
                return index, raw
            # 아직 도착하지 않은 각 구간에 대해 시작 계산이 실제 사용한 값을 보관한다.
            used = {}
            for k in range(count - 1, -1, -1):
                if not any(p.kind == HOLD and p.index >= following for p in self.groups[k]):
                    break
                i = self.counts[k + 1] - 1
                used[k] = np.asarray(gyro[i], dtype=np.float64).copy() if i >= 0 else np.zeros(3)
            if used:
                return index, raw, used
        return None

    @cached_property
    def _pieces(self):
        if self.extended:
            return self._arrival_pieces()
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

    def _arrival_pieces(self):
        # 마지막 자력계 뒤에는 남은 모든 자이로가 도착했을 때의 적분을 보관한다.
        rows = [[] for _ in range(len(self.mag) + 1)]
        arrived_in = np.searchsorted(self.mag, self.arrival, side="left")
        boundaries = np.searchsorted(self.mag, np.maximum(self.start, 0.), side="right")
        for i in range(self.history_count, len(self.end)):
            s, e = max(0., self.start[i]), self.end[i]
            left = s
            k = boundaries[i]
            holds = []
            while k < arrived_in[i] and left < e:
                right = min(e, self.mag[k])
                index = int(self.counts[k + 1] - 1)
                duration = right - left
                rows[k].append(Piece(i, HOLD, duration, index, hold_group=k))
                holds.append((k, index, duration))
                left = right
                k += 1
            if not holds:
                rows[k].append(Piece(i, FULL, e - s))
                continue
            group, index, duration = holds.pop()
            remaining = e - left
            kind = REMAINDER if remaining else CORRECTION
            rows[arrived_in[i]].append(Piece(i, kind, remaining, index, e - s, duration,
                                             group, tuple(holds)))
        return rows[:-1], rows[-1]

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


def window_timing(window, gyro_nominal_hz=None, window_s=None, *, origin=0., restore_grid=False, mag_rate_hz=None):
    """창 시작 기준 시각을 검사한다. 시각 없는 기존 메모리 입력은 10 Hz 격자를 쓴다."""
    cached = window.get("_timing")
    mag_hz = window.get("mag_rate_hz", 1 if mag_rate_hz is None else mag_rate_hz)
    if (isinstance(mag_hz, (bool, np.bool_)) or not isinstance(mag_hz, (int, np.integer)) or mag_hz < 1
            or mag_rate_hz is not None and mag_hz != mag_rate_hz):
        raise ValueError("창과 자료에는 같은 양의 정수 자력계 주파수가 필요합니다.")
    hz = window.get("gyro_nominal_hz", gyro_nominal_hz)
    if "gyro_nominal_hz" in window and gyro_nominal_hz is not None and hz != gyro_nominal_hz:
        raise ValueError("창과 자료의 공칭 자이로 주파수가 다릅니다.")
    if (isinstance(cached, Timing) and origin == 0 and not restore_grid and hz == cached.nominal_hz
            and cached.mag_rate_hz == mag_hz and type(hz) is not bool and not isinstance(hz, np.bool_)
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
        if mag_hz != 1 or len(window["gyro_raw_rad_s"]) != n * LEGACY_GYRO_HZ:
            raise ValueError("10 Hz 격자 이외의 자료에는 자이로와 자력계의 시각이 필요합니다.")
        end = np.arange(1, n * LEGACY_GYRO_HZ + 1) / LEGACY_GYRO_HZ
        mag = np.arange(1, n + 1, dtype=np.float64)
    else:
        raise ValueError("자이로와 자력계 시각을 함께 넣어 주세요.")
    default_start = np.r_[origin, end[:-1]] if end.size else end
    start = _times(window.get("gyro_start_s", default_start), "자이로 시작")
    arrival = _times(window.get("gyro_arrival_s", end), "자이로 도착")
    if (start.shape != end.shape or (start.size and start[0] > origin)
            or not np.array_equal(start[1:], end[:-1]) or np.any(end <= start)):
        raise ValueError("자이로 구간은 창 시작이나 그 전부터 빈틈없이 이어지고 길이가 양수여야 합니다.")
    if arrival.shape != end.shape or np.any(arrival < end) or np.any(np.diff(arrival) < 0):
        raise ValueError("자이로 도착 시각은 구간 끝보다 이르거나 앞 표본의 도착 시각보다 이를 수 없습니다.")
    if "time_s" in window and not np.array_equal(window["time_s"], mag):
        raise ValueError("기준장 시각은 자력계 측정 시각과 같아야 합니다.")
    extended = (start.size and start[0] < origin) or not np.array_equal(arrival, end)
    stored_grid_hz = recorded_integer_hz(end, mag, origin) if restore_grid and not extended and mag_hz == 1 else None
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
    period = 1 / mag_hz
    if (np.any(delta <= 0) or np.any(mag[1:] < mag[:-1] + (period - .001))
            or np.any(mag[1:] > mag[:-1] + (period + .001))):
        raise ValueError(f"자력계 측정은 {period:g}초마다 있어야 하며 허용 오차는 1밀리초입니다.")
    if extended and len(mag):
        first = np.searchsorted(mag, end, side="left")
        deadline = first[first + 1 < len(mag)] + 1
        if np.any(arrival[first + 1 < len(mag)] > mag[deadline]):
            raise ValueError("자이로 값은 유지한 뒤 다음 자력계 관측까지 도착해야 합니다.")
    legacy = (mag_hz == 1 and not extended and len(end) == len(mag) * LEGACY_GYRO_HZ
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
    return Timing(start, end, arrival, mag, float(hz), legacy, int(mag_hz))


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


def stored_window_timing(raw, field_times, left, window_s, gyro_nominal_hz=None, mag_rate_hz=None):
    """v1 파일의 임무 시각 또는 창 기준 시각을 동일한 창 기준으로 옮긴다."""
    mag = _times(raw["mag_t_s"], "자력계")
    # v1의 임무 시각은 receipt의 창 시작 뒤에 기록된다.
    origin = left if len(mag) and mag[-1] > window_s else 0.
    return window_timing({**raw, "time_s": field_times}, gyro_nominal_hz, window_s,
                         origin=origin, restore_grid=True, mag_rate_hz=mag_rate_hz)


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
    extra = max((len(p.earlier_holds) for t, row in zip(timings, groups) if t.extended
                 for group in row for p in group), default=0)
    if extra:
        packed["earlier_index"] = np.full((*shape, extra), -1, dtype=np.int64)
        packed["earlier_dt"] = np.zeros((*shape, extra))
    extended_prefix = prefix_holds is not None and any(p is not None and len(p) > 2 for p in prefix_holds)
    if extended_prefix:
        packed["prefix_mask"] = np.zeros(shape, dtype=bool)
        packed["prefix_rate"] = np.zeros((*shape, 3))
        if extra:
            packed["earlier_prefix_mask"] = np.zeros((*shape, extra), dtype=bool)
            packed["earlier_prefix_rate"] = np.zeros((*shape, extra, 3))
    for b, (timing, row, start, off) in enumerate(zip(timings, groups, gyro_starts, offsets, strict=True)):
        prefix = prefix_holds[b] if prefix_holds is not None else None
        old = prefix[2] if prefix is not None and len(prefix) > 2 else {}
        for k, group in enumerate(row):
            packed["first_index"][b, k] = max(timing.counts[off + k], timing.history_count) - start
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
                if piece.hold_group in old:
                    packed["prefix_mask"][at] = True
                    packed["prefix_rate"][at] = old[piece.hold_group]
                for n, (g, index, duration) in enumerate(piece.earlier_holds):
                    where = (*at, n)
                    packed["earlier_index"][where] = index - start if index >= 0 else -1
                    packed["earlier_dt"][where] = duration
                    if g in old:
                        packed["earlier_prefix_mask"][where] = True
                        packed["earlier_prefix_rate"][where] = old[g]
    if prefix_holds is not None:
        for b, old in enumerate(prefix_holds):
            if old is None or len(old) > 2:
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


def _piece_values(gyro, pieces):
    """양의 길이 조각은 각속도, 길이 0의 보정 조각은 남은 회전각을 반환한다."""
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
    remaining = measured * pieces["full_dt"][..., None] - hold * pieces["held_dt"][..., None]
    if "earlier_index" in pieces:
        for j, hi in enumerate(pieces["earlier_index"].unbind(-1)):
            previous = torch.where(hi[..., None] >= 0, gyro[batch, hi.clamp_min(0)], 0.)
            if "earlier_prefix_mask" in pieces:
                previous = torch.where(pieces["earlier_prefix_mask"][..., j, None],
                                       pieces["earlier_prefix_rate"][..., j, :], previous)
            remaining = remaining - previous * pieces["earlier_dt"][..., j, None]
    remainder = remaining / remainder_dt
    rate = torch.where(kind == FULL, measured, torch.where(kind == HOLD, hold, remainder))
    return torch.where(pieces["mask"][..., None], rate, 0.)


def piece_rates(gyro, pieces):
    """유한 시간 전파의 각속도다. 순간 보정의 회전각은 piece_angles에 포함한다."""
    return _piece_values(gyro, pieces).masked_fill((pieces["kind"] == CORRECTION)[..., None], 0.)


def piece_angles(gyro, pieces):
    import torch

    values = _piece_values(gyro, pieces)
    return torch.where((pieces["kind"] == CORRECTION)[..., None], values, values * pieces["dt"][..., None])
