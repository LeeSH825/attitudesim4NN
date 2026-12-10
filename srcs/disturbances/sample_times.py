"""실측 시각을 검색해 사건의 양 끝과 초기화 후 남는 표본 구간을 구한다."""

from bisect import bisect_left, bisect_right

import numpy as np

from ..filters.acquisition import RAW60_SECONDS


class _RegularClock:
    """생성 참값과 같은 k/Hz 시각을 검색하되 임무 전체 배열은 만들지 않는다."""

    def __init__(self, duration, hz):
        self.size = duration * hz
        self.hz = hz

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        if not 0 <= index < self.size:
            raise IndexError(index)
        return (index + 1) / self.hz

    def searchsorted(self, time, side="left"):
        search = bisect_left if side == "left" else bisect_right
        if isinstance(time, (list, tuple)):
            return [search(self, t) for t in time]
        return search(self, time)


class _Axis:
    def __init__(self, times, excluded):
        self.times = times
        self.starts = []
        self.stops = []
        left = 0
        # 제외 시각 (a, b] 사이에 표본이 없어도 양쪽은 별도 구간으로 둔다.
        for a, b in sorted(excluded):
            start, stop = times.searchsorted([a, b], side="right")
            if left < start:
                self.starts.append(left)
                self.stops.append(int(start))
            left = max(left, int(stop))
        if left < len(times):
            self.starts.append(left)
            self.stops.append(len(times))

    def intervals(self, first, stop):
        ranges = []
        count = 0
        begin = bisect_right(self.stops, first)
        end = bisect_left(self.starts, stop)
        for i in range(begin, end):
            a = max(first, self.starts[i])
            b = min(stop, self.stops[i])
            if a < b:
                ranges.append({"start_s": float(self.times[a]), "end_s": float(self.times[b - 1])})
                count += b - a
        return ranges, stop - first - count


class SampleTimeline:
    """스파이크는 창 본문 표본을 세고 지속형 교란은 저장된 이력까지 시간으로 찾는다."""

    def __init__(self, sample_times, history_times=None, *, saved_starts, window_s, duration_s, init_window):
        starts = tuple(sorted(saved_starts))
        self.geometry = (starts, window_s, duration_s, init_window)
        mask_width = RAW60_SECONDS if init_window == "clear" else 0
        gaps = [(a + window_s, b) for a, b in zip(starts, starts[1:]) if a + window_s < b]
        masks = [(s, s + mask_width) for s in starts] if mask_width else []
        self.core = {}
        self.full = {}
        for sensor, core in sample_times.items():
            core = np.asarray(core, dtype=np.float64)
            if (core.ndim != 1 or not np.isfinite(core).all() or np.any(core[1:] <= core[:-1])
                    or (core.size and (core[0] <= 0 or core[-1] > duration_s))):
                raise ValueError("창의 표본 시각은 임무 시작 뒤부터 끝까지 증가하는 유한한 수여야 합니다.")
            empty_gaps = [(a, b) for a, b in gaps
                          if core.searchsorted(a, side="right") == core.searchsorted(b, side="right")]
            self.core[sensor] = _Axis(core, empty_gaps + masks)
            history = np.asarray((history_times or {}).get(sensor, ()), dtype=np.float64)
            if history.ndim != 1 or not np.isfinite(history).all():
                raise ValueError("이력의 표본 시각은 유한한 수여야 합니다.")
            # 같은 시각이 여러 창에 저장되면 각각의 저장 표본으로 센다.
            full = np.sort(np.concatenate((core, history)), kind="stable") if history.size else core
            self.full[sensor] = _Axis(full, masks)

    @classmethod
    def regular(cls, sampling, *, saved_starts, window_s, duration_s, init_window):
        """생성 창, 완충 구간과 꼬리의 표본을 같은 실제 시각 규칙으로 검색한다."""
        timeline = cls.__new__(cls)
        starts = tuple(sorted(saved_starts))
        timeline.geometry = (starts, window_s, duration_s, init_window)
        width = min(window_s, RAW60_SECONDS)
        excluded = [(s, s + width) for s in starts] if init_window == "clear" else []
        timeline.core = {sensor: _Axis(_RegularClock(duration_s, hz), excluded)
                         for sensor, hz in (("gyro", sampling.gyro), ("mag", sampling.mag))}
        timeline.full = timeline.core
        return timeline

    def count_samples(self, event):
        """양 끝을 포함한 기록 구간에 속하는 저장 행을 이력과 함께 센다."""
        times = self.full[event["sensor"]].times
        return sum(int(times.searchsorted(interval["end_s"], side="right") - times.searchsorted(interval["start_s"]))
                   for interval in event["applied_intervals"])

    def apply(self, event, include_end, duration):
        spike = event["kind"] == "spike"
        axis = (self.core if spike else self.full)[event["sensor"]]
        times = axis.times
        first = int(times.searchsorted(event["start_s"]))
        if spike:
            requested = first + event["length_samples"]
            stop = min(requested, len(times))
            event["clipped"] = requested > len(times)
            event["end_s"] = float(times[stop - 1]) if first < stop else float(duration)
        else:
            side = "right" if include_end else "left"
            stop = int(times.searchsorted(event["end_s"], side=side))
        event["applied_intervals"], event["masked_samples"] = axis.intervals(first, stop)
