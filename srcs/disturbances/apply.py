"""창별 측정값의 가산·고착·포화 교란과 창 경계의 포화 전 상태를 관리한다."""

from collections import defaultdict

import numpy as np

from ..configs import stage3
from ..sensors.common import make_rng
from .events import DISTURBANCE_NOISE_ID, axis_vector


def _ranges(event, times):
    """양 끝을 포함하는 표본 시각 기록을 현재 창의 반열린 배열 슬라이스로 바꾼다."""
    if not len(times) or event["end_s"] < times[0] or event["start_s"] > times[-1]:
        return
    for interval in event["applied_intervals"]:
        start, end = interval["start_s"], interval["end_s"]
        if end < times[0]:
            continue
        if start > times[-1]:
            break
        left = int(times.searchsorted(start))
        right = int(times.searchsorted(end, side="right"))
        if left < right:
            yield left, right, start


def _triangle(fraction):
    """켜진 구간 안의 위치(0~1)에서 0 → 1 → 0으로 곧게 오르내리는 배율."""
    return np.clip(1. - np.abs(2. * fraction - 1.), 0., 1.)


def _field(event, times):
    vector = np.asarray(event["vector"])
    triangle = event.get("shape") == "triangle"
    if "period_s" not in event:
        if triangle:
            # 뽑힌 지속시간 전체가 한 번의 삼각형이다. 임무 끝에서 잘려도 모양은 뽑힌 지속시간을 따른다.
            return _triangle((times - event["start_s"]) / event["duration_s"])[:, None] * vector
        return np.broadcast_to(vector, (len(times), 3))
    phase = (times - event["start_s"]) % event["period_s"]
    if triangle:
        on = event["duty"] * event["period_s"]
        return ((phase < on) * _triangle(phase / on))[:, None] * vector
    return (phase < event["duty"] * event["period_s"])[:, None] * vector


def _add(rows, change):
    # A zero component must preserve the sign bit of an existing negative zero.
    np.add(rows, change, out=rows, where=change != 0.)


def _along(rows, axis, *, anchor=None, limit=None):
    if isinstance(axis, str):
        columns = slice(None) if axis == "xyz" else "xyz".index(axis)
        if anchor is None:
            rows[:, columns] = np.clip(rows[:, columns], -limit, limit)
        else:
            rows[:, columns] = anchor[columns]
        return
    direction = np.asarray(axis)
    projection = rows @ direction
    target = np.clip(projection, -limit, limit) if anchor is None else anchor @ direction
    _add(rows, (target - projection)[:, None] * direction)


class WindowState:
    def __init__(self, record):
        self.record = record
        self.events = defaultdict(list)
        for event in record["disturbances"]:
            for profile in event["profiles"]:
                self.events[profile, event["sensor"]].append(event)
        self.previous = {}
        self.anchors = {}

    def field_vector(self, name, t_mag_s):
        """현재 표본에 센서 응답 앞에서 합산할 본체 좌표 자기장을 구한다."""
        times = np.asarray(t_mag_s)
        field = np.zeros((len(times), 3))
        if self.record.get("field_injection") == "before_response":
            for event in self.events[name, "mag"]:
                if event["kind"] == "external_field":
                    for a, b, _ in _ranges(event, times):
                        _add(field[a:b], _field(event, times[a:b]))
        return field

    def _additive(self, event, rows, times, rng, sigma):
        kind = event["kind"]
        if kind in ("bias_step", "spike"):
            _add(rows, event["file_value"] * axis_vector(event["axis"]))
        elif kind == "bias_drift":
            elapsed_h = (np.minimum(times, event["ramp_end_s"]) - event["start_s"]) / 3600.
            _add(rows, (event["file_value"] * elapsed_h)[:, None] * axis_vector(event["axis"]))
        elif kind == "external_field":
            if self.record.get("field_injection") != "before_response":
                _add(rows, _field(event, times))
        elif kind == "noise_burst":
            sigma_extra = sigma * np.sqrt(event["factor"] ** 2 - 1)
            _add(rows, sigma_extra * rng.standard_normal(rows.shape))

    def _stuck(self, key, rows, periods):
        # Capture after previous stuck operations and before clipping. A masked interval restarts the capture.
        changes = defaultdict(list)
        for a, b, start, event in periods:
            changes[a].append((True, event, start))
            changes[b].append((False, event, start))
        active = {}
        boundaries = sorted(changes)
        for index, left in enumerate(boundaries[:-1]):
            for begins, event, start in changes[left]:
                if begins:
                    active[event["id"]] = (event, start)
                else:
                    active.pop(event["id"])
            for event_id, (event, start) in sorted(active.items()):
                anchor_key = (*key, event_id, start)
                if anchor_key not in self.anchors:
                    previous = rows[left - 1] if left else self.previous.get(key, rows[0])
                    self.anchors[anchor_key] = previous.copy()
                _along(rows[left:boundaries[index + 1]], event["axis"], anchor=self.anchors[anchor_key])

    def _channel(self, name, sensor, window_id, rng_id, times, rows, sigma, baseline, saved):
        key = name, sensor
        active = []
        for event in self.events[key]:
            ranges = list(_ranges(event, times))
            if ranges:
                active.append((event, ranges))
        if not active:
            if len(rows):
                self.previous[key] = rows[-1].copy()
            return None

        original = rows.copy() if baseline is None else baseline
        occupancy = np.zeros(len(times) + 1, dtype=np.int32)
        stuck, saturations = [], []
        sensor_id = stage3.GYRO_WHITE_ID if sensor == "gyro" else stage3.MAG_WHITE_ID
        for event, ranges in active:
            kind = event["kind"]
            rng = None
            if kind == "noise_burst":
                realization = (self.record["realization"],) if "realization" in self.record else ()
                rng = make_rng(self.record["seed"], DISTURBANCE_NOISE_ID, event["id"], rng_id,
                               sensor_id, window_id, *realization)
            for a, b, start in ranges:
                occupancy[a] += 1
                occupancy[b] -= 1
                if kind == "stuck":
                    stuck.append((a, b, start, event))
                elif kind == "saturation":
                    saturations.append((a, b, event))
                else:
                    active_sigma = sigma
                    if kind == "noise_burst" and np.ndim(sigma) == 2:
                        active_sigma = sigma[a:b]
                    self._additive(event, rows[a:b], times[a:b], rng, active_sigma)
        self._stuck(key, rows, stuck)
        self.previous[key] = rows[-1].copy()
        for a, b, event in saturations:
            _along(rows[a:b], event["axis"], limit=event["file_value"])

        component = np.subtract(rows, original, dtype=np.float64)
        affected = np.any(component != 0., axis=1)
        width = int(occupancy.cumsum().max())
        ids = np.zeros((len(times), width), dtype=np.int32)
        fill = np.zeros(len(times), dtype=np.intp)
        for event, ranges in active:
            for a, b, _ in ranges:
                ids[np.arange(a, b), fill[a:b]] = event["id"]
                fill[a:b] += 1
                event["samples"][name] += b - a
                if saved:
                    event["saved_samples"][name] += b - a
                event["affected"][name] += int(affected[a:b].sum())
        return [event["id"] for event, _ in active], component, ids

    def apply(self, name, rng_id, window_id, arrays, sigmas, *, baseline_mag=None, saved=True):
        """원시 배열에 교란을 적용한다. 표본별 σ는 (N, 1) 열 배열로 전달한다."""
        window_ids = set()
        components = {}
        for sensor, unit in (("gyro", "rad_s"), ("mag", "uT")):
            if sensor + "_t_s" not in arrays:
                continue
            rows = arrays[f"{sensor}_raw_{unit}"]
            outcome = self._channel(name, sensor, window_id, rng_id, arrays[sensor + "_t_s"], rows,
                                    sigmas[f"{sensor}_{unit}"], baseline_mag if sensor == "mag" else None, saved)
            if outcome is not None:
                ids, delta, encoded = outcome
                window_ids.update(ids)
                components[f"{sensor}_disturbance_{unit}"] = delta
                components[f"{sensor}_disturbance_ids"] = encoded
        if window_ids:
            for sensor, unit in (("gyro", "rad_s"), ("mag", "uT")):
                raw = arrays.get(f"{sensor}_raw_{unit}")
                if raw is not None and f"{sensor}_disturbance_ids" not in components:
                    components[f"{sensor}_disturbance_{unit}"] = np.zeros(raw.shape, dtype=np.float64)
                    components[f"{sensor}_disturbance_ids"] = np.zeros((len(raw), 1), dtype=np.int32)
        return sorted(window_ids), components
