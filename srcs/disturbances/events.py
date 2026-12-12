"""입력 검증, 독립 난수열의 사건 실현, 표본 격자에서의 초기화 마스크를 공유한다."""

from bisect import bisect_left, bisect_right
import math

import numpy as np

from ..configs.truth import LEGACY_RATES
from ..filters.acquisition import RAW60_SECONDS
from ..sensors.common import make_rng
from .sample_times import SampleTimeline
from .settings import ATTITUDE_KINDS, ATTITUDE_RATES_KEY, MAX_EVENTS, SPREAD_KEY, VALUE_KEYS, canonical


DISTURBANCE_EVENT_ID = 35001
DISTURBANCE_NOISE_ID = 35002
IDS_ENCODING = "int32 (N,K), K=max(1, maximum simultaneous IDs); sorted ascending, zero padded."
RNG_RULE = (
    f"PCG64 SeedSequence([seed,{DISTURBANCE_EVENT_ID},generator_index]): Poisson count, sorted uniform "
    "starts, then duration, magnitude, axis/direction, spike length for each event. "
    f"Independent noise: SeedSequence([seed,{DISTURBANCE_NOISE_ID},disturbance_id,rng_id,sensor_id,window_id]), "
    "standard normal (number of active samples,3), in sample order."
)
ATTITUDE_RNG_RULE = (
    " A generator with rates per attitude segment kind draws Poisson counts for sun, slew and station "
    "(mean = total segment length * rate / 3600), then sorted uniform starts within each kind's segments "
    "outside the cleared initialization spans, in the same kind order. All starts are then sorted and each "
    "event draws its values in that order."
)
SEGMENTS_RULE = ("Mission seconds [start_s, end_s), covering 0 to the mission end without gaps. sun = holding the "
                 "Sun-pointing attitude, slew = turning toward or away from the ground station, station = holding "
                 "the ground-station attitude.")
SPREAD_RNG_RULE = (" A random direction with direction_spread multiplies the standard normal (3,) draw by the "
                   "per-axis spread (an axis with spread 0 is exactly 0) before normalizing.")
_AXES = {"x": [1., 0., 0.], "y": [0., 1., 0.], "z": [0., 0., 1.], "xyz": [1., 1., 1.]}


class SegmentedSettings(dict):
    """참값 자료에서 구한 자세 구간표를 함께 넘기는 교란 설정. 설정 항목은 원래 dict와 같다."""

    def __init__(self, settings, attitude_segments, source):
        super().__init__(settings)
        self.attitude_segments = attitude_segments
        self.attitude_segments_source = source


def axis_vector(axis):
    return np.array(_AXES[axis] if isinstance(axis, str) else axis, dtype=np.float64)


def _unit(vector):
    scaled = vector / np.abs(vector).max()
    return scaled / np.linalg.norm(scaled)


def _sample_axis(axis, rng, spread=None):
    if isinstance(axis, list):
        return _unit(np.asarray(axis)).tolist()
    if axis == "random_axis":
        return ("x", "y", "z")[rng.integers(3)]
    if axis == "random_direction":
        draw = rng.standard_normal(3)
        if spread is not None:
            # 퍼짐이 0인 축은 부호 없는 0으로 둔다. 나머지 축은 표준정규에 축별 퍼짐을 곱한다.
            scale = np.asarray(spread, dtype=np.float64)
            draw = np.where(scale > 0., draw * scale, 0.)
            if not draw.any():
                raise ValueError("방향 퍼짐이 있는 축에서 뽑은 값이 모두 0이라 방향을 정할 수 없습니다.")
        return _unit(draw).tolist()
    return axis


def _sample_value(bounds, rng):
    lo, hi = bounds
    u = rng.random()
    if math.isfinite(hi - lo):
        return min(hi, lo + u * (hi - lo))
    # Opposite-sign finite endpoints can have a non-representable span.
    return min(hi, max(lo, (1. - u) * lo + u * hi))


def _sample_length(bounds, rng):
    lo, hi = bounds
    if hi < 2**63 - 1:
        return int(rng.integers(lo, hi + 1))
    width = hi - lo
    size = (width.bit_length() + 7) // 8
    while True:
        draw = int.from_bytes(rng.bytes(size), "little") & ((1 << width.bit_length()) - 1)
        if draw <= width:
            return lo + draw


def _first_tick(t, hz):
    """First positive sample index whose stored time (index / Hz) reaches t."""
    tick = math.floor(t * hz)
    return max(1, tick + (tick / hz < t))


def _allowed_ranges(duration, starts, width):
    ranges = []
    left = 0.
    for s in starts:
        if s > left:
            ranges.append((left, s))
        left = max(left, s + min(width, RAW60_SECONDS))
    if left < duration:
        ranges.append((left, duration))
    return ranges


def _random_starts(rng, count, duration, allowed):
    if not count:
        return []
    if allowed is None:
        return np.sort(rng.uniform(0., duration, count))
    if not allowed:
        raise ValueError("초기화 구간 밖에 무작위 교란을 시작할 시간이 없습니다.")
    lengths = np.array([b - a for a, b in allowed])
    cumulative = np.r_[0., np.cumsum(lengths)]
    offsets = np.sort(rng.uniform(0., cumulative[-1], count))
    indices = np.minimum(np.searchsorted(cumulative[1:], offsets, side="right"), len(allowed)-1)
    left = np.array([a for a, b in allowed])[indices]
    right = np.array([b for a, b in allowed])[indices]
    values = left + (offsets - cumulative[indices])
    return np.minimum(np.maximum(values, np.nextafter(left, right)), np.nextafter(right, left))


def checked_segments(segments, duration):
    """자세 구간표: 종류(sun, slew, station)와 시작·끝 [s]. 0부터 임무 끝까지 빈틈없이 시간순으로 이어진다."""
    if not isinstance(segments, list) or not segments:
        raise ValueError("자세 구간표가 비어 있습니다.")
    out = []
    left = 0.
    for item in segments:
        if not isinstance(item, dict) or item.keys() != {"kind", "start_s", "end_s"} or item["kind"] not in ATTITUDE_KINDS:
            raise ValueError("자세 구간표의 각 행에는 종류(sun, slew, station)와 시작·끝 시각이 있어야 합니다.")
        start, end = float(item["start_s"]), float(item["end_s"])
        if start != left or not end > start:
            raise ValueError("자세 구간표는 0초부터 빈틈과 겹침 없이 시간순으로 이어져야 합니다.")
        out.append({"kind": item["kind"], "start_s": start, "end_s": end})
        left = end
    if left != duration:
        raise ValueError("자세 구간표가 임무 끝에서 끝나야 합니다.")
    return out


def _overlap(ranges, allowed):
    """두 구간 목록의 교집합. allowed가 None이면 막힌 시간이 없다."""
    if allowed is None:
        return list(ranges)
    out = []
    for a, b in ranges:
        for c, d in allowed:
            lo, hi = max(a, c), min(b, d)
            if lo < hi:
                out.append((lo, hi))
    return out


def _segment_starts(rng, rates, segments, allowed):
    """자세 구간 종류마다 «구간 길이 합 × 발생률 / 3600»을 평균으로 개수를 뽑고 그 종류의 구간 안에 놓는다."""
    ranges = {kind: [(s["start_s"], s["end_s"]) for s in segments if s["kind"] == kind] for kind in ATTITUDE_KINDS}
    counts = {}
    for kind in ATTITUDE_KINDS:
        total = sum(b - a for a, b in ranges[kind])
        try:
            counts[kind] = int(rng.poisson(rates[kind] * (total / 3600)))
        except ValueError:
            raise ValueError("교란 수가 너무 많습니다.") from None
    if sum(counts.values()) > MAX_EVENTS:
        raise ValueError("교란 수가 너무 많습니다.")
    starts = []
    for kind in ATTITUDE_KINDS:
        if counts[kind]:
            open_ranges = _overlap(ranges[kind], allowed)
            if not open_ranges:
                raise ValueError(f"초기화 구간 밖에 «{ATTITUDE_LABELS[kind]}» 교란을 시작할 시간이 없습니다.")
            starts.extend(_random_starts(rng, counts[kind], None, open_ranges))
    return np.sort(np.asarray(starts, dtype=np.float64))


ATTITUDE_LABELS = {"sun": "태양 지향 중", "slew": "회전 중", "station": "지상국 지향 중"}


def _intervals(first, last, hz, starts, mask_width):
    left = first
    intervals = []
    lo = bisect_left(starts, first / hz - mask_width)
    hi = bisect_right(starts, last / hz)
    for s in starts[lo:hi]:
        a, b = int(s * hz) + 1, int((s + mask_width) * hz)
        if left < a:
            intervals.append((left, min(a - 1, last)))
        left = max(left, b + 1)
        if left > last:
            break
    if left <= last:
        intervals.append((left, last))
    return [{"start_s": a / hz, "end_s": b / hz} for a, b in intervals if a <= b]


def _event(row, source, source_index, event_index, start, duration, channels, rng, starts, mask_width, timeline):
    kind, sensor = row["kind"], row["sensor"]
    random = source == "random"
    profiles = sorted(p for p, kinds in channels.items() if sensor in kinds and row["profile"] in (p, "*"))
    event = dict(kind=kind, sensor=sensor, profiles=profiles, source=source, source_index=source_index,
                 event_index=event_index, start_s=float(start), until_end=False, clipped=False,
                 samples=dict.fromkeys(profiles, 0), saved_samples=dict.fromkeys(profiles, 0),
                 affected=dict.fromkeys(profiles, 0))
    if kind != "spike":
        length = _sample_value(row["duration_s"], rng) if random else row["duration_s"]
        end = duration if length is None else start + length
        event.update(duration_s=length, until_end=length is None, clipped=end > duration, end_s=min(duration, end))
    if kind in VALUE_KEYS:
        key = VALUE_KEYS[kind]
        value = _sample_value(row[key], rng) if random else row[key]
        unit = row["unit"]
        event.update({key: value, "unit": unit, "file_unit": unit.replace("deg", "rad"),
                      "file_value": math.radians(value) if unit.startswith("deg") else value})
    if kind == "external_field":
        if "vector" in row:
            vector = row["vector"][:]
        else:
            magnitude = _sample_value(row["magnitude_uT"], rng)
            direction = _unit(axis_vector(_sample_axis(row["direction"], rng, row.get(SPREAD_KEY))))
            vector = (magnitude * direction).tolist()
            event.update(magnitude_uT=magnitude, direction=direction.tolist())
        event.update(vector=vector, file_value=vector, file_unit="uT", unit="uT")
        if "period_s" in row:
            event.update(period_s=row["period_s"], duty=row["duty"])
        if row.get("shape") == "triangle":
            # 모양은 난수를 쓰지 않는다. vector는 삼각형 꼭대기의 값이다.
            event["shape"] = "triangle"
    if "axis" in row:
        event["axis"] = _sample_axis(row["axis"], rng)
    if kind == "spike":
        n = _sample_length(row["length_samples"], rng) if random else row["length_samples"]
        event.update(time_s=float(start), length_samples=n)
    if kind == "bias_drift":
        event["after"] = row["after"]
        event["ramp_end_s"] = event["end_s"]
        if row["after"] == "hold" and not (event["clipped"] or event["until_end"]):
            event.update(hold_start_s=event["end_s"], hold_end_s=duration, end_s=duration)
    include_end = event["clipped"] or event["until_end"] or "hold_end_s" in event
    if timeline is not None:
        timeline.apply(event, include_end, duration)
        return event

    hz = LEGACY_RATES.gyro if sensor == "gyro" else LEGACY_RATES.mag
    max_tick = int(duration * hz)
    first = _first_tick(start, hz)
    if kind == "spike":
        last = first + n - 1
        if last > max_tick and not random:
            raise ValueError("스파이크 길이에 필요한 표본이 임무 끝까지 남아 있지 않습니다.")
        event.update(clipped=last > max_tick, end_s=min(last, max_tick)/hz)
        last = min(last, max_tick)
    else:
        last = max_tick if include_end else _first_tick(event["end_s"], hz) - 1
    applied = event["applied_intervals"] = _intervals(first, last, hz, starts, mask_width)
    actual = sum(round((r["end_s"] - r["start_s"]) * hz) + 1 for r in applied)
    event["masked_samples"] = max(0, last - first + 1) - actual
    return event


def realize(settings, seed, duration_s, channels, *, saved_starts, window_s, native,
            sample_times=None, history_times=None, realization=None, sampling=None, attitude_segments=None):
    """저장 창과 표본 시각에 맞춰 실현한다. 여러 실현에서 같은 SampleTimeline을 재사용할 수 있다.

    attitude_segments는 자세 구간별 발생률을 쓰는 생성기에 필요한 구간표다. SegmentedSettings로 넘겨도 된다.
    """
    if attitude_segments is None:
        attitude_segments = getattr(settings, "attitude_segments", None)
    cfg = canonical(settings, duration_s, channels, native)
    segmented = any(ATTITUDE_RATES_KEY in row for row in cfg.get("random", []))
    segments = None
    if segmented:
        if attitude_segments is None:
            raise ValueError("자세 구간별 발생률을 쓰려면 자세 구간표(태양 지향·회전·지상국 지향 구간)가 필요합니다.")
        segments = checked_segments(attitude_segments, duration_s)
    clear = cfg["init_window"] == "clear"
    saved_starts = sorted(saved_starts)
    starts = saved_starts if clear else []
    mask_width = min(RAW60_SECONDS, window_s) if sample_times is None else RAW60_SECONDS
    allowed = _allowed_ranges(duration_s, starts, mask_width) if clear else None
    events = []
    timeline = None
    if isinstance(sample_times, SampleTimeline):
        geometry = (tuple(saved_starts), window_s, duration_s, cfg["init_window"])
        if history_times is not None or sample_times.geometry != geometry:
            raise ValueError("준비한 표본 시각의 이력·창 배치·초기화 정책을 확인하세요.")
        timeline = sample_times
    elif sample_times is not None:
        timeline = SampleTimeline(sample_times, history_times, saved_starts=saved_starts, window_s=window_s,
                                  duration_s=duration_s, init_window=cfg["init_window"])
    elif sampling is not None and sampling != LEGACY_RATES:
        timeline = SampleTimeline.regular(sampling, saved_starts=saved_starts, window_s=window_s,
                                          duration_s=duration_s, init_window=cfg["init_window"])
    entropy_suffix = () if realization is None else (realization,)
    for i, row in enumerate(cfg.get("manual", [])):
        start = row["time_s" if row["kind"] == "spike" else "start_s"]
        events.append(_event(row, "manual", i, 0, start, duration_s, channels, None, starts, mask_width, timeline))
    for i, row in enumerate(cfg.get("random", [])):
        rng = make_rng(seed, DISTURBANCE_EVENT_ID, i, *entropy_suffix)
        if ATTITUDE_RATES_KEY in row:
            row_starts = _segment_starts(rng, row[ATTITUDE_RATES_KEY], segments, allowed)
            if len(row_starts) + len(events) > MAX_EVENTS:
                raise ValueError("교란 수가 너무 많습니다.")
        else:
            try:
                count = int(rng.poisson(row["rate_per_hour"] * (duration_s / 3600)))
            except ValueError:
                raise ValueError("교란 수가 너무 많습니다.") from None
            if count + len(events) > MAX_EVENTS:
                raise ValueError("교란 수가 너무 많습니다.")
            row_starts = _random_starts(rng, count, duration_s, allowed)
        for j, start in enumerate(row_starts):
            events.append(_event(row, "random", i, j, float(start), duration_s, channels, rng, starts, mask_width, timeline))
    events.sort(key=lambda e: tuple(e[k] for k in ("start_s", "sensor", "kind", "source", "source_index", "event_index")))
    warnings = []
    for i, event in enumerate(events, 1):
        event["id"] = i
        if event["clipped"]:
            warnings.append(f"교란 {i}: 임무 끝에서 잘렸습니다.")
        if not event["applied_intervals"]:
            warnings.append(f"교란 {i}: 적용되는 표본이 없습니다.")
        elif event["masked_samples"]:
            warnings.append(f"교란 {i}: 초기화 구간의 {event['masked_samples']}개 표본을 비웠습니다.")
    order = ["additive", "stuck", "saturation"]
    record = dict(schema="orbit-studio-disturbances/1", settings=cfg, seed=int(seed),
                  mission_duration_s=duration_s, window_s=window_s, init_window=cfg["init_window"],
                  initialization_rule=f"Stored windows only: start_s < t <= start_s + {RAW60_SECONDS}s, within window.",
                  intervals_rule="applied_intervals endpoints are inclusive times of the first and last active samples.",
                  counts_rule=("Per profile, samples counts active samples after masking, including GUARD and "
                               "the discarded tail. affected counts those with a nonzero total output change. "
                               "saved_samples counts active samples in saved windows, including zero changes."),
                  rng_rule=RNG_RULE, order=order, overlap_rule="Overlaps allowed. Add in ID order, then stuck, then saturation in ID order.",
                  ids_encoding=IDS_ENCODING, units={"gyro": "rad/s", "mag": "uT", "time": "s"},
                  disturbances=events, windows={}, warnings=warnings)
    if sample_times is not None:
        record.update(
            initialization_rule=f"Every window start: start_s < t <= start_s + {RAW60_SECONDS}s, including history.",
            time_rule="Mission seconds from split_lock.epoch_utc. Window start plus sensor sample time, including gyro history.",
            spike_rule="Count consecutive (start_s, end_s] samples across stored windows. Apply history by recorded intervals.",
            counts_rule=("samples and saved_samples count stored rows including gyro history after masking. "
                         "affected counts those with a nonzero total output change."),
            noise_sigma_rule=("Gyro white sigma per sample: ASD[rad/s/sqrt(Hz)] * sqrt(1/(2*dt_i)); "
                              "magnetometer white sigma: profile noise_rms_uT."),
        )
    if sampling is not None and sampling != LEGACY_RATES:
        record["time_rule"] = "Mission seconds at the generated sensor samples (k/Hz), including guard windows and the tail."
    if realization is not None:
        record["realization"] = realization
        record["rng_rule"] = RNG_RULE.replace("generator_index]", "generator_index,realization]").replace(
            "window_id]", "window_id,realization]")
    # 새 항목은 쓰는 설정에만 기록한다. 쓰지 않는 설정의 기록은 예전과 바이트까지 같다.
    if segmented:
        record["rng_rule"] += ATTITUDE_RNG_RULE
        record["attitude_segments"] = segments
        record["attitude_segments_rule"] = SEGMENTS_RULE
        source = getattr(settings, "attitude_segments_source", None)
        if source:
            record["attitude_segments_source"] = source
    if any(SPREAD_KEY in row for row in cfg.get("random", [])):
        record["rng_rule"] += SPREAD_RNG_RULE
    if "field_injection" in cfg:
        record["field_injection"] = cfg["field_injection"]
        if cfg["field_injection"] == "before_response":
            order.insert(0, "before_response")
    return record


def normalize(settings, seed, duration_s, channels, *, saved_starts, window_s, native, sampling=None):
    """설정 단계에서도 같은 사건 수 상한, 스파이크 길이와 마스크 가능 여부를 검사한다.

    자세 구간별 발생률을 쓰는 생성기는 참값을 만든 뒤에야 구간표가 생기므로 설정 항목만 검사하고,
    나머지 행은 지금처럼 실현해 검사한다.
    """
    cfg = canonical(settings, duration_s, channels, native)
    rows = cfg.get("random", [])
    if not any(ATTITUDE_RATES_KEY in row for row in rows):
        return realize(settings, seed, duration_s, channels, saved_starts=saved_starts,
                       window_s=window_s, native=native, sampling=sampling)["settings"]
    rest = dict(cfg, random=[row for row in rows if ATTITUDE_RATES_KEY not in row])
    if not any(row["kind"] == "external_field" for key in ("manual", "random") for row in rest.get(key, [])):
        rest.pop("field_injection", None)
    if rest.get("manual") or rest["random"]:
        realize(rest, seed, duration_s, channels, saved_starts=saved_starts,
                window_s=window_s, native=native, sampling=sampling)
    return cfg
