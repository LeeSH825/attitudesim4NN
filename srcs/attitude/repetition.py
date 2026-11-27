"""Repeat a mission-time pointing template from the start of each scenario."""

from collections.abc import Mapping
from math import floor, isfinite, pi, sqrt
from numbers import Real

import numpy as np


def normalize_repeat(repeat):
    if not isinstance(repeat, Mapping) or set(repeat) - {"mode", "period_s"}:
        raise ValueError("지향 반복 설정에는 mode와 주기(초)를 지정하세요.")
    mode = repeat.get("mode")
    if mode not in ("once", "period", "orbit"):
        raise ValueError("지향 반복 방식은 단회, 지정 주기 또는 궤도 주기 중 하나여야 합니다.")
    if mode == "once":
        if "period_s" in repeat:
            raise ValueError("단회 지향에 반복 주기가 지정되었습니다.")
        return {"mode": mode}
    if mode == "orbit" and "period_s" not in repeat:
        return {"mode": mode}
    value = repeat.get("period_s")
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value <= 0:
        raise ValueError("지향 반복 주기는 유한한 양수(초)여야 합니다.")
    return {"mode": mode, "period_s": float(value)}


def period_from_state(position_m, velocity_m_s):
    """Two-body osculating period at the first sample, using Basilisk's Earth GM."""
    from Basilisk.utilities.orbitalMotion import MU_EARTH

    mu = MU_EARTH * 1e9
    radius = np.linalg.norm(position_m)
    if not isfinite(radius) or radius <= 0:
        raise ValueError("궤도 주기 계산에는 유효한 초기 지구중심 위치가 필요합니다.")
    inverse_a = 2 / radius - np.dot(velocity_m_s, velocity_m_s) / mu
    angular_momentum = np.linalg.norm(np.cross(position_m, velocity_m_s))
    if not isfinite(inverse_a) or inverse_a <= 0 or not isfinite(angular_momentum) or angular_momentum == 0:
        raise ValueError("초기 상태가 지구 타원궤도가 아닙니다. 지향 반복 주기를 초 단위로 지정하세요.")
    a = 1 / inverse_a
    period = 2 * pi * a * sqrt(a / mu)
    if not isfinite(period):
        raise ValueError("초기 상태에서 유한한 궤도 주기를 계산할 수 없습니다.")
    return float(period)


def validate_cycle(timeline, commands, period):
    if timeline is not None:
        if not len(timeline.ends):
            raise ValueError("반복할 지향 전환을 하나 이상 입력하세요.")
        if timeline.targets[-1] != timeline.initial_target:
            raise ValueError("연속적인 반복 기동을 위해 주기 마지막에 초기 지향 대상으로 돌아오는 전환을 추가하세요.")
        if period is not None and timeline.ends[-1] > period:
            raise ValueError("반복하는 지향 전환의 종료 시각이 한 주기를 벗어납니다.")
    elif not len(commands):
        raise ValueError("반복할 지향 명령을 하나 이상 입력하세요.")
    elif period is not None and any(cmd["time_s"] >= period for cmd in commands):
        raise ValueError("반복 명령 시각은 0초 이상, 한 주기 미만이어야 합니다.")


def cycle_count(span_s, period_s, events, *, timed):
    # Transitions add up to 57 knots each to the existing rotation spline.
    # Reject an unrepresentable/oversized clock before allocating its timeline.
    ratio = span_s / period_s
    if not isfinite(ratio) or ratio >= np.iinfo(np.intp).max / events:
        raise ValueError("반복할 지향 일정이 너무 큽니다. 반복 주기를 늘리거나 기간을 줄이세요.")
    cycles = floor(ratio) + 1
    estimated_bytes = cycles * events * (57 * 256 if timed else 1024)
    if estimated_bytes > 64 * 1024**2:
        import psutil
        if estimated_bytes > psutil.virtual_memory().available:
            raise ValueError("반복 지향 일정을 계산할 메모리가 부족합니다. 주기를 늘리거나 생성 기간을 줄이세요.")
    return cycles


def repeat_commands(commands, initial_target, start, stop, period):
    moves = list(commands)
    if moves[0]["time_s"] != 0:
        moves.insert(0, {"time_s": 0, "target": initial_target})
    cycles = cycle_count(stop - start, period, len(moves), timed=False)
    for cycle in range(cycles):
        offset = start + cycle * period
        for move in moves:
            time = offset + move["time_s"]
            if time > stop:
                return
            yield {"time_s": time, "target": move["target"]}
