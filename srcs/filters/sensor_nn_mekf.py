"""선택한 시작 시점부터 자이로와 자력계를 보정해 MEKF에 전달한다."""

from numbers import Integral

import numpy as np
import torch

from .acquisition import RAW60_SECONDS, initialize_raw60
from .tracking import run_mekf_window

if "." in __package__:
    from ..sensors.timing import LEGACY_GYRO_HZ, window_timing
    from ..sensors.gyro_nn import GYRO_HISTORY_SAMPLES
    from ..training.options import RECORDED_STARTS
else:
    from sensors.timing import LEGACY_GYRO_HZ, window_timing
    from sensors.gyro_nn import GYRO_HISTORY_SAMPLES
    from training.options import RECORDED_STARTS


def validate_chunk_seconds(chunk_s):
    if isinstance(chunk_s, bool) or not isinstance(chunk_s, Integral) or chunk_s < 1:
        raise ValueError("chunk_s에는 양의 정수 초가 필요합니다.")


def sensor_chunk(sensor, raw_gyro, raw_mag, start_s, stop_s, *, return_hidden=True, details=False,
                 timing=None, gyro_start=None, gyro_stop=None):
    """앞선 이력으로 보정하되 [start_s, stop_s) 구간의 보정값과 은닉 특징만 반환한다."""
    if timing is None:
        start, stop = start_s * LEGACY_GYRO_HZ, stop_s * LEGACY_GYRO_HZ
    else:
        start, stop = timing.counts[start_s], timing.counts[stop_s]
    start = start if gyro_start is None else gyro_start
    stop = stop if gyro_stop is None else gyro_stop
    history_start = max(0, start - GYRO_HISTORY_SAMPLES)
    packet = {"g": raw_gyro[:, history_start:stop], "m": raw_mag[:, start_s:stop_s]}
    if timing is not None and getattr(getattr(sensor, "gyro", None), "gyro_dt_input", None) == "normalized":
        dt = timing.end[history_start:stop] - timing.start[history_start:stop]
        packet["gyro_dt"] = torch.as_tensor(dt, dtype=raw_gyro.dtype, device=raw_gyro.device).expand(len(raw_gyro), -1)
    active = start - history_start
    if hasattr(sensor, "correct_interval"):
        if details:
            return sensor.correct_interval(packet, start_s, stop_s, active, return_hidden=return_hidden, details=True)
        return sensor.correct_interval(packet, start_s, stop_s, active, return_hidden=return_hidden)
    if details:
        if not hasattr(sensor, "outputs"):
            raise ValueError("선택한 센서는 특징 계산에 필요한 보정기 출력을 제공하지 않습니다.")
        return sensor.outputs(packet["g"], packet["m"], active_start=active,
                              return_hidden=return_hidden, details=True,
                              **({"gyro_dt": packet["gyro_dt"]} if "gyro_dt" in packet else {}))
    corrected_g, hg, corrected_m, hm = sensor(packet)
    return corrected_g[:, active:], hg[:, active:] if hg is not None else None, corrected_m, hm


@torch.no_grad()
def corrected_arrays(sensor, gyro, mag, chunk_s=30, *, start_s=RAW60_SECONDS, timing=None):
    """start_s까지 원시값을 유지하고 이후 표본은 앞선 자이로 이력과 함께 보정한다."""
    validate_chunk_seconds(chunk_s)
    if isinstance(start_s, bool) or not isinstance(start_s, Integral) or start_s < 0:
        raise ValueError("보정 시작 시각에는 음이 아닌 정수 초가 필요합니다.")
    gyro = np.require(gyro, dtype=np.float64, requirements=["C", "W"])
    mag = np.require(mag, dtype=np.float64, requirements=["C", "W"])
    if timing is None:
        timing = window_timing({"gyro_raw_rad_s": gyro, "mag_raw_uT": mag})
    if (mag.ndim != 2 or mag.shape[1] != 3 or gyro.ndim != 2 or gyro.shape[1] != 3
            or len(mag) > len(timing.mag) or not timing.counts[len(mag)] <= len(gyro) <= len(timing.end)):
        raise ValueError("보정 입력에는 센서 시각에 맞는 3축 관측이 필요합니다.")
    if not np.isfinite(gyro).all() or not np.isfinite(mag).all():
        raise ValueError("센서 측정값은 모두 유한해야 합니다.")

    gyro_used, mag_used = gyro.copy(), mag.copy()
    raw_g = torch.from_numpy(gyro).unsqueeze(0)
    raw_m = torch.from_numpy(mag).unsqueeze(0)
    start_s *= timing.mag_rate_hz
    chunk_samples = chunk_s * timing.mag_rate_hz
    chunks = range(start_s, len(mag), chunk_samples)
    if start_s == len(mag) and len(gyro) > timing.counts[start_s]:
        chunks = (start_s,)
    for chunk_start in chunks:
        stop_s = min(chunk_start + chunk_samples, len(mag))
        start = timing.counts[chunk_start]
        if timing.extended and chunk_start == start_s:
            # 직접 시작의 과거 유지값도 같은 CNN으로 보정한다.
            start = 0 if start_s == 0 else timing.gyro_slice_start(chunk_start, stop_s - chunk_start)
        stop = len(gyro) if stop_s == len(mag) else timing.counts[stop_s]
        corrected_g, _, corrected_m, _ = sensor_chunk(sensor, raw_g, raw_m, chunk_start, stop_s,
                                                      return_hidden=False, timing=timing, gyro_start=start, gyro_stop=stop)
        gyro_used[start:stop] = corrected_g[0].numpy()
        mag_used[chunk_start:stop_s] = corrected_m[0].numpy()
    return gyro_used, mag_used


def run_sensor_nn_mekf(data, sigmas, sensor, trace=False, *, initial="raw60", gyro_diagnostics=False, initial_state=None):
    """초기 상태 {q0, b0, P0}로 0초부터 시작하거나 원시 관측으로 raw60을 계산한다."""
    gyro, mag = data["gyro_raw_rad_s"], data["mag_raw_uT"]
    timing = window_timing(data)
    model_hz = getattr(sensor, "gyro_nominal_hz", timing.nominal_hz)
    if model_hz != timing.nominal_hz:
        raise ValueError(f"이 모델은 {model_hz:g} Hz 자이로로 학습되어 {timing.nominal_hz:g} Hz 자료에 쓸 수 없습니다.")

    if isinstance(initial, str) and initial not in RECORDED_STARTS:
        if initial != "raw60":
            raise ValueError("initial에는 'raw60' 또는 직접 시작할 초기 상태를 지정하세요.")
        initial = initialize_raw60(gyro, mag, data["B_I_uT"], sigmas, timing=timing)
    correction_start = RAW60_SECONDS if "q_prefix" in initial else 0
    gyro_used, mag_used = corrected_arrays(sensor, gyro, mag, start_s=correction_start, timing=timing)
    held = initial.get("gyro_prefix_hold") if not isinstance(initial, str) else None
    if held is not None and not timing.extended:
        gyro_used[held[0]] = held[1]
    corrected_data = {**data, "gyro_raw_rad_s": gyro_used, "mag_raw_uT": mag_used}
    result = run_mekf_window(corrected_data, sigmas, initial=initial, trace=trace,
                             gyro_diagnostics=gyro_diagnostics, initial_state=initial_state)
    result["gyro_used_rad_s"] = gyro_used
    result["mag_used_uT"] = mag_used
    return result
