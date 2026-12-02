"""선택한 시작 시점부터 10 Hz 자이로와 1 Hz 자력계를 보정해 MEKF에 전달한다."""

from numbers import Integral

import numpy as np
import torch

from .acquisition import RAW60_SECONDS, initialize_raw60
from .tracking import run_mekf_window

if "." in __package__:
    from ..sensors.common import on_grid
    from ..sensors.gyro_nn import GYRO_HISTORY_SAMPLES
else:
    from sensors.common import on_grid
    from sensors.gyro_nn import GYRO_HISTORY_SAMPLES


# 가중치를 학습할 때의 표본 주파수. 새 데이터셋의 생성 설정과 독립적이다.
SENSOR_NN_GYRO_HZ = 10


def validate_chunk_seconds(chunk_s):
    if isinstance(chunk_s, bool) or not isinstance(chunk_s, Integral) or chunk_s < 1:
        raise ValueError("chunk_s에는 양의 정수 초가 필요합니다.")


def sensor_chunk(sensor, raw_gyro, raw_mag, start_s, stop_s, *, return_hidden=True, details=False):
    """앞선 이력으로 보정하되 [start_s, stop_s) 구간의 보정값과 은닉 특징만 반환한다."""
    start, stop = start_s * SENSOR_NN_GYRO_HZ, stop_s * SENSOR_NN_GYRO_HZ
    history_start = max(0, start - GYRO_HISTORY_SAMPLES)
    packet = {"g": raw_gyro[:, history_start:stop], "m": raw_mag[:, start_s:stop_s]}
    active = start - history_start
    if hasattr(sensor, "correct_interval"):
        if details:
            return sensor.correct_interval(packet, start_s, stop_s, active, return_hidden=return_hidden, details=True)
        return sensor.correct_interval(packet, start_s, stop_s, active, return_hidden=return_hidden)
    if details:
        if not hasattr(sensor, "outputs"):
            raise ValueError("선택한 센서는 특징 계산에 필요한 보정기 출력을 제공하지 않습니다.")
        return sensor.outputs(packet["g"], packet["m"], active_start=active,
                              return_hidden=return_hidden, details=True)
    corrected_g, hg, corrected_m, hm = sensor(packet)
    return corrected_g[:, active:], hg[:, active:] if hg is not None else None, corrected_m, hm


@torch.no_grad()
def corrected_arrays(sensor, gyro, mag, chunk_s=30, *, start_s=RAW60_SECONDS):
    """start_s까지 원시값을 유지하고 이후 표본은 앞선 자이로 이력과 함께 보정한다."""
    validate_chunk_seconds(chunk_s)
    if isinstance(start_s, bool) or not isinstance(start_s, Integral) or start_s < 0:
        raise ValueError("보정 시작 시각에는 음이 아닌 정수 초가 필요합니다.")
    gyro = np.require(gyro, dtype=np.float64, requirements=["C", "W"])
    mag = np.require(mag, dtype=np.float64, requirements=["C", "W"])
    if mag.ndim != 2 or mag.shape[1] != 3 or gyro.shape != (len(mag) * SENSOR_NN_GYRO_HZ, 3):
        raise ValueError("보정 입력은 10 Hz 자이로 (10T, 3)와 1 Hz 자력계 (T, 3)여야 합니다.")
    if not np.isfinite(gyro).all() or not np.isfinite(mag).all():
        raise ValueError("센서 측정값은 모두 유한해야 합니다.")

    gyro_used, mag_used = gyro.copy(), mag.copy()
    raw_g = torch.from_numpy(gyro).unsqueeze(0)
    raw_m = torch.from_numpy(mag).unsqueeze(0)
    for chunk_start in range(start_s, len(mag), chunk_s):
        stop_s = min(chunk_start + chunk_s, len(mag))
        start, stop = chunk_start * SENSOR_NN_GYRO_HZ, stop_s * SENSOR_NN_GYRO_HZ
        corrected_g, _, corrected_m, _ = sensor_chunk(sensor, raw_g, raw_m, chunk_start, stop_s, return_hidden=False)
        gyro_used[start:stop] = corrected_g[0].numpy()
        mag_used[chunk_start:stop_s] = corrected_m[0].numpy()
    return gyro_used, mag_used


def run_sensor_nn_mekf(data, sigmas, sensor, trace=False, *, initial="raw60", gyro_diagnostics=False):
    """초기 상태 {q0, b0, P0}로 0초부터 시작하거나 원시 관측으로 raw60을 계산한다."""
    gyro, mag = data["gyro_raw_rad_s"], data["mag_raw_uT"]
    gyro_t = np.asarray(data["gyro_t_s"], dtype=np.float64)
    mag_t = np.asarray(data["mag_t_s"], dtype=np.float64)
    if (not on_grid(gyro_t, np.arange(1, len(gyro) + 1) / SENSOR_NN_GYRO_HZ)
            or not on_grid(mag_t, np.arange(1, len(mag) + 1))):
        raise ValueError("센서 보정 NN에는 창 시작 기준 10 Hz 자이로와 1 Hz 자력계 시각이 필요합니다.")

    if isinstance(initial, str):
        if initial != "raw60":
            raise ValueError("initial에는 'raw60' 또는 직접 시작할 초기 상태를 지정하세요.")
        initial = initialize_raw60(gyro, mag, data["B_I_uT"], sigmas, gyro_t_s=gyro_t, mag_t_s=mag_t)
    correction_start = RAW60_SECONDS if "q_prefix" in initial else 0
    gyro_used, mag_used = corrected_arrays(sensor, gyro, mag, start_s=correction_start)
    corrected_data = {**data, "gyro_raw_rad_s": gyro_used, "mag_raw_uT": mag_used}
    result = run_mekf_window(corrected_data, sigmas, initial=initial, trace=trace,
                             gyro_diagnostics=gyro_diagnostics)
    result["gyro_used_rad_s"] = gyro_used
    result["mag_used_uT"] = mag_used
    return result
