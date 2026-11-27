"""자이로 구간 끝에서 같은 시각의 자력계 표본을 갱신한다."""

from collections.abc import Mapping

import numpy as np

from . import acquisition
from .mekf import mekf_propagate, mekf_update, sensor_variances

if "." in __package__:
    from ..attitude.quaternion import qnormalize
else:
    from attitude.quaternion import qnormalize


def _sensor_data(data, t0_s):
    keys = ("gyro_t_s", "gyro_raw_rad_s", "mag_t_s", "mag_raw_uT", "B_I_uT")
    arrays = {key: np.asarray(data[key], dtype=np.float64) for key in keys}
    gyro_t, mag_t = arrays["gyro_t_s"], arrays["mag_t_s"]
    for times in (gyro_t, mag_t):
        if times.ndim != 1 or np.any(np.diff(times) <= 0):
            raise ValueError("센서 시각은 1차원 배열이며 엄격히 증가해야 합니다.")
    for key, times in (("gyro_raw_rad_s", gyro_t), ("mag_raw_uT", mag_t), ("B_I_uT", mag_t)):
        if arrays[key].shape != (len(times), 3):
            raise ValueError(f"{key}에는 측정 시각마다 3축 표본 한 개가 필요합니다.")
    if not all(np.isfinite(value).all() for value in arrays.values()) or not np.isfinite(t0_s):
        raise ValueError("시각과 센서 입력은 모두 유한해야 합니다.")
    if gyro_t.size and gyro_t[0] <= t0_s:
        raise ValueError("첫 자이로 구간은 초기 시각보다 뒤에 끝나야 합니다.")
    if not np.isin(mag_t, np.r_[t0_s, gyro_t]).all():
        raise ValueError("자력계 시각은 자이로 구간의 경계와 일치해야 합니다.")
    return arrays


def _track(data, q, b, P, *, Q, R, Qb, t0_s, trace, gyro_diagnostics=False):
    gyro_t, gyro = data["gyro_t_s"], data["gyro_raw_rad_s"]
    mag_t, mag, field = data["mag_t_s"], data["mag_raw_uT"], data["B_I_uT"]
    edges = np.r_[t0_s, gyro_t]
    qhat = np.empty((len(mag_t), 4))
    if gyro_diagnostics:
        rates = np.empty_like(gyro)
        biases = np.empty((len(mag_t), 3))
    records = []
    j = 0
    for k, t in enumerate(edges):
        if k:
            dt = t - edges[k - 1]
            if gyro_diagnostics:
                # This interval uses the bias before the update at its right edge.
                rates[k - 1] = gyro[k - 1] - b
            q, b, P = mekf_propagate(q, b, P, gyro[k - 1], dt, Q, Qb)
        if j < len(mag_t) and t == mag_t[j]:
            q, b, P, record = mekf_update(q, b, P, mag[j], field[j], R, trace=trace)
            qhat[j] = q
            if gyro_diagnostics:
                biases[j] = b
            if trace:
                records.append(record)
            j += 1

    history = {}
    if records:
        for key in records[0]:
            history[key] = np.stack([row[key] for row in records])
    result = {
        "mag_t_s": mag_t.copy(), "qhat_wxyz": qhat,
        "final_time_s": float(edges[-1]), "final_q": q, "final_bias_rad_s": b, "final_P": P,
        "trace": history,
    }
    if gyro_diagnostics:
        result.update(gyro_rate_rad_s=rates, bias_post_rad_s=biases)
    return result


def _initial_state(q0, b0, P0):
    q = qnormalize(q0)
    b = np.array(b0, dtype=np.float64, copy=True)
    P = np.array(P0, dtype=np.float64, copy=True)
    if q.shape != (4,) or b.shape != (3,) or P.shape != (6, 6):
        raise ValueError("초기 상태의 크기는 q0 (4,), b0 (3,), P0 (6, 6)이어야 합니다.")
    if not np.isfinite(b).all() or not np.isfinite(P).all():
        raise ValueError("초기 바이어스와 공분산은 유한해야 합니다.")
    return q, b, P


def run_mekf_from_initial(data, q0, b0, P0, *, Q, R, Qb=0.0, t0_s=0.0, trace=False):
    """직접 정한 초기 상태에서 시작한다. qhat_wxyz는 자력계 갱신 직후의 자세다."""
    data = _sensor_data(data, t0_s)
    q, b, P = _initial_state(q0, b0, P0)
    if not np.isfinite([Q, Qb, R]).all() or Q < 0 or Qb < 0 or R <= 0:
        raise ValueError("Q와 Qb는 음이 아닌 PSD, R은 양의 측정 분산이어야 합니다.")
    return _track(data, q, b, P, Q=Q, R=R, Qb=Qb, t0_s=t0_s, trace=trace)


def run_mekf_window(data, sigmas, *, initial, trace=False, gyro_diagnostics=False):
    """한 창의 초기화를 선택한다. initial은 'raw60', 계산해 둔 raw60 결과 또는 {q0, b0, P0}다.

    gyro_diagnostics는 전체 gyro_t_s의 실제 전파 각속도와 추적 구간
    trace_mag_t_s의 사후 바이어스 상태만 추가로 기록한다.
    """
    data = _sensor_data(data, 0.0)
    gyro_t, mag_t = data["gyro_t_s"], data["mag_t_s"]
    if not gyro_t.size:
        raise ValueError("창의 자이로 주기를 결정할 첫 표본이 필요합니다.")
    if isinstance(initial, str):
        if initial != "raw60":
            raise ValueError("initial에는 'raw60' 또는 초기 상태를 지정하세요.")
        initial = acquisition.initialize_raw60(
            data["gyro_raw_rad_s"], data["mag_raw_uT"], data["B_I_uT"], sigmas,
            gyro_t_s=gyro_t, mag_t_s=mag_t,
        )
    elif not isinstance(initial, Mapping):
        raise TypeError("initial에는 'raw60' 또는 초기 상태 딕셔너리가 필요합니다.")
    elif "q_prefix" in initial:
        # 다른 실행에서 만든 prefix를 이 창의 같은 시각에 붙일 수 있는지 확인한다.
        acquisition.raw60_grid(gyro_t, mag_t)

    gyro_variance, R = sensor_variances(sigmas)
    prefix = None
    if "q_prefix" in initial:
        t0 = acquisition.RAW60_SECONDS
        prefix = np.asarray(initial["q_prefix"], dtype=np.float64)
        if prefix.shape != (t0, 4) or not np.isfinite(prefix).all():
            raise ValueError("q_prefix는 1~60초의 자세 60개가 필요합니다.")
        q, b, P = _initial_state(initial["q60"], initial["bias60"], initial["P60"])
        gyro_count = np.searchsorted(gyro_t, t0, side="right")
        if gyro_diagnostics:
            # Acquisition integrates raw gyro with zero bias and has no posterior bias samples.
            prefix_rates = data["gyro_raw_rad_s"][:gyro_count]
        mag_count = len(prefix)
        Q = gyro_variance / (gyro_count / t0)
        data = {
            "gyro_t_s": gyro_t[gyro_count:], "gyro_raw_rad_s": data["gyro_raw_rad_s"][gyro_count:],
            "mag_t_s": mag_t[mag_count:], "mag_raw_uT": data["mag_raw_uT"][mag_count:],
            "B_I_uT": data["B_I_uT"][mag_count:],
        }
    else:
        t0 = 0
        q, b, P = _initial_state(initial["q0"], initial["b0"], initial["P0"])
        Q = gyro_variance * gyro_t[0]

    result = _track(data, q, b, P, Q=Q, R=R, Qb=0.0, t0_s=t0, trace=trace,
                    gyro_diagnostics=gyro_diagnostics)
    result["initial"] = initial
    result["trace_mag_t_s"] = result["mag_t_s"]
    if prefix is not None:
        result["mag_t_s"] = mag_t.copy()
        result["qhat_wxyz"] = np.concatenate((prefix, result["qhat_wxyz"]))
        if gyro_diagnostics:
            result["gyro_rate_rad_s"] = np.concatenate((prefix_rates, result["gyro_rate_rad_s"]))
    return result


def run_raw60_mekf(data, sigmas, *, trace=False):
    """raw60 초기화를 사용하는 기존 호출 방식."""
    return run_mekf_window(data, sigmas, initial="raw60", trace=trace)
