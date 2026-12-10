"""도착한 자이로로 전파하고 자력계 측정 시각마다 자세와 공분산을 갱신한다."""

from collections.abc import Mapping

import numpy as np

from . import acquisition
from .mekf import mekf_propagate, mekf_update, sensor_variances
from .start_state import recorded_mekf_initial

if "." in __package__:
    from ..attitude.quaternion import qexp, qmul, qnormalize
    from ..sensors.timing import CORRECTION, FULL, HOLD, LEGACY_GYRO_HZ, recorded_legacy_grid, window_timing
    from ..training.options import initial_state_record
else:
    from attitude.quaternion import qexp, qmul, qnormalize
    from sensors.timing import CORRECTION, FULL, HOLD, LEGACY_GYRO_HZ, recorded_legacy_grid, window_timing
    from training.options import initial_state_record


def _sensor_data(data, t0_s):
    keys = ("gyro_t_s", "gyro_raw_rad_s", "mag_t_s", "mag_raw_uT", "B_I_uT")
    arrays = {key: np.asarray(data[key], dtype=np.float64) for key in keys}
    gyro_t, mag_t = arrays["gyro_t_s"], arrays["mag_t_s"]
    for key, times in (("gyro_raw_rad_s", gyro_t), ("mag_raw_uT", mag_t), ("B_I_uT", mag_t)):
        if arrays[key].shape != (len(times), 3):
            raise ValueError(f"{key}에는 측정 시각마다 3축 표본 한 개가 필요합니다.")
    if not all(np.isfinite(value).all() for value in arrays.values()) or not np.isfinite(t0_s):
        raise ValueError("시각과 센서 입력은 모두 유한해야 합니다.")
    if t0_s:
        hz = data.get("gyro_nominal_hz")
        if hz is None and recorded_legacy_grid(gyro_t, mag_t, t0_s):
            hz = LEGACY_GYRO_HZ
        timing = window_timing(data, hz, origin=t0_s)
    else:
        timing = window_timing(data)
    return arrays, timing


def _track(data, timing, q, b, P, *, Q, R, Qb, trace, offset=0, t0_s=0., gyro_diagnostics=False,
           prefix_hold=None, singular_initial_covariance=False):
    gyro = data["gyro_raw_rad_s"]
    mag_t, mag, field = data["mag_t_s"], data["mag_raw_uT"], data["B_I_uT"]
    qhat = np.empty((len(mag_t) - offset, 4))
    if gyro_diagnostics:
        rates = gyro.copy()
        biases = np.empty((len(qhat), 3))
        # 처음 60개 관측의 상대 자세에는 자이로 바이어스 보정을 적용하지 않았다.
        integrated = np.zeros_like(gyro)
        if offset:
            for group in timing.groups[:offset]:
                for piece in group:
                    if piece.kind == HOLD:
                        integrated[piece.index] += piece.rate(gyro, prefix_hold) * piece.dt
    records = []
    for j in range(offset, len(mag_t) + 1):
        group = timing.groups[j] if j < len(mag_t) else timing.tail
        for piece in group:
            if piece.kind == CORRECTION:
                angle = piece.angle(gyro, prefix_hold)
                q = qnormalize(qmul(q, qexp(angle)))
                if gyro_diagnostics:
                    integrated[piece.index] += angle
                    rates[piece.index] = integrated[piece.index] / piece.full_dt
                continue
            omega = piece.rate(gyro, prefix_hold)
            if gyro_diagnostics:
                if piece.kind == FULL:
                    rates[piece.index] = omega - b
                else:
                    integrated[piece.index] += (omega - b) * piece.dt
                    if piece.kind != HOLD:
                        rates[piece.index] = integrated[piece.index] / piece.full_dt
            q, b, P = mekf_propagate(q, b, P, omega, piece.dt, Q, Qb)
        if j < len(mag_t):
            q, b, P, record = mekf_update(q, b, P, mag[j], field[j], R, trace=trace,
                                         singular_initial_covariance=singular_initial_covariance)
            qhat[j - offset] = q
            if gyro_diagnostics:
                biases[j - offset] = b
            if trace:
                records.append(record)

    history = {}
    if records:
        for key in records[0]:
            history[key] = np.stack([row[key] for row in records])
    result = {
        "mag_t_s": mag_t[offset:].copy(), "qhat_wxyz": qhat,
        "final_time_s": float(data["gyro_t_s"][-1]) if len(gyro) else float(t0_s), "final_q": q, "final_bias_rad_s": b, "final_P": P,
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
    data, timing = _sensor_data(data, t0_s)
    q, b, P = _initial_state(q0, b0, P0)
    if not np.isfinite([Q, Qb, R]).all() or Q < 0 or Qb < 0 or R <= 0:
        raise ValueError("Q와 Qb는 음이 아닌 PSD, R은 양의 측정 분산이어야 합니다.")
    return _track(data, timing, q, b, P, Q=Q, R=R, Qb=Qb, t0_s=t0_s, trace=trace)


def run_mekf_window(data, sigmas, *, initial, trace=False, gyro_diagnostics=False, initial_state=None):
    """한 창의 초기화를 선택한다. initial은 'raw60', 계산해 둔 raw60 결과 또는 {q0, b0, P0}다.

    gyro_diagnostics는 전체 gyro_t_s의 실제 전파 각속도와 추적 구간
    trace_mag_t_s의 사후 바이어스 상태만 추가로 기록한다.
    """
    record = initial_state_record(initial, initial_state, uses_covariance=True)
    qb = 0.0
    if record:
        initial = recorded_mekf_initial(data, initial, record)
        qb = record["initial_state"]["qb_rad2_s3"]
    data, timing = _sensor_data(data, 0.0)
    gyro_t, mag_t = data["gyro_t_s"], data["mag_t_s"]
    if not gyro_t.size:
        raise ValueError("창의 자이로 주기를 결정할 첫 표본이 필요합니다.")
    if isinstance(initial, str):
        if initial != "raw60":
            raise ValueError("initial에는 'raw60' 또는 초기 상태를 지정하세요.")
        initial = acquisition.initialize_raw60(
            data["gyro_raw_rad_s"], data["mag_raw_uT"], data["B_I_uT"], sigmas,
            timing=timing,
        )
    elif not isinstance(initial, Mapping):
        raise TypeError("initial에는 'raw60' 또는 초기 상태 딕셔너리가 필요합니다.")
    gyro_variance, R = sensor_variances(sigmas)
    offset = 0
    prefix = None
    if "q_prefix" in initial:
        offset = acquisition.RAW60_SECONDS * timing.mag_rate_hz
        prefix = np.asarray(initial["q_prefix"], dtype=np.float64)
        if len(mag_t) < offset or prefix.shape != (offset, 4) or not np.isfinite(prefix).all():
            raise ValueError("초기화에는 처음 60초의 자력계 시각별 자세가 필요합니다.")
        q, b, P = _initial_state(initial["q60"], initial["bias60"], initial["P60"])
        Q = gyro_variance / timing.nominal_hz
    else:
        q, b, P = _initial_state(initial["q0"], initial["b0"], initial["P0"])
        Q = gyro_variance * gyro_t[0] if timing.legacy else gyro_variance / timing.nominal_hz

    result = _track(data, timing, q, b, P, Q=Q, R=R, Qb=qb, offset=offset, trace=trace,
                    gyro_diagnostics=gyro_diagnostics, prefix_hold=initial.get("gyro_prefix_hold"),
                    singular_initial_covariance=bool(record and np.any(np.diag(P) == 0)))
    result["initial"] = initial
    result["trace_mag_t_s"] = result["mag_t_s"]
    if prefix is not None:
        result["mag_t_s"] = mag_t.copy()
        result["qhat_wxyz"] = np.concatenate((prefix, result["qhat_wxyz"]))
    return result


def run_raw60_mekf(data, sigmas, *, trace=False):
    """raw60 초기화를 사용하는 기존 호출 방식."""
    return run_mekf_window(data, sigmas, initial="raw60", trace=trace)
