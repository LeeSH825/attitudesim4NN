"""실측 창의 구간과 기준값에 센서 응답 및 창별 독립 잡음을 적용한다."""

from numbers import Integral

import numpy as np

from .common import make_rng
from .measurements import _measure
from .profiles import resolve_sensor_profile
from .response import gyro_clean, mag_clean

if "." in __package__:
    from ..configs import stage3
else:
    from configs import stage3


def temperature_terms_status(profile, *, no_temperature_terms):
    """궤도 일조 계산 없이 기준 온도에서 재생할 수 있는지 확인한다."""
    if not isinstance(no_temperature_terms, bool):
        raise ValueError("온도·태양전지·히터 항을 끌지 선택하세요.")
    gyro, mag = profile["gyro"], profile["mag"]
    slopes = ((gyro, "kb_deg_s_per_C"), (mag, "kb_uT_per_C"))
    active = (any(sensor.get("use_temperature", True) and (np.any(sensor[kb]) or np.any(sensor["ks_percent_per_C"]))
                  for sensor, kb in slopes)
              or np.any(mag["platform_sunlit_uT"]) or np.any(mag["platform_heater_uT"]))
    if active and not no_temperature_terms:
        raise ValueError("이 프로파일은 온도 또는 위성 자체 자기장 항을 사용합니다. "
                         "같은 구간 재생에는 ‘온도·태양전지·히터 항 끔(기준 온도로 고정)’을 선택하세요.")
    return "적용" if active else "해당 항 없음"


def _stationary_bias(times, sd, tau, rng):
    """첫 행은 정상분포에서 뽑고 이후의 전이 분산은 실제 두 시각 사이의 간격으로 정한다."""
    if not np.any(sd):
        return np.zeros((len(times), 3))
    dt = np.diff(times)
    decay = np.exp(-dt / tau)
    # 1 − exp(−2Δt/τ)는 Δt/τ가 작아도 유효 자릿수를 보존한다.
    innovation_scale = np.sqrt(-np.expm1(-2.0 * dt / tau))
    bias = rng.standard_normal((len(times), 3)) * sd
    bias[1:] *= innovation_scale[:, None]
    for index, phi in enumerate(decay):
        bias[index + 1] += phi * bias[index]
    return bias


def gyro_white_sigma(profile, dt):
    """각 자이로 적분 구간의 백색 잡음 표준편차 [rad/s]."""
    return np.deg2rad(profile["gyro"]["noise_asd_deg_s_sqrt_hz"]) * np.sqrt(1 / (2 * dt))


def replay_window(profile, timing_arrays, truth, field_reference, *, seed, window_id, realization,
                  no_temperature_terms, field_delta_uT=None):
    """음수 시각의 이력을 포함한 한 창의 자이로·자력계 배열을 독립적으로 생성한다."""
    coefficients = resolve_sensor_profile(profile)
    temperature_terms_status(profile, no_temperature_terms=no_temperature_terms)
    entropy = (seed, profile["rng_id"], window_id, realization)
    if any(isinstance(value, bool) or not isinstance(value, Integral) or value < 0 for value in entropy):
        raise ValueError("시드·프로파일 난수 번호·창 번호·실현 번호는 0 이상의 정수여야 합니다.")

    start = np.asarray(timing_arrays["gyro_start_s"], dtype=np.float64)
    end = np.asarray(timing_arrays["gyro_t_s"], dtype=np.float64)
    mag_time = np.asarray(timing_arrays["mag_t_s"], dtype=np.float64)
    rates = np.asarray(truth["gyro_true_rad_s"], dtype=np.float64)
    field = np.asarray(truth["mag_true_B_uT"], dtype=np.float64)
    if (end.ndim != 1 or start.shape != end.shape or mag_time.ndim != 1
            or rates.shape != (end.size, 3) or field.shape != (mag_time.size, 3)):
        raise ValueError("재생할 자이로 구간과 자력계 시각마다 세 축의 기준값이 필요합니다.")
    if not all(np.isfinite(array).all() for array in (start, end, mag_time, rates, field)):
        raise ValueError("재생할 구간과 센서 기준값은 유한해야 합니다.")
    dt = end - start
    if np.any(dt <= 0) or np.any(np.diff(end) <= 0) or np.any(np.diff(mag_time) <= 0):
        raise ValueError("자이로 구간 길이는 양수이고 센서별 표본 시각은 증가해야 합니다.")

    gyro_bias = _stationary_bias(end, coefficients["gyro_slow_bias_sd_rad_s"], coefficients["gyro_slow_bias_tau_s"],
                                 make_rng(*entropy, stage3.GYRO_BIAS_ID))
    mag_bias = _stationary_bias(mag_time, coefficients["mag_slow_bias_sd_uT"], coefficients["mag_slow_bias_tau_s"],
                                make_rng(*entropy, stage3.MAG_BIAS_ID))
    reference = stage3.REFERENCE_C
    gyro = gyro_clean(rates, reference, gyro_bias, coefficients, reference_C=reference)
    mag = mag_clean(field, reference, mag_bias, 0., coefficients, reference_C=reference,
                    torquer_current_mA=field_reference.get("mag_torquer_current_mA"))
    sigma = gyro_white_sigma(profile, dt)
    noise = make_rng(*entropy, stage3.MAG_WHITE_ID).standard_normal(mag.shape) * coefficients["sigma_mag_uT"]
    raw = {
        "gyro_raw_rad_s": _measure(gyro, sigma[:, None], make_rng(*entropy, stage3.GYRO_WHITE_ID)),
        "mag_raw_uT": mag + noise,
    }
    if field_delta_uT is not None:
        active = np.any(field_delta_uT != 0, axis=1)
        if np.any(active):
            raw["mag_baseline_uT"] = raw["mag_raw_uT"].copy()
            response = mag_clean(field, reference, mag_bias, field_delta_uT, coefficients, reference_C=reference,
                                 torquer_current_mA=field_reference.get("mag_torquer_current_mA"))
            raw["mag_raw_uT"][active] = (response + noise)[active]
    return raw
