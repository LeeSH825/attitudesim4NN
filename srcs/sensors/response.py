"""본체 좌표계 참값에 센서 오차를 적용한다. clean은 백색 잡음을 더하기 직전의 값이다."""

import numpy as np

if "." in __package__:
    from ..configs import stage3
else:
    from configs import stage3


def temperature_at(t, temperature_config):
    """기본 V5 모델에서 임무 시각 t [s]에 해당하는 온도 [°C]를 구한다.

    상수 모드는 value_C를 지정한다. 사인파 모드는 mean_C, amplitude_C, period_s와 phase_rad를
    모두 지정하며 T(t) = mean_C + amplitude_C × sin(2π t / period_s + phase_rad)를 쓴다.
    그림자에 따른 확장 모델의 온도는 processes.temperature_series에서 구한다.
    """
    t = np.asarray(t, dtype=np.float64)
    kind = temperature_config["kind"]
    if kind == "constant":
        return np.full(t.shape, temperature_config["value_C"], dtype=np.float64)
    if kind == "sinusoid":
        period = temperature_config["period_s"]
        if period <= 0:
            raise ValueError("온도 사인파의 주기 period_s는 양수여야 합니다.")
        phase = 2.0 * np.pi * t / period + temperature_config["phase_rad"]
        return temperature_config["mean_C"] + temperature_config["amplitude_C"] * np.sin(phase)
    raise ValueError(f"지원하지 않는 V5 온도 모델입니다: {kind!r}")


def apply_clean(x, T, coeffs, reference_C=stage3.REFERENCE_C):
    """입력 x에 교차축 감도, 온도에 따른 축별 감도와 바이어스를 적용한다.

    표본 하나의 출력축 i에 대해 다음 식을 계산한다. ΔT = T − reference_C [°C]다.
        y_i = (1 + s_i + ks_i × ΔT) × Σ_j C[i,j] x_j + b0_i + kb_i × ΔT
    해당 센서의 use_temperature가 false면 ΔT를 0으로 두어 온도에 따른 두 항만 끈다.
    s는 기준 온도의 감도 오차(무차원), ks는 감도 변화율 [1/°C]이다.
    b0는 기준 온도의 바이어스 [자이로 rad/s, 자력계 µT], kb는 °C당 바이어스 변화량이다.
    coeffs는 profiles.resolve_sensor_profile에서 단위를 변환한 gyro 또는 mag 계수 묶음이다.
    """
    x = np.asarray(x, dtype=np.float64)
    # T는 시각당 값 하나다. 마지막 차원을 추가하면 같은 ΔT로 세 축의 감도·바이어스를 계산한다.
    temperatures = np.asarray(T, dtype=np.float64)
    # 구형 V5의 계수 사전에는 스위치가 없고 항상 실제 온도차를 사용한다.
    delta = temperatures - reference_C if coeffs.get("use_temperature", True) else np.zeros_like(temperatures)
    delta = delta[..., None]
    gain = 1.0 + np.asarray(coeffs["s"], dtype=np.float64) + coeffs["ks"] * delta
    # C[i,j]는 입력축 j가 출력축 i에 섞이는 비율이다. x의 각 행이 xyz 표본이므로 C.T를 곱한다.
    mixed = x @ np.asarray(coeffs["C"], dtype=np.float64).T
    return mixed * gain + coeffs["b0"] + coeffs["kb"] * delta


def mag_nonlinear(B, si):
    """축마다 자기장 B [µT]의 비선형 오차 f(B) = a2·B² + a3·B³ [µT]를 계산한다.

    R은 configs/stage3.py의 NONLINEAR_REFERENCE_UT다. 기본 R=50 µT에서 JSONC의
    nonlinear_a2_uT_at_50uT와 nonlinear_a3_uT_at_50uT는 입력 +R에서 각 항이 만드는
    오차 [µT]다. si의 a2와 a3는 이 값을 각각 R²와 R³으로 나눈 계수다.
    """
    B = np.asarray(B, dtype=np.float64)
    return si["nonlinear_a2"] * B**2 + si["nonlinear_a3"] * B**3


def additive_bias(temperature, slow, coeffs, reference_C=stage3.REFERENCE_C):
    """센서 출력축의 기준 온도 오프셋과 온도 의존 오프셋, 느린 바이어스의 합."""
    offset = coeffs["b0"]
    if coeffs.get("use_temperature", True):
        delta = np.asarray(temperature, dtype=np.float64) - reference_C
        offset = offset + delta[:, None] * coeffs["kb"]
    return offset + slow


def gyro_additive_bias(T_g, b_g, si, reference_C=stage3.REFERENCE_C):
    return additive_bias(T_g, b_g, si["gyro"], reference_C)


def gyro_clean(omega, T_g, b_g, si, reference_C=stage3.REFERENCE_C):
    """자이로 출력 [rad/s] = apply_clean(ω, T_g) + b_g.

    ω는 자이로 표본 구간의 본체 평균 각속도, T_g는 구간 중점 온도 [°C],
    b_g는 그 표본의 느린 바이어스 [rad/s]다.
    """
    return apply_clean(omega, T_g, si["gyro"], reference_C) + b_g


def require_no_torquer_current(mag):
    """토커 전류 입력이 없는 생성기에 전류 의존 프로파일을 넘겼는지 검사한다."""
    if "torquer_C_uT_per_mA" in mag and np.any(mag["torquer_C_uT_per_mA"]):
        raise ValueError("토커 전류 계수는 기록된 토커 전류가 있는 같은 구간 재생에서만 쓸 수 있습니다.")


def mag_clean(m_B, T_m, b_m, m_p, si, reference_C=stage3.REFERENCE_C, *, torquer_current_mA=None):
    """자력계 출력 [µT] = apply_clean(B_s, T_m) + C·I + f(B_s) + b_m.

    m_B는 본체 좌표계로 회전한 지구 자기장이고, m_p는 위성 전류가 만드는
    본체 자기장이다. T_m은 측정 순간의 온도 [°C], b_m은 느린 바이어스 [µT]다.
    """
    # 센서에 실제로 걸리는 B_s는 두 자기장의 합이다. 기본 응답과 비선형 항 모두 이 합을 입력받는다.
    sensed_field = np.asarray(m_B, dtype=np.float64) + m_p
    affine_field = apply_clean(sensed_field, T_m, si["mag"], reference_C)
    if "torquer_C_uT_per_mA" in si["mag"]:
        if torquer_current_mA is None:
            require_no_torquer_current(si["mag"])
        else:
            # 전류 열 순서 1A, 2A, 3A, 1B, 2B, 3B. 출력축의 가산 항이므로 A를 다시 곱하지 않는다.
            message = "자력계 표본마다 유한한 토커 전류 6개(mA)가 필요합니다."
            try:
                current = np.asarray(torquer_current_mA)
            except (TypeError, ValueError) as exc:
                raise ValueError(message) from exc
            if (current.shape != (*sensed_field.shape[:-1], 6) or current.dtype.kind not in "fiu"
                    or not np.isfinite(current).all()):
                raise ValueError(message)
            affine_field += current @ si["mag"]["torquer_C_uT_per_mA"].T
    return affine_field + mag_nonlinear(sensed_field, si) + b_m
