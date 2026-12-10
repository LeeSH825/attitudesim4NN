"""BEE-1012 센서의 JSONC 설정을 읽고, 각 프로파일의 계수를 측정식의 단위로 변환한다.

load_sensor_config() 결과에서 config["profiles"][이름]을 고른 뒤
resolve_sensor_profile()에 넘긴다. 반환값 si는 response.py의 센서 응답식과
processes.py의 느린 바이어스 및 위성 자체 자기장 계산에 쓰인다.
"""

import json
from collections.abc import Mapping
from math import isfinite
from numbers import Integral, Real
from pathlib import Path

import numpy as np


if "." in __package__:
    from ..configs.stage3 import GYRO_HZ, NOISE_SCALE, NONLINEAR_REFERENCE_UT, SENSOR_MODEL_PATH
else:
    from configs.stage3 import GYRO_HZ, NOISE_SCALE, NONLINEAR_REFERENCE_UT, SENSOR_MODEL_PATH


SENSOR_MODEL_SCHEMA = "bee1012-sensor-model-v1"
GRACEFO_SENSOR_MODEL_PATH = SENSOR_MODEL_PATH.with_name("sensor_model_gracefo.jsonc")
GRACEFO_SATELLITES = {
    "GRACE-FO 1 (Astrix 120 · TFM100SH)": "GF1",
    "GRACE-FO 2 (Astrix 120 · TFM100SH)": "GF2",
}

# 키 이름에 기준 자기장의 단위를 포함해 기존 50 µT 계수를 다른 크기로 오해하지 않도록 한다.
_MAG_A2_KEY = f"nonlinear_a2_uT_at_{NONLINEAR_REFERENCE_UT:g}uT"
_MAG_A3_KEY = f"nonlinear_a3_uT_at_{NONLINEAR_REFERENCE_UT:g}uT"
_CROSS_KEYS = {"cross_percent", "cross_deg"}
_MAG_MATRICES = {"matrix_A": (3, 3), "torquer_C_uT_per_mA": (3, 6)}
_VECTOR_KEYS = {
    "gyro": {"b0_deg_s", "scale_percent", "kb_deg_s_per_C", "ks_percent_per_C",
             "slow_bias_sd_deg_s"},
    "mag": {"b0_uT", "scale_percent", "kb_uT_per_C", "ks_percent_per_C",
            "slow_bias_sd_uT", "platform_sunlit_uT", "platform_heater_uT",
            _MAG_A2_KEY, _MAG_A3_KEY},
}
_SCALAR_KEYS = {
    "gyro": {"noise_asd_deg_s_sqrt_hz", "slow_bias_tau_s"},
    "mag": {"noise_rms_uT", "slow_bias_tau_s", "heater_period_s", "heater_duty",
            "heater_phase_s"},
}


def _without_line_comments(source):
    """JSONC에서 문자열 밖의 // 줄 주석만 지운다. 문자열 안의 URL과 이스케이프는 보존한다."""
    chars = []
    quoted = escaped = comment = False
    for index, char in enumerate(source):
        if comment:
            if char not in "\r\n":
                continue
            comment = False
        elif not quoted and source.startswith("//", index):
            comment = True
            continue
        chars.append(char)
        if escaped:
            escaped = False
        elif quoted and char == "\\":
            escaped = True
        elif char == '"':
            quoted = not quoted
    return "".join(chars)


def _reject_constant(token):
    """JSON 설정에 NaN, Infinity 또는 -Infinity가 들어 있으면 읽기를 중단한다."""
    raise ValueError(f"JSON 설정에서 사용할 수 없는 수입니다: {token}")


def _object(value, path):
    """해당 설정 경로에 JSON 객체(딕셔너리)가 있는지 확인한다."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{path}에는 설정 객체가 필요합니다.")
    return value


def _number(value, path):
    """계수 한 개가 유한한 수인지 검사한다. 참·거짓 값은 수로 받지 않는다."""
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{path}은 유한한 수여야 합니다.")
    return value


def _validate_sensor(sensor, kind, path, *, allow_null):
    """자이로 또는 자력계의 필수 키, xyz 벡터 길이, 각 계수의 허용 범위를 검사한다.

    설정 파일을 읽을 때는 미확정 계수(null)를 보존하고, 계산용 계수를 만들 때는
    값이 미정인 항목의 경로를 오류로 알린다.
    """
    _object(sensor, path)
    required = _VECTOR_KEYS[kind] | _SCALAR_KEYS[kind]
    unknown = sensor.keys() - required - _CROSS_KEYS - {"use_temperature"}
    if kind == "mag":
        unknown -= _MAG_MATRICES.keys()
    if unknown:
        raise ValueError(f"{path}에 정의되지 않은 항목이 있습니다: {', '.join(sorted(unknown))}")
    missing = required - sensor.keys()
    if missing:
        raise ValueError(f"{path}에 필요한 항목이 빠졌습니다: {', '.join(sorted(missing))}")
    if len(_CROSS_KEYS & sensor.keys()) != 1:
        raise ValueError(f"{path}에는 cross_percent와 cross_deg 중 하나만 지정해야 합니다.")

    for key, value in sensor.items():
        field = f"{path}.{key}"
        if key in _MAG_MATRICES:
            rows, cols = _MAG_MATRICES[key]
            elements = np.asarray(value, dtype=object)
            if elements.shape != (rows, cols):
                raise ValueError(f"{field}에는 {rows}행 {cols}열의 계수 행렬을 지정하세요.")
            for element in elements.flat:
                _number(element, field)
            continue
        if key == "use_temperature":
            if not isinstance(value, bool):
                raise ValueError(f"{field}에는 true 또는 false를 지정해야 합니다.")
            continue
        if value is None:
            if allow_null:
                continue
            raise ValueError(f"{field}의 계수가 미확정(null)입니다.")
        if key in _SCALAR_KEYS[kind]:
            _number(value, field)
        else:
            if not isinstance(value, (list, tuple, np.ndarray)) or np.shape(value) != (3,):
                raise ValueError(f"{field}에는 세 축의 수를 지정해야 합니다.")
            for element in value:
                _number(element, field)

        if key in {"slow_bias_tau_s", "heater_period_s"} and value <= 0:
            raise ValueError(f"{field}은 양수여야 합니다.")
        if key == "heater_duty" and not 0 <= value <= 1:
            raise ValueError(f"{field}은 0에서 1 사이여야 합니다.")
        if key.startswith(("noise_", "slow_bias_sd_")) and np.any(np.asarray(value) < 0):
            raise ValueError(f"{field}은 0 이상이어야 합니다.")
    if "matrix_A" in sensor:
        for key in {"scale_percent", *_CROSS_KEYS} & sensor.keys():
            if sensor[key] is None or np.any(sensor[key]):
                raise ValueError("자력계 전체 응답 행렬을 쓰면 척도와 교차축 계수가 모두 0이어야 합니다.")
    # 스위치가 없던 v1 프로파일은 항상 온도 항을 사용했다. 입력을 바꾸지 않고
    # 당시 의미를 복원해 데이터셋의 profiles.json에도 선택을 명시한다.
    return sensor if "use_temperature" in sensor else {**sensor, "use_temperature": True}


def profile_enabled(profile, *, require_flag, name="profile"):
    """확장 모델은 enabled를 명시하고, 구형 잡음·V5 모델에서는 등록 자체가 활성 상태다."""
    if "enabled" not in profile and not require_flag:
        return True
    enabled = profile.get("enabled")
    if not isinstance(enabled, bool):
        raise ValueError(f"{name}.enabled에는 true 또는 false를 지정해야 합니다.")
    return enabled


def validate_profiles(config):
    """파일과 메모리 입력에 같은 검사를 적용하고 실제 계산에 쓰는 설정을 반환한다.

    확장 모델에서는 enabled를 명시한다. 원본 잡음 전용 형식은 enabled 항목
    없이 프로파일을 등록하며, 등록한 프로파일은 모두 사용 대상이다.
    """
    _object(config, "config")
    native = config.get("schema") == SENSOR_MODEL_SCHEMA
    if native:
        _number(config.get("reference_C"), "reference_C")
        temperature = _object(config.get("temperature"), "temperature")
        if temperature.get("kind") != "eclipse_lag":
            raise ValueError("temperature.kind에는 eclipse_lag를 지정해야 합니다.")
        for key in ("sunlit_C", "eclipse_C", "tau_s"):
            _number(temperature.get(key), f"temperature.{key}")
        if temperature["tau_s"] <= 0:
            raise ValueError("temperature.tau_s는 양수여야 합니다.")
    rng_ids = set()
    native_profiles = {}
    for name, profile in _object(config.get("profiles"), "profiles").items():
        _object(profile, name)
        enabled = profile_enabled(profile, require_flag=native, name=name)
        rng_id = profile.get("rng_id")
        if isinstance(rng_id, bool) or not isinstance(rng_id, Integral) or rng_id < 0:
            raise ValueError(f"{name}.rng_id에는 0 이상의 정수를 지정해야 합니다.")
        if rng_id in rng_ids:
            raise ValueError(f"{name}.rng_id 값 {rng_id}을 다른 프로파일도 사용합니다.")
        rng_ids.add(rng_id)
        if native:
            checked = dict(profile)
            for kind in ("gyro", "mag"):
                checked[kind] = _validate_sensor(profile.get(kind), kind, f"{name}.{kind}", allow_null=True)
            native_profiles[name] = checked
        else:
            if "gyro" in profile or "mag" in profile or "gyro_asd_deg_s_sqrt_hz" not in profile:
                raise ValueError(f"확장 모델에는 schema={SENSOR_MODEL_SCHEMA}가 필요합니다. "
                                 f"잡음 전용 형식에서는 {name}에 잡음 계수를 직접 지정합니다.")
            if enabled:
                _nominal_sigmas(profile)
    return {**config, "profiles": native_profiles} if native else config


def load_sensor_config(path=SENSOR_MODEL_PATH):
    """srcs/configs의 기본 프로파일 또는 지정한 JSON(C)을 원래 단위 그대로 읽는다."""
    source = Path(path).read_text(encoding="utf-8")
    config = json.loads(_without_line_comments(source), parse_constant=_reject_constant)
    return validate_profiles(config)


def _nominal_sigmas(profile, gyro_hz=GYRO_HZ):
    """센서 사양에 해당하는 축별 백색 잡음 표준편차를 구한다."""
    if "gyro_asd_deg_s_sqrt_hz" in profile:  # 구형 V5는 오차 계수와 별도로 잡음 사양을 최상위에 둔다.
        asd = _number(profile["gyro_asd_deg_s_sqrt_hz"], "gyro_asd_deg_s_sqrt_hz")
        rms = _number(profile.get("mag_output_rms_uT"), "mag_output_rms_uT")
    else:
        asd = _number(profile["gyro"].get("noise_asd_deg_s_sqrt_hz"), "noise_asd_deg_s_sqrt_hz")
        rms = _number(profile["mag"].get("noise_rms_uT"), "noise_rms_uT")
    if min(asd, rms) < 0:
        raise ValueError("잡음 밀도와 RMS는 0 이상이어야 합니다.")
    return np.deg2rad(asd) * np.sqrt(gyro_hz / 2), rms


def profile_sigmas(profile, noise_scale=NOISE_SCALE, *, gyro_hz=GYRO_HZ):
    """측정식 raw = clean + σ·z에 넣을 축당 백색 잡음 표준편차 (σ_g, σ_m)를 구한다.

    자이로는 잡음 밀도[°/s/√Hz]를 rad/s/√Hz로 바꾸고 표본 주파수의 절반인
    대역폭[Hz]의 제곱근을 곱한다. 자력계는 출력 RMS[µT]를 사용한다.
    마지막으로 두 센서에 실험별 noise_scale을 곱한다.
    """
    sigma_gyro, sigma_mag = _nominal_sigmas(profile, gyro_hz)
    if _number(noise_scale, "noise_scale") < 0:
        raise ValueError("noise_scale은 0 이상이어야 합니다.")
    return sigma_gyro * noise_scale, sigma_mag * noise_scale


def _affine(sensor, unit, factor):
    """축별 응답 y = (x @ C.T) * (1 + s + ks·ΔT) + b0 + kb·ΔT 의 계수를 만든다.

    ΔT는 측정 온도와 reference_C의 차이[°C]다. s와 ks는 감도 오차와 그 온도
    기울기이므로 %와 %/°C를 각각 100으로 나눈다. b0와 kb는 기준 바이어스와
    그 온도 기울기다. 자이로에는 factor = π/180을 곱해 °/s를 rad/s로 바꾸고,
    자력계에는 factor = 1을 써서 µT를 유지한다.
    """
    # 교차축 오차가 %이면 혼입 비율로, 각도 θ[°]이면 tan(θ)로 바꿔 C에 넣는다.
    if "cross_percent" in sensor:
        cross = np.asarray(sensor["cross_percent"], dtype=float) / 100
    else:
        cross = np.tan(np.deg2rad(np.asarray(sensor["cross_deg"], dtype=float)))
    alignment = np.eye(3)
    # 설정 순서 (xy, xz, yz)에서 xy는 입력 y가 출력 x에 섞이는 비율이다.
    # 감도 배율을 곱하기 전의 x축 값은 x_mix = x + C[0,1]·y + C[0,2]·z 이다.
    alignment[0, 1], alignment[0, 2], alignment[1, 2] = cross
    coeffs = {
        "b0": np.asarray(sensor[f"b0_{unit}"], dtype=float) * factor,
        "s": np.asarray(sensor["scale_percent"], dtype=float) / 100,
        "kb": np.asarray(sensor[f"kb_{unit}_per_C"], dtype=float) * factor,
        "ks": np.asarray(sensor["ks_percent_per_C"], dtype=float) / 100,
        "C": alignment,
    }
    # 기존 SI 계수 사전은 온도 항을 항상 사용한다. 끌 때에도 kb·ks 값은 보존한다.
    if not sensor["use_temperature"]:
        coeffs["use_temperature"] = False
    if "matrix_A" in sensor:
        coeffs["C"] = np.asarray(sensor["matrix_A"], dtype=float)
    if "torquer_C_uT_per_mA" in sensor:
        coeffs["torquer_C_uT_per_mA"] = np.asarray(sensor["torquer_C_uT_per_mA"], dtype=float)
    return coeffs


def resolve_sensor_profile(profile, *, gyro_hz=GYRO_HZ):
    """활성 프로파일 하나를 자이로[rad/s]·자력계[µT] 계산에 쓸 계수 사전으로 변환한다.

    gyro와 mag에는 각각 _affine()의 계수가 들어간다. 나머지 키는 백색 잡음,
    시간에 따라 변하는 바이어스, 위성 자체 자기장과 자력계 비선형 응답에 쓰인다.
    """
    gyro = _validate_sensor(profile.get("gyro"), "gyro", "gyro", allow_null=False)
    mag = _validate_sensor(profile.get("mag"), "mag", "mag", allow_null=False)
    if not profile_enabled(profile, require_flag=True):
        raise ValueError("센서 계수를 사용하려면 해당 프로파일의 enabled를 true로 지정해야 합니다.")
    sigma_gyro, sigma_mag = _nominal_sigmas(profile, gyro_hz)
    radians_per_degree = np.pi / 180
    return {
        "gyro": _affine(gyro, "deg_s", radians_per_degree),
        "mag": _affine(mag, "uT", 1.0),
        "sigma_gyro_rad_s": sigma_gyro,
        "sigma_mag_uT": sigma_mag,
        # slow_bias()에서 sd는 정상상태의 축별 표준편차, tau_s는 상관시간이다.
        # 시간 간격 Δt 뒤에 남는 이전 바이어스의 비율은 exp(−Δt/tau_s)이다.
        "gyro_slow_bias_sd_rad_s": np.asarray(gyro["slow_bias_sd_deg_s"], dtype=float) * radians_per_degree,
        "gyro_slow_bias_tau_s": gyro["slow_bias_tau_s"],
        "mag_slow_bias_sd_uT": np.asarray(mag["slow_bias_sd_uT"], dtype=float),
        "mag_slow_bias_tau_s": mag["slow_bias_tau_s"],
        # 자체 자기장[µT] = 일조 여부 × 태양전지 벡터 + 히터 작동 여부 × 히터 벡터.
        # heater_duty는 한 주기 중 켜진 비율, heater_phase_s는 주기의 시작 위상[초]이다.
        "platform_sunlit_uT": np.asarray(mag["platform_sunlit_uT"], dtype=float),
        "platform_heater_uT": np.asarray(mag["platform_heater_uT"], dtype=float),
        "heater_period_s": mag["heater_period_s"],
        "heater_duty": mag["heater_duty"],
        "heater_phase_s": mag["heater_phase_s"],
        # 기준 자기장에서의 오차 A2, A3를 a2·B² + a3·B³에 쓰도록 단위를 바꾼다.
        "nonlinear_a2": np.asarray(mag[_MAG_A2_KEY], dtype=float) / NONLINEAR_REFERENCE_UT**2,
        "nonlinear_a3": np.asarray(mag[_MAG_A3_KEY], dtype=float) / NONLINEAR_REFERENCE_UT**3,
    }
