"""참값으로 백색 잡음 모델 또는 V5 온도 모델의 자이로·자력계 측정값을 만든다."""

from .common import make_rng, truth_arrays
from .profiles import profile_enabled, profile_sigmas
from .response import apply_clean, require_no_torquer_current, temperature_at

if "." in __package__:
    from ..configs import stage3
else:
    from configs import stage3


def sensor_rngs(seed, rng_id, window_id=None):
    """자이로·자력계의 서로 다른 센서 번호로 독립 백색 잡음 생성기를 돌려준다.

    rng_id는 설정 파일의 프로파일 번호다. window_id를 주면 같은 창의 잡음을
    따로 재현할 수 있고, 생략하면 두 생성기를 다음 구간에 이어서 쓸 수 있다.
    """
    entropy = (seed, rng_id) if window_id is None else (seed, rng_id, window_id)
    return make_rng(*entropy, stage3.GYRO_WHITE_ID), make_rng(*entropy, stage3.MAG_WHITE_ID)


def _measure(clean, sigma, rng):
    """각 표본·축에 독립 표준정규 난수 z를 뽑아 raw = clean + σ·z를 계산한다."""
    return clean + rng.standard_normal(clean.shape) * sigma


def _measurement_sigmas(profile, noise_scale, gyro_hz):
    """구형 모델의 생략 가능한 enabled를 해석하고 활성 센서의 측정 잡음만 구한다."""
    if not profile_enabled(profile, require_flag=False):
        raise ValueError("측정값을 만들려면 해당 프로파일의 enabled를 true로 지정해야 합니다.")
    if "mag" in profile:
        require_no_torquer_current(profile["mag"])
    return profile_sigmas(profile, noise_scale, gyro_hz=gyro_hz)


def sensor_output(truth, profile, gyro_rng, mag_rng, noise_scale=stage3.NOISE_SCALE, *, channels=("gyro", "mag"), gyro_hz=None):
    """참 각속도와 참 자기장에 백색 잡음을 더해 두 센서의 시각과 측정값을 반환한다.

    sg는 자이로 표본의 표준편차[rad/s], sm은 자력계 표본의 표준편차[µT]다.
    gyro_t_s는 구간의 끝 시각이고 mag_t_s는 자기장을 측정한 순간이다.
    channels로 지정한 센서에서만 잡음을 뽑는다.
    """
    if not channels or set(channels) - {"gyro", "mag"}:
        raise ValueError("백색 잡음 모델에서 생성할 채널을 확인하세요.")
    edges, rates, times, fields = truth_arrays(truth)
    if gyro_hz is None:
        gyro_hz = round(len(rates) / (edges[-1] - edges[0])) if len(rates) else stage3.GYRO_HZ
    sg, sm = _measurement_sigmas(profile, noise_scale, gyro_hz)
    result = {}
    if "gyro" in channels:
        result.update(gyro_t_s=edges[1:].copy(), gyro_raw_rad_s=_measure(rates, sg, gyro_rng))
    if "mag" in channels:
        result.update(mag_t_s=times.copy(), mag_raw_uT=_measure(fields, sm, mag_rng))
    return result


def affine_output(truth, profile, resolved, temperature_config, gyro_rng, mag_rng, noise_scale=stage3.NOISE_SCALE):
    """V5 모델의 (측정값, 진단값)을 반환한다. 모든 시각은 임무 시작부터의 초다.

    상수 또는 사인파 온도를 각 자이로 구간의 중점과 자력계 표본 시각에서 구한다.
    apply_clean은 resolved에 든 교차축 행렬, 감도, 바이어스와 온도 계수를 적용한다.
    그 결과가 clean이고, 여기에 profile의 표준편차로 백색 잡음을 더하면 raw다.
    진단값에는 두 센서의 온도[°C], 온도를 계산한 시각[s], clean 출력이 들어간다.
    """
    edges, rates, times, fields = truth_arrays(truth)
    hz = round(len(rates) / (edges[-1] - edges[0])) if len(rates) else stage3.GYRO_HZ
    sg, sm = _measurement_sigmas(profile, noise_scale, hz)
    midpoints = (edges[:-1] + edges[1:]) / 2.0
    gyro_temp = temperature_at(midpoints, temperature_config)
    mag_temp = temperature_at(times, temperature_config)
    reference = temperature_config["reference_C"]
    clean_g = apply_clean(rates, gyro_temp, resolved["gyro"], reference)
    clean_m = apply_clean(fields, mag_temp, resolved["mag"], reference)
    runtime = {
        "gyro_t_s": edges[1:].copy(),
        "gyro_raw_rad_s": _measure(clean_g, sg, gyro_rng),
        "mag_t_s": times.copy(),
        "mag_raw_uT": _measure(clean_m, sm, mag_rng),
    }
    diagnostics = {
        "gyro_temperature_time_s": midpoints,
        "gyro_temperature_C": gyro_temp,
        "mag_temperature_time_s": times.copy(),
        "mag_temperature_C": mag_temp,
        "gyro_clean_rad_s": clean_g,
        "mag_clean_uT": clean_m,
    }
    return runtime, diagnostics
