"""BEE-1012 참값의 표본 주파수와 한 번에 생성할 구간 길이."""

from numbers import Integral


TRUTH_CONFIG = {
    "gyro_rate_hz": 10,          # 자세 경계와 구간 평균 각속도
    "mag_rate_hz": 1,            # 자력계 순간값. 각 표본은 자이로 경계와 일치한다.
    "chunk_duration_s": 86_400,  # 28일 실행을 하루씩 생성
}


def resolve_truth_config(cfg=None):
    overrides = {} if cfg is None else cfg.get("truth", {})
    settings = {**TRUTH_CONFIG, **overrides}
    unknown = settings.keys() - {"gyro_rate_hz", "mag_rate_hz", "chunk_duration_s"}
    if unknown:
        raise ValueError(f"Unknown truth setting(s) {sorted(unknown)}")
    for key, value in settings.items():
        if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
            raise ValueError(f"truth.{key} must be a positive integer")
        settings[key] = int(value)
    if settings["gyro_rate_hz"] % settings["mag_rate_hz"]:
        raise ValueError("truth.gyro_rate_hz must be a multiple of truth.mag_rate_hz")
    return settings
