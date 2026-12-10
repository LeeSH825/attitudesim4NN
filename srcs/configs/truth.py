"""BEE-1012 참값의 표본 주파수와 한 번에 생성할 구간 길이."""

from numbers import Integral
from typing import NamedTuple


TRUTH_CONFIG = {
    "chunk_duration_s": 86_400,  # 28일 실행을 하루씩 생성
}


class SamplingRates(NamedTuple):
    gyro: int
    mag: int

    @classmethod
    def checked(cls, gyro, mag):
        if any(isinstance(v, bool) or not isinstance(v, Integral) or v < 1 for v in (gyro, mag)):
            raise ValueError("자이로와 자력계 표본 주파수에 양의 정수 Hz를 입력하세요.")
        if gyro % mag:
            raise ValueError("자이로 주파수는 자력계 주파수의 정수배여야 합니다.")
        return cls(int(gyro), int(mag))


LEGACY_RATES = SamplingRates(10, 1)


def resolve_truth_config(cfg=None):
    overrides = {} if cfg is None else cfg.get("truth", {})
    settings = {**TRUTH_CONFIG, **overrides}
    unknown = settings.keys() - {"gyro_rate_hz", "mag_rate_hz", "chunk_duration_s"}
    if unknown:
        raise ValueError(f"알 수 없는 참값 설정입니다: {sorted(unknown)}")
    rates = SamplingRates.checked(settings.get("gyro_rate_hz"), settings.get("mag_rate_hz"))
    width = settings["chunk_duration_s"]
    if isinstance(width, bool) or not isinstance(width, Integral) or width < 1:
        raise ValueError("참값 생성 구간 길이에 양의 정수 초를 입력하세요.")
    return {"gyro_rate_hz": rates.gyro, "mag_rate_hz": rates.mag, "chunk_duration_s": int(width)}
