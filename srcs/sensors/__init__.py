"""자이로·자력계 측정 모델과 신경망 보정의 공개 인터페이스.

2단계의 자세·환경으로 얻은 iter_truth_chunks(att, env)의 출력을
iter_sensor_chunks에 같은 env와 함께 넘기면 본체 축의 원시 측정값을 얻는다.
프로파일의 오차 계수와 단위 변환은 profiles, 측정식은 response에 있다.
학습된 보정 가중치는 load_sensor로 읽는다.
"""

from .measurements import affine_output, sensor_output, sensor_rngs
from .profiles import load_sensor_config, profile_sigmas, resolve_sensor_profile
from .simulation import iter_sensor_chunks

__all__ = [
    "iter_sensor_chunks", "load_sensor_config", "resolve_sensor_profile",
    "sensor_output", "affine_output", "sensor_rngs", "profile_sigmas",
    "build_sensor", "load_sensor",
]


def __getattr__(name):
    # 원시 측정만 생성하는 실행에서는 PyTorch를 불러올 필요가 없다.
    if name in ("build_sensor", "load_sensor"):
        from . import calibration
        return getattr(calibration, name)
    raise AttributeError(name)
