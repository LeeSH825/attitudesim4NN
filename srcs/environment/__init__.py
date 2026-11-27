"""지구 궤도 전파와 환경 계산의 공개 인터페이스."""

if "." in __package__:
    from ..api import environment_from_states, propagate_environment
    from ..configs.environment import DYNAMICS_CONFIG, EPHEMERIS_CONFIG, MAGNETIC_FIELD_CONFIG, SAMPLING_CONFIG
    from ..configs.spacecraft import SPACECRAFT_CONFIG
else:
    from api import environment_from_states, propagate_environment
    from configs.environment import DYNAMICS_CONFIG, EPHEMERIS_CONFIG, MAGNETIC_FIELD_CONFIG, SAMPLING_CONFIG
    from configs.spacecraft import SPACECRAFT_CONFIG

__all__ = [
    "propagate_environment",
    "environment_from_states",
    "DYNAMICS_CONFIG",
    "EPHEMERIS_CONFIG",
    "MAGNETIC_FIELD_CONFIG",
    "SAMPLING_CONFIG",
    "SPACECRAFT_CONFIG",
]
