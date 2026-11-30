"""센서·데이터셋 설정. 값을 바꾼 뒤 새 Python 실행에 적용한다.

센서별 계수, 온도와 활성 프로파일은 이 폴더의 sensor_model.jsonc에서 편집한다.
데이터 생성 원본의 시작 UTC는 해당 실행의 run.json에서 읽는다. 메모리 API에는
같은 실행의 epoch_utc를 명시해야 한다.
"""

from math import isfinite
from numbers import Integral, Real
from pathlib import Path

from .truth import TRUTH_CONFIG


# 입력과 출력. 둘 다 지정하면 python -m srcs.datasets 만으로 저장을 시작할 수 있다.
STAGE2_SOURCE_DIR = None     # 데이터 생성 작업 폴더 또는 results.zip을 푼 폴더
DATASET_OUTPUT_DIR = None    # 새 폴더 또는 빈 폴더
SENSOR_MODEL_PATH = Path(__file__).with_name("sensor_model.jsonc")
RECEIPTS_PATH = Path(__file__).resolve().parents[2] / "data" / "beacon" / "bee1012_bcn_receipts_20261125.csv"

# 측정과 저장. NOISE_SCALE은 백색 잡음의 표준편차에만 곱한다.
WEB_DATASET_ENABLED = False  # 생성한 센서 데이터셋을 웹 결과 ZIP에도 포함할지 정하는 초기값.
WEB_DEFAULT_SENSOR_TYPES = ("gyro", "mag")  # 처음 배치할 센서 종류. ()이면 센서 추가 대화상자에서 시작한다.
WINDOW_S = 600               # 한 창의 길이 [s]. 3600도 지원한다.
SEED = 11                    # 임무 전체의 기준 시드
NOISE_SCALE = 1.0
GYRO_HZ = TRUTH_CONFIG["gyro_rate_hz"]  # 자이로 주파수는 참값 생성과 공유하므로 truth.py에서 변경한다.
MAG_HZ = TRUTH_CONFIG["mag_rate_hz"]    # v1 데이터셋은 정수 초마다 자력계 1표본을 저장한다.

# 센서 종류별 생성 화면과 저장 형식. 키는 sensor_model.jsonc의 장치별 계수 그룹 이름이다.
# default_profile에 장치 이름을 적으면 웹에서 그 프로파일을 먼저 선택한다.
# None은 설정 파일에서 처음 활성화한 장치를 사용한다. 온도 초기값은 해당 장치의 계수를 따른다.
SENSOR_TYPES = {
    "gyro": {"label": "Gyro · 자이로", "default_profile": None, "supports_temperature": True,
             "legacy_field": "gyro_asd_deg_s_sqrt_hz", "sigma_key": "gyro_rad_s"},
    "mag": {"label": "Mag · 자력계", "default_profile": None, "supports_temperature": True,
            "legacy_field": "mag_output_rms_uT", "sigma_key": "mag_uT"},
}
# 분할. 비콘 TEST 창 양옆을 제외한 뒤 시간순으로 TRAIN/VAL을 나눈다.
TRAIN_FRACTION = 0.8
GUARD_WINDOWS = 1              # TEST 좌우에서 제외할 이웃 창 개수
GUARD_TRAIN_VAL_BOUNDARY = True  # TRAIN의 마지막 창도 완충 구간으로 사용
VALIDATION_SELECTION_LIMIT = 16
TAIL_POLICY = "discard"        # v1에서 지원하는 정책. 불완전한 마지막 창은 제외한다.

# 물리 모델과 단위 규약. 확장 센서 모델의 기준 온도는 JSONC의 reference_C가 정한다.
EARTH_RADIUS_M = 6_378_137.0    # 원통 그림자 모델의 지구 반경 [m]
NONLINEAR_REFERENCE_UT = 50.0  # 계수가 정의된 입력 [µT]. 변경 시 JSONC의 *_at_50uT 이름과 값도 맞춘다.
REFERENCE_C = 25.0             # 독립 V5 함수 호출의 기준 온도 [°C]

# 독립 V5 검산을 실행할 때 affine_output의 temperature_config에 하나를 선택해 넘긴다.
# 센서 데이터셋의 확장 모델은 sensor_model.jsonc의 그림자 온도 이력을 사용한다.
V5_TEMPERATURE_CONFIGS = {
    "constant": {"kind": "constant", "value_C": 25.0, "reference_C": REFERENCE_C},
    "sinusoid": {"kind": "sinusoid", "mean_C": 25.0, "amplitude_C": 15.0,
                 "period_s": 6000.0, "phase_rad": 0.0, "reference_C": REFERENCE_C},
}

# PCG64 독립 난수열 번호. 백색 잡음은 창별, 느린 바이어스는 임무 전체에서 이어진다.
GYRO_WHITE_ID = 1
MAG_WHITE_ID = 2
GYRO_BIAS_ID = 3
MAG_BIAS_ID = 4


def sensor_types_for_model(*, native):
    """확장 모델의 센서 또는 과거 잡음 전용 형식에서 계수 필드가 있는 센서를 반환한다."""
    if native:
        return SENSOR_TYPES
    return {kind: entry for kind, entry in SENSOR_TYPES.items() if entry.get("legacy_field")}


def validate_sensor_settings():
    """센서 데이터셋 생성 전에 표본 격자, 물리량과 독립 난수열 번호를 확인한다."""
    if isinstance(GYRO_HZ, bool) or not isinstance(GYRO_HZ, Integral) or GYRO_HZ < 1:
        raise ValueError("자이로 주파수는 양의 정수 Hz여야 합니다.")
    if isinstance(MAG_HZ, bool) or not isinstance(MAG_HZ, Integral) or MAG_HZ != 1:
        raise ValueError("센서 데이터셋 v1 형식은 1 Hz 자력계 참값이 필요합니다. configs/truth.py를 확인하세요.")
    for name, value in (("EARTH_RADIUS_M", EARTH_RADIUS_M), ("NONLINEAR_REFERENCE_UT", NONLINEAR_REFERENCE_UT)):
        if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value <= 0:
            raise ValueError(f"{name}에는 유한한 양수를 지정해야 합니다.")
    if isinstance(REFERENCE_C, bool) or not isinstance(REFERENCE_C, Real) or not isfinite(REFERENCE_C):
        raise ValueError("V5 기준 온도는 유한한 수여야 합니다.")
    stream_ids = (GYRO_WHITE_ID, MAG_WHITE_ID, GYRO_BIAS_ID, MAG_BIAS_ID)
    if any(isinstance(i, bool) or not isinstance(i, Integral) or i < 0 for i in stream_ids):
        raise ValueError("센서 난수열 번호는 0 이상의 정수여야 합니다.")
    if len(set(stream_ids)) != len(stream_ids):
        raise ValueError("자이로·자력계의 백색 잡음과 바이어스 난수열 번호는 모두 달라야 합니다.")
