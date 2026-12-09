"""필터 분석 화면과 실행 요청이 공유하는 센서·필터 선택 규약."""

from dataclasses import asdict, dataclass
from math import isfinite

from srcs.attitude.quaternion import qnormalize
from srcs.datasets.windows import profile_filename
from srcs.filters.acquisition import DEFAULT_INITIAL_Q_WXYZ, RAW60_SECONDS
from srcs.training.options import RECORDED_STARTS, START_MODES, validate_initial_state
from .filter_data import recorded_start_metadata, require_recorded_start
from .stage9_checkpoints import get_stage9_run, stage9_catalog


# 같은 측정 창을 서로 다른 장치로 비교할 때 공통으로 쓰는 필터 가정. 표본당, 축당 1σ.
DEFAULT_GYRO_SIGMA_RAD_S = 0.001
DEFAULT_MAG_SIGMA_UT = 1.0
DEFAULT_INITIAL_GAIN_SCALE = 1.0

# PROPOSED에는 특징을 전달할 때만 거치는 FiLM 층이 있다.
FILM_CHECKPOINT = "PROPOSED"


_CHOICES = {
    "models": {
        "none": "보정 없음 (원시값)",
        "SENSOR_NN_MEKF": "SENSOR_NN_MEKF",
        "FROZEN_SENSOR_SPLIT": "FROZEN_SENSOR_SPLIT",
        "PROPOSED": "PROPOSED",
    },
    "weights_sets": {"600s": "600초 가중치", "3600s": "3600초 가중치"},
    "baselines": {"mekf": "MEKF", "split_kalmannet": "Split-KalmanNet"},
    "split_gain_modes": {"checkpoint": "학습된 가중치", "initial": "학습 전 초기 이득"},
    "split_models": {"RAW_SPLIT": "RAW_SPLIT", "FROZEN_SENSOR_SPLIT": "FROZEN_SENSOR_SPLIT", "PROPOSED": "PROPOSED"},
    "film_modes": {"off": "보정 특징 안 줌", "on": "FiLM"},
}


def filter_options():
    options = {"filter_noise_defaults": {"gyro_sigma_rad_s": DEFAULT_GYRO_SIGMA_RAD_S,
                                         "mag_sigma_uT": DEFAULT_MAG_SIGMA_UT},
               "initial_q_wxyz": list(DEFAULT_INITIAL_Q_WXYZ), "initial_gain_scale": DEFAULT_INITIAL_GAIN_SCALE}
    for group, choices in _CHOICES.items():
        options[group] = [{"id": key, "label": label, "available": True} for key, label in choices.items()]
    for checkpoint in options["split_models"]:
        checkpoint["film"] = checkpoint["id"] == FILM_CHECKPOINT
    options["stage9_runs"], options["stage9_warnings"] = stage9_catalog()
    return options


@dataclass(frozen=True)
class SensorSelection:
    profile: str
    model: str
    weights_set: str


@dataclass(frozen=True)
class FilterConfig:
    gyro: SensorSelection
    mag: SensorSelection
    baseline: str
    film: bool
    initial: str
    gyro_sigma_rad_s: float | None = DEFAULT_GYRO_SIGMA_RAD_S
    mag_sigma_uT: float | None = DEFAULT_MAG_SIGMA_UT
    q0: tuple[float, ...] | None = None
    split_gain: str | None = None
    split_profile: str | None = None
    split_weights_set: str | None = None
    split_model: str | None = None
    mag_scale_uT: float | None = None
    initial_gain_scale: float | None = None
    stage9_run: str | None = None
    stage9_sha256: str | None = None

    initial_state: dict | None = None

    def document(self):
        result = asdict(self)
        if self.initial_state is None:
            del result["initial_state"]
        return result

    @property
    def calibrated(self):
        return self.gyro.model != "none" or self.mag.model != "none"

    def __post_init__(self):
        if self.initial == "calibrated60" and not self.calibrated:
            raise ValueError("보정값 60초 초기화에는 자이로 또는 자력계의 보정 NN이 필요합니다.")

    @property
    def tracking_start_s(self):
        return 0 if self.initial in ("direct", *RECORDED_STARTS) else RAW60_SECONDS

    @property
    def unavailable_reason(self):
        if self.film and self.baseline != "split_kalmannet":
            return "FiLM을 사용하려면 기준 필터에서 Split-KalmanNet을 선택하세요."
        if self.film and not self.stage9_run and self.split_gain == "checkpoint" and self.split_model != FILM_CHECKPOINT:
            return "FiLM으로 보정 특징을 전달하려면 FiLM 층이 있는 PROPOSED 이득망을 선택하세요."
        if self.film and (self.gyro.model == "none" or self.mag.model == "none"):
            return "FiLM에는 두 센서의 은닉 특징이 필요합니다. 센서 입력·보정 탭에서 자이로와 자력계의 보정 모델을 각각 선택하세요."
        return ""


@dataclass(frozen=True, kw_only=True)
class RuleFilterConfig(FilterConfig):
    rule_gate: dict


def _choice(group, value):
    if not isinstance(value, str) or value not in _CHOICES[group]:
        raise ValueError(f"{group} 선택을 확인하세요. 가능한 값은 {', '.join(_CHOICES[group])}입니다.")
    return value


def _assumed_sigma(value, label):
    # GET은 문자열, POST는 JSON 수치다. 제곱이 0 또는 무한대이면 공분산에 사용할 수 없다.
    try:
        if isinstance(value, bool):
            raise ValueError
        sigma = float(value)
        variance = sigma * sigma
        if sigma <= 0 or variance == 0 or not isfinite(variance):
            raise ValueError
    except (ValueError, TypeError, OverflowError):
        raise ValueError(f"필터의 {label} 가정 표준편차에는 유한한 양수를 입력하세요.") from None
    return sigma


def _direct_q0(value):
    """한 GET 쿼리 값 또는 POST의 4원소 배열을 본체→관성 단위 자세로 바꾼다."""
    components = value.split(",") if isinstance(value, str) else value
    if not isinstance(components, (tuple, list)) or len(components) != 4:
        raise ValueError("초기 자세 q0를 w, x, y, z 네 성분으로 입력하세요.")
    try:
        if any(isinstance(component, bool) for component in components):
            raise ValueError
        return tuple(qnormalize([float(component) for component in components]).tolist())
    except (TypeError, ValueError, OverflowError):
        raise ValueError("초기 자세 q0는 유한한 네 수로 구성된 영이 아닌 쿼터니언이어야 합니다.") from None


_CHECKPOINT_FIELDS = {"split_profile", "split_model", "split_weights_set"}
_INITIAL_GAIN_FIELDS = {"mag_scale_uT", "initial_gain_scale"}
_SPLIT_FIELDS = {"split_gain"} | _CHECKPOINT_FIELDS | _INITIAL_GAIN_FIELDS


def _gain_number(value, label):
    try:
        if isinstance(value, bool):
            raise ValueError
        result = float(value)
        if not isfinite(result):
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"Split의 {label}에는 유한한 수를 입력하세요.") from None
    return result


def _split_settings(params, baseline, gyro_profile, default_weights, film):
    if baseline != "split_kalmannet":
        if not params.keys().isdisjoint(_SPLIT_FIELDS):
            raise ValueError("Split 이득 설정을 적용하려면 기준 필터에서 Split-KalmanNet을 선택하세요.")
        return {}
    mode = _choice("split_gain_modes", params.get("split_gain", "checkpoint"))
    if mode == "checkpoint":
        if not params.keys().isdisjoint(_INITIAL_GAIN_FIELDS):
            raise ValueError("학습된 이득을 선택하면 자기장 척도와 이득은 체크포인트에서 불러옵니다.")
        profile = params.get("split_profile", gyro_profile)
        profile_filename(profile)
        return {"split_gain": mode, "split_profile": profile,
                "split_model": _choice("split_models", params.get("split_model", FILM_CHECKPOINT if film else "RAW_SPLIT")),
                "split_weights_set": _choice("weights_sets", params.get("split_weights_set", default_weights))}
    if not params.keys().isdisjoint(_CHECKPOINT_FIELDS):
        raise ValueError("체크포인트를 지정하려면 학습된 이득을 선택하세요.")
    scale = _gain_number(params.get("mag_scale_uT"), "자기장 척도(µT)")
    if scale <= 0:
        raise ValueError("Split 자기장 척도(µT)는 양수여야 합니다.")
    alpha = _gain_number(params.get("initial_gain_scale", DEFAULT_INITIAL_GAIN_SCALE), "초기 이득 계수 α")
    return {"split_gain": mode, "mag_scale_uT": scale, "initial_gain_scale": alpha}


def parse_filter_config(params, window_s, *, manifest=None):
    """기존 단일 프로파일 요청과 센서별 요청을 같은 실행 설정으로 변환한다."""
    common = {"dataset", "window", "initial", "gyro_sigma_rad_s", "mag_sigma_uT", "q0", "initial_state"}
    legacy_fields = {"profile", "method", "weights_set"}
    sensor_fields = {f"{kind}_{field}" for kind in ("gyro", "mag") for field in ("profile", "model", "weights_set")}
    legacy = not params.keys().isdisjoint(legacy_fields)
    allowed = legacy_fields if legacy else sensor_fields | {"baseline", "film"} | _SPLIT_FIELDS
    preset = "stage9_run" in params
    if preset:
        allowed = {"stage9_run", "stage9_sha256", "gyro_profile", "mag_profile", "rule_gate", "start_gate_sha256"}
    if params.keys() - (common | allowed):
        raise ValueError("학습 실행, 센서별 설정 또는 기존 단일 프로파일 설정 중 한 형식으로 요청하세요.")
    initial = params.get("initial", "raw60" if preset else None)
    if initial not in START_MODES:
        raise ValueError("필터 초기화 방식을 선택하세요.")
    if manifest is not None and initial in RECORDED_STARTS:
        require_recorded_start(initial, recorded_start_metadata([manifest]).get("recorded_starts", ()))
    if "initial_state" in params and initial not in RECORDED_STARTS:
        raise ValueError("초기 상태 수치는 공칭 자세 또는 기준 자세 첫 값에서 시작할 때만 입력하세요.")
    state = validate_initial_state(initial, params.get("initial_state"))
    if initial == "trusted60" and not preset:
        raise ValueError("믿을 초 60개 시작은 시작용 배율을 가진 보정 NN 고정 Split 실행에서만 고를 수 있습니다.")
    if "start_gate_sha256" in params and initial != "trusted60":
        raise ValueError("시작용 배율은 믿을 초 60개 시작에서만 씁니다.")
    if initial != "direct" and "q0" in params:
        raise ValueError("초기 자세 q0를 직접 지정하려면 기본 초기값으로 시작을 선택하세요.")
    q0 = _direct_q0(params["q0"]) if "q0" in params else None
    source_noise = preset or (manifest is not None and manifest.get("schema") == "bee-profile-data-v2")
    def sigma(key, label, default):
        if source_noise and key not in params:
            return None
        return _assumed_sigma(params.get(key, default), label)
    gyro_sigma = sigma("gyro_sigma_rad_s", "자이로(rad/s)", DEFAULT_GYRO_SIGMA_RAD_S)
    mag_sigma = sigma("mag_sigma_uT", "자력계(µT)", DEFAULT_MAG_SIGMA_UT)
    if preset:
        run = get_stage9_run(params["stage9_run"], params.get("stage9_sha256"))
        gyro_profile = params.get("gyro_profile", run.profile)
        mag_profile = params.get("mag_profile", run.profile)
        for profile in (gyro_profile, mag_profile):
            profile_filename(profile)
        model = "stage9" if run.sensor_nn else "none"
        gyro = SensorSelection(gyro_profile, model, run.id)
        mag = SensorSelection(mag_profile, model, run.id)
        is_split = run.kind == "split"
        if initial == "trusted60":
            digest = run.start_gate_sha256
            if not (is_split and run.sensor_nn and not run.joint and digest):
                raise ValueError("믿을 초 60개 시작에는 보정 NN을 고정하고 시작용 배율을 학습한 Split 실행이 필요합니다.")
            if params.get("start_gate_sha256", digest) != digest:
                raise ValueError("시작용 배율이 변경되었습니다. 조건 목록을 새로고침하세요.")
        config_type, rule_args = FilterConfig, {}
        if "rule_gate" in params:
            from .experiment_rule import rule_eligible
            if not rule_eligible(run.public()) or initial != run.options.get("start", "raw60"):
                raise ValueError("규칙 배율은 배율 없이 보정 NN을 고정한 모델의 학습 시작 방식에서만 쓸 수 있습니다.")
            rule = params["rule_gate"]
            if not isinstance(rule, dict) or not all(type(rule.get(key)) in (float, int)
                                                     and isfinite(rule[key]) and rule[key] >= 0
                                                     for key in ("d1_uT", "d3_uT")):
                raise ValueError("규칙 배율의 크기·변화 임계값을 확인하세요.")
            config_type, rule_args = RuleFilterConfig, {"rule_gate": rule}
        return config_type(gyro, mag, "split_kalmannet" if is_split else "mekf", run.features,
                            initial, gyro_sigma, mag_sigma, q0=q0, split_gain="checkpoint" if is_split else None,
                            split_profile=run.profile if is_split else None, split_weights_set=run.id if is_split else None,
                            split_model="stage9" if is_split else None, stage9_run=run.id,
                            stage9_sha256=run.checkpoint_sha256, initial_state=state, **rule_args)
    default_weights = "3600s" if window_s == 3600 else "600s"
    if legacy:
        method = params.get("method", "raw_mekf")
        if method not in ("raw_mekf", "sensor_nn_mekf"):
            raise ValueError("필터 방법을 선택하세요.")
        model = "none" if method == "raw_mekf" else "SENSOR_NN_MEKF"
        weights = params.get("weights_set")
        sensor = SensorSelection(params.get("profile"), model,
                                 _choice("weights_sets", default_weights if weights is None else weights))
        return FilterConfig(sensor, sensor, "mekf", False, initial, gyro_sigma, mag_sigma, q0=q0, initial_state=state)

    def sensor(kind):
        profile = params.get(f"{kind}_profile")
        if not isinstance(profile, str) or not profile:
            raise ValueError("자이로와 자력계의 프로파일을 각각 선택하세요.")
        return SensorSelection(profile, _choice("models", params.get(f"{kind}_model", "none")),
                               _choice("weights_sets", params.get(f"{kind}_weights_set", default_weights)))

    # 전달 방식을 생략했던 요청은 해당 체크포인트의 기존 실행 방식을 사용한다.
    film = params.get("film", params.get("split_model") == FILM_CHECKPOINT)
    if type(film) is not bool:
        if film not in ("true", "false"):
            raise ValueError("FiLM 사용 여부는 true 또는 false여야 합니다.")
        film = film == "true"
    gyro, mag = sensor("gyro"), sensor("mag")
    baseline = _choice("baselines", params.get("baseline", "mekf"))
    split = _split_settings(params, baseline, gyro.profile, default_weights, film)
    return FilterConfig(gyro, mag, baseline, film, initial, gyro_sigma, mag_sigma, q0=q0, initial_state=state, **split)
