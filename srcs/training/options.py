"""학습 요청과 저장된 모델에 공통으로 쓰는 옵션."""

from collections.abc import Mapping
import json
import math
from pathlib import Path


def _seed(value):
    return type(value) is int and 0 <= value <= 2**31 - 1


def _choice(*values):
    return lambda value: isinstance(value, str) and value in values


GYRO_MODES = ("legacy", "affine", "affine_cnn", "legacy_uncapped", "brossard")
# CNN 잔차에 상한이 없어 보정 상한 비율(calibrator 특징)을 만들 수 없는 방식.
UNCAPPED_GYRO_MODES = ("legacy_uncapped", "brossard")
# 새 학습 요청(웹·명령줄)에서 보정 NN을 쓰면서 자이로 방식을 적지 않았을 때 쓰는 방식.
# 저장된 기록·체크포인트에서 빠진 값은 FIELDS의 legacy로 읽는다.
NEW_REQUEST_GYRO_NN = "brossard"
MAG_MODES = ("legacy", "direction")
RECORDED_STARTS = ("nominal", "reference_first")
START_MODES = ("raw60", "direct", "calibrated60", "trusted60", *RECORDED_STARTS)
START_LABELS = {
    "raw60": "원시 60초 초기화 (기존 방식)",
    "calibrated60": "보정값 60초 초기화",
    "direct": "0초 직접 시작",
    "trusted60": "믿을 초 60개 시작",
    "nominal": "궤도로 계산한 공칭 자세에서 시작",
    "reference_first": "기준 자세(SCA1B) 첫 값에서 시작",
}
ATTITUDE_SOURCES = {
    "nominal": "궤도로 계산한 공칭 자세",
    "reference_first": "기준 자세(SCA1B) 첫 값을 사용한 참고 행",
}
NOMINAL_UNAVAILABLE = "이 자료에는 궤도로 계산한 공칭 자세가 없어 이 시작 방식을 쓸 수 없습니다."
REFERENCE_UNAVAILABLE = "이 자료에는 기준 자세(SCA1B) 첫 값이 없어 이 시작 방식을 쓸 수 없습니다."
INITIAL_STATE_FIELDS = ("attitude_std_deg", "bias_rad_s", "bias_std_rad_s", "qb_rad2_s3")


def validate_initial_state(start, initial_state):
    """선택한 시작에 필요한 네 입력을 JSON의 단위 그대로 확인한다."""
    if start not in RECORDED_STARTS:
        if initial_state is not None:
            raise ValueError("초기 상태 수치는 공칭 자세 또는 기준 자세 첫 값에서 시작할 때만 입력하세요.")
        return None
    if not isinstance(initial_state, dict) or set(initial_state) != set(INITIAL_STATE_FIELDS):
        raise ValueError("초기 자세 표준편차, 초기 바이어스, 바이어스 표준편차와 바이어스 랜덤워크를 모두 입력하세요.")

    def number(value, label):
        if type(value) in (int, float):
            try:
                if math.isfinite(value):
                    return float(value)
            except OverflowError:
                pass
        raise ValueError(f"{label}에는 유한한 수를 입력하세요.")

    def vector(key, label):
        rows = initial_state[key]
        if not isinstance(rows, (tuple, list)) or len(rows) != 3:
            raise ValueError(f"{label}에는 몸체 세 축의 값을 모두 입력하세요.")
        return [number(value, label) for value in rows]

    attitude = vector("attitude_std_deg", "초기 자세 표준편차")
    bias = vector("bias_rad_s", "초기 바이어스")
    std = number(initial_state["bias_std_rad_s"], "초기 바이어스 표준편차")
    qb = number(initial_state["qb_rad2_s3"], "바이어스 랜덤워크")
    if min(*attitude, std, qb) < 0:
        raise ValueError("초기 표준편차와 바이어스 랜덤워크는 0 이상이어야 합니다.")
    if not all(math.isfinite(x * x) for x in (*map(math.radians, attitude), std)):
        raise ValueError("초기 표준편차의 제곱은 유한해야 합니다.")
    return dict(attitude_std_deg=attitude, bias_rad_s=bias, bias_std_rad_s=std, qb_rad2_s3=qb)


def initial_state_record(start, initial_state, *, uses_covariance):
    values = validate_initial_state(start, initial_state)
    if values is None:
        return {}
    usage = "MEKF 초기 바이어스·공분산과 바이어스 랜덤워크에 사용" if uses_covariance else "이 모델에는 쓰이지 않음"
    return dict(initial_state=values, initial_state_usage=usage, attitude_source=ATTITUDE_SOURCES[start])


def recorded_start_description(start, initial_state, *, uses_covariance):
    record = initial_state_record(start, initial_state, uses_covariance=uses_covariance)
    if not record:
        return ""
    values = record["initial_state"]
    attitude = " / ".join(map(str, values["attitude_std_deg"]))
    bias = " / ".join(map(str, values["bias_rad_s"]))
    role = "주 결과" if start == "nominal" else "참고 행"
    return (f"{role} · {START_LABELS[start]} · 자세 표준편차 {attitude}° · 바이어스 {bias} rad/s · "
            f"바이어스 표준편차 {values['bias_std_rad_s']} rad/s · Qb {values['qb_rad2_s3']} rad²/s³ · "
            f"{record['initial_state_usage']}")


MAG_DISTURBANCE_LOSSES = ("include", "exclude")
MAG_GATE_FORMS = ("none", "log_linear", "square_linear", "mlp")
MAG_GATE_TRAININGS = ("attitude", "frozen", "finetune")


def _real(low, high=math.inf, *, above=False):
    return lambda value: (type(value) in (int, float) and math.isfinite(value)
                          and (value > low if above else value >= low) and value <= high)


def _count(value):
    return type(value) is int and value >= 1


# 자력계 배율의 사전학습·척도·추적 설정. (처음 값, 검사, 허용 범위, 화면 이름)
MAG_GATE_SETTINGS = {
    "mag_gate_min_disturbance_uT": (2, _real(0, above=True), "0보다 큰 수", "교란으로 볼 크기 기준 (µT)"),
    "mag_gate_quantile": (0.99, _real(0, 1, above=True), "0보다 크고 1 이하인 수", "척도를 잴 때의 분위"),
    "mag_gate_change_floor": (0.5, _real(0), "0 이상인 수", "변화 척도 하한 (크기 척도의 배수)"),
    "mag_gate_alpha": (0.3, _real(0, 1), "0 이상 1 이하인 수", "기준 벡터가 측정값을 따라가는 속도 α"),
    "mag_gate_gamma_uT_s": (0.05, _real(0), "0 이상인 수", "배율이 닫혀 있는 동안 허용 오차가 커지는 속도 γ (µT/s)"),
    "mag_gate_t_max_s": (180.0, _real(0, above=True), "0보다 큰 수", "기준 벡터를 다시 잡는 최대 시간 T_max (s)"),
    "mag_gate_lr": (0.01, _real(0, above=True), "0보다 큰 수", "배율 사전학습 학습률"),
    "mag_gate_steps_per_cycle": (100, _count, "1 이상의 정수", "배율 사전학습 한 번의 갱신 횟수"),
    "mag_gate_max_cycles": (60, _count, "1 이상의 정수", "배율 사전학습 최대 번 수"),
    "mag_gate_patience": (5, _count, "1 이상의 정수", "연속으로 나아지지 않으면 멈출 번 수"),
}
MAG_GATE_FIELDS = {
    "mag_gate": ("none", _choice(*MAG_GATE_FORMS)),
    "mag_gate_training": ("attitude", _choice(*MAG_GATE_TRAININGS)),
    **{name: spec[:2] for name, spec in MAG_GATE_SETTINGS.items()},
}
FEATURE_SOURCES = ("hidden", "calibrator", "window", "physical", "oracle_vector", "oracle_magnitude", "mag_check")
DIAGNOSTIC_SOURCES = frozenset(("oracle_vector", "oracle_magnitude"))
FEATURE_CONTROLS = ("none", "batch_roll")
FEATURE_NORMS = ("legacy", "spread")
INJECTIONS = ("film", "shift", "gain_scale", "attention", "gain_sigmoid")


def canonical_feature_sources(sources):
    """사용자가 고른 특징을 블록 순서의 중복 없는 목록으로 반환한다."""
    if not isinstance(sources, list) or any(s not in FEATURE_SOURCES for s in sources):
        raise ValueError(f"feature_sources에는 알려진 특징 이름의 목록이 필요합니다: {sources!r}")
    return [s for s in FEATURE_SOURCES if s in sources]


def _sources_valid(value):
    return (isinstance(value, list) and all(s in FEATURE_SOURCES for s in value)
            and value == canonical_feature_sources(value))


LEGACY_GYRO_CNN_SCALE_DEG_S = (1., 2., 5.)
LEGACY_ATTITUDE_SCALE_DEG = 2.
SCALE_FIELDS = ("gyro_cnn_scale_deg_s", "attitude_scale_deg")


def _positive_number(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _gyro_scale(value):
    return isinstance(value, (list, tuple)) and len(value) == 3 and all(_positive_number(v) for v in value)


def scale_values(record, *, required=False):
    if required and any(key not in record for key in SCALE_FIELDS):
        raise ValueError("GRACE-FO 자료에는 자이로 CNN 출력 크기 세 축과 이득망 자세 단위 D를 모두 입력하세요.")
    gyro = record.get("gyro_cnn_scale_deg_s", LEGACY_GYRO_CNN_SCALE_DEG_S)
    attitude = record.get("attitude_scale_deg", LEGACY_ATTITUDE_SCALE_DEG)
    if not _gyro_scale(gyro):
        raise ValueError("자이로 CNN 출력 크기는 세 축 각각 유한한 양수여야 합니다.")
    if not _positive_number(attitude):
        raise ValueError("이득망 자세 단위 D는 유한한 양수여야 합니다.")
    return dict(gyro_cnn_scale_deg_s=list(gyro), attitude_scale_deg=attitude)


def recorded_scales(record, *, required=False):
    """요청에서 지정한 단위만 설정·정규화·체크포인트에 남긴다."""
    return {key: value for key, value in scale_values(record, required=required).items() if key in record}


def scale_usage(*, uses_cnn, uses_gain, fields=SCALE_FIELDS):
    return {key: "사용" if used else "이 모델에는 쓰이지 않음"
            for key, used in zip(SCALE_FIELDS, (uses_cnn, uses_gain)) if key in fields}


def scale_description(record, *, uses_cnn, uses_gain):
    values = scale_values(record)
    usage = scale_usage(uses_cnn=uses_cnn, uses_gain=uses_gain)
    gyro = " / ".join(f"{v:g}" for v in values["gyro_cnn_scale_deg_s"])
    labels = (f"자이로 CNN 출력 크기 {gyro} °/s", f"자세 단위 D {values['attitude_scale_deg']:g}°")
    parts = []
    for key, label in zip(SCALE_FIELDS, labels):
        notes = [] if key in record else ["기존 값"]
        if usage[key] != "사용":
            notes.append(usage[key])
        parts.append(label + (f" ({', '.join(notes)})" if notes else ""))
    return " · ".join(parts)


FIELDS = {
    "gyro_cnn_scale_deg_s": (None, _gyro_scale),
    "attitude_scale_deg": (None, _positive_number),
    "seed": (11, _seed),
    "gyro_nn": ("legacy", _choice(*GYRO_MODES)),
    "gyro_dt_input": (None, _choice("normalized")),
    "mag_nn": ("legacy", _choice(*MAG_MODES)),
    "start": ("raw60", _choice(*START_MODES)),
    "initial_state": (None, lambda value: isinstance(value, dict)),
    "mag_disturbance_loss": ("include", _choice(*MAG_DISTURBANCE_LOSSES)),
    "feature_sources": (None, _sources_valid),
    "feature_control": ("none", _choice(*FEATURE_CONTROLS)),
    "feature_norm": ("legacy", _choice(*FEATURE_NORMS)),
    "injection": ("film", _choice(*INJECTIONS)),
}

FEATURE_FIELDS = ("feature_sources", "feature_control", "feature_norm", "injection")
WEB_FIELDS = tuple(FIELDS)
WEB_RECORDED = ("start", "gyro_nn", "gyro_dt_input")


class GyroTimeInputError(ValueError):
    reason = "gyro_time_input"
    message = "시간 간격 입력 값이 올바르지 않습니다"

    def __init__(self):
        super().__init__(self.message)


class GyroTimeInputNeedsCNN(GyroTimeInputError):
    reason = "gyro_time_input_requires_cnn"
    message = "시간 간격 입력은 보정 CNN이 있는 자이로 방식에서만 고를 수 있습니다"


def validate_gyro_dt_input(value, *, has_cnn):
    if not FIELDS["gyro_dt_input"][1](value):
        raise GyroTimeInputError()
    if not has_cnn:
        raise GyroTimeInputNeedsCNN()


def resolve_mag_gate(options=None):
    """실험 요청의 자력계 배율 선택지를 확인한다."""
    if options is None:
        options = {}
    if not isinstance(options, Mapping):
        raise ValueError("mag_gate 옵션은 매핑이어야 합니다.")
    unknown = options.keys() - MAG_GATE_FIELDS.keys()
    if unknown:
        raise ValueError(f"알 수 없는 자력계 배율 옵션: {sorted(map(str, unknown))}")
    values = {}
    for name in ("mag_gate", "mag_gate_training"):
        default, valid = MAG_GATE_FIELDS[name]
        value = options.get(name, default)
        if not valid(value):
            raise ValueError(f"{name} 값이 올바르지 않습니다: {value!r}")
        values[name] = value
    if values["mag_gate"] == "none" and values["mag_gate_training"] != "attitude":
        raise ValueError("배율 학습 방식을 변경하려면 mag_gate를 선택하세요.")
    given = given_mag_gate_settings(options)
    if values["mag_gate"] == "none" and given:
        raise ValueError("자력계 배율 설정을 바꾸려면 mag_gate를 선택하세요.")
    values.update(mag_gate_settings(given))
    return values


def given_mag_gate_settings(options):
    """요청에 적힌 자력계 배율 설정만 범위를 검사해 돌려준다."""
    values = {}
    for name, (_, valid, allowed, label) in MAG_GATE_SETTINGS.items():
        if name in options:
            if not valid(options[name]):
                raise ValueError(f"{label} 값은 {allowed}여야 합니다: {options[name]!r}")
            values[name] = options[name]
    return values


def mag_gate_settings(values=None):
    """기록된 자력계 배율 설정을 처음 값으로 채워 돌려준다."""
    values = values or {}
    return {name: values.get(name, spec[0]) for name, spec in MAG_GATE_SETTINGS.items()}


def gate_tracking(values=None):
    """자력계 배율 추적기의 (α, γ, T_max)."""
    settings = mag_gate_settings(values)
    return tuple(settings[name] for name in ("mag_gate_alpha", "mag_gate_gamma_uT_s", "mag_gate_t_max_s"))


def validate_mag_gate(gate, *, sensor_nn, joint, injection, mag_gate_file, mag_gate_sha256,
                      pretrain_mag_gate=False):
    if gate["mag_gate"] != "none":
        if not sensor_nn or joint:
            raise ValueError("mag_gate에는 고정된 보정 센서가 필요합니다 (sensor_nn=True, joint=False).")
        if injection == "gain_sigmoid":
            raise ValueError("mag_gate와 gain_sigmoid를 함께 선택할 수 없습니다.")
    if pretrain_mag_gate:
        if gate["mag_gate_training"] not in ("frozen", "finetune"):
            raise ValueError("교란 기록을 이용한 배율 사전학습은 방법 B·C에서만 고를 수 있습니다.")
        if mag_gate_file is not None or mag_gate_sha256 is not None:
            raise ValueError("실행에서 배율을 사전학습할 때는 배율 파일을 지정할 수 없습니다.")
    elif gate["mag_gate_training"] == "attitude":
        if mag_gate_file is not None or mag_gate_sha256 is not None:
            raise ValueError("attitude 학습에는 배율 파일과 SHA-256을 지정할 수 없습니다.")
    elif not mag_gate_file or not mag_gate_sha256:
        raise ValueError("frozen과 finetune에는 배율 파일과 SHA-256이 모두 필요합니다.")


def _default(name, features):
    if name == "feature_sources":
        return ["hidden"] if features else []
    return FIELDS[name][0]


def is_default_option(name, value, *, features):
    """해당 기법에서 생략한 값과 같은지 판정한다."""
    return value == _default(name, features)


def option_fields(record, *, keep_start=False):
    values = {name: record[name] for name in FIELDS if name in record}
    if not keep_start and values.get("start") == FIELDS["start"][0]:
        del values["start"]
    if type(record.get("features")) is bool:
        for name in FEATURE_FIELDS:
            if name in values and is_default_option(name, values[name], features=record["features"]):
                del values[name]
    return values


def resolve_options(options=None, *, features=None):
    if options is None:
        options = {}
    if not isinstance(options, Mapping):
        raise ValueError("학습 옵션은 필드 이름과 값의 매핑이어야 합니다.")
    unknown = options.keys() - FIELDS.keys()
    if unknown:
        raise ValueError(f"알 수 없는 학습 옵션: {sorted(map(str, unknown))}")
    result = {}
    # 기법을 받지 않는 기존 보정 옵션 호출은 기존 요청 필드를 유지한다.
    include_features = features is not None or any(k in options for k in FEATURE_FIELDS)
    for name, (_, valid) in FIELDS.items():
        if name in SCALE_FIELDS:
            if name in options:
                result[name] = scale_values(options)[name]
            continue
        if name == "initial_state":
            start = options.get("start")
            if name in options and start not in RECORDED_STARTS:
                raise ValueError("초기 상태 수치는 공칭 자세 또는 기준 자세 첫 값에서 시작할 때만 입력하세요.")
            initial_state = validate_initial_state(start, options.get(name))
            if initial_state is not None:
                result[name] = initial_state
            continue
        if name == "gyro_dt_input":
            if name not in options:
                continue
            validate_gyro_dt_input(options[name], has_cnn=options.get("gyro_nn") != "affine")
        if name in FEATURE_FIELDS and not include_features:
            continue
        # 센서 옵션만 조회하는 기존 호출의 필드와 조합 이름을 보존한다.
        if name == "start" and features is None and name not in options:
            continue
        value = options.get(name, _default(name, features))
        if not valid(value):
            raise ValueError(f"학습 옵션 {name} 값이 올바르지 않습니다: {value!r}")
        result[name] = list(value) if name == "feature_sources" else value
    return result


def nondefault_options(options=None, *, features=False, keep=()):
    return {k: v for k, v in resolve_options(options, features=features).items()
            if k in keep or not is_default_option(k, v, features=features)}


def options_for_record(options, *, config=None):
    """기존 평가 기록에서 생략하던 기본 옵션은 그대로 둔다."""
    record = dict(options)
    if record.get("mag_disturbance_loss") == "include":
        del record["mag_disturbance_loss"]
    if config is not None and "start" not in config and record.get("start") == "raw60":
        del record["start"]
    return record


class TrustedStartRollError(ValueError):
    message = "다른 창의 특징으로 바꿔 넣기는 믿을 초 60개 시작과 함께 쓸 수 없습니다."


def validate_start_control(start, control):
    if start == "trusted60" and control == "batch_roll":
        raise TrustedStartRollError(TrustedStartRollError.message)


def validate_feature_options(options, *, features, joint=None):
    values = resolve_options(options, features=features)
    validate_start_control(values["start"], values["feature_control"])
    if joint is False and values["mag_disturbance_loss"] == "exclude":
        raise ValueError("자력계 교란 초 제외는 센서와 이득망의 연계 학습에서만 선택할 수 있습니다.")
    if values["gyro_nn"] in UNCAPPED_GYRO_MODES and "calibrator" in values["feature_sources"]:
        raise ValueError(f"calibrator 특징에는 자이로 보정 상한 비율이 필요하므로 {values['gyro_nn']}와 함께 쓸 수 없습니다.")
    if features and not values["feature_sources"]:
        raise ValueError("특징을 켜면 feature_sources에 한 종류 이상 필요합니다.")
    if not features and any(not is_default_option(k, values[k], features=False) for k in FEATURE_FIELDS):
        raise ValueError("특징을 끈 기법에는 전달 특징, 대조군, 정규화 또는 전달 방식 옵션을 적용할 수 없습니다.")
    return values


def diagnostic_reason(options):
    """일반 추론을 할 수 없는 이유를 반환한다."""
    oracle = [s for s in options.get("feature_sources", ()) if s in DIAGNOSTIC_SOURCES]
    reasons = []
    if oracle:
        reasons.append(f"참값을 쓰는 진단용 특징({', '.join(oracle)})으로 학습한 모델이라 일반 추론에 쓸 수 없습니다.")
    if options.get("feature_control") == "batch_roll":
        reasons.append("다른 창의 특징을 받는 대조군(batch_roll)으로 학습한 모델이라 창 하나의 추론에 쓸 수 없습니다.")
    return " ".join([*reasons, "평가 도구로 평가하세요."]) if reasons else None


def config_options(config):
    features = config.get("features", False if "dataset" in config else None)
    return resolve_options(option_fields(config, keep_start=True), features=features)


def _sibling_config(path):
    if isinstance(path, (str, Path)):
        sibling = Path(path).with_name("config.json")
        if sibling.is_file():
            return json.loads(sibling.read_bytes())
    return None


def checkpoint_features(checkpoint, path=None, *, config=None):
    """설정의 특징 사용 여부와 저장된 자력계 투영층을 대조한다."""
    if config is None:
        config = _sibling_config(path)
    gain = checkpoint.get("gain")
    if gain is not None and not isinstance(gain, Mapping):
        raise ValueError("체크포인트의 Split 이득 가중치 형식이 올바르지 않습니다.")
    enabled = "split.project_m.weight" in gain if gain is not None else None
    for cfg in (config, checkpoint.get("config")):
        if cfg is None:
            continue
        if gain is None and "features" not in cfg:
            continue
        value = cfg.get("features")
        if type(value) is not bool or (enabled is not None and value != enabled):
            raise ValueError("체크포인트의 FiLM 층과 설정의 features 값이 다릅니다.")
        enabled = value
    return bool(enabled)


_UNSPECIFIED = object()


def _checkpoint_timing(checkpoint, config=None):
    norm = checkpoint.get("norm") or {}
    frequency = norm.get("gyro_nominal_hz", 10)
    if type(frequency) not in (float, int) or not math.isfinite(frequency) or frequency <= 0:
        raise ValueError("모델의 공칭 자이로 주파수는 유한한 양수여야 합니다.")
    dt_input = checkpoint.get("options", {}).get("gyro_dt_input")
    if dt_input != norm.get("gyro_dt_input"):
        raise ValueError("모델과 정규화 기록의 시간 간격 입력 설정이 다릅니다.")
    for cfg in (config, checkpoint.get("config")):
        if cfg is not None and (frequency != cfg.get("gyro_nominal_hz", 10)
                                or dt_input != cfg.get("gyro_dt_input")):
            raise ValueError("학습 설정과 모델의 자이로 주파수 또는 시간 간격 입력 설정이 다릅니다.")
    sensor = checkpoint.get("sensor") or {}
    weight = sensor.get("gyro.cnn.1.weight")
    if weight is not None and weight.shape[1] != (4 if dt_input else 3):
        raise ValueError("모델의 자이로 CNN 입력 수와 시간 간격 입력 설정이 다릅니다.")
    if dt_input is not None:
        mean, std = norm.get("gyro_dt_mean_s"), norm.get("gyro_dt_std_s")
        if (dt_input != "normalized" or not isinstance(mean, (float, int))
                or not isinstance(std, (float, int)) or not math.isfinite(mean)
                or not math.isfinite(std) or mean <= 0 or std < 0):
            raise ValueError("모델에 자이로 시간 간격의 평균과 표준편차가 필요합니다.")
    return frequency, dt_input


def validate_checkpoint_timing(checkpoint, gyro_nominal_hz, gyro_dt_input=_UNSPECIFIED):
    frequency, dt_input = _checkpoint_timing(checkpoint)
    if frequency != gyro_nominal_hz:
        raise ValueError(f"이 모델은 {frequency:g} Hz 자이로로 학습되어 {gyro_nominal_hz:g} Hz 자료에 쓸 수 없습니다.")
    if gyro_dt_input is not _UNSPECIFIED and dt_input != gyro_dt_input:
        raise ValueError("모델과 요청의 시간 간격 입력 설정이 다릅니다.")


def checkpoint_options(checkpoint, path=None, *, config=None):
    """체크포인트와 정규화, 저장 당시 설정에 기록된 옵션을 대조한다."""
    recorded_options = checkpoint.get("options", {})
    if not isinstance(recorded_options, Mapping):
        raise ValueError("체크포인트의 options는 매핑이어야 합니다.")
    if config is None:
        config = _sibling_config(path)
    features = checkpoint_features(checkpoint, config=config)
    if not features and any(k in recorded_options for k in FEATURE_FIELDS):
        raise ValueError("특징을 끈 체크포인트에 특징 옵션이 기록되어 있습니다.")
    joint_flags = [cfg["joint"] for cfg in (checkpoint.get("config"), config)
                   if cfg is not None and type(cfg.get("joint")) is bool]
    joint = all(joint_flags) if joint_flags else None
    if joint is None and checkpoint.get("kind") == "stage9_pretrained_sensor":
        joint = False
    options = validate_feature_options(recorded_options, features=features, joint=joint)
    norm_mode = checkpoint.get("norm", {}).get("gyro_nn", FIELDS["gyro_nn"][0])
    if options["gyro_nn"] != norm_mode:
        raise ValueError(f"체크포인트의 gyro_nn={options['gyro_nn']}과 norm의 gyro_nn={norm_mode}이 다릅니다.")
    if scale_values(options) != scale_values(checkpoint.get("norm", {})):
        raise ValueError("모델과 정규화 기록의 자이로 CNN 출력 크기 또는 자세 단위 D가 다릅니다.")
    _checkpoint_timing(checkpoint, config)
    for label, cfg in (("저장 당시 설정", checkpoint.get("config")), ("config.json", config)):
        if cfg is not None:
            if not features and any(k in cfg for k in FEATURE_FIELDS):
                raise ValueError(f"{label}에서 특징을 껐지만 특징 옵션이 기록되어 있습니다.")
            recorded = resolve_options(option_fields(cfg), features=features)
            differences = [key for key in FIELDS if options.get(key) != recorded.get(key)]
            if differences:
                raise ValueError(f"{label}과 체크포인트의 학습 옵션이 다릅니다: {', '.join(differences)}")
    return options
