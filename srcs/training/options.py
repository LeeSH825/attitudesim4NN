"""학습 요청과 저장된 모델에 공통으로 쓰는 옵션."""

from collections.abc import Mapping
import json
from pathlib import Path


def _seed(value):
    return type(value) is int and 0 <= value <= 2**31 - 1


def _choice(*values):
    return lambda value: isinstance(value, str) and value in values


GYRO_MODES = ("legacy", "affine", "affine_cnn")
MAG_MODES = ("legacy", "direction")
FIELDS = {
    "seed": (11, _seed),
    "gyro_nn": ("legacy", _choice(*GYRO_MODES)),
    "mag_nn": ("legacy", _choice(*MAG_MODES)),
}


def option_fields(record):
    return {name: record[name] for name in FIELDS if name in record}


def resolve_options(options=None):
    if options is None:
        options = {}
    if not isinstance(options, Mapping):
        raise ValueError("학습 옵션은 필드 이름과 값의 매핑이어야 합니다.")
    unknown = options.keys() - FIELDS.keys()
    if unknown:
        raise ValueError(f"알 수 없는 학습 옵션: {sorted(map(str, unknown))}")
    result = {}
    for name, (default, valid) in FIELDS.items():
        value = options.get(name, default)
        if not valid(value):
            raise ValueError(f"학습 옵션 {name} 값이 올바르지 않습니다: {value!r}")
        result[name] = value
    return result


def nondefault_options(options=None):
    return {k: v for k, v in resolve_options(options).items() if v != FIELDS[k][0]}


def config_options(config):
    return resolve_options(option_fields(config))


def checkpoint_options(checkpoint, path=None, *, config=None):
    """체크포인트와 정규화, 저장 당시 설정에 기록된 옵션을 대조한다."""
    recorded_options = checkpoint.get("options", {})
    if not isinstance(recorded_options, Mapping):
        raise ValueError("체크포인트의 options는 매핑이어야 합니다.")
    options = resolve_options(recorded_options)
    norm_mode = checkpoint.get("norm", {}).get("gyro_nn", FIELDS["gyro_nn"][0])
    if options["gyro_nn"] != norm_mode:
        raise ValueError(f"체크포인트의 gyro_nn={options['gyro_nn']}과 norm의 gyro_nn={norm_mode}이 다릅니다.")
    if config is None and isinstance(path, (str, Path)):
        sibling = Path(path).with_name("config.json")
        if sibling.is_file():
            config = json.loads(sibling.read_bytes())
    for label, cfg in (("저장 당시 설정", checkpoint.get("config")), ("config.json", config)):
        if cfg is not None:
            recorded = config_options(cfg)
            differences = [key for key in FIELDS if options[key] != recorded[key]]
            if differences:
                raise ValueError(f"{label}과 체크포인트의 학습 옵션이 다릅니다: {', '.join(differences)}")
    return options
