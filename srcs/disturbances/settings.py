"""사용자가 고른 값만 보존한다. 행 순서와 입력 벡터를 유지하고 키는 정렬한다."""

import math
from collections.abc import Mapping

KINDS = ("bias_step", "bias_drift", "external_field", "spike", "noise_burst", "stuck", "saturation")
VALUE_KEYS = {"bias_step": "magnitude", "bias_drift": "rate", "spike": "magnitude",
              "noise_burst": "factor", "saturation": "limit"}
MAX_FACTOR = 100.0
# 외부 자기장 모양. 사각형은 켜진 동안 같은 벡터, 삼각형은 켜진 구간의 앞 절반에 0에서 벡터까지 오르고
# 뒤 절반에 0까지 내린다. 사각형은 항목을 저장하지 않는다(항목이 없는 예전 설정과 같다).
FIELD_SHAPES = ("rectangle", "triangle")
# 자세 구간 종류: 평소 자세 중(sun), 회전 중, 지상국 지향 중. 무작위 생성기의 시간당 발생 수를 종류마다 따로 받는다.
# 자료의 자세 설정에 없는 자세의 칸은 0으로 잠긴다(lock_attitudes). 세 값이 같으면 rate_per_hour 하나만 저장한다
# (예전 설정과 같은 기록과 같은 난수 사용).
ATTITUDE_KINDS = ("sun", "slew", "station")
ATTITUDE_LABELS = {"sun": "평소 자세 중", "slew": "회전 중", "station": "지상국 지향 중"}
ATTITUDE_RATES_KEY = "rate_per_hour_by_attitude"
# 무작위 방향의 축별 퍼짐(본체 또는 센서 출력 축 x, y, z). 세 값이 같으면 저장하지 않는다(모든 방향 균등).
SPREAD_KEY = "direction_spread"
MAX_EVENTS = 10_000


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError("유한한 수를 입력하세요.")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number):
        raise ValueError("유한한 수를 입력하세요.")
    return number


def _length(value):
    if type(value) is not int or value < 1:
        raise ValueError("스파이크 길이는 1 이상의 정수 표본 수여야 합니다.")
    return value


def _positive(value):
    value = _number(value)
    if value <= 0:
        raise ValueError("0보다 큰 값을 입력하세요.")
    return value


def _value(key, value):
    if key == "length_samples":
        return _length(value)
    if key in ("duration_s", "limit"):
        return _positive(value)
    value = _number(value)
    if key == "factor" and not 1 < value <= MAX_FACTOR:
        raise ValueError(f"잡음 배율은 1 초과 {MAX_FACTOR:g} 이하여야 합니다.")
    return value


def _parameter(row, key, random):
    value = row[key]
    if not random:
        return _value(key, value)
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{key} 범위에 최솟값과 최댓값을 입력하세요.")
    lo, hi = (_value(key, v) for v in value)
    if lo > hi:
        raise ValueError(f"{key}의 최솟값이 최댓값보다 큽니다.")
    return [lo, hi]


def _vector(value, direction):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError("벡터에는 세 축의 유한한 수를 넣으세요.")
    vector = [_number(v) for v in value]
    if direction and not any(vector):
        raise ValueError("방향 벡터는 0이 아니어야 합니다.")
    return vector


def _attitude_rates(value):
    if not isinstance(value, dict) or set(value) != set(ATTITUDE_KINDS):
        raise ValueError("평소 자세 중, 회전 중, 지상국 지향 중의 시간당 평균 발생 수를 모두 입력하세요.")
    # 0이면 그 자세 구간에서는 생기지 않는다(예: 지상국 지향 중에만 생김). 세 칸이 모두 0일 수는 없다.
    rates = {kind: _number(value[kind]) + 0. for kind in ATTITUDE_KINDS}  # -0.0은 0.0으로 저장한다.
    if any(rate < 0 for rate in rates.values()):
        raise ValueError("자세 구간별 시간당 평균 발생 수는 0 이상이어야 합니다.")
    if not any(rates.values()):
        raise ValueError("자세 구간별 시간당 평균 발생 수 중 하나 이상은 0보다 커야 합니다.")
    return rates


def _spread(value):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError("방향 퍼짐에는 X, Y, Z 세 축의 값을 넣으세요.")
    spread = [_number(v) for v in value]
    if any(v < 0 for v in spread):
        raise ValueError("방향 퍼짐은 0 이상이어야 합니다.")
    if not any(spread):
        raise ValueError("방향 퍼짐이 모두 0이면 방향을 정할 수 없습니다.")
    return spread


def uses_attitude_rates(settings):
    """세 값이 서로 다른 자세 구간별 발생률을 쓰는 무작위 생성기가 있는지 본다(검사 전 설정)."""
    if not isinstance(settings, dict) or not isinstance(settings.get("random"), list):
        return False
    for row in settings["random"]:
        rates = row.get(ATTITUDE_RATES_KEY) if isinstance(row, dict) else None
        if isinstance(rates, dict) and any(v != rates.get("sun") for v in rates.values()):
            return True
    return False


def has_attitude_rates(settings):
    """자세 구간별 칸(rate_per_hour_by_attitude)으로 입력한 무작위 생성기가 있는지 본다(검사 전 설정)."""
    if not isinstance(settings, dict) or not isinstance(settings.get("random"), list):
        return False
    return any(isinstance(row, dict) and ATTITUDE_RATES_KEY in row for row in settings["random"])


def lock_attitudes(settings, open_kinds):
    """자료의 자세 설정에 없는 자세의 칸은 0으로 잠긴다. 잠긴 칸에 0이 아닌 값이 오면 막는다.

    열린 칸이 «평소 자세 중» 하나뿐이면 그 값이 임무 전체의 발생률이다. 한 칸 설정(rate_per_hour)으로 바꿔
    예전과 같은 실현과 기록을 쓴다. 자세 구간별 칸이 없는 설정은 받은 그대로 돌려준다.
    """
    if not has_attitude_rates(settings):
        return settings
    rows = []
    for index, row in enumerate(settings["random"], 1):
        if isinstance(row, dict) and ATTITUDE_RATES_KEY in row:
            try:
                rates = _attitude_rates(row[ATTITUDE_RATES_KEY])
                for kind in ATTITUDE_KINDS:
                    if kind not in open_kinds and rates[kind] != 0:
                        raise ValueError(f"이 자료의 자세 설정에는 «{ATTITUDE_LABELS[kind]}» 구간이 없어 "
                                         "그 칸은 0이어야 합니다.")
            except ValueError as exc:
                raise ValueError(f"무작위 {index}행: {exc}") from None
            if tuple(open_kinds) == ("sun",) and "rate_per_hour" not in row:
                row = {key: value for key, value in row.items() if key != ATTITUDE_RATES_KEY}
                row["rate_per_hour"] = rates["sun"]
        rows.append(row)
    return {**settings, "random": rows}


def _axis(value, random, direction=False):
    if not isinstance(value, str):
        return _vector(value, True)
    options = ["x", "y", "z", "xyz"]
    if random:
        options.append("random_direction")
        if not direction:
            options.append("random_axis")
    if value not in options:
        raise ValueError("축 또는 본체 좌표의 방향 벡터를 고르세요.")
    return value


def unit_for(kind, sensor):
    if kind == "stuck":
        return None
    if kind == "noise_burst":
        return "ratio"
    unit = "deg/s" if sensor == "gyro" else "uT"
    return unit + "/h" if kind == "bias_drift" else unit


def _row(row, random, duration, channels, field_injection, native):
    if not isinstance(row, dict):
        raise ValueError("교란 행은 객체여야 합니다.")
    kind, sensor, profile = (row.get(k) for k in ("kind", "sensor", "profile"))
    if kind not in KINDS or sensor not in ("gyro", "mag"):
        raise ValueError("교란 종류와 센서를 고르세요.")
    if kind == "external_field" and sensor != "mag":
        raise ValueError("외부 자기장은 자력계에만 넣을 수 있습니다.")
    targets = [p for p, selected in channels.items() if sensor in selected and profile in ("*", p)]
    if not targets:
        raise ValueError("해당 센서 채널을 생성하는 프로파일을 고르세요.")
    if kind == "external_field" and field_injection == "before_response":
        if not all(native[p] if isinstance(native, Mapping) else native for p in targets):
            raise ValueError("잡음만 쓰는 프로파일에는 센서 응답이 없어 출력에 직접 더함만 고를 수 있습니다.")
    out = {"kind": kind, "sensor": sensor, "profile": profile}
    unit = unit_for(kind, sensor)
    if unit is not None:
        if row.get("unit") != unit:
            raise ValueError(f"이 교란의 단위는 {unit}입니다.")
        out["unit"] = unit
    extra_keys = set()
    if random and ATTITUDE_RATES_KEY in row:
        if "rate_per_hour" in row:
            raise ValueError("시간당 발생 수는 한 칸 또는 자세 구간별 세 칸 중 하나로만 입력하세요.")
        rates = _attitude_rates(row[ATTITUDE_RATES_KEY])
        if len(set(rates.values())) == 1:
            # 세 값이 같으면 예전처럼 한 값만 남긴다. 실현과 기록이 한 칸 설정과 바이트까지 같다.
            out["rate_per_hour"] = rates["sun"]
            extra_keys.add(ATTITUDE_RATES_KEY)
        else:
            out[ATTITUDE_RATES_KEY] = rates
    elif random:
        out["rate_per_hour"] = _positive(row["rate_per_hour"])
    else:
        time_key = "time_s" if kind == "spike" else "start_s"
        start = out[time_key] = _number(row[time_key])
        if not 0 <= start < duration:
            raise ValueError("시작 시각은 0 이상이고 임무 길이 미만이어야 합니다.")
    if kind == "spike":
        out["length_samples"] = _parameter(row, "length_samples", random)
    elif not random and row["duration_s"] is None:
        out["duration_s"] = None
    else:
        length = out["duration_s"] = _parameter(row, "duration_s", random)
        if not random and start + length > duration:
            raise ValueError("임무 끝까지는 지속을 비우세요.")
    if kind in VALUE_KEYS:
        key = VALUE_KEYS[kind]
        out[key] = _parameter(row, key, random)
    if kind == "bias_drift":
        if row.get("after") not in ("hold", "zero"):
            raise ValueError("드리프트가 끝난 뒤 유지 또는 0으로 복귀를 고르세요.")
        out["after"] = row["after"]
    if kind == "external_field":
        if random and "vector" not in row:
            out["direction"] = _axis(row["direction"], True, direction=True)
            out["magnitude_uT"] = _parameter(row, "magnitude_uT", True)
            if SPREAD_KEY in row:
                if out["direction"] != "random_direction":
                    raise ValueError("방향 퍼짐은 무작위 방향에서만 지정할 수 있습니다.")
                spread = _spread(row[SPREAD_KEY])
                if len(set(spread)) == 1:
                    # 세 값이 같으면 모든 방향 균등과 같다. 예전 설정처럼 저장하지 않는다.
                    extra_keys.add(SPREAD_KEY)
                else:
                    out[SPREAD_KEY] = spread
        else:
            out["vector"] = _vector(row["vector"], False)
        if "period_s" in row or "duty" in row:
            out["period_s"] = _positive(row["period_s"])
            out["duty"] = _positive(row["duty"])
            if out["duty"] > 1:
                raise ValueError("켜짐 비율은 0 초과 1 이하여야 합니다.")
        shape = row.get("shape", "rectangle")
        if shape not in FIELD_SHAPES:
            raise ValueError("외부 자기장 모양은 사각형 또는 삼각형을 고르세요.")
        if shape == "triangle":
            if out.get("duration_s") is None and "period_s" not in out:
                raise ValueError("삼각형 모양에는 지속시간 또는 주기 펄스를 지정하세요.")
            out["shape"] = shape
    elif kind != "noise_burst":
        out["axis"] = _axis(row["axis"], random)
    extra = row.keys() - out.keys() - extra_keys - ({"shape"} if kind == "external_field" else set())
    if extra:
        raise ValueError(f"지원하지 않는 교란 항목입니다: {', '.join(sorted(extra))}")
    return dict(sorted(out.items()))


def canonical(settings, duration, channels, native):
    if not isinstance(settings, dict):
        raise ValueError("센서 교란 설정은 객체여야 합니다.")
    if not settings:
        raise ValueError("교란을 하나 이상 넣거나 센서 교란을 끄세요.")
    if type(settings.get("version")) is not int or settings["version"] != 1:
        raise ValueError("센서 교란 설정 버전은 1이어야 합니다.")
    if settings.keys() - {"version", "manual", "random", "init_window", "field_injection"}:
        raise ValueError("지원하지 않는 센서 교란 설정 항목입니다.")
    if any(p.casefold().startswith("disturbance_") for p in channels):
        raise ValueError("교란 기록 파일 이름과 겹치는 프로파일 이름입니다.")
    rows = [settings.get(key, []) for key in ("manual", "random")]
    if not all(isinstance(group, list) for group in rows):
        raise ValueError("직접 지정과 무작위는 행 목록이어야 합니다.")
    if not any(rows):
        raise ValueError("교란을 하나 이상 넣거나 센서 교란을 끄세요.")
    if len(rows[0]) > MAX_EVENTS:
        raise ValueError("교란 수가 너무 많습니다.")
    if settings.get("init_window") not in ("allow", "clear"):
        raise ValueError("초기화 구간 정책을 고르세요.")
    out = {"version": 1, "init_window": settings["init_window"]}
    external = any(isinstance(row, dict) and row.get("kind") == "external_field" for group in rows for row in group)
    injection = settings.get("field_injection")
    if external:
        if injection not in ("before_response", "output"):
            raise ValueError("외부 자기장 주입 위치를 고르세요.")
        out["field_injection"] = injection
    elif "field_injection" in settings:
        raise ValueError("외부 자기장이 있을 때만 주입 위치를 고르세요.")
    for key, group in zip(("manual", "random"), rows):
        if key not in settings:
            continue
        out[key] = []
        for index, row in enumerate(group, 1):
            label = "직접 지정" if key == "manual" else "무작위"
            try:
                item = _row(row, key == "random", duration, channels, injection, native)
            except KeyError as exc:
                raise ValueError(f"{label} {index}행: {exc.args[0]} 값을 입력하세요.") from None
            except ValueError as exc:
                raise ValueError(f"{label} {index}행: {exc}") from None
            out[key].append(item)
    return dict(sorted(out.items()))
