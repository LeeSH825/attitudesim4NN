"""BEE-1012의 자세 유도 설정. 축 벡터는 위성 본체 좌표계 성분이다."""

from collections.abc import Mapping
from math import isfinite
from numbers import Real

from .ground_stations import (
    GROUND_STATION_CONFIG, get_ground_station_profile, ground_station_settings, resolve_ground_stations,
)
if "." in __package__:
    from ..attitude.repetition import normalize_repeat
else:
    from attitude.repetition import normalize_repeat

ATTITUDE_CONFIG = {
    "model": "sun_pointing",        # "sun_pointing", "earth_pointing", "scheduled_pointing", "reaction_wheels" 또는 함수
    "knot_step_s": 1.0,
    # 사용자 정의 함수를 선택하면 그 함수에 필요한 키워드 인자를 여기에 추가한다.
}

SUN_POINTING_CONFIG = {
    "sun_axis_B": (1.0, 0.0, 0.0),  # 태양을 향하는 패널 법선
    "roll_axis_B": (0.0, 1.0, 0.0),  # 태양 방향에 수직으로 투영한 궤도 법선을 향하는 축
}

_default_station = get_ground_station_profile()
SLEW_CONFIG = {
    "earth_axis_B": (0.0, 0.0, 1.0),       # 지구 중심을 향하는 본체 축
    "earth_roll_axis_B": (0.0, 1.0, 0.0),  # 궤도면 법선을 향하는 본체 축
    "initial_target": "sun",  # 시각 명령 모드의 초기 자세 및 첫 명령 전 추적 대상
    "commands": (),  # 예: ({"time_s": 10.0, "target": "earth"}, {"time_s": 120.0, "target": "sun"})
    "schedule_s": (),  # 전환 시작·종료 시각과 목표. 형식은 README.md 참조
    "repeat": {"mode": "once"},  # "orbit" 또는 {"mode": "period", "period_s": 초}
    "ground_stations": {_default_station["station_id"]: ground_station_settings(_default_station)},
    "station_visibility": None,  # 선택한 지상국의 고도각으로 지향 대상을 자동 전환
}


def normalize_station_visibility(value, stations, *, timed_slew=True):
    """Validate and freeze an optional ground-station elevation override."""
    if value is None:
        return None
    if not isinstance(value, Mapping) or set(value) - {"station_id", "min_elevation_deg", "slew_s", "min_contact_s"}:
        raise ValueError("지상국 고도각 지향 설정에는 station_id, min_elevation_deg와 선택 항목 slew_s, "
                         "min_contact_s를 지정하세요.")
    station = value.get("station_id")
    if not isinstance(station, str) or not isinstance(stations, Mapping) or station not in stations:
        raise ValueError("고도각 기준을 적용할 지상국을 등록된 목록에서 선택하세요.")
    if "." in __package__:
        from ..attitude.visibility import validate_min_elevation
    else:
        from attitude.visibility import validate_min_elevation
    elevation = validate_min_elevation(value.get("min_elevation_deg"))
    normalized = {"station_id": station, "min_elevation_deg": elevation}
    # 최소 가시 시간보다 짧은 구간은 건너뛴다. 기본값은 진입·복귀 기동을 모두 넣을 수 있는 기동 시간의 두 배이고,
    # 휠 명령 모드는 기동 시간이 없어 0초(모든 구간 사용)이다.
    contact = 0.0
    if timed_slew:
        slew = value.get("slew_s", 10.0)
        if isinstance(slew, bool) or not isinstance(slew, Real) or not isfinite(slew) or slew <= 0:
            raise ValueError("고도각 지향 전환 시간은 유한한 양수(초)여야 합니다.")
        normalized["slew_s"] = float(slew)
        contact = 2 * float(slew)
    contact = value.get("min_contact_s", contact)
    if isinstance(contact, bool) or not isinstance(contact, Real) or not isfinite(contact) or contact < 0:
        raise ValueError("최소 가시 시간은 0 이상의 유한한 수(초)여야 합니다.")
    normalized["min_contact_s"] = float(contact)
    return normalized


def resolve_attitude_config(cfg=None):
    """Return the knot spacing and the selected pointing law's own settings."""
    cfg = {} if cfg is None else cfg
    overrides = cfg.get("attitude", {})
    model = overrides.get("model", ATTITUDE_CONFIG["model"])
    schedule = overrides.get("schedule_s", cfg.get("schedule_s"))
    if callable(model):
        if overrides.get("station_visibility") is not None:
            # 고도각 조건은 등록된 지향 모드에만 적용된다. 함수 법칙에 그대로 넘기면 오류가 나거나 조용히 무시된다.
            raise ValueError("지상국 고도각 조건은 태양·지구·예약 지향과 반작용휠 모드에서만 사용할 수 있습니다.")
        options = ATTITUDE_CONFIG.copy() if model is ATTITUDE_CONFIG["model"] else {}
        options.update(overrides)
    elif isinstance(model, str) and model in ("sun_pointing", "earth_pointing", "scheduled_pointing", "reaction_wheels"):
        # A supplied timetable also works with existing flat mission configurations.
        if model == "sun_pointing" and schedule is not None and len(schedule):
            model = "scheduled_pointing"
        options = SUN_POINTING_CONFIG.copy()
        use_visibility = overrides.get("station_visibility") is not None
        if model != "sun_pointing" or use_visibility:
            options.update(SLEW_CONFIG)
        options.update(overrides)
        if schedule is not None:
            options["schedule_s"] = schedule
        if model == "earth_pointing":
            # 지구 지향은 전환 없이 지구 중심만 추적한다. 지상국 고도각 조건은 그 위에 적용한다.
            if len(options.pop("commands", None) or ()) or len(options.pop("schedule_s", None) or ()):
                raise ValueError("지구 지향에는 전환 일정이나 목표 명령을 지정할 수 없습니다. 예약 지향 또는 반작용휠을 선택하세요.")
        commands = options.get("commands", ())
        timetable = options.get("schedule_s")
        has_timetable = timetable is not None and len(timetable) > 0
        if len(commands):
            if model != "reaction_wheels":
                raise ValueError("Select attitude.model='reaction_wheels' to issue instantaneous target commands")
            if has_timetable:
                raise ValueError("Choose either attitude.commands or attitude.schedule_s for one run")
        instant_commands = model == "reaction_wheels" and not has_timetable
        if not instant_commands:
            options.pop("initial_target", None)
        repeat = normalize_repeat(options.get("repeat", {"mode": "once"}))
        if repeat["mode"] == "once":
            options.pop("repeat", None)
        elif model in ("sun_pointing", "earth_pointing"):
            raise ValueError("지향을 반복하려면 전환 일정 또는 반작용휠 명령을 선택하세요.")
        else:
            options["repeat"] = repeat
        visibility = options.pop("station_visibility", None)
        if model == "sun_pointing" and not use_visibility:
            for key in ("commands", "schedule_s", "ground_stations"):
                options.pop(key, None)
        elif model == "earth_pointing" and not use_visibility:
            options.pop("ground_stations", None)
        else:
            stations = resolve_ground_stations(options["ground_stations"])
            options["ground_stations"] = stations
            if instant_commands:
                options.pop("schedule_s", None)
                target = options["initial_target"]
                if not isinstance(target, str) or (target not in ("sun", "earth") and target not in stations):
                    raise ValueError("초기 지향 대상은 태양(sun), 지구(earth) 또는 등록한 지상국 이름이어야 합니다.")
            if visibility is not None:
                options["station_visibility"] = normalize_station_visibility(
                    visibility, stations, timed_slew=not instant_commands)
    else:
        raise ValueError("Unknown attitude.model. Choose sun_pointing, earth_pointing, scheduled_pointing, "
                         "reaction_wheels or a function")

    options["model"] = model
    options["knot_step_s"] = overrides.get(
        "knot_step_s", cfg.get("attitude_knot_step_s", ATTITUDE_CONFIG["knot_step_s"])
    )
    return options
