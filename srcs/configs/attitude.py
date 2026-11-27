"""BEE-1012의 2b 자세 유도 설정. 축 벡터는 위성 본체 좌표계 성분이다."""

from collections.abc import Mapping

from .ground_stations import GROUND_STATION_CONFIG, get_ground_station_profile, ground_station_settings
if "." in __package__:
    from ..attitude.repetition import normalize_repeat
else:
    from attitude.repetition import normalize_repeat

ATTITUDE_CONFIG = {
    "model": "sun_pointing",        # "sun_pointing", "scheduled_pointing", "reaction_wheels" 또는 함수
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
}


def resolve_attitude_config(cfg=None):
    """Return the knot spacing and the selected pointing law's own settings."""
    cfg = {} if cfg is None else cfg
    overrides = cfg.get("attitude", {})
    model = overrides.get("model", ATTITUDE_CONFIG["model"])
    schedule = overrides.get("schedule_s", cfg.get("schedule_s"))
    if callable(model):
        options = ATTITUDE_CONFIG.copy() if model is ATTITUDE_CONFIG["model"] else {}
        options.update(overrides)
    elif isinstance(model, str) and model in ("sun_pointing", "scheduled_pointing", "reaction_wheels"):
        # A supplied timetable also works with existing flat mission configurations.
        if model == "sun_pointing" and schedule is not None and len(schedule):
            model = "scheduled_pointing"
        options = SUN_POINTING_CONFIG.copy()
        if model != "sun_pointing":
            options.update(SLEW_CONFIG)
        options.update(overrides)
        if schedule is not None:
            options["schedule_s"] = schedule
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
        elif model == "sun_pointing":
            raise ValueError("지향을 반복하려면 전환 일정 또는 반작용휠 명령을 선택하세요.")
        else:
            options["repeat"] = repeat
        if model == "sun_pointing":
            for key in ("commands", "schedule_s", "ground_stations"):
                options.pop(key, None)
        else:
            stations = options["ground_stations"]
            if not isinstance(stations, Mapping) or not all(isinstance(site, Mapping) for site in stations.values()):
                raise ValueError("ground_stations must map each station name to its settings")
            if instant_commands:
                options.pop("schedule_s", None)
                target = options["initial_target"]
                if not isinstance(target, str) or (target not in ("sun", "earth") and target not in stations):
                    raise ValueError("초기 지향 대상은 태양(sun), 지구(earth) 또는 등록한 지상국 이름이어야 합니다.")
            # Persist the actual antenna axes and site height for run.json replay.
            options["ground_stations"] = {name: {**GROUND_STATION_CONFIG, **site} for name, site in stations.items()}
    else:
        raise ValueError("Unknown attitude.model. Choose sun_pointing, scheduled_pointing, reaction_wheels or a function")

    options["model"] = model
    options["knot_step_s"] = overrides.get(
        "knot_step_s", cfg.get("attitude_knot_step_s", ATTITUDE_CONFIG["knot_step_s"])
    )
    return options
