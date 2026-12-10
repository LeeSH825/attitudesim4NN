"""BEE-1012 orbit and attitude scenario.

    from srcs.api import propagate_environment, scenario_config

    env = propagate_environment(scenario_config(duration_s=600))
"""

from copy import deepcopy
from datetime import datetime

from .nearest_tle import nearest_tle_plan
from .received_tle import received_tle_plan
from .tle import select_tle
from .tle_catalog import get_tle_history, load_tle_histories

if "." in __package__:
    from ..configs.actuator import resolve_actuator_config
    from ..configs.attitude import resolve_attitude_config
    from ..configs.orbit import BEE1012_TLE_PATH, SCENARIO_CONFIG, TLE_CONFIG
    from ..configs.truth import resolve_truth_config
else:
    from configs.actuator import resolve_actuator_config
    from configs.attitude import resolve_attitude_config
    from configs.orbit import BEE1012_TLE_PATH, SCENARIO_CONFIG, TLE_CONFIG
    from configs.truth import resolve_truth_config


def _copy_options(value):
    # 사용자 모델 함수와 Basilisk 객체를 소유한 호출 객체의 동일성을 유지한다.
    if callable(value):
        return value
    if isinstance(value, dict):
        return {key: _copy_options(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_copy_options(item) for item in value)
    if isinstance(value, list):
        return [_copy_options(item) for item in value]
    return deepcopy(value)


def scenario_config(
    duration_s: int | None = None, *, epoch_utc_iso=None, orbit_source=None,
    tle=None, orbit=None, cartesian=None, spacecraft=None, dynamics=None,
    magnetic_field=None, ephemeris=None, sampling=None, attitude=None, actuator=None, truth=None,
) -> dict:
    """Build a run configuration for the requested start UTC and duration.

    Supply one of tle, orbit (classical elements), or cartesian to select the
    orbit source for a run. The default on_tle_arrival selection integrates
    with the configured forces between accepted TLE deliveries. For an explicit
    availability log pass tle.received_at_utc in catalog order. nearest_each_sample
    evaluates the closest TLE with SGP4 over the 1 Hz grid. A single TLE selected by first, index, or
    latest_before_start initializes the configured Basilisk force models instead.
    Other sections such as spacecraft and magnetic_field are passed to propagate_environment.
    attitude selects the pointing law, body axes and target commands used by
    make_attitude. actuator configures the reaction wheels and their controller.
    truth selects the gyro and magnetometer sample rates and chunk duration.

        cfg = scenario_config(600, tle={"selection": "nearest_each_sample"})
        cfg = scenario_config(600, tle={"history_id": "UEL-Y-Sys", "selection": "first"})
        cfg = scenario_config(600, tle={"index": 3}, dynamics={"earth_gravity": "point_mass"})
        cfg = scenario_config(600, epoch_utc_iso="2026-11-01T00:00:00Z",
                              tle={"selection": "latest_before_start"})
        cfg = scenario_config(60, cartesian={"r_I_m": r0, "v_I_m_s": v0})
    """
    inputs = {"tle": tle, "elements": orbit, "cartesian": cartesian}
    supplied = [name for name, value in inputs.items() if value is not None]
    if len(supplied) > 1:
        raise ValueError("Choose one initial-state input: tle, orbit, or cartesian")
    if supplied and orbit_source not in (None, supplied[0]):
        raise ValueError(f"{orbit_source=} conflicts with the supplied {supplied[0]} input")
    source = orbit_source if orbit_source is not None else SCENARIO_CONFIG["orbit_source"]
    if supplied:
        source = supplied[0]

    epoch_text = SCENARIO_CONFIG["epoch_utc_iso"] if epoch_utc_iso is None else epoch_utc_iso
    epoch = datetime.fromisoformat(epoch_text)
    if epoch.utcoffset() is None:
        raise ValueError("epoch_utc_iso must specify UTC or a UTC offset")
    cfg = {
        "epoch_utc_iso": epoch_text,
        "duration_s": SCENARIO_CONFIG["duration_s"] if duration_s is None else duration_s,
        "environment_step_s": 1,
        "orbit_source": source,
        "attitude": _copy_options(resolve_attitude_config({"attitude": attitude or {}})),
    }
    if truth is not None:
        cfg["truth"] = resolve_truth_config({"truth": truth})
    if actuator is not None or cfg["attitude"]["model"] == "reaction_wheels":
        cfg["actuator"] = _copy_options(resolve_actuator_config(actuator))
    for key, value in (
        ("spacecraft", spacecraft), ("dynamics", dynamics), ("magnetic_field", magnetic_field),
        ("ephemeris", ephemeris), ("sampling", sampling),
    ):
        if value is not None:
            cfg[key] = _copy_options(value)
    if source == "tle":
        options = {**TLE_CONFIG, **(tle or {})}
        history = None
        records = None
        if "history_id" in options:
            if tle and "path" in tle:
                raise ValueError("TLE 이력 식별자와 파일 경로 중 하나를 지정하세요.")
            history = get_tle_history(options.pop("history_id"))
        elif not (tle and "path" in tle) and options["path"] == BEE1012_TLE_PATH:
            default_id, histories = load_tle_histories()
            history = histories[default_id]
        if history is not None:
            options["path"] = history.path
            records = history.read_pairs()
        if tle and "index" in tle and "selection" not in tle:
            options["selection"] = "index"
        if options["selection"] == "on_tle_arrival":
            unknown = options.keys() - {"path", "selection", "index", "received_at_utc"}
            if unknown:
                raise ValueError(f"Unknown TLE options: {sorted(unknown)}")
            cfg["tle"] = received_tle_plan(options["path"], start_utc=epoch, duration_s=cfg["duration_s"],
                                           received_at_utc=options.get("received_at_utc"), _records=records)
        elif options["selection"] == "nearest_each_sample":
            unknown = options.keys() - {"path", "selection", "index"}
            if unknown:
                raise ValueError(f"Unknown TLE options: {sorted(unknown)}")
            cfg["tle"] = nearest_tle_plan(options["path"], start_utc=epoch, duration_s=cfg["duration_s"],
                                          _records=records)
        else:
            cfg["tle_lines"], cfg["tle"] = select_tle(start_utc=epoch, _records=records, **options)
        if history is not None:
            cfg["tle"].update(history_id=history.id, history_label=history.label,
                              satellite_id=records[0][0][2:7].strip())
    elif source == "elements":
        cfg["orbit"] = deepcopy({**SCENARIO_CONFIG["orbit"], **(orbit or {})})
    elif source == "cartesian":
        state = SCENARIO_CONFIG["cartesian"] if cartesian is None else cartesian
        if state is None or "r_I_m" not in state or "v_I_m_s" not in state:
            raise ValueError("cartesian requires r_I_m and v_I_m_s at the scenario epoch")
        cfg["cartesian"] = deepcopy(state)
    else:
        raise ValueError(f"orbit_source must be 'tle', 'elements', or 'cartesian', got {source!r}")
    return cfg


# 기존 코드에서 쓰는 함수 이름이다.
bee1012_config = scenario_config
