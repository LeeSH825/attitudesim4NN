"""Translate settings from the local web form to the scenario API."""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
from math import isfinite
from pathlib import Path
from threading import Lock

import numpy as np

from srcs.attitude.ground_station import geodetic_position
from srcs.attitude.pointing import _body_basis
from srcs.attitude.repetition import cycle_count, normalize_repeat, period_from_state, validate_cycle
from srcs.attitude.schedule import PointingSchedule
from srcs.attitude.targets import _command_intervals
from srcs.configs import stage3
from srcs.configs.actuator import ACTUATOR_CONFIG
from srcs.configs.attitude import (
    ATTITUDE_CONFIG, GROUND_STATION_CONFIG, SLEW_CONFIG, SUN_POINTING_CONFIG, normalize_station_visibility,
)
from srcs.configs.environment import DYNAMICS_CONFIG, EPHEMERIS_CONFIG, MAGNETIC_FIELD_CONFIG, SAMPLING_CONFIG
from srcs.configs.ground_stations import (
    GROUND_STATION_CATALOG_PATH, ground_station_settings, load_ground_station_catalog, resolve_ground_stations,
    select_ground_station_profile,
)
from srcs.configs.orbit import SCENARIO_CONFIG, TLE_CONFIG
from srcs.configs.reaction_wheels import load_reaction_wheel_catalog
from srcs.configs.paths import PROJECT_ROOT
from srcs.configs.spacecraft import (
    SPACECRAFT_CATALOG_PATH, DuplicateSpacecraftError, add_spacecraft_profile, get_spacecraft_profile,
    load_spacecraft_catalog,
)
from srcs.configs.truth import TRUTH_CONFIG, resolve_truth_config
from srcs.dynamics.gravity import _BODY_BY_TARGET, spice_target_names
from srcs.dynamics.inertia import inertia_tensor
from srcs.recording.samples import integration_step_ns
from srcs.scenario import scenario_config
from srcs.scenario.tle import _element_epoch, _tle_pairs
from srcs.scenario.tle_catalog import load_tle_histories
from srcs.sensors.profiles import (
    GRACEFO_SATELLITES, GRACEFO_SENSOR_MODEL_PATH, SENSOR_MODEL_SCHEMA, load_sensor_config, profile_enabled,
    resolve_sensor_profile, validate_profiles,
)


CHOICES = {
    "orbit_source": ["tle", "elements", "cartesian", "external"],
    "earth_gravity": ["j2", "point_mass"],
    "third_bodies": list(_BODY_BY_TARGET),
    "ephemeris_targets": ["earth", *_BODY_BY_TARGET],
    "magnetic_model": ["wmm2025", "centered_dipole"],
    "attitude_model": ["sun_pointing", "earth_pointing", "scheduled_pointing", "reaction_wheels"],
    "tle_selection": ["on_tle_arrival", "nearest_each_sample", "first", "index", "latest_before_start", "manual"],
}


def _stage3_defaults(profiles):
    """웹의 센서 출력 초기값을 CLI와 같은 프로젝트 설정에서 읽는다."""
    return {"enabled": stage3.WEB_DATASET_ENABLED, "window_s": stage3.WINDOW_S,
            "seed": stage3.SEED, "noise_scale": stage3.NOISE_SCALE, "profiles": profiles}


_PARSED = {}
_PARSED_LOCK = Lock()


def _parsed(loader, path):
    """Parse a settings file again only after it changes.

    A batch builds one configuration per scenario, and re-reading these files dominated that time.
    """
    try:
        stat = Path(path).stat()
    except OSError:
        return loader(path)
    key, signature = (loader, str(path)), (stat.st_mtime_ns, stat.st_size)
    with _PARSED_LOCK:
        hit = _PARSED.get(key)
    if hit is None or hit[0] != signature:
        hit = (signature, loader(path))
        with _PARSED_LOCK:
            _PARSED[key] = hit
    return deepcopy(hit[1])


def _sensor_model():
    try:
        bee = _parsed(load_sensor_config, stage3.SENSOR_MODEL_PATH)
        gracefo = _parsed(load_sensor_config, GRACEFO_SENSOR_MODEL_PATH)
    except (OSError, ValueError) as exc:
        raise ValueError(f"센서 설정 파일을 확인하세요. ({exc})") from exc
    for key in ("schema", "reference_C", "temperature"):
        if bee.get(key) != gracefo.get(key):
            raise ValueError(f"센서 설정 파일의 {key} 값이 서로 다릅니다.")
    if bee["profiles"].keys() & gracefo["profiles"].keys():
        raise ValueError("센서 설정 파일에 같은 프로파일 이름이 있습니다.")
    return validate_profiles({**bee, "profiles": {**bee["profiles"], **gracefo["profiles"]}})


def _available_profiles(sensor_model):
    native = sensor_model.get("schema") == SENSOR_MODEL_SCHEMA
    return [name for name, profile in sensor_model["profiles"].items()
            if profile_enabled(profile, require_flag=native, name=name)]


def _sensor_types(model, names):
    """구현한 센서 종류마다 사용할 수 있는 장치와 설정 기능을 웹에 제공한다."""
    native = model.get("schema") == SENSOR_MODEL_SCHEMA
    catalog = []
    for kind, descriptor in stage3.sensor_types_for_model(native=native).items():
        field = kind if native else descriptor["legacy_field"]
        profiles = [name for name in names if field in model["profiles"][name]]
        if not profiles:
            continue
        preferred = descriptor["default_profile"]
        name = profiles[0] if preferred is None else preferred
        if name not in profiles:
            raise ValueError(f"{descriptor['label']}의 기본 프로파일 {name}을 활성 프로파일에서 찾을 수 없습니다.")
        supports_temperature = native and descriptor["supports_temperature"]
        thermal = model["profiles"][name][kind]["use_temperature"] if supports_temperature else False
        catalog.append({
            "id": kind, "label": descriptor["label"], "legacy_field": descriptor.get("legacy_field"),
            "profiles": profiles, "supports_temperature": supports_temperature,
            "default_selection": {"profile": name, "use_temperature": thermal},
        })
    return catalog


def _default_sensor_selection(types):
    """선택 대화상자의 전체 목록 중 설정 파일에 지정한 센서만 처음부터 배치한다."""
    available = {sensor["id"]: sensor["default_selection"] for sensor in types}
    selection = {}
    for kind in stage3.WEB_DEFAULT_SENSOR_TYPES:
        if kind not in available or kind in selection:
            raise ValueError(f"WEB_DEFAULT_SENSOR_TYPES의 센서 종류와 활성 프로파일을 확인하세요: {kind}")
        selection[kind] = available[kind].copy()
    return selection


def _selected_sensor_model(model, names):
    """선택한 장치의 계수와 공통 모델을 JSONC에 적힌 원래 단위로 반환한다."""
    return {**model, "profiles": {name: model["profiles"][name] for name in names}}


def _defaults(catalog_path, station_catalog, spacecraft_profile=None, ground_station_profile=None):
    try:
        vehicle = get_spacecraft_profile(spacecraft_profile, path=catalog_path)
    except KeyError:
        raise ValueError(f"저장된 위성 목록에서 모델 태그를 찾을 수 없습니다. {spacecraft_profile}") from None
    try:
        station = select_ground_station_profile(station_catalog, ground_station_profile)
    except KeyError:
        raise ValueError(f"저장된 지상국 목록에서 식별자를 찾을 수 없습니다. {ground_station_profile}") from None
    stations = {station["station_id"]: ground_station_settings(station)}
    return deepcopy({
        **SCENARIO_CONFIG,
        "tle": {key: TLE_CONFIG[key] for key in ("selection", "index")},
        "spacecraft": vehicle,
        "dynamics": DYNAMICS_CONFIG,
        "magnetic_field": MAGNETIC_FIELD_CONFIG,
        "ephemeris": EPHEMERIS_CONFIG,
        "sampling": SAMPLING_CONFIG,
        "attitude": {**ATTITUDE_CONFIG, **SUN_POINTING_CONFIG, **SLEW_CONFIG, "ground_stations": stations},
        "actuator": ACTUATOR_CONFIG,
        "truth": TRUTH_CONFIG,
    })


# 웹 생성 화면의 처음값. 기준 BEE 데이터(태양 지향, 지상국 통과 중 지상국 지향)와 같게 둔다.
# 화면에 처음 채우는 값만 바꾸며, 값을 빼고 보낸 API·명령줄 요청의 기본값(srcs/configs)은 그대로다.
WEB_SCREEN_DEFAULTS = {
    "third_bodies": ["sun", "moon"],
    "station_visibility": {"min_elevation_deg": 5.0, "slew_s": 63.0, "min_contact_s": 126.0},
    "window_s": 5400,
    "use_temperature": False,
}


def _apply_screen_defaults(defaults, types, selection):
    defaults["dynamics"]["third_bodies"] = list(WEB_SCREEN_DEFAULTS["third_bodies"])
    station_id = next(iter(defaults["attitude"]["ground_stations"]))
    defaults["attitude"]["station_visibility"] = {"station_id": station_id, **WEB_SCREEN_DEFAULTS["station_visibility"]}
    defaults["stage3"]["window_s"] = WEB_SCREEN_DEFAULTS["window_s"]
    for sensor in types:
        if sensor["supports_temperature"]:
            sensor["default_selection"]["use_temperature"] = WEB_SCREEN_DEFAULTS["use_temperature"]
    for _, choice in sensor_choices(selection):
        choice["use_temperature"] = WEB_SCREEN_DEFAULTS["use_temperature"]


# Published nominal orbits offered as buttons in the orbit-elements form. A button only fills the
# visible fields; the run records whatever values the fields hold when it starts.
ORBIT_ELEMENT_PRESETS = (
    {
        "id": "GRACE-FO",
        "label": "GRACE-FO 공칭 궤도",
        "values": {"altitude_m": 490_000, "eccentricity": 0.0, "inclination_deg": 89.0},
        "note": "고도 약 490 km의 근원형 극궤도(경사각 89°)를 원 궤도로 둡니다. "
                "승교점 적경, 근지점 인수, 진근점 이각은 바꾸지 않습니다.",
        "source_url": "https://www.jpl.nasa.gov/news/press_kits/grace-fo/download/grace-fo_launch_press_kit.pdf",
    },
)


def add_released_spacecraft(path=SPACECRAFT_CATALOG_PATH):
    """Copy spacecraft a newer release ships into a catalog that an earlier release seeded."""
    shipped = PROJECT_ROOT / "config" / "spacecraft.json"
    if Path(path).resolve() == shipped.resolve():
        return []
    known = {row["model_tag"].casefold() for row in load_spacecraft_catalog(path)["spacecraft"]}
    added = []
    for row in load_spacecraft_catalog(shipped)["spacecraft"]:
        if row["model_tag"].casefold() in known:
            continue
        try:
            add_spacecraft_profile(row, path=path)
        except DuplicateSpacecraftError:
            continue
        added.append(row["model_tag"])
    return added


def options(*, catalog_path=SPACECRAFT_CATALOG_PATH, ground_station_catalog_path=GROUND_STATION_CATALOG_PATH):
    """Return editable presets and TLE epochs, with paths confined to the project configuration."""
    default_id, histories = load_tle_histories()
    history_options = {key: history.web_options() for key, history in histories.items()}
    defaults = _defaults(catalog_path, load_ground_station_catalog(ground_station_catalog_path))
    defaults["tle"]["history_id"] = default_id
    choices = deepcopy(CHOICES)
    try:
        model = _sensor_model()
        profiles = _available_profiles(model)
        types = _sensor_types(model, profiles)
        selection = _default_sensor_selection(types)
        choices["gracefo_sensor_profiles"] = _parsed(load_sensor_config, GRACEFO_SENSOR_MODEL_PATH)["profiles"]
        choices["stage3_sensor_model"] = _selected_sensor_model(model, profiles)
    except ValueError as exc:
        # 선택 기능인 센서 설정에 오류가 있어도 기존 참값 생성 작업은 생성할 수 있다.
        profiles = []
        types, selection = [], {}
        choices["stage3_error"] = str(exc)
    selected_names = list(dict.fromkeys(choice["profile"] for _, choice in sensor_choices(selection)))
    defaults["stage3"] = {**_stage3_defaults(selected_names), "sensors": selection,
                          "enabled": bool(selection), "include_in_zip": bool(selection) and stage3.WEB_DATASET_ENABLED}
    _apply_screen_defaults(defaults, types, selection)
    choices.update(stage3_profiles=profiles.copy(), stage3_sensor_types=types)
    try:
        wheels = load_reaction_wheel_catalog()
    except ValueError as exc:
        choices["reaction_wheel_error"] = str(exc)
        wheels = {"default_product_id": None, "products": []}
    if wheels["default_product_id"] is not None:
        product = next(row for row in wheels["products"] if row["id"] == wheels["default_product_id"])
        defaults["actuator"]["wheel_product_id"] = product["id"]
        defaults["actuator"]["wheel"].update(product["wheel"])
    return {"defaults": defaults, "tle_records": history_options[default_id]["records"],
            "tle_histories": list(history_options.values()), "choices": choices,
            "orbit_element_presets": deepcopy(ORBIT_ELEMENT_PRESETS),
            "reaction_wheel_products": wheels["products"], "reaction_wheel_custom": ACTUATOR_CONFIG["wheel"].copy()}


def _fields(value, allowed, name):
    if not isinstance(value, dict):
        raise ValueError(f"{name} 항목은 JSON 객체여야 합니다.")
    unexpected = value.keys() - set(allowed)
    if unexpected:
        raise ValueError(f"{name}에서 지원하지 않는 항목입니다: {', '.join(sorted(unexpected))}")
    return value


def _number(value, name, *, positive=False):
    if type(value) not in (float, int) or not isfinite(value) or (positive and value <= 0):
        raise ValueError(f"{name}에 유한한 {'양수' if positive else '수'}를 입력하세요.")
    return value


def _vector(value, name):
    if not isinstance(value, (tuple, list)) or len(value) != 3:
        raise ValueError(f"{name}에는 성분 3개를 입력하세요.")
    return [_number(component, name) for component in value]


def _check_model_section(submitted, original, editable, path):
    """편집 폼은 표시한 모든 필드를 보낸다. 단위·모델 종류·설명은 원본과 대조한다."""
    _fields(submitted, original, path)
    missing = original.keys() - submitted.keys()
    if missing:
        raise ValueError(f"{path}에 필요한 항목이 빠졌습니다: {', '.join(sorted(missing))}")
    for key in original.keys() - editable:
        if type(submitted[key]) is not type(original[key]) or submitted[key] != original[key]:
            raise ValueError(f"{path}.{key}는 센서 설정 파일에서 정한 값이어야 합니다.")


def _edited_sensor_model(submitted, original):
    """실행에 선택한 장치만 편집하며 계수 범위와 난수열 번호는 센서 데이터셋 공통 규칙으로 검사한다."""
    native = original.get("schema") == SENSOR_MODEL_SCHEMA
    top_fields = {"profiles", "reference_C", "temperature"} if native else {"profiles"}
    _check_model_section(submitted, original, top_fields, "sensor_model")
    if native:
        _check_model_section(submitted["temperature"], original["temperature"],
                             {"sunlit_C", "eclipse_C", "tau_s"}, "sensor_model.temperature")

    profiles = submitted["profiles"]
    if not isinstance(profiles, dict) or profiles.keys() != original["profiles"].keys():
        raise ValueError("sensor_model.profiles에는 이번 실행에 선택한 프로파일을 모두 지정해야 합니다.")
    types = stage3.sensor_types_for_model(native=native)
    profile_fields = {"rng_id"}
    profile_fields.update(types if native else (entry["legacy_field"] for entry in types.values()))
    for name, template in original["profiles"].items():
        _check_model_section(profiles[name], template, profile_fields, f"sensor_model.profiles.{name}")
        if name in GRACEFO_SATELLITES:
            for key in ("matrix_A", "torquer_C_uT_per_mA"):
                if profiles[name]["mag"].get(key) != template["mag"].get(key):
                    raise ValueError(f"{name}의 {key}는 센서 설정 파일에서 정한 값이어야 합니다.")

    # 제출된 모델은 완전한 스냅샷이다. 이전 스냅샷의 생략된 온도 선택은 당시 동작(적용)으로 복원한다.
    return validate_profiles(deepcopy(_selected_sensor_model(submitted, original["profiles"])))


def sensor_choices(selection):
    """센서별 선택을 (센서 종류, 선택) 쌍으로 펼친다.

    프로파일 하나는 {"profile", "use_temperature"} 객체로, 둘 이상은 그 객체의 목록으로 저장한다.
    """
    for kind, entry in selection.items():
        for choice in entry if isinstance(entry, list) else (entry,):
            yield kind, choice


def _selects_gracefo(settings):
    names = settings.get("profiles", [])
    if isinstance(names, list) and any(isinstance(name, str) and name in GRACEFO_SATELLITES for name in names):
        return True
    sensors = settings.get("sensors", {})
    return isinstance(sensors, dict) and any(
        isinstance(choice, dict) and isinstance(choice.get("profile"), str) and choice["profile"] in GRACEFO_SATELLITES
        for _, choice in sensor_choices(sensors))


def _sensor_choice(value, sensor, path):
    choice = _fields(value, {"profile", "use_temperature"}, path)
    name = choice.get("profile")
    if not isinstance(name, str) or name not in sensor["profiles"]:
        raise ValueError(f"{path}.profile에는 이 센서에서 사용 가능한 프로파일을 선택하세요.")
    thermal = choice.get("use_temperature", None if sensor["supports_temperature"] else False)
    if type(thermal) is not bool:
        raise ValueError(f"{path}.use_temperature에는 true 또는 false를 지정하세요.")
    if thermal and not sensor["supports_temperature"]:
        raise ValueError(f"{path}.use_temperature를 켤 수 있는 온도 항이 이 센서 모델에 없습니다.")
    return {"profile": name, "use_temperature": thermal}


def _sensor_selection(value, types):
    """추가한 센서만 검사하고 각 센서의 프로파일과 온도 선택을 보존한다.

    한 센서에 프로파일을 여러 개 고르면 같은 참값에서 프로파일마다 측정값을 만든다.
    프로파일이 하나뿐인 목록은 기존 요청과 같은 객체 형식으로 저장한다.
    """
    _fields(value, (sensor["id"] for sensor in types), "stage3.sensors")
    selection = {}
    for sensor in types:
        kind = sensor["id"]
        if kind not in value:
            continue
        path = f"stage3.sensors.{kind}"
        entry = value[kind]
        if not isinstance(entry, list):
            selection[kind] = _sensor_choice(entry, sensor, path)
            continue
        if not entry:
            raise ValueError(f"{path}에 사용할 프로파일을 하나 이상 선택하세요.")
        choices = [_sensor_choice(item, sensor, f"{path}[{index}]") for index, item in enumerate(entry)]
        names = [choice["profile"] for choice in choices]
        if len(set(names)) != len(names):
            raise ValueError(f"{path}에 같은 프로파일을 두 번 선택할 수 없습니다.")
        selection[kind] = choices if len(choices) > 1 else choices[0]
    return selection


def _stage3_output(requested, cfg):
    """센서 설정을 실행 기록에 고정하고, 출력을 요청한 경우 생성 조건도 확인한다."""
    defaults = _stage3_defaults([])
    output = {**defaults, **_fields(requested, {*defaults, "sensor_model", "sensors", "include_in_zip",
                                              "window_policy", "disturbances", "torquer_term"}, "센서 데이터셋 출력")}
    if output.get("window_policy", "beacon") not in ("beacon", "scenario_group"):
        raise ValueError("센서 창 배정 방식은 beacon 또는 scenario_group이어야 합니다.")
    enabled = output["enabled"]
    if type(enabled) is not bool:
        raise ValueError("센서 데이터셋 출력의 enabled에는 true 또는 false를 지정하세요.")
    if not enabled and "disturbances" in requested:
        raise ValueError("센서 교란을 넣으려면 센서 데이터셋 생성을 켜세요.")
    # ZIP 선택을 따로 보내지 않았던 요청은 생성한 데이터셋을 항상 ZIP에도 담았다.
    include_in_zip = requested.get("include_in_zip", enabled)
    if type(include_in_zip) is not bool:
        raise ValueError("센서 데이터셋 출력의 include_in_zip에는 true 또는 false를 지정하세요.")
    if include_in_zip and not enabled:
        raise ValueError("결과 ZIP에 센서 데이터셋을 포함하려면 로컬에서 센서 데이터를 생성해야 합니다.")
    output["include_in_zip"] = include_in_zip
    if (not enabled and "include_in_zip" not in requested and "sensor_model" not in requested
            and "torquer_term" not in requested and not _selects_gracefo(requested)):
        # 이전 웹 폼은 생성을 꺼도 당시 기본 프로파일 목록을 보냈다. 이 요청은 계수 파일 없이 실행한다.
        return {"enabled": False}
    if not enabled and requested.keys().isdisjoint({"sensors", "profiles", "sensor_model", "torquer_term"}):
        return {"enabled": False, "include_in_zip": False}

    if type(output["window_s"]) is not int or output["window_s"] < 1:
        raise ValueError("센서 데이터셋 창 길이는 1초 이상의 정수여야 합니다.")
    if enabled and output["window_s"] > cfg["duration_s"]:
        raise ValueError("센서 데이터셋 창 길이는 1초 이상이며 시나리오 생성 기간 이하인 정수여야 합니다.")
    if type(output["seed"]) is not int or output["seed"] < 0:
        raise ValueError("센서 데이터셋 난수 시드는 0 이상의 정수여야 합니다.")
    if _number(output["noise_scale"], "센서 데이터셋 백색 잡음 배율") < 0:
        raise ValueError("센서 데이터셋 백색 잡음 배율은 0 이상이어야 합니다.")
    if enabled:
        stage3.validate_sensor_settings()

    if (not enabled and requested.get("sensors") == {} and output["profiles"] == []
            and "sensor_model" not in requested and "torquer_term" not in requested):
        # 센서를 모두 제거하고 계수 스냅샷도 생략한 참값 전용 요청.
        return output
    model = _sensor_model()
    available = _available_profiles(model)
    selection = None
    if "sensors" in requested:
        selection = _sensor_selection(requested["sensors"], _sensor_types(model, available))
        if enabled and not selection:
            raise ValueError("센서 데이터셋에 사용할 센서를 하나 이상 추가하세요.")
        selected_names = list(dict.fromkeys(choice["profile"] for _, choice in sensor_choices(selection)))
    else:
        # 종전 여러 장치 일괄 생성 요청은 장치별로 모든 센서를 생성한다.
        selected_names = [name for name in available if name not in GRACEFO_SATELLITES]
    names = requested.get("profiles", selected_names)
    if (not isinstance(names, list) or (enabled and not names)
            or any(not isinstance(name, str) or name not in available for name in names)):
        raise ValueError("센서 데이터셋 출력에서 활성 센서 프로파일을 하나 이상 선택하세요.")
    if len(names) != len(set(names)):
        raise ValueError("센서 프로파일은 중복 없이 선택하세요.")
    if selection is not None and set(names) != set(selected_names):
        raise ValueError("stage3.profiles가 센서별로 선택한 프로파일 목록과 일치해야 합니다.")
    selected = _selected_sensor_model(model, names)
    if "sensor_model" in requested:
        selected = _edited_sensor_model(requested["sensor_model"], selected)
    mag_names = names if selection is None else [c["profile"] for k, c in sensor_choices(selection) if k == "mag"]
    uses_torquer = any(np.any(selected["profiles"][name].get("mag", {}).get("torquer_C_uT_per_mA", 0))
                       for name in mag_names)
    if uses_torquer and requested.get("torquer_term") != "none":
        raise ValueError("토커 전류가 없으므로 stage3.torquer_term에 토커 항 없음(none)을 지정하세요.")
    if not uses_torquer and "torquer_term" in requested:
        raise ValueError("토커 계수가 있는 자력계를 고른 경우에만 stage3.torquer_term을 지정할 수 있습니다.")
    if selected.get("schema") == SENSOR_MODEL_SCHEMA:
        if selection is not None:
            selected = deepcopy(selected)
            for kind, choice in sensor_choices(selection):
                if stage3.SENSOR_TYPES[kind]["supports_temperature"]:
                    selected["profiles"][choice["profile"]][kind]["use_temperature"] = choice["use_temperature"]
        if enabled:
            for name, profile in selected["profiles"].items():
                try:
                    resolve_sensor_profile(profile)
                except ValueError as exc:
                    raise ValueError(f"sensor_model.profiles.{name}: {exc}") from exc
    if selection is not None:
        output["sensors"] = selection
    output = {**output, "profiles": list(names), "sensor_model": selected}
    if "disturbances" in requested:
        from .disturbance_views import sensor_disturbances
        output["disturbances"] = sensor_disturbances(output, cfg, normalize_only=True)
    return output


def _choice(value, group):
    if value not in CHOICES[group]:
        raise ValueError(f"{group}에서 선택할 수 있는 값은 {', '.join(CHOICES[group])}입니다.")
    return value


def _select_orbit(payload, defaults, epoch):
    source = payload.get("orbit_source")
    if source is None:
        supplied = [source for key, source in (("tle", "tle"), ("orbit", "elements"), ("cartesian", "cartesian"))
                    if payload.get(key) is not None]
        if len(supplied) > 1:
            raise ValueError("초기 궤도 형식을 하나만 지정하거나 orbit_source를 선택하세요.")
        source = supplied[0] if supplied else defaults["orbit_source"]
    _choice(source, "orbit_source")
    if source == "cartesian":
        state = _fields(payload.get("cartesian", defaults["cartesian"]), ("r_I_m", "v_I_m_s"), "cartesian")
        pos, vel = (_vector(state.get(key), key) for key in ("r_I_m", "v_I_m_s"))
        if not any(pos):
            raise ValueError("r_I_m은 지구 중심에서 떨어진 J2000 위치여야 합니다.")
        return {"cartesian": {"r_I_m": pos, "v_I_m_s": vel}}, {}
    if source == "elements":
        elements = {**defaults["orbit"], **_fields(payload.get("orbit", {}), defaults["orbit"], "orbit")}
        for key, value in elements.items():
            _number(value, key)
        if not 0 <= elements["eccentricity"] < 1 or elements["altitude_m"] <= -6_378_136.3:
            raise ValueError("타원 궤도의 이심률은 0 이상 1 미만이고 장반경은 양수여야 합니다.")
        return {"orbit": elements}, {}
    # scenario_config resolves the shared attitude/truth settings before we replace its seed.
    if source == "external":
        return {"orbit_source": "elements"}, {"orbit_source": "external"}

    tle = _fields(payload.get("tle", {}), ("selection", "index", "lines", "received_at_utc", "history_id"), "tle")
    selection = tle.get("selection", "index" if "index" in tle else defaults["tle"]["selection"])
    _choice(selection, "tle_selection")
    if selection != "manual":
        history_id = tle["history_id"] if "history_id" in tle else load_tle_histories()[0]
        settings = {"selection": selection, "history_id": history_id}
    if selection == "on_tle_arrival":
        if "received_at_utc" in tle:
            settings["received_at_utc"] = tle["received_at_utc"]
        return {"tle": settings}, {}
    if "received_at_utc" in tle:
        raise ValueError("수신 시각 목록은 새 TLE 수신 시 갱신 방식에서 사용하세요.")
    if selection == "nearest_each_sample":
        return {"tle": settings}, {}
    if selection != "manual":
        index = tle.get("index", defaults["tle"]["index"])
        if selection == "index" and (type(index) is not int or index < 0):
            raise ValueError("TLE 기록 번호는 0 이상의 정수여야 합니다.")
        return {"tle": {**settings, "index": index}}, {}

    lines = tle.get("lines")
    if not isinstance(lines, (tuple, list)) or len(lines) != 2 or not all(isinstance(s, str) for s in lines):
        raise ValueError("직접 입력할 TLE의 첫째 줄과 둘째 줄을 입력하세요.")
    lines = [s.rstrip("\r\n") for s in lines]
    if not all(len(s) in (68, 69) and s.isascii() and s.isprintable() for s in lines):
        raise ValueError("각 TLE 줄에는 공백을 포함한 고정폭 68~69자의 ASCII 문자가 필요합니다.")
    from sgp4.earth_gravity import wgs72
    from sgp4.io import twoline2rv, verify_checksum
    from srcs.scenario.tle import tle_initial_state

    pair = next(_tle_pairs(lines))
    verify_checksum(*pair)
    twoline2rv(*pair, wgs72)
    tle_initial_state(*pair, epoch)
    return {"orbit_source": "elements"}, {
        "orbit_source": "tle", "tle_lines": pair,
        "tle": {"selection": "manual", "epoch_utc": _element_epoch(pair).isoformat().replace("+00:00", "Z")},
    }


def _validate_environment(settings, epoch, end, *, prescribed_orbit):
    vehicle, dynamics = settings["spacecraft"], settings["dynamics"]
    tag = vehicle["model_tag"]
    if not isinstance(tag, str) or not tag.strip() or not tag.isprintable():
        raise ValueError("spacecraft.model_tag에 위성 이름을 입력하세요.")
    mass = _number(vehicle["mass_kg"], "mass_kg", positive=True)
    sides = vehicle["uniform_box_m"]
    if sides is not None and min(_vector(sides, "uniform_box_m")) <= 0:
        raise ValueError("본체 XYZ 치수는 0보다 커야 합니다.")
    if vehicle["inertia_kg_m2"] is not None or sides is not None:
        inertia_tensor(vehicle, mass)
    elif not prescribed_orbit or settings["attitude"]["model"] == "reaction_wheels":
        raise ValueError("Basilisk 궤도 적분이나 반작용휠을 사용하려면 본체 XYZ 치수 또는 관성 텐서를 입력하세요.")
    _choice(dynamics["earth_gravity"], "earth_gravity")
    if dynamics["force_models"] not in ([], ()):
        raise ValueError("웹에서 선택할 수 있는 힘 모델은 기본 중력·제3체·대기 항력·태양 복사압입니다.")
    for section, key in ((dynamics, "third_bodies"), (settings["ephemeris"], "targets"),
                         (settings["ephemeris"], "record_positions")):
        if not isinstance(section[key], (list, tuple)):
            raise ValueError(f"{key}에 천체 이름 목록을 입력하세요.")
        section[key] = spice_target_names(section[key])
    third_bodies = dynamics["third_bodies"]
    if "earth" in third_bodies or len(set(third_bodies)) != len(third_bodies):
        raise ValueError("제3체는 지구 외의 천체를 중복 없이 선택하세요.")
    if type(dynamics["solar_radiation_pressure"]) is not bool:
        raise ValueError("solar_radiation_pressure에는 true 또는 false를 입력하세요.")
    drag = dynamics["atmospheric_drag"]
    if drag is not None:
        _fields(drag, ("reference_altitude_m", "reference_density_kg_m3", "scale_height_m"), "atmospheric_drag")
        for key in ("reference_altitude_m", "reference_density_kg_m3", "scale_height_m"):
            _number(drag.get(key), key, positive=key != "reference_altitude_m")
    for key, coefficient, active in (("drag_surface", "cd", drag is not None),
                                     ("srp_surface", "cr", dynamics["solar_radiation_pressure"])):
        surface = vehicle[key]
        if surface is None and not active:
            continue
        _fields(surface, ("area_m2", coefficient), f"spacecraft.{key}")
        _number(surface.get("area_m2"), f"{key}.area_m2", positive=True)
        if _number(surface.get(coefficient), f"{key}.{coefficient}") < 0:
            raise ValueError(f"{key}.{coefficient}는 0 이상이어야 합니다.")
    magnetic = settings["magnetic_field"]
    _choice(magnetic["model"], "magnetic_model")
    if magnetic["model"] == "wmm2025":
        if magnetic.pop("coefficients_nt", None) is not None:
            raise ValueError("coefficients_nt는 중심 쌍극자 모델에서 설정하세요.")
        if epoch < datetime(2025, 1, 1, tzinfo=timezone.utc) or end > datetime(2030, 1, 1, tzinfo=timezone.utc):
            raise ValueError("WMM2025의 유효 기간은 2025-01-01부터 2030-01-01 UTC까지입니다. 시작 시각과 생성 기간을 확인하세요.")
    elif magnetic.get("coefficients_nt") is not None:
        _vector(magnetic["coefficients_nt"], "coefficients_nt")
    integration_step_ns(settings["sampling"]["integration_step_s"])


def _attitude(settings, duration, station_catalog):
    model = _choice(settings["model"], "attitude_model")
    repeat = normalize_repeat(settings["repeat"])
    repeating = repeat["mode"] != "once"
    if repeat["mode"] == "orbit":
        repeat.pop("period_s", None)  # Recompute for this epoch, including when reusing a saved config.
    settings["repeat"] = repeat
    _number(settings["knot_step_s"], "knot_step_s", positive=True)
    _body_basis(settings["sun_axis_B"], settings["roll_axis_B"])
    if model == "sun_pointing" and not settings["schedule_s"]:
        if repeating:
            raise ValueError("반복할 지향 일정 또는 반작용휠 명령을 선택하세요.")
        if settings["commands"]:
            raise ValueError("목표 전환 명령은 반작용휠 모델에서 설정하세요.")
        if settings.get("station_visibility") is None:
            return {key: settings[key] for key in (*ATTITUDE_CONFIG, *SUN_POINTING_CONFIG)}
    _body_basis(settings["earth_axis_B"], settings["earth_roll_axis_B"])
    earth_keys = (*ATTITUDE_CONFIG, *SUN_POINTING_CONFIG, "earth_axis_B", "earth_roll_axis_B")
    if model == "earth_pointing":
        if repeating:
            raise ValueError("반복할 지향 일정 또는 반작용휠 명령을 선택하세요.")
        if settings["schedule_s"] or settings["commands"]:
            raise ValueError("지구 지향에는 전환 일정이나 목표 명령을 지정할 수 없습니다. 예약 지향 또는 반작용휠을 선택하세요.")
        if settings.get("station_visibility") is None:
            return {key: settings[key] for key in earth_keys}
    stations = settings["ground_stations"]
    if not isinstance(stations, dict):
        raise ValueError("ground_stations에 지상국 이름과 좌표를 입력하세요.")
    stations = resolve_ground_stations(stations, catalog=station_catalog)
    settings["ground_stations"] = stations
    names = {"earth", "sun"}
    for name, site in stations.items():
        if not name.strip() or name in names:
            raise ValueError("지상국 이름은 비어 있거나 기본 지향 대상과 중복될 수 없습니다.")
        _fields(site, (*GROUND_STATION_CONFIG, "latitude_deg", "longitude_deg"), name)
        geodetic_position(site.get("latitude_deg"), site.get("longitude_deg"), site["height_m"])
        _body_basis(site["axis_B"], site["roll_axis_B"])
        names.add(name)
    timed_slew = model != "reaction_wheels" or bool(settings["schedule_s"])
    visibility = normalize_station_visibility(settings.get("station_visibility"), stations, timed_slew=timed_slew)
    if visibility is not None:
        settings["station_visibility"] = visibility
        if model == "sun_pointing" and not settings["schedule_s"]:
            return {key: settings[key] for key in (*ATTITUDE_CONFIG, *SUN_POINTING_CONFIG,
                                                   "ground_stations", "station_visibility")}
        if model == "earth_pointing":
            return {key: settings[key] for key in (*earth_keys, "ground_stations", "station_visibility")}
    else:
        settings.pop("station_visibility", None)
    timeline = None
    if settings["schedule_s"]:
        timeline = PointingSchedule(settings["schedule_s"])
        if set(timeline.targets) - names:
            raise ValueError("전환 일정의 목표는 태양(sun), 지구(earth) 또는 등록한 지상국 이름이어야 합니다.")
        if not repeating and len(timeline.ends) and (timeline.ends[-1] > duration or (timeline.is_legacy and timeline.ends[-1] == duration)):
            raise ValueError("자세 전환 일정이 생성 기간을 벗어납니다.")
    if settings["commands"]:
        limit = repeat.get("period_s", float("inf")) if repeating else duration
        _command_intervals(settings["commands"], 0, limit, names, settings["initial_target"])
    if repeating:
        validate_cycle(timeline, settings["commands"], repeat.get("period_s"))
    return settings


def resolve_attitude_repeat(cfg, initial_state=None):
    """Validate the template against this scenario's period; defer external CSV until the first state is known."""
    attitude = cfg["attitude"]
    repeat = attitude.get("repeat")
    if not repeat or repeat["mode"] == "once":
        return
    if repeat["mode"] == "orbit":
        if initial_state is None:
            if cfg["orbit_source"] in ("external", "external_states"):
                return
            if "tle" in cfg:
                from srcs.scenario.tle import tle_initial_state
                lines = cfg.get("tle_lines") or cfg["tle"]["segments"][0]["lines"]
                initial_state = tle_initial_state(*lines, datetime.fromisoformat(cfg["epoch_utc_iso"]))
            else:
                from Basilisk.utilities import simIncludeGravBody
                from srcs.environment.propagation import _initial_state
                earth = simIncludeGravBody.gravBodyFactory().createEarth()
                initial_state = _initial_state(cfg, earth, datetime.fromisoformat(cfg["epoch_utc_iso"]))
        repeat["period_s"] = period_from_state(*initial_state)
    period = repeat["period_s"]
    timeline = PointingSchedule(attitude["schedule_s"]) if attitude.get("schedule_s") else None
    commands = attitude.get("commands", ())
    validate_cycle(timeline, commands, period)
    events = len(timeline.starts) if timeline is not None else len(commands) + 1
    cycle_count(cfg["duration_s"], period, events, timed=timeline is not None)


def _validate_wheels(actuator, spacecraft):
    from Basilisk.architecture import messaging

    period = _number(actuator["control_step_s"], "control_step_s", positive=True) * 1e9
    if not 1 <= period < 2**63 or abs(period - round(period)) > np.spacing(period):
        raise ValueError("control_step_s는 나노초 정수로 표현할 수 있는 양수여야 합니다.")
    for key, value in actuator["gains"].items():
        _number(value, f"actuator.gains.{key}", positive=True)
    wheels = actuator["wheels"]
    if not isinstance(wheels, (list, tuple)) or not 3 <= len(wheels) <= messaging.MAX_EFF_CNT:
        raise ValueError(f"반작용휠은 3개 이상 {messaging.MAX_EFF_CNT}개 이하로 설정하세요.")
    free_inertia = inertia_tensor(spacecraft, spacecraft["mass_kg"])
    axes = []
    for i, item in enumerate(wheels):
        wheel = {**actuator["wheel"], **item}
        axis = np.asarray(_vector(wheel.get("axis_B"), f"wheels[{i}].axis_B"))
        if abs(np.linalg.norm(axis) - 1) > 1e-8:
            raise ValueError(f"wheels[{i}].axis_B는 단위벡터여야 합니다.")
        axes.append(axis)
        for key in ("max_speed_rad_s", "max_torque_Nm", "spin_inertia_kg_m2"):
            _number(wheel.get(key), f"wheels[{i}].{key}", positive=True)
        initial = _number(wheel["initial_speed_rad_s"], f"wheels[{i}].initial_speed_rad_s")
        if abs(initial) > wheel["max_speed_rad_s"]:
            raise ValueError("각 휠의 초기 속력은 해당 휠의 최대 속력을 초과할 수 없습니다.")
        free_inertia -= wheel["spin_inertia_kg_m2"] * np.outer(axis, axis)
    if np.linalg.matrix_rank(axes) != 3 or np.linalg.eigvalsh(free_inertia)[0] <= 0:
        raise ValueError("휠 축들이 세 방향을 모두 제어할 수 있고 로터를 제외한 본체 관성이 양의 정부호인지 확인하세요.")


def host_memory_capacity():
    try:
        import psutil
    except ImportError:
        return float("inf")
    return psutil.virtual_memory().total + psutil.swap_memory().total


def _check_sample_sizes(cfg, memory_capacity=None):
    duration, truth = cfg["duration_s"], cfg["truth"]
    if duration * truth["gyro_rate_hz"] >= 2**53:
        raise ValueError("자이로 표본 수가 실수 시계의 정확한 정수 범위를 넘습니다. 기간 또는 주파수를 줄이세요.")
    # Use the actual machine's memory in preference to a fixed duration/rate limit.
    # Only count arrays the pipeline must hold together, excluding solver workspace.
    span = min(duration, truth["chunk_duration_s"])
    environment_bytes = (duration + 1) * (176 + 24 * len(set(cfg["ephemeris"]["record_positions"]) - {"sun"}))
    truth_bytes = span * (64 * truth["gyro_rate_hz"] + 88 * truth["mag_rate_hz"])
    knot_count = duration / cfg["attitude"]["knot_step_s"]
    if not isfinite(knot_count) or knot_count >= np.iinfo(np.intp).max:
        raise ValueError("자세 보간 표본 수가 배열 범위를 초과합니다. knot_step_s를 늘리세요.")
    attitude_bytes = int(knot_count) * 40
    if "actuator" in cfg:
        actuator = cfg["actuator"]
        control_samples = int(duration / actuator["control_step_s"]) + 1
        attitude_bytes += control_samples * (8 + 48 + 16 * len(actuator["wheels"]))
    if memory_capacity is None:
        memory_capacity = host_memory_capacity()
    if environment_bytes + attitude_bytes + truth_bytes > memory_capacity:
        raise ValueError("선택한 설정의 필수 배열이 이 컴퓨터의 전체 메모리를 초과합니다. 기간, 시간 간격 또는 참값 청크 크기를 조정하세요.")


def build_config(payload, *, catalog_path=SPACECRAFT_CATALOG_PATH,
                 ground_station_catalog_path=GROUND_STATION_CATALOG_PATH, memory_capacity=None):
    """Validate a browser scenario and resolve it with the same settings as the Python API."""
    try:
        return _build_config(payload, catalog_path, ground_station_catalog_path, memory_capacity)
    except (TypeError, KeyError, AttributeError, OverflowError) as exc:
        raise ValueError(f"설정의 필수 항목, 자료형 또는 수치 범위를 확인하세요. ({exc})") from exc


def _build_config(payload, catalog_path, ground_station_catalog_path, memory_capacity=None):
    station_catalog = _parsed(load_ground_station_catalog, ground_station_catalog_path)
    defaults = _defaults(catalog_path, station_catalog, payload.get("spacecraft_profile"),
                         payload.get("ground_station_profile"))
    _fields(payload, {*defaults, "stage3", "spacecraft_profile", "ground_station_profile"}, "시나리오")
    duration = payload.get("duration_s", defaults["duration_s"])
    if type(duration) is not int or not 0 < duration < 2**63 / 1e9:
        raise ValueError("생성 기간은 1 이상의 정수 초이며 Basilisk 나노초 시계의 범위 안에 있어야 합니다.")
    epoch_text = payload.get("epoch_utc_iso", defaults["epoch_utc_iso"])
    if not isinstance(epoch_text, str):
        raise ValueError("시작 시각을 UTC ISO 8601 형식으로 입력하세요.")
    epoch = datetime.fromisoformat(epoch_text)
    if epoch.utcoffset() is None:
        raise ValueError("시작 시각에 UTC 표시 Z 또는 시간대 오프셋을 포함하세요.")
    epoch = epoch.astimezone(timezone.utc)
    end = epoch + timedelta(seconds=duration)
    initial, replacement = _select_orbit(payload, defaults, epoch)
    settings = {}
    for name in ("spacecraft", "dynamics", "magnetic_field", "ephemeris", "sampling", "attitude"):
        preset = defaults[name]
        allowed = set(preset)
        if name == "magnetic_field":
            allowed.add("coefficients_nt")
        settings[name] = {**preset, **_fields(deepcopy(payload.get(name, {})), allowed, name)}
    settings["truth"] = resolve_truth_config(payload)
    prescribed_orbit = (replacement.get("orbit_source") == "external"
                        or initial.get("tle", {}).get("selection") == "nearest_each_sample")
    _validate_environment(settings, epoch, end, prescribed_orbit=prescribed_orbit)
    settings["attitude"] = _attitude(settings["attitude"], duration, station_catalog)
    if settings["attitude"]["model"] == "reaction_wheels":
        settings["actuator"] = _fields(payload.get("actuator", {}), ACTUATOR_CONFIG.keys() | {"wheel_product_id"},
                                       "actuator")
    cfg = scenario_config(duration, epoch_utc_iso=epoch.isoformat().replace("+00:00", "Z"), **initial, **settings)
    if replacement:
        del cfg["orbit"]
        cfg.update(replacement)
    resolve_attitude_repeat(cfg)
    if "actuator" in cfg:
        _validate_wheels(cfg["actuator"], cfg["spacecraft"])
    if isinstance(payload.get("stage3"), dict) and "disturbances" in payload["stage3"]:
        # 창 목록을 펼치기 전에 같은 임무의 필수 배열이 메모리에 들어가는지 확인한다.
        _check_sample_sizes(cfg, memory_capacity)
    if "stage3" in payload:
        cfg["stage3"] = _stage3_output(payload["stage3"], cfg)
    _check_sample_sizes(cfg, memory_capacity)
    return cfg
