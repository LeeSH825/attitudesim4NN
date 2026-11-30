"""Ground-station catalog for WGS 84 locations and spacecraft pointing axes."""

from collections.abc import Mapping
from copy import deepcopy

from .catalog_io import catalog_name, edit_catalog, finite_number, read_catalog_document, vector3, writable_catalog

if "." in __package__:
    from ..attitude.ground_station import geodetic_position
    from ..attitude.pointing import _body_basis
else:
    from attitude.ground_station import geodetic_position
    from attitude.pointing import _body_basis


GROUND_STATION_CATALOG_PATH = writable_catalog("ground_stations.json")
_STATION_FIELDS = ("latitude_deg", "longitude_deg", "height_m", "axis_B", "roll_axis_B")


class DuplicateGroundStationError(ValueError):
    """An existing ground station already uses the proposed identifier."""


def _station_id(value):
    name = catalog_name(value, "지상국 식별자를 입력하세요.")
    if name.casefold() in {"earth", "sun", "__proto__", "constructor", "prototype"}:
        raise ValueError("지상국 식별자에 예약된 이름을 사용할 수 없습니다.")
    return name


def _pointing_defaults(data):
    if not isinstance(data, dict) or not {"height_m", "axis_B", "roll_axis_B"} <= data.keys():
        raise ValueError("지상국 높이, 안테나 지향축과 롤 기준축을 지정하세요.")
    height = finite_number(data["height_m"], "height_m")
    axis = vector3(data["axis_B"], "axis_B")
    roll = vector3(data["roll_axis_B"], "roll_axis_B")
    try:
        _body_basis(axis, roll)
    except ValueError as exc:
        raise ValueError("지상국 안테나 지향축과 롤 기준축은 길이가 0보다 크고 서로 수직이어야 합니다.") from exc
    return {"height_m": height, "axis_B": axis, "roll_axis_B": roll}


# Legacy callers can supply just latitude and longitude and inherit height and antenna axes.
GROUND_STATION_CONFIG = _pointing_defaults(read_catalog_document(GROUND_STATION_CATALOG_PATH)["station_defaults"])
for _axis in ("axis_B", "roll_axis_B"):
    GROUND_STATION_CONFIG[_axis] = tuple(GROUND_STATION_CONFIG[_axis])


def _profile(data, defaults):
    required = {"station_id", "latitude_deg", "longitude_deg"}
    if not isinstance(data, dict) or not required <= data.keys():
        raise ValueError("지상국 식별자, 위도와 경도를 입력하세요.")
    unknown = data.keys() - {"station_id", "display_name", *_STATION_FIELDS}
    if unknown:
        raise ValueError(f"알 수 없는 지상국 항목입니다: {', '.join(sorted(unknown))}")
    station_id = _station_id(data["station_id"])
    display = catalog_name(data.get("display_name", station_id), "지상국 표시 이름을 입력하세요.")
    latitude = finite_number(data["latitude_deg"], "latitude_deg")
    longitude = finite_number(data["longitude_deg"], "longitude_deg")
    properties = _pointing_defaults({**defaults, **data})
    try:
        geodetic_position(latitude, longitude, properties["height_m"])
    except ValueError as exc:
        raise ValueError("지상국 위도는 -90도부터 90도 사이여야 합니다.") from exc
    return {"station_id": station_id, "display_name": display, "latitude_deg": latitude,
            "longitude_deg": longitude, **properties}


def load_ground_station_catalog(path=GROUND_STATION_CATALOG_PATH):
    """Read and validate the latest catalog, preserving its chosen default and metadata."""
    document = read_catalog_document(path)
    if not isinstance(document, dict) or not isinstance(document.get("ground_stations"), list):
        raise ValueError("지상국 목록 JSON에 ground_stations 배열이 필요합니다.")
    default_id = _station_id(document.get("default_station_id"))
    defaults = _pointing_defaults(document.get("station_defaults", GROUND_STATION_CONFIG))
    stations = [_profile(entry, defaults) for entry in document["ground_stations"]]
    ids = {entry["station_id"].casefold(): entry["station_id"] for entry in stations}
    if len(ids) != len(stations):
        raise ValueError("지상국 목록 JSON에 같은 식별자가 여러 번 있습니다.")
    if default_id.casefold() not in ids:
        raise ValueError("default_station_id에 해당하는 지상국이 목록에 없습니다.")
    document.update(default_station_id=ids[default_id.casefold()], ground_stations=stations)
    return document


def select_ground_station_profile(catalog, station_id=None):
    """Select from an already loaded catalog and return independent profile data."""
    key = catalog["default_station_id"] if station_id is None else _station_id(station_id)
    for profile in catalog["ground_stations"]:
        if profile["station_id"].casefold() == key.casefold():
            return deepcopy(profile)
    raise KeyError(key)


def get_ground_station_profile(station_id=None, *, path=GROUND_STATION_CATALOG_PATH):
    """Read a saved station by identifier, or the default station if omitted."""
    return select_ground_station_profile(load_ground_station_catalog(path), station_id)


def ground_station_settings(profile):
    """Return just the fields accepted by the attitude solver, as a fresh mapping."""
    return {key: deepcopy(profile[key]) for key in _STATION_FIELDS}


def resolve_ground_stations(stations, *, catalog=None):
    """Fill partial station settings from their registered profile or the catalog defaults."""
    if not isinstance(stations, Mapping) or not all(isinstance(site, Mapping) for site in stations.values()):
        raise ValueError("ground_stations must map each station name to its settings")
    resolved = {name: deepcopy(dict(site)) for name, site in stations.items()}
    required = set(_STATION_FIELDS)
    partial = [name for name, site in resolved.items() if not required.issubset(site)]
    if partial:
        # Complete geometry is a saved run snapshot and needs no live catalog.
        if catalog is None:
            catalog = load_ground_station_catalog()
        profiles = {entry["station_id"]: entry for entry in catalog["ground_stations"]}
        defaults = _pointing_defaults(catalog.get("station_defaults", GROUND_STATION_CONFIG))
        for name in partial:
            baseline = ground_station_settings(profiles[name]) if name in profiles else deepcopy(defaults)
            resolved[name] = {**baseline, **resolved[name]}
    return resolved


def add_ground_station_profile(profile, *, path=GROUND_STATION_CATALOG_PATH):
    """Append an independently identifiable station; concurrent additions are serialized."""
    with edit_catalog(path, load_ground_station_catalog) as catalog:
        station = _profile(profile, catalog.get("station_defaults", GROUND_STATION_CONFIG))
        key = station["station_id"]
        if any(entry["station_id"].casefold() == key.casefold() for entry in catalog["ground_stations"]):
            raise DuplicateGroundStationError(f"이미 등록된 지상국 식별자입니다: {key}")
        catalog["ground_stations"].append(station)
    return station
