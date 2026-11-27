"""Read and save spacecraft properties in the shared JSON catalog (SI units)."""

from urllib.parse import urlsplit

import numpy as np

from .catalog_io import catalog_name, edit_catalog, finite_number, read_catalog_document, vector3, writable_catalog

if "." in __package__:
    from ..dynamics.inertia import inertia_tensor
else:
    from dynamics.inertia import inertia_tensor


SPACECRAFT_CATALOG_PATH = writable_catalog("spacecraft.json")
_CATALOG_FIELDS = {"form_factor", "source_url"}


class DuplicateSpacecraftError(ValueError):
    """An existing spacecraft already uses the proposed tag."""


def _tag(value):
    return catalog_name(value, "model_tag에 위성 이름을 입력하세요.")


def _profile(data):
    required = {"model_tag", "mass_kg"}
    optional = {"uniform_box_m", "inertia_kg_m2", "drag_surface", "srp_surface"} | _CATALOG_FIELDS
    if not isinstance(data, dict) or not required <= data.keys():
        raise ValueError("위성 태그와 질량(kg)을 입력하세요.")
    unknown = data.keys() - required - optional
    if unknown:
        raise ValueError(f"알 수 없는 위성 물성 항목입니다: {', '.join(sorted(unknown))}")
    mass = finite_number(data["mass_kg"], "mass_kg")
    if mass <= 0:
        raise ValueError("위성 질량은 0보다 커야 합니다.")
    sides = data.get("uniform_box_m")
    if sides is not None:
        sides = vector3(sides, "uniform_box_m")
        if min(sides) <= 0:
            raise ValueError("본체 크기는 0보다 커야 합니다.")
    tensor = data.get("inertia_kg_m2")
    if tensor is not None:
        if not isinstance(tensor, (list, tuple)) or len(tensor) != 3:
            raise ValueError("inertia_kg_m2에는 3×3 관성 텐서를 입력하세요.")
        tensor = [vector3(row, "inertia_kg_m2") for row in tensor]
    profile = {"model_tag": _tag(data["model_tag"]), "mass_kg": mass, "uniform_box_m": sides,
               "inertia_kg_m2": tensor}
    if tensor is not None or sides is not None:
        try:
            with np.errstate(over="raise", invalid="raise"):
                computed_inertia = inertia_tensor(profile, mass)
            if not np.isfinite(computed_inertia).all():
                raise FloatingPointError
        except (FloatingPointError, np.linalg.LinAlgError) as exc:
            raise ValueError("위성 관성 텐서가 계산 가능한 범위를 초과합니다.") from exc
    for field, coefficient in (("drag_surface", "cd"), ("srp_surface", "cr")):
        surface = data.get(field)
        if surface is not None:
            if not isinstance(surface, dict) or surface.keys() != {"area_m2", coefficient}:
                raise ValueError(f"{field}에는 area_m2와 {coefficient}가 필요합니다.")
            area = finite_number(surface["area_m2"], f"{field}.area_m2")
            factor = finite_number(surface[coefficient], f"{field}.{coefficient}")
            if area <= 0 or factor < 0:
                raise ValueError(f"{field} 면적은 0보다 크고 {coefficient}는 0 이상이어야 합니다.")
            surface = {"area_m2": area, coefficient: factor}
        profile[field] = surface
    if data.get("form_factor") is not None:
        profile["form_factor"] = catalog_name(data["form_factor"], "위성 규격 이름을 입력하세요.")
    if data.get("source_url") is not None:
        source = catalog_name(data["source_url"], "물성 출처 URL을 입력하세요.")
        url = urlsplit(source)
        if url.scheme not in ("https", "http") or not url.hostname:
            raise ValueError("물성 출처에는 HTTP 또는 HTTPS URL을 입력하세요.")
        profile["source_url"] = source
    return profile


def load_spacecraft_catalog(path=SPACECRAFT_CATALOG_PATH):
    """Read a fresh catalog and validate that its default identifies one entry."""
    document = read_catalog_document(path)
    if not isinstance(document, dict) or not isinstance(document.get("spacecraft"), list):
        raise ValueError("위성 목록 JSON에 spacecraft 배열이 필요합니다.")
    default_tag = _tag(document.get("default_model_tag"))
    profiles = [_profile(item) for item in document["spacecraft"]]
    tags = {item["model_tag"].casefold(): item["model_tag"] for item in profiles}
    if len(tags) != len(profiles):
        raise ValueError("위성 목록 JSON에 같은 모델 태그가 여러 번 있습니다.")
    if default_tag.casefold() not in tags:
        raise ValueError("default_model_tag에 해당하는 위성이 목록에 없습니다.")
    document.update(default_model_tag=tags[default_tag.casefold()], spacecraft=profiles)
    return document


def get_spacecraft_profile(model_tag=None, *, path=SPACECRAFT_CATALOG_PATH):
    """Return only physical inputs for scenario_config; unknown properties stay None."""
    catalog = load_spacecraft_catalog(path)
    tag = catalog["default_model_tag"] if model_tag is None else _tag(model_tag)
    for profile in catalog["spacecraft"]:
        if profile["model_tag"].casefold() == tag.casefold():
            return {key: value for key, value in profile.items() if key not in _CATALOG_FIELDS}
    raise KeyError(tag)


def add_spacecraft_profile(profile, *, path=SPACECRAFT_CATALOG_PATH):
    """Append a new tag and atomically publish the complete JSON catalog."""
    profile = _profile(profile)
    with edit_catalog(path, load_spacecraft_catalog) as catalog:
        tag = profile["model_tag"]
        if any(entry["model_tag"].casefold() == tag.casefold() for entry in catalog["spacecraft"]):
            raise DuplicateSpacecraftError(f"이미 등록된 위성 태그입니다: {tag}")
        catalog["spacecraft"].append(profile)
    return profile


# Legacy config consumers expect a dict and a tuple of three side lengths.
SPACECRAFT_CONFIG = get_spacecraft_profile()
if SPACECRAFT_CONFIG["uniform_box_m"] is not None:
    SPACECRAFT_CONFIG["uniform_box_m"] = tuple(SPACECRAFT_CONFIG["uniform_box_m"])
