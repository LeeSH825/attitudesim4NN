"""Manufacturer specifications and SI inputs for the reaction-wheel model."""

from math import tau
from pathlib import Path
from urllib.parse import urlsplit

from .catalog_io import catalog_name, finite_number, read_catalog_document


REACTION_WHEEL_CATALOG_PATH = Path(__file__).resolve().parents[2] / "config" / "reaction_wheels.json"
_SPEC_FIELDS = {
    "spin_inertia_kg_m2", "max_speed_rpm", "max_torque_mNm", "torque_at_rated_momentum_mNm",
    "momentum_mNms", "momentum_at_rpm",
}


def _source_url(value):
    url = catalog_name(value, "반작용휠 제원 출처 URL을 입력하세요.")
    parts = urlsplit(url)
    if parts.scheme not in {"https", "http"} or not parts.hostname:
        raise ValueError("반작용휠 제원 출처에는 HTTP 또는 HTTPS URL을 입력하세요.")
    return url


def _product(raw):
    if not isinstance(raw, dict):
        raise ValueError("반작용휠 제품은 JSON 객체여야 합니다.")
    product = {key: catalog_name(raw.get(key), f"반작용휠 제품의 {key}를 입력하세요.")
               for key in ("id", "manufacturer", "model")}
    product["source_url"] = _source_url(raw.get("source_url"))
    if raw.get("inertia_source_url") is not None:
        product["inertia_source_url"] = _source_url(raw["inertia_source_url"])
    if raw.get("notes") is not None:
        product["notes"] = catalog_name(raw["notes"], "반작용휠 제원 설명을 문자열로 입력하세요.")
    specs = raw.get("specifications")
    if not isinstance(specs, dict) or specs.keys() - _SPEC_FIELDS:
        raise ValueError(f"{product['id']}의 specifications 항목과 단위를 확인하세요.")
    for key, value in specs.items():
        if value is not None and finite_number(value, key) <= 0:
            raise ValueError(f"{product['id']}의 {key}는 양수여야 합니다.")
    product["specifications"] = specs.copy()
    torque = specs.get("max_torque_mNm")
    if torque is None:
        # CubeSpace lists torque at rated momentum. The simulation uses a single constant limit.
        torque = specs.get("torque_at_rated_momentum_mNm")
    rpm = specs.get("max_speed_rpm")
    product["wheel"] = {
        "max_torque_Nm": None if torque is None else torque / 1000,
        "max_speed_rad_s": None if rpm is None else rpm * (tau / 60),
        "spin_inertia_kg_m2": specs.get("spin_inertia_kg_m2"),
    }
    return product


def load_reaction_wheel_catalog(path=None):
    """Read the editable catalog. Unknown physical parameters remain None."""
    path = REACTION_WHEEL_CATALOG_PATH if path is None else Path(path)
    try:
        catalog = read_catalog_document(path)
    except OSError as exc:
        raise ValueError(f"반작용휠 제품 목록을 읽을 수 없습니다. {path.name}") from exc
    if not isinstance(catalog, dict) or not isinstance(catalog.get("products"), list):
        raise ValueError("반작용휠 목록 JSON에 products 배열이 필요합니다.")
    products = [_product(row) for row in catalog["products"]]
    ids = {p["id"] for p in products}
    if len(ids) != len(products):
        raise ValueError("반작용휠 제품 ID가 중복되었습니다.")
    default = catalog.get("default_product_id")
    if default is not None and (not isinstance(default, str) or default not in ids):
        raise ValueError("default_product_id에 등록된 반작용휠 제품 ID 또는 null을 입력하세요.")
    return {"default_product_id": default, "products": products}


def get_reaction_wheel_product(product_id=None):
    catalog = load_reaction_wheel_catalog()
    if product_id is None:
        product_id = catalog["default_product_id"]
        if product_id is None:
            return None
    for product in catalog["products"]:
        if product["id"] == product_id:
            return product
    raise ValueError(f"반작용휠 목록에서 제품 ID를 찾을 수 없습니다. {product_id}")
