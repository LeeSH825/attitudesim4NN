"""BEE-1012 합성 시나리오의 반작용휠 예제 제원과 자세 제어 설정."""

from collections.abc import Mapping

from .reaction_wheels import get_reaction_wheel_product


ACTUATOR_CONFIG = {
    "control_step_s": 0.1,
    "gains": {"K": 0.035, "P": 0.09},  # MRP 자세 오차 [N·m], 각속도 오차 [N·m·s/rad]
    "wheel": {  # 모든 휠에 적용할 공통 제원. 개별 휠에서 덮어쓸 수 있다.
        "spin_inertia_kg_m2": 1e-4,
        "max_torque_Nm": 0.003,
        "max_speed_rad_s": 600.0,
        "initial_speed_rad_s": 0.0,
    },
    "wheels": (
        {"axis_B": (1.0, 0.0, 0.0)},
        {"axis_B": (0.0, 1.0, 0.0)},
        {"axis_B": (0.0, 0.0, 1.0)},
    ),
}


def _check_fields(section, settings, allowed):
    if not isinstance(settings, Mapping):
        raise ValueError(f"{section} must be a mapping")
    unknown = settings.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown {section} field(s) {sorted(unknown)}. Expected {sorted(allowed)}")


def resolve_actuator_config(overrides=None):
    """Resolve product specifications, common overrides and per-wheel overrides in that order."""
    overrides = {} if overrides is None else overrides
    _check_fields("actuator", overrides, ACTUATOR_CONFIG.keys() | {"wheel_product_id", "wheel_product"})
    config = {**ACTUATOR_CONFIG, **overrides}
    product_id = config.pop("wheel_product_id", None)
    product = config.pop("wheel_product", None)
    common = ACTUATOR_CONFIG["wheel"]
    if product is not None:
        # A saved run owns a snapshot of the product and its numeric limits.
        # Replaying it must work after the catalog is edited or the product removed.
        if (not isinstance(product, Mapping) or product.get("id") != product_id
                or not isinstance(product.get("wheel"), Mapping) or not product_id):
            raise ValueError("저장된 반작용휠 제품 정보와 제품 ID를 확인하세요.")
    elif product_id is not None:
        product = get_reaction_wheel_product(product_id)
    elif "wheel_product_id" not in overrides:
        # An explicit hardware parameter in a legacy request uses the original numeric preset.
        # Controller gains, axes and initial wheel speeds also apply to a catalog default.
        hardware = common.keys() - {"initial_speed_rad_s"}
        rows = (overrides.get("wheel", {}), *overrides.get("wheels", ()))
        if not any(hardware.intersection(row) for row in rows):
            product = get_reaction_wheel_product()
    if product is not None:
        common = {**product["wheel"], "initial_speed_rad_s": common["initial_speed_rad_s"]}
        product_id = product["id"]
        config.update(wheel_product_id=product_id, wheel_product=product)
    config["gains"] = {**ACTUATOR_CONFIG["gains"], **overrides.get("gains", {})}
    config["wheel"] = {**common, **overrides.get("wheel", {})}
    _check_fields("actuator.gains", config["gains"], {"K", "P"})
    properties = {"spin_inertia_kg_m2", "max_speed_rad_s", "max_torque_Nm", "initial_speed_rad_s"}
    _check_fields("actuator.wheel", config["wheel"], properties)
    for wheel in config["wheels"]:
        _check_fields("actuator.wheels", wheel, properties | {"axis_B"})
        if product is not None:
            effective = {**config["wheel"], **wheel}
            missing = sorted(key for key in properties if effective.get(key) is None)
            if missing:
                raise ValueError(f"{product_id}의 미확인 휠 제원을 입력하세요: {', '.join(missing)}")
    return config
