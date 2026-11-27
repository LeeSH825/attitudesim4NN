"""Effective-area drag and solar radiation pressure for an Earth-orbiting spacecraft.

Drag uses an exponential atmosphere co-rotating with Earth. Solar radiation
pressure uses the visible Sun fraction from Basilisk's Earth eclipse model.
The configured areas are constant projected areas in square metres.
"""

from math import exp, isfinite, log

from Basilisk.simulation import (
    dragDynamicEffector,
    eclipse,
    exponentialAtmosphere,
    radiationPressure,
    zeroWindModel,
)


def _surface(vehicle, name, coefficient):
    surface = vehicle.get(name)
    if surface is None:
        raise ValueError(f"Enable this force with spacecraft.{name} containing area_m2 and {coefficient}")
    area = float(surface["area_m2"])
    factor = float(surface[coefficient])
    if not isfinite(area) or area <= 0 or not isfinite(factor) or factor < 0:
        raise ValueError(f"{name} needs a finite positive area_m2 and a finite nonnegative {coefficient}")
    return area, factor


def _drag_models(profile, vehicle, satellite, earth, earth_state):
    altitude = float(profile["reference_altitude_m"])
    density = float(profile["reference_density_kg_m3"])
    scale_height = float(profile["scale_height_m"])
    if not isfinite(altitude) or not isfinite(density) or not isfinite(scale_height):
        raise ValueError("Exponential atmosphere parameters must be finite")
    if density <= 0 or scale_height <= 0:
        raise ValueError("reference_density_kg_m3 and scale_height_m must be positive")

    atmosphere = exponentialAtmosphere.ExponentialAtmosphere()
    atmosphere.planetRadius = earth.radEquator
    atmosphere.scaleHeight = scale_height
    # Basilisk expects rho(0), while LEO data normally gives rho at a reference altitude.
    try:
        base_density = exp(log(density) + altitude / scale_height)
    except OverflowError as exc:
        raise ValueError("Exponential atmosphere surface density exceeds float64 range") from exc
    if not isfinite(base_density) or base_density == 0:
        raise ValueError("Exponential atmosphere surface density is outside float64 range")
    atmosphere.baseDensity = base_density

    wind = zeroWindModel.ZeroWindModel()
    for model in (atmosphere, wind):
        model.planetPosInMsg.subscribeTo(earth_state)
        model.addSpacecraftToModel(satellite.scStateOutMsg)

    drag = dragDynamicEffector.DragDynamicEffector()
    drag.modelType = "cannonball"
    drag.coreParams.projectedArea, drag.coreParams.dragCoeff = _surface(vehicle, "drag_surface", "cd")
    drag.atmoDensInMsg.subscribeTo(atmosphere.envOutMsgs[0])
    drag.windVelInMsg.subscribeTo(wind.envOutMsgs[0])
    return (atmosphere, wind), drag


def _srp_models(vehicle, satellite, body_states):
    shadow = eclipse.Eclipse()
    shadow.sunInMsg.subscribeTo(body_states["sun"])
    shadow.addPlanetToModel(body_states["earth"])
    shadow.addSpacecraftToModel(satellite.scStateOutMsg)

    srp = radiationPressure.RadiationPressure()
    srp.setUseCannonballModel()
    srp.area, srp.coefficientReflection = _surface(vehicle, "srp_surface", "cr")
    srp.sunEphmInMsg.subscribeTo(body_states["sun"])
    srp.sunEclipseInMsg.subscribeTo(shadow.eclipseOutMsgs[0])
    return (shadow,), srp


def install_surface_forces(dynamics, vehicle, sim, task, satellite, earth, body_states):
    """Attach selected forces and return their owners for the simulation lifetime."""
    models = []
    profile = dynamics["atmospheric_drag"]
    if profile is not None:
        models.append(_drag_models(profile, vehicle, satellite, earth, body_states["earth"]))
    if dynamics["solar_radiation_pressure"]:
        models.append(_srp_models(vehicle, satellite, body_states))

    for auxiliary, force in models:
        # After the spacecraft publishes state k (priority 50), prepare the
        # environmental inputs for its next integration interval [k, k+1].
        for model in auxiliary:
            sim.AddModelToTask(task, model, ModelPriority=40)
        satellite.addDynamicEffector(force)
        sim.AddModelToTask(task, force, ModelPriority=35)
    return models
