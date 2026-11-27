"""Basilisk gravity, SPICE targets, and custom force model installation."""

from Basilisk.utilities import simIncludeGravBody
from Basilisk.utilities.supportDataTools.dataFetcher import DataFile, get_path


# DE430의 SPICE 대상 이름과 Basilisk 중력 천체 식별자.
# 외행성계는 DE430에서 제공하는 질량중심 위치에 점질량을 놓는다.
_BODY_BY_TARGET = {
    "sun": "sun",
    "moon": "moon",
    "mercury": "mercury",
    "venus": "venus",
    "mars barycenter": "mars barycenter",
    "jupiter barycenter": "jupiter barycenter",
    "saturn barycenter": "saturn",
    "uranus barycenter": "uranus",
    "neptune barycenter": "neptune",
}


def create_gravity(dynamics):
    """Configure the central Earth and any DE430 third-body point masses.

    earth_gravity accepts "j2", "point_mass", or a function configure(earth)
    that sets the Basilisk GravBodyData model, for example with
    earth.useSphericalHarmonicsGravityModel(coefficient_file, degree).
    """
    gravity = simIncludeGravBody.gravBodyFactory()
    earth = gravity.createEarth()
    model = dynamics["earth_gravity"]
    if callable(model):
        model(earth)
    elif model == "j2":
        coefficients = get_path(DataFile.LocalGravData.GGM03S_J2_only)
        earth.useSphericalHarmonicsGravityModel(str(coefficients), 2)
    elif model != "point_mass":
        raise ValueError("earth_gravity must be 'j2', 'point_mass', or a function of earth")
    earth.isCentralBody = True

    for target in spice_target_names(dynamics["third_bodies"]):
        if target == "earth":
            raise ValueError("Earth is already the central gravity body")
        body_id = _BODY_BY_TARGET[target]
        if body_id in gravity.gravBodies:
            raise ValueError(f"Repeated third body {target!r}")
        gravity.createBody(body_id)
    return gravity


def spice_target_names(names):
    """Return canonical DE430 target names in the supplied order."""
    if isinstance(names, str):
        names = (names,)
    targets = []
    for name in names:
        if not isinstance(name, str):
            raise TypeError("SPICE target names must be strings")
        target = " ".join(name.lower().replace("_", " ").split())
        if target != "earth" and target not in _BODY_BY_TARGET:
            choices = ", ".join(("earth", *_BODY_BY_TARGET))
            raise ValueError(f"Unknown SPICE target {name!r}. Choose from {choices}")
        targets.append(target)
    return targets


def gravity_spice_targets(gravity, targets=(), record_positions=()):
    """Put gravity sources first, then solar geometry and extra ephemeris targets.

    Extra targets only request SPICE states. They do not add forces to the spacecraft.
    """
    target_by_body = {body: target for target, body in _BODY_BY_TARGET.items()}
    gravity_names = ["earth" if body == "earth" else target_by_body[body] for body in gravity.gravBodies]
    return list(dict.fromkeys([
        *gravity_names, "sun", *spice_target_names(targets), *spice_target_names(record_positions),
    ]))


def add_force_models(dynamics, sim, task, satellite, body_states, epoch_msg):
    """Install force models before initialization and retain their Python owners.

    Each force_models entry is a callable with arguments
    (sim, task, satellite, body_states, epoch_msg). body_states maps SPICE
    target names such as "earth" and "sun" to their planet-state messages.
    An installer connects its model inputs, calls satellite.addDynamicEffector
    for the force, and calls sim.AddModelToTask for scheduled modules. SPICE
    runs at priority 100 and the spacecraft at 50. Return the created effector
    and any auxiliary models or messages as one object or tuple.
    """
    owners = []
    for install in dynamics["force_models"]:
        if not callable(install):
            raise TypeError("Each force_models entry must be a callable")
        owner = install(sim, task, satellite, body_states, epoch_msg)
        if owner is None:
            raise ValueError("A force installer must return the Basilisk objects it created")
        owners.append(owner)
    return owners
