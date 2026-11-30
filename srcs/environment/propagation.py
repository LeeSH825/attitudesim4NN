"""One-second spacecraft orbit and environment in Earth-centered J2000."""

from datetime import datetime, timedelta, timezone

import numpy as np
from Basilisk.simulation import spacecraft
from Basilisk.utilities import SimulationBaseClass, orbitalMotion, simIncludeGravBody

from .magnetic_field import create_magnetic_field
from .prescribed import PrescribedStates
from .received import ReceiptEvents, sampled_record_indices, translation_updates

if "." in __package__:
    from ..configs.environment import DYNAMICS_CONFIG, EPHEMERIS_CONFIG, MAGNETIC_FIELD_CONFIG, SAMPLING_CONFIG
    from ..configs.spacecraft import SPACECRAFT_CONFIG
    from ..dynamics.gravity import add_force_models, create_gravity, gravity_spice_targets, spice_target_names
    from ..dynamics.inertia import inertia_tensor
    from ..dynamics.surface_forces import install_surface_forces
    from ..recording.run_output import check_output_dir, save_environment_run
    from ..recording.samples import integration_step_ns, record_environment
    from ..scenario.nearest_tle import nearest_tle_states
    from ..scenario.tle import tle_initial_state
else:
    from configs.environment import DYNAMICS_CONFIG, EPHEMERIS_CONFIG, MAGNETIC_FIELD_CONFIG, SAMPLING_CONFIG
    from configs.spacecraft import SPACECRAFT_CONFIG
    from dynamics.gravity import add_force_models, create_gravity, gravity_spice_targets, spice_target_names
    from dynamics.inertia import inertia_tensor
    from dynamics.surface_forces import install_surface_forces
    from recording.run_output import check_output_dir, save_environment_run
    from recording.samples import integration_step_ns, record_environment
    from scenario.nearest_tle import nearest_tle_states
    from scenario.tle import tle_initial_state


def _run_config(cfg):
    """Resolve the settings once for the simulation and its saved run record."""
    run = dict(cfg)
    # 저장된 실행은 현재 설정 파일의 변경과 독립적으로 재생한다.
    if "resolved_config_version" in run:
        if run["resolved_config_version"] != 1:
            raise ValueError("Unsupported resolved configuration version")
        return run
    for section, preset in (
        ("spacecraft", SPACECRAFT_CONFIG), ("dynamics", DYNAMICS_CONFIG),
        ("ephemeris", EPHEMERIS_CONFIG), ("sampling", SAMPLING_CONFIG),
    ):
        run[section] = {**preset, **cfg.get(section, {})}
    magnetic = cfg.get("magnetic_field", {})
    if magnetic.get("model", MAGNETIC_FIELD_CONFIG["model"]) == MAGNETIC_FIELD_CONFIG["model"]:
        magnetic = {**MAGNETIC_FIELD_CONFIG, **magnetic}
    run["magnetic_field"] = magnetic
    run.setdefault("environment_step_s", 1)
    run["resolved_config_version"] = 1
    return run


def _initial_state(cfg, earth, epoch):
    """Resolve the selected orbit to a geocentric J2000 state at the simulation epoch."""
    if sum(key in cfg for key in ("tle_lines", "orbit", "cartesian")) != 1:
        raise ValueError("Provide exactly one of tle_lines, orbit, or cartesian")
    if "tle_lines" in cfg:
        line1, line2 = cfg["tle_lines"]
        return tle_initial_state(line1, line2, epoch)
    if "cartesian" in cfg:
        state = cfg["cartesian"]
        r = np.asarray(state["r_I_m"], dtype=float)
        v = np.asarray(state["v_I_m_s"], dtype=float)
        if r.shape != (3,) or v.shape != (3,) or not (np.isfinite(r).all() and np.isfinite(v).all()):
            raise ValueError("Cartesian r_I_m and v_I_m_s must each contain three finite J2000 components")
        if not np.any(r):
            raise ValueError("Geocentric r_I_m must be nonzero")
        return r, v

    orbit = cfg["orbit"]
    elements = orbitalMotion.ClassicElements()
    elements.a = earth.radEquator + orbit["altitude_m"]
    elements.e = orbit["eccentricity"]
    elements.i = np.deg2rad(orbit["inclination_deg"])
    elements.Omega = np.deg2rad(orbit["raan_deg"])
    elements.omega = np.deg2rad(orbit["arg_periapsis_deg"])
    elements.f = np.deg2rad(orbit["true_anomaly_deg"])
    return orbitalMotion.elem2rv(earth.mu, elements)


def _make_spacecraft(cfg, earth, epoch, initial_update=None):
    vehicle = cfg["spacecraft"]
    mass = float(vehicle["mass_kg"])
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("mass_kg must be finite and positive")
    satellite = spacecraft.Spacecraft()
    satellite.ModelTag = vehicle["model_tag"]
    satellite.hub.mHub = mass
    satellite.hub.IHubPntBc_B = inertia_tensor(vehicle, mass).tolist()
    if initial_update is None:
        r_m, v_m_s = _initial_state(cfg, earth, epoch)
    else:
        r_m, v_m_s = initial_update.position_m, initial_update.velocity_m_s
    satellite.hub.r_CN_NInit = np.asarray(r_m).reshape(3).tolist()
    satellite.hub.v_CN_NInit = np.asarray(v_m_s).reshape(3).tolist()
    return satellite


def propagate_environment(cfg: dict, *, output_dir=None) -> dict[str, np.ndarray]:
    """Compute the configured orbit and sample the environment at 1 Hz.

    An on_tle_arrival plan propagates with the configured Basilisk dynamics and
    updates position and velocity at TLE receipt. nearest_each_sample supplies
    SGP4 states at every output timestamp. Single tle_lines, orbit or cartesian
    initialize the configured dynamics once. See srcs/configs/README.md.
    If output_dir is supplied, save the arrays and resolved run configuration there.

    The 1 Hz arrays have duration_s + 1 rows. At each t_s the spacecraft
    state is (r_I_m, v_I_m_s), sun_I_m points from Earth to the Sun, and
    B_I_uT is the inertial magnetic field in microtesla. The 3-by-3 matrix
    C_EarthFixed_from_I maps J2000 components to IAU_EARTH. With a TLE plan,
    tle_record_index identifies the zero-based catalog record at each row. Runs
    with in-flight TLE updates also store tle_reset_t_s and the corresponding
    post-update tle_reset_r_I_m, tle_reset_v_I_m_s and tle_reset_B_I_uT.
    """
    if output_dir is not None:
        output_dir = check_output_dir(output_dir)
    cfg = _run_config(cfg)
    env = _sample_environment(cfg)
    if output_dir is not None:
        save_environment_run(output_dir, cfg, env)
    return env


def environment_from_states(cfg, r, v):
    """Sample the configured environment along externally supplied 1 Hz states.

    Row k gives the geocentric J2000 position [m] and velocity [m/s] at
    epoch_utc_iso + k seconds. Return the same environment keys and units
    as propagate_environment. A supplied duration_s must match the sample span.
    """
    source = PrescribedStates(r, v)
    span = len(source.position) - 1
    cfg = _run_config(cfg)
    if cfg.setdefault("duration_s", span) != span:
        raise ValueError("Prescribed states must contain duration_s + 1 rows")
    return _sample_environment(cfg, source)


def _sample_environment(cfg, prescribed=None):
    duration = int(cfg["duration_s"])
    if duration < 0 or duration != cfg["duration_s"]:
        raise ValueError("duration_s must be a nonnegative whole number of seconds")
    if cfg["environment_step_s"] != 1:
        raise ValueError("Environment sampling uses a one-second step")
    epoch = datetime.fromisoformat(cfg["epoch_utc_iso"])
    if epoch.tzinfo is None:
        raise ValueError("epoch_utc_iso must specify UTC or a UTC offset")
    epoch = epoch.astimezone(timezone.utc)
    end = epoch + timedelta(seconds=duration)
    dynamics = cfg["dynamics"]
    ephemeris = cfg["ephemeris"]
    tle_indices = None
    updates = None
    tle = cfg.get("tle", {})
    if prescribed is None and tle.get("selection") == "nearest_each_sample" and "segments" in tle:
        r, v, tle_indices = nearest_tle_states(tle, start_utc=epoch, duration_s=duration)
        prescribed = PrescribedStates(r, v)
    elif prescribed is None and tle.get("selection") == "on_tle_arrival" and "segments" in tle:
        updates = translation_updates(tle, epoch, duration)
        tle_indices = sampled_record_indices(updates, duration)
    step_ns = integration_step_ns(cfg["sampling"]["integration_step_s"] if prescribed is None else 1.0)

    sim = SimulationBaseClass.SimBaseClass()
    task = "environment"
    process = sim.CreateNewProcess("orbit")
    physics_task = sim.CreateNewTask(task, step_ns)
    process.addTask(physics_task)

    targets = ephemeris["targets"]
    if prescribed is None:
        gravity = create_gravity(dynamics)
        satellite = _make_spacecraft(cfg, gravity.gravBodies["earth"], epoch, updates[0] if updates else None)
        gravity.addBodiesTo(satellite)
    else:
        # Keep third-body ephemerides available to custom field models even
        # though translation comes entirely from the supplied samples.
        gravity = simIncludeGravBody.gravBodyFactory()
        gravity.createEarth()
        satellite = prescribed
        targets = [*spice_target_names(dynamics["third_bodies"]), *spice_target_names(targets)]

    # Basilisk가 중력체를 등록 순서대로 SPICE 출력에 연결한다.
    targets = gravity_spice_targets(gravity, targets, ephemeris["record_positions"])
    frames = ["IAU_EARTH" if name == "earth" else "J2000" for name in targets]
    spice_epoch = epoch.replace(tzinfo=None).isoformat(timespec="microseconds")
    try:
        spice = gravity.createSpiceInterface(
            time=spice_epoch, spicePlanetNames=targets, spicePlanetFrames=frames, epochInMsg=True,
        )
        if not spice.SPICELoaded:
            raise RuntimeError("Basilisk could not load the SPICE kernels")
        spice.zeroBase = "earth"
        body_states = dict(zip(targets, spice.planetStateOutMsgs, strict=True))
        field, field_output = create_magnetic_field(
            cfg["magnetic_field"], epoch, end, satellite.scStateOutMsg, body_states, gravity.epochMsg,
        )
        sim.AddModelToTask(task, spice, ModelPriority=100)
        sim.AddModelToTask(task, satellite, ModelPriority=50)
        sim.AddModelToTask(task, field, ModelPriority=30)
        # 네이티브 적분기가 참조하는 추가 힘 모델은 시뮬레이션 끝까지 유지한다.
        if prescribed is None:
            _surface_models = install_surface_forces(
                dynamics, cfg["spacecraft"], sim, task, satellite, gravity.gravBodies["earth"], body_states,
            )
            _force_model_owners = add_force_models(dynamics, sim, task, satellite, body_states, gravity.epochMsg)
        receipts = None
        if updates and len(updates) > 1:
            receipts = ReceiptEvents(sim, physics_task, satellite, field_output, step_ns, updates)
        env = record_environment(sim, task, satellite, body_states, field_output, duration, ephemeris["record_positions"],
                                 before_advance=receipts.apply_through if receipts else None)
        if tle_indices is not None:
            env["tle_record_index"] = tle_indices
        if receipts is not None:
            env.update(receipts.knots)
        return env
    finally:
        gravity.unloadSpiceKernels()
