"""Basilisk rigid-body attitude tracking using a cluster of balanced reaction wheels."""

import numpy as np
from Basilisk.architecture import messaging, sysModel
from Basilisk.fswAlgorithms import attTrackingError, mrpFeedback, rwMotorTorque
from Basilisk.simulation import reactionWheelStateEffector, simpleNav, spacecraft as bsk_spacecraft
from Basilisk.utilities import SimulationBaseClass, macros, simIncludeRW
from scipy.spatial.transform import Rotation

if "." in __package__:
    from ..dynamics.inertia import inertia_tensor
else:
    from dynamics.inertia import inertia_tensor


def _positive(value, name):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _wheel_factory(wheels, inertia):
    if not 3 <= len(wheels) <= messaging.MAX_EFF_CNT:
        raise ValueError(f"Three-axis control requires 3 to {messaging.MAX_EFF_CNT} reaction wheels")
    axes = np.asarray([wheel["axis_B"] for wheel in wheels], dtype=float)
    if (axes.shape != (len(wheels), 3) or not np.isfinite(axes).all()
            or not np.allclose(np.linalg.norm(axes, axis=1), 1., atol=1e-8, rtol=0)
            or np.linalg.matrix_rank(axes) != 3):
        raise ValueError("Wheel axis_B vectors must be unit vectors spanning all three body axes")
    factory = simIncludeRW.rwFactory()
    free_inertia = inertia.copy()
    for wheel, axis in zip(wheels, axes):
        js = _positive(wheel["spin_inertia_kg_m2"], "spin_inertia_kg_m2")
        torque = _positive(wheel["max_torque_Nm"], "max_torque_Nm")
        speed = _positive(wheel["max_speed_rad_s"], "max_speed_rad_s")
        initial = float(wheel["initial_speed_rad_s"])
        if not np.isfinite(initial) or abs(initial) > speed:
            raise ValueError("initial_speed_rad_s must be finite and within the wheel speed limits")
        axis = axis / np.linalg.norm(axis)
        free_inertia -= js * np.outer(axis, axis)
        # rwFactory accepts RPM and computes Js = maxMomentum / Omega_max in SI.
        factory.create("custom", axis, Omega=float(initial / macros.RPM),
                       Omega_max=float(speed / macros.RPM), maxMomentum=float(js * speed),
                       u_max=torque, useMaxTorque=True, RWModel=messaging.BalancedWheels)
    if np.linalg.eigvalsh(free_inertia)[0] <= 0:
        raise ValueError("Spacecraft locked-wheel inertia minus rotor spin inertias must be positive definite")
    return factory


class _ReferencePublisher(sysModel.SysModel):
    """Write the moving target frame and its inertial derivatives at controller ticks."""

    def __init__(self):
        super().__init__()
        self.out = messaging.AttRefMsg()
        self.payload = messaging.AttRefMsgPayload()

    def load(self, reference, times):
        rotation, omega, alpha = reference(times)
        # SciPy's active body→inertial MRP has Basilisk's sigma_RN sign.
        # AttRefMsg specifies both angular derivatives in inertial components.
        samples = (rotation.as_mrp(), rotation.apply(omega), rotation.apply(alpha))
        if any(array.shape != (len(times), 3) or not np.isfinite(array).all() for array in samples):
            raise ValueError("The target must supply one finite orientation, angular rate and acceleration per tick")
        self.samples = zip(*(array.tolist() for array in samples), strict=True)

    def UpdateState(self, current_ns):
        self.payload.sigma_RN, self.payload.omega_RN_N, self.payload.domega_RN_N = next(self.samples)
        self.out.write(self.payload, current_ns, self.moduleID)


def simulate_wheels(time_span_s, reference, initial_rotation, initial_rate_B, spacecraft, actuator):
    """Integrate a closed loop on the control grid, including a short final interval.

    time_span_s contains the start and stop times. The initial rotation maps body
    components to inertial and rates are in body components. The reference
    accepts an array of elapsed seconds. Wheel speeds
    are relative to the body. Reported motor torques are the saturating effector's
    actual commands for the interval beginning at each returned sample.
    """
    span = np.asarray(time_span_s, dtype=float)
    if span.shape != (2,) or not np.isfinite(span).all() or span[1] <= span[0]:
        raise ValueError("Reaction wheel dynamics needs finite, increasing start and stop times")
    step = _positive(actuator["control_step_s"], "control_step_s") * 1e9
    if not 1 <= step < 2**63:
        raise ValueError("control_step_s must fit the integer nanosecond clock")
    step_ns = round(step)
    if abs(step_ns - step) > np.spacing(step):
        raise ValueError("control_step_s must be representable in whole nanoseconds")
    duration = (span[1] - span[0]) * 1e9
    if not 0.5 < duration < 2**63:
        raise ValueError("Time span must fit the nanosecond clock and contain at least one clock tick")
    end_ns = round(float(duration))
    full_steps, last_step_ns = divmod(end_ns, step_ns)
    count = full_steps + 1 + bool(last_step_ns)
    offsets_ns = np.empty(count, dtype=np.int64)
    offsets_ns[:full_steps + 1] = np.arange(full_steps + 1, dtype=np.int64) * step_ns
    offsets_ns[-1] = end_ns
    times = span[0] + offsets_ns * 1e-9
    times[-1] = span[1]
    if np.any(np.diff(times) <= 0):
        raise ValueError("control_step_s is too small to represent distinct times over this interval")

    mass = _positive(spacecraft["mass_kg"], "mass_kg")
    inertia = inertia_tensor(spacecraft, mass)
    wheels = actuator["wheels"]
    factory = _wheel_factory(wheels, inertia)
    satellite = bsk_spacecraft.Spacecraft()
    satellite.ModelTag = spacecraft["model_tag"]
    satellite.hub.mHub = mass
    satellite.hub.IHubPntBc_B = inertia.tolist()
    satellite.hub.sigma_BNInit = initial_rotation.as_mrp().tolist()
    rate = np.asarray(initial_rate_B, dtype=float)
    if rate.shape != (3,) or not np.isfinite(rate).all():
        raise ValueError("initial_rate_B must contain three finite body components")
    satellite.hub.omega_BN_BInit = rate.tolist()

    effector = reactionWheelStateEffector.ReactionWheelStateEffector()
    factory.addToSpacecraft("reactionWheels", effector, satellite)
    rw_config = factory.getConfigMessage()
    vehicle = messaging.VehicleConfigMsgPayload()
    vehicle.ISCPntB_B = inertia.ravel().tolist()
    vehicle_config = messaging.VehicleConfigMsg().write(vehicle)
    nav = simpleNav.SimpleNav()
    nav.scStateInMsg.subscribeTo(satellite.scStateOutMsg)
    target = _ReferencePublisher()
    tracking = attTrackingError.attTrackingError()
    tracking.attRefInMsg.subscribeTo(target.out)
    tracking.attNavInMsg.subscribeTo(nav.attOutMsg)
    controller = mrpFeedback.mrpFeedback()
    controller.guidInMsg.subscribeTo(tracking.attGuidOutMsg)
    controller.vehConfigInMsg.subscribeTo(vehicle_config)
    controller.rwParamsInMsg.subscribeTo(rw_config)
    controller.rwSpeedsInMsg.subscribeTo(effector.rwSpeedOutMsg)
    controller.K = _positive(actuator["gains"]["K"], "gains.K")
    controller.P = _positive(actuator["gains"]["P"], "gains.P")
    controller.Ki = -1.0
    allocation = rwMotorTorque.rwMotorTorque()
    allocation.controlAxes_B = np.eye(3).ravel().tolist()
    allocation.vehControlInMsg.subscribeTo(controller.cmdTorqueOutMsg)
    allocation.rwParamsInMsg.subscribeTo(rw_config)
    effector.rwMotorCmdInMsg.subscribeTo(allocation.rwMotorTorqueOutMsg)

    sim = SimulationBaseClass.SimBaseClass()
    process = sim.CreateNewProcess("attitudeDynamics")
    task = sim.CreateNewTask("wheelControl", step_ns)
    process.addTask(task)
    # Integrate the PREVIOUS interval before sampling nav and commanding the next one.
    for priority, model in enumerate((effector, allocation, controller, tracking, target, nav, satellite), 1):
        sim.AddModelToTask(task.Name, model, ModelPriority=priority)
    state = satellite.scStateOutMsg.recorder()
    wheel_logs = [effector.rwOutMsgs[i].recorder() for i in range(len(wheels))]
    for log in [state, *wheel_logs]:
        sim.AddModelToTask(task.Name, log, ModelPriority=0)

    mrp = np.empty((len(times), 3))
    rates = np.empty_like(mrp)
    speeds = np.empty((len(times), len(wheels)))
    torques = np.empty_like(speeds)
    sim.InitializeSimulation()
    batch_size = 4096
    for start in range(0, len(times), batch_size):
        stop = min(len(times), start + batch_size)
        rows = slice(start, stop)
        target.load(reference, times[rows])
        sim.ConfigureStopTime(int(offsets_ns[stop - 1]))
        sim.ExecuteSimulation()
        if stop == len(times) and last_step_ns:
            # The periodic scheduler stops at the last full step. Integrate to the real endpoint.
            task.TaskData.ExecuteTaskList(int(offsets_ns[-1]))
        if not np.array_equal(state.times(), offsets_ns[rows]):
            raise RuntimeError("Basilisk did not record the requested wheel dynamics time grid")
        mrp[rows] = state.sigma_BN
        rates[rows] = state.omega_BN_B
        state.clear()
        for i, log in enumerate(wheel_logs):
            speeds[rows, i] = log.Omega
            torques[rows, i] = log.u_current
            log.clear()
    if not all(np.isfinite(array).all() for array in (mrp, rates, speeds, torques)):
        raise ValueError("Nonfinite spacecraft or reaction wheel state; check the control step and physical parameters")
    return {"t_s": times, "rotations": Rotation.from_mrp(mrp), "omega_B_rad_s": rates,
            "wheel_speed_rad_s": speeds, "wheel_torque_Nm": torques}
