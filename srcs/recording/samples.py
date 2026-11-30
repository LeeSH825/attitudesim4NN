"""Orbit and environment recorder for Earth-centered J2000 output on the one-second grid."""

from math import isclose, ulp
from numbers import Real

import numpy as np

_SECOND_NS = 1_000_000_000
_SAMPLES_PER_BATCH = 86_400


def integration_step_ns(step_s):
    """Return the Basilisk task interval. Each output second must contain whole steps."""
    if isinstance(step_s, bool) or not isinstance(step_s, Real) or not 0 < step_s <= 1:
        raise ValueError("integration_step_s must be positive and at most one second")
    nanoseconds = float(step_s) * _SECOND_NS
    step = round(nanoseconds)
    if step == 0 or not isclose(nanoseconds, step, rel_tol=0, abs_tol=ulp(nanoseconds)) or _SECOND_NS % step:
        raise ValueError("integration_step_s must be whole nanoseconds that divide one second")
    return step


def record_environment(sim, task, satellite, body_states, field_output, duration, record_positions=(),
                       *, before_advance=None):
    """Run the simulation and record elapsed seconds 0..duration, including both ends.

    An optional target such as "moon" adds moon_I_m, its Earth-centered J2000
    position in metres. Spaces in target names become underscores in array keys.
    """
    if __package__ == "recording":
        from dynamics.gravity import spice_target_names
    else:
        from ..dynamics.gravity import spice_target_names

    position_keys = {
        name: f"{name.replace(' ', '_')}_I_m" for name in ("sun", *spice_target_names(record_positions))
    }
    bodies = {
        name: body_states[name].recorder(_SECOND_NS) for name in dict.fromkeys(("earth", *position_keys))
    }
    state = satellite.scStateOutMsg.recorder(_SECOND_NS)
    magnetic = field_output.recorder(_SECOND_NS)
    recorders = (state, *bodies.values(), magnetic)
    for recorder in recorders:
        sim.AddModelToTask(task, recorder, ModelPriority=0)

    count = duration + 1
    shapes = {
        "t_s": (), "r_I_m": (3,), "v_I_m_s": (3,), "sun_I_m": (3,),
        "C_EarthFixed_from_I": (3, 3), "B_I_uT": (3,),
    }
    shapes.update((key, (3,)) for key in position_keys.values())
    env = {key: np.empty((count, *shape), dtype=np.float64) for key, shape in shapes.items()}

    sim.InitializeSimulation()
    # 구간마다 기록을 옮겨 비우고, 적분은 이전 구간에서 이어 간다.
    for first in range(0, count, _SAMPLES_PER_BATCH):
        stop = min(first + _SAMPLES_PER_BATCH, count)
        stop_ns = (stop - 1) * _SECOND_NS
        if before_advance is not None:
            before_advance(stop_ns)
        sim.ConfigureStopTime(stop_ns)
        sim.ExecuteSimulation()
        times = state.times()
        if not np.array_equal(times, np.arange(first, stop, dtype=np.int64) * _SECOND_NS):
            raise RuntimeError("Basilisk recorder timestamps do not match the 1 Hz output grid")
        rows = slice(first, stop)
        env["t_s"][rows] = times * 1e-9
        env["r_I_m"][rows] = state.r_BN_N
        env["v_I_m_s"][rows] = state.v_BN_N
        for name, key in position_keys.items():
            env[key][rows] = bodies[name].PositionVector
        env["C_EarthFixed_from_I"][rows] = np.asarray(bodies["earth"].J20002Pfix).reshape(-1, 3, 3)
        env["B_I_uT"][rows] = np.asarray(magnetic.magField_N) * 1e6
        for recorder in recorders:
            recorder.clear()
    return env
