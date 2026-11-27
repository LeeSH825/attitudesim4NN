"""Continuous body-to-J2000 guidance from sampled orbit and Sun ephemerides."""

from math import ceil
from numbers import Real

import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline

from .pointing import pointing_frames

if "." in __package__:
    from ..configs.attitude import resolve_attitude_config
    from ..recording.orbit_sampling import ResetArcSampler
else:
    from configs.attitude import resolve_attitude_config
    from recording.orbit_sampling import ResetArcSampler


def _knot_times(times, step):
    if isinstance(step, (bool, np.bool_)) or not isinstance(step, Real) or not np.isfinite(step) or step <= 0:
        raise ValueError("knot_step_s must be a finite positive number of seconds")
    intervals = (times[-1] - times[0]) / step
    if not np.isfinite(intervals):
        raise ValueError("knot_step_s is too small for the time span")
    nearest = round(intervals)
    # t_s comes from integer nanoseconds times 1e-9. Avoid a one-ULP final interval.
    if nearest > 0 and abs(intervals - nearest) <= 4 * np.spacing(intervals):
        count = nearest
    else:
        count = max(1, ceil(intervals))
    knots = times[0] + np.arange(count + 1, dtype=np.float64) * step
    knots[-1] = times[-1]
    if np.any(np.diff(knots) <= 0):
        raise ValueError("knot_step_s must produce distinct knot times")
    return knots


def _orbit_at_knots(times, knots, r, v, sun, env):
    # At coincident knots the interpolants reproduce r, v, and sun. Reuse the
    # source samples to avoid building full-span orbit and Sun splines.
    tolerance = 4 * np.spacing(np.maximum(1.0, np.abs(knots)))
    if knots.shape == times.shape and np.all(np.abs(times - knots) <= tolerance):
        return r, v, sun
    rows = np.searchsorted(times, knots - tolerance)
    if np.all(np.abs(times[rows] - knots) <= tolerance):
        return r[rows], v[rows], sun[rows]

    if len(env.get("tle_reset_t_s", ())):
        r_knots, v_knots = ResetArcSampler(env).orbit_at(knots)
    else:
        orbit = CubicHermiteSpline(times, r, v)
        r_knots = orbit(knots)
        v_knots = orbit(knots, 1)
        del orbit
    sun_knots = CubicSpline(times, sun)(knots)
    return r_knots, v_knots, sun_knots


def _custom_rotations(model, options, knots, r, v, sun):
    # An in-place operation inside a user law must not alter the environment
    # or the knot grid used by RotationSpline.
    result = model(knots.copy(), r.copy(), v.copy(), sun.copy(), **options)
    if isinstance(result, Rotation):
        if result.single or len(result) != len(knots):
            raise ValueError("The attitude model must return one rotation per knot")
        norms = np.linalg.norm(result.as_quat(), axis=1)
        if not np.allclose(norms, 1.0, atol=1e-10, rtol=0):
            raise ValueError("The attitude model returned a non-unit rotation")
        return result

    matrices = np.asarray(result, dtype=np.float64)
    if matrices.shape != (len(knots), 3, 3) or not np.isfinite(matrices).all():
        raise ValueError("The attitude model must return finite (N, 3, 3) rotation matrices")
    gram = matrices.swapaxes(1, 2) @ matrices
    if not np.allclose(gram, np.eye(3), atol=1e-10, rtol=0) or np.any(np.linalg.det(matrices) <= 0):
        raise ValueError("The attitude model must return right-handed orthonormal frames")
    return Rotation.from_matrix(matrices)


def _target_attitude(model, settings, cfg, env, times, knots, vectors):
    from .repetition import period_from_state
    timetable = settings.pop("schedule_s", ())
    repeat = settings.pop("repeat", None)
    period = None
    if repeat is not None:
        period = (period_from_state(vectors[0][0], vectors[1][0]) if repeat["mode"] == "orbit"
                  else repeat["period_s"])
    if model == "reaction_wheels" and (timetable is None or len(timetable) == 0):
        from .actuated import make_actuated_attitude
        r, v, sun = _orbit_at_knots(times, knots, *vectors, env=env)
        result = make_actuated_attitude(knots, r, v, sun, settings, cfg, env=env, period_s=period)
        if repeat is not None:
            result.attitude_repeat = {"mode": repeat["mode"], "period_s": period}
        return result

    from .schedule import PointingSchedule
    from .targets import TargetFrames
    from .timed import SlewReference, refine_knots

    schedule = PointingSchedule(timetable)
    if period is not None:
        schedule = schedule.repeated_over(times[0], times[-1], period)
    knots = refine_knots(knots, schedule)
    r, v, sun = _orbit_at_knots(times, knots, *vectors, env=env)
    settings.pop("commands", None)
    geometry = TargetFrames(knots, r, v, sun, env=env, **settings)
    reference = SlewReference(knots, geometry, schedule)
    if model == "scheduled_pointing":
        result = reference.spline
    else:
        from .actuated import follow_reference
        result = follow_reference(knots, reference, cfg)
    if repeat is not None:
        result.attitude_repeat = {"mode": repeat["mode"], "period_s": period}
    return result


def make_attitude(env, cfg=None):
    """Build ideal or actuator-driven pointing on the environment time span.

    att(t) rotates body components into J2000. att(t, 1) gives body angular
    velocity in rad/s and att(t, 2) gives body angular acceleration in rad/s².
    A callable attitude model receives knot times, J2000 r, v, Earth-to-Sun
    vectors, and its configured keyword options.
    """
    times = np.asarray(env["t_s"], dtype=np.float64)
    if times.ndim != 1 or times.size < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Attitude guidance needs at least two finite, strictly increasing environment times")
    vectors = []
    for key in ("r_I_m", "v_I_m_s", "sun_I_m"):
        vector = np.asarray(env[key], dtype=np.float64)
        if vector.shape != (len(times), 3) or not np.isfinite(vector).all():
            raise ValueError(f"{key} must contain one finite J2000 three-vector per environment time")
        vectors.append(vector)

    options = resolve_attitude_config(cfg)
    model = options.pop("model")
    knots = _knot_times(times, options.pop("knot_step_s"))
    if isinstance(model, str) and model in ("scheduled_pointing", "reaction_wheels"):
        return _target_attitude(model, options, cfg, env, times, knots, vectors)
    r, v, sun = _orbit_at_knots(times, knots, *vectors, env=env)
    if callable(model):
        rotations = _custom_rotations(model, options, knots, r, v, sun)
    else:
        rotations = Rotation.from_matrix(pointing_frames(r, v, sun, **options))
    return RotationSpline(knots, rotations)
