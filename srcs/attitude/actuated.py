"""Continuous attitude reconstructed from the integrated body attitude and rate."""

import numpy as np
from scipy.spatial.transform import Rotation

from .quaternion import qconj, qmul

if "." in __package__:
    from ..configs.actuator import resolve_actuator_config
    from ..configs.spacecraft import SPACECRAFT_CONFIG
else:
    from configs.actuator import resolve_actuator_config
    from configs.spacecraft import SPACECRAFT_CONFIG


def make_actuated_attitude(knots, r, v, sun, pointing, cfg=None, *, env=None, period_s=None):
    """Propagate a sequence of instantaneous target commands on the given orbit knots."""
    from .targets import build_reference

    reference = build_reference(knots, r, v, sun, env=env, period_s=period_s, **pointing)
    return follow_reference(knots, reference, cfg)


def follow_reference(knots, reference, cfg=None):
    """Initialize at the reference's physical tracking state and integrate the wheel response."""
    from .wheel_dynamics import simulate_wheels

    cfg = {} if cfg is None else cfg
    initial_rotation, initial_rate, _ = reference.initial_state()
    vehicle = {**SPACECRAFT_CONFIG, **cfg.get("spacecraft", {})}
    actuator = resolve_actuator_config(cfg.get("actuator"))
    actuator["wheels"] = [{**actuator["wheel"], **wheel} for wheel in actuator["wheels"]]
    samples = simulate_wheels((knots[0], knots[-1]), reference, initial_rotation, initial_rate, vehicle, actuator)
    return ActuatedAttitude(samples, reference)


class ActuatedAttitude:
    """att(t, order) returns achieved rotation, body rate or body acceleration."""

    def __init__(self, telemetry, reference):
        self.telemetry = telemetry
        self.reference = reference
        self.times = telemetry["t_s"]
        # Motor torque can change at a control tick inside a gyro sampling interval.
        self.rate_breaks_s = self.times
        self.rotations = telemetry["rotations"]

        # Choose continuous quaternion signs before interpolating. For a
        # body-to-inertial attitude, qdot = 1/2 q ⊗ [0, omega_B].
        q = self.rotations.as_quat(scalar_first=True)
        flips = np.einsum("ij,ij->i", q[1:], q[:-1]) < 0
        signs = np.where(flips, np.int8(-1), np.int8(1))
        q[1:] *= np.cumprod(signs, dtype=np.int8)[:, None]
        self._q = q

    def __call__(self, t, order=0):
        t = np.asarray(t, dtype=float)
        if t.ndim > 1 or not np.isfinite(t).all() or np.any((t < self.times[0]) | (t > self.times[-1])):
            raise ValueError("Attitude queries must be scalar or 1-D times inside the simulated interval")
        if order not in (0, 1, 2):
            raise ValueError("Attitude derivative order must be 0, 1 or 2")
        # Form the cubic Hermite polynomial only for intervals being queried.
        # A multi-day run can have tens of millions of control samples.
        i = np.clip(np.searchsorted(self.times, t, side="right") - 1, 0, len(self.times) - 2)
        dt = (self.times[i + 1] - self.times[i])[..., None]
        u = (t - self.times[i])[..., None] / dt
        q0, q1 = self._q[i], self._q[i + 1]
        rates = self.telemetry["omega_B_rad_s"]
        zero = np.zeros_like(u)
        d0 = 0.5 * dt * qmul(q0, np.concatenate((zero, rates[i]), axis=-1))
        d1 = 0.5 * dt * qmul(q1, np.concatenate((zero, rates[i + 1]), axis=-1))
        difference = q1 - q0
        a = 3 * difference - 2 * d0 - d1
        b = d0 + d1 - 2 * difference
        p = q0 + u * (d0 + u * (a + u * b))
        if order == 0:
            return Rotation.from_quat(p, scalar_first=True)

        # For the normalized quaternion p/|p|, the vector part of
        # conj(p) ⊗ pdot already cancels the radial normalization derivative.
        dp = (d0 + u * (2 * a + 3 * u * b)) / dt
        norm2 = np.sum(p * p, axis=-1, keepdims=True)
        omega = 2 * qmul(qconj(p), dp)[..., 1:] / norm2
        if order == 1:
            return omega
        ddp = (2 * a + 6 * u * b) / dt**2
        radial = np.sum(p * dp, axis=-1, keepdims=True)
        return 2 * (qmul(qconj(p), ddp)[..., 1:] - radial * omega) / norm2
