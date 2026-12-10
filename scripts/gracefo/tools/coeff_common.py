"""Shared TRAIN guards, quaternion conventions and overlapping Allan statistics."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def require_train(record):
    if record.get("split") != "TRAIN":
        raise ValueError("Only TRAIN windows may enter the inversion")


class Attitude:
    """SCA wxyz specifies body to inertial. All input times are GPS seconds."""

    def __init__(self, times_gps_seconds, wxyz):
        times = np.asarray(times_gps_seconds, dtype=np.float64)
        q = np.asarray(wxyz, dtype=np.float64)
        if (times.ndim != 1 or len(times) < 2 or q.shape != (len(times), 4)
                or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0)
                or not np.isfinite(q).all() or np.any(np.linalg.norm(q, axis=1) == 0)):
            raise ValueError("Invalid SCA time or quaternion")
        dots = np.einsum("ij,ij->i", q[:-1], q[1:])
        sign = np.ones(len(q))
        sign[1:] = np.cumprod(np.where(dots < 0, -1, 1))
        continuous = q[:, [1, 2, 3, 0]] * sign[:, None]
        self.origin = times[0]
        self._slerp = Slerp(times - self.origin, Rotation.from_quat(continuous))

    def rotation(self, query_times):
        return self._slerp(np.asarray(query_times, dtype=np.float64) - self.origin)

    def rotation_us(self, query_us):
        """Preserve IMU microseconds by subtracting the SCA epoch in integers."""
        origin_us = round(self.origin * 1_000_000)
        return self._slerp((np.asarray(query_us, dtype=np.int64) - origin_us) / 1_000_000)

    def rate(self, s, e):
        s, e = np.asarray(s, dtype=float), np.asarray(e, dtype=float)
        if s.shape != e.shape or np.any(e <= s):
            raise ValueError("Attitude rate needs positive matching intervals")
        relative = self.rotation(s).inv() * self.rotation(e)
        return relative.as_rotvec() / (e - s)[..., None]


def body_reference_nT(attitude, field, times):
    return attitude.rotation(times).apply(field.total_uT(times), inverse=True) * 1000.0


def allan_sums(values, factors):
    """Squared differences of adjacent m-sample means at every possible start.

    Return raw sums and pair counts. A pair must cover 2m consecutive finite
    vectors. Call separately on sampling runs with different time support.
    """
    values = np.asarray(values, dtype=float)
    factors = np.asarray(factors)
    if (values.ndim != 2 or factors.ndim != 1 or factors.dtype.kind not in "iu"
            or np.any(factors < 1)):
        raise ValueError("Expected a sample matrix and positive integer Allan factors")
    finite = np.isfinite(values).all(axis=1)
    gaps = None
    if not finite.all():
        values = np.where(finite[:, None], values, 0.0)
        gaps = np.r_[0, np.cumsum(~finite)]
    prefix = np.empty((len(values) + 1, values.shape[1]))
    prefix[0] = 0.0
    np.cumsum(values, axis=0, out=prefix[1:])
    sums = np.zeros((len(factors), values.shape[1]))
    counts = np.zeros(len(factors), dtype=np.int64)
    for i, factor in enumerate(factors):
        m = int(factor)
        if 2 * m > len(values):
            continue
        diff = (prefix[2*m:] - 2 * prefix[m:-m] + prefix[:-2*m]) / m
        if gaps is not None:
            diff = diff[gaps[2*m:] == gaps[:-2*m]]
        sums[i] = np.einsum("ij,ij->j", diff, diff)
        counts[i] = len(diff)
    return sums, counts


def overlapping_allan(values, factors):
    sums, counts = allan_sums(values, factors)
    variance = np.full_like(sums, np.nan)
    np.divide(sums, 2 * counts[:, None], out=variance, where=counts[:, None] > 0)
    return np.sqrt(variance)
