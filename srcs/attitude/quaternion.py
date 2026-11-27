"""Hamilton quaternions in (w, x, y, z) order for body-to-inertial rotations.

Components occupy the last axis. Leading batch dimensions follow NumPy
broadcasting rules, and all calculations use float64.
"""

import numpy as np


def _components(value, size):
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 0 or array.shape[-1] != size:
        raise ValueError(f"Expected a last axis of length {size}, got {array.shape}")
    return array


def qmul(a, b):
    """Return the Hamilton product a ⊗ b, preserving its sign and magnitude."""
    a = _components(a, 4)
    b = _components(b, 4)
    aw, av = a[..., :1], a[..., 1:]
    bw, bv = b[..., :1], b[..., 1:]
    scalar = aw * bw - np.sum(av * bv, axis=-1, keepdims=True)
    vector = aw * bv + bw * av + np.cross(av, bv)
    return np.concatenate((scalar, vector), axis=-1)


def qconj(q):
    """Return the conjugate (w, -x, -y, -z), the inverse for unit q."""
    q = _components(q, 4)
    return np.concatenate((q[..., :1], -q[..., 1:]), axis=-1)


def qnormalize(q):
    """Return unit quaternions. Zero or nonfinite inputs raise ValueError."""
    q = _components(q, 4)
    # 절댓값이 가장 큰 성분으로 먼저 나눠 제곱합이 넘치거나 0이 되는 것을 막는다.
    scale = np.max(np.abs(q), axis=-1, keepdims=True)
    if np.any((scale == 0) | ~np.isfinite(scale)):
        raise ValueError("Each quaternion must be finite and nonzero")
    scaled = q / scale
    return scaled / np.linalg.norm(scaled, axis=-1, keepdims=True)


def qexp(phi):
    """Map a rotation vector in radians to a unit quaternion."""
    phi = _components(phi, 3)
    half_angle = 0.5 * np.hypot.reduce(phi, axis=-1, keepdims=True)
    vector = (0.5 * np.sinc(half_angle / np.pi)) * phi
    return np.concatenate((np.cos(half_angle), vector), axis=-1)


def qlog(q):
    """Return the principal rotation vector in radians, with norm at most π."""
    q = qnormalize(q)
    q = np.where(q[..., :1] < 0, -q, q)
    vector = q[..., 1:]
    length = np.hypot.reduce(vector, axis=-1, keepdims=True)
    angle = 2 * np.arctan2(length, q[..., :1])
    # 회전각이 0에 가까우면 근사식을 써서 0으로 나누는 경우를 피한다.
    factor = 2 + length**2 / 3
    np.divide(angle, length, out=factor, where=length >= 1e-8)
    return factor * vector


def skew(v):
    """Return the skew-symmetric matrix satisfying skew(v) @ b = v × b."""
    v = _components(v, 3)
    x, y, z = np.moveaxis(v, -1, 0)
    zero = np.zeros_like(x)
    entries = np.stack((zero, -z, y, z, zero, -x, -y, x, zero), axis=-1)
    return entries.reshape(v.shape[:-1] + (3, 3))


def body(q, B):
    """Express an inertial vector B in body axes using the unit quaternion q."""
    q = _components(q, 4)
    B = _components(B, 3)
    vector = q[..., 1:]
    cross = np.cross(vector, B)
    return B - 2 * q[..., :1] * cross + 2 * np.cross(vector, cross)


def rotmat(q):
    """Return the body-to-inertial rotation matrix for each unit quaternion."""
    q = _components(q, 4)
    w, vector = q[..., :1], q[..., 1:]
    diagonal = w**2 - np.sum(vector**2, axis=-1, keepdims=True)
    outer = vector[..., :, None] * vector[..., None, :]
    return diagonal[..., None] * np.eye(3) + 2 * outer + 2 * w[..., None] * skew(vector)


def qangle(q, ref):
    """Return the shortest angular distance between two unit attitudes in radians."""
    error = qmul(qconj(ref), q)
    return 2 * np.arctan2(np.hypot.reduce(error[..., 1:], axis=-1), np.abs(error[..., 0]))
