"""Sun-pointing body-to-J2000 rotations from an Earth-centered orbit."""

import numpy as np


def _unit(vector, name, min_length=0.0):
    length = np.linalg.norm(vector, axis=-1, keepdims=True)
    if np.any(~np.isfinite(length) | (length == 0.0) | (length < min_length)):
        raise ValueError(f"Cannot determine {name} from the supplied geometry")
    return vector / length


def _body_basis(sun_axis_B, roll_axis_B):
    axes = np.asarray([sun_axis_B, roll_axis_B], dtype=np.float64)
    if axes.shape != (2, 3):
        raise ValueError("sun_axis_B and roll_axis_B must be three-component body vectors")
    primary, secondary = _unit(axes, "body axes")
    if abs(primary @ secondary) > 1e-12:
        raise ValueError("sun_axis_B and roll_axis_B must be perpendicular")
    third = _unit(np.cross(primary, secondary), "third body axis")
    return np.column_stack((primary, np.cross(third, primary), third))


def pointing_frames(r, v, sun, *, sun_axis_B=None, roll_axis_B=None):
    """Return a body-to-J2000 matrix (or stack) for the supplied orbit states.

    r and sun are geocentric positions [m], v is spacecraft velocity [m/s].
    Each input may be one vector or an (N, 3) array. The configured sun axis
    points toward the Sun as seen from the spacecraft. The orthogonal roll
    axis points along the orbital normal projected onto the Sun-normal plane.
    """
    if sun_axis_B is None or roll_axis_B is None:
        if "." in __package__:
            from ..configs.attitude import SUN_POINTING_CONFIG
        else:
            from configs.attitude import SUN_POINTING_CONFIG
        if sun_axis_B is None:
            sun_axis_B = SUN_POINTING_CONFIG["sun_axis_B"]
        if roll_axis_B is None:
            roll_axis_B = SUN_POINTING_CONFIG["roll_axis_B"]
    body_basis = _body_basis(sun_axis_B, roll_axis_B)

    vectors = [np.asarray(value, dtype=np.float64) for value in (r, v, sun)]
    for vector in vectors:
        if vector.ndim not in (1, 2) or vector.shape[-1] != 3:
            raise ValueError("r, v and sun must have shape (3,) or (N, 3)")
    r, v, sun = np.broadcast_arrays(*vectors)
    single = r.ndim == 1
    r, v, sun = map(np.atleast_2d, (r, v, sun))
    result = np.empty((len(r), 3, 3), dtype=np.float64)

    # 긴 실행에서도 외적 계산에 필요한 임시 배열은 한 구간 크기로 제한한다.
    batch_size = 65_536
    for start in range(0, len(r), batch_size):
        rows = slice(start, start + batch_size)
        if not all(np.isfinite(vector[rows]).all() for vector in (r, v, sun)):
            raise ValueError("r, v and sun must contain finite values")
        toward_sun = _unit(sun[rows] - r[rows], "spacecraft-to-Sun direction")
        normal = _unit(np.cross(r[rows], v[rows]), "orbital normal")
        third = _unit(np.cross(toward_sun, normal), "Sun-pointing roll axis", min_length=1e-4)
        # (s × h) × s = h - (h·s)s for a unit Sun direction s.
        roll = np.cross(third, toward_sun)
        inertial_basis = np.stack((toward_sun, roll, third), axis=-1)
        np.matmul(inertial_basis, body_basis.T, out=result[rows])
    return result[0] if single else result
