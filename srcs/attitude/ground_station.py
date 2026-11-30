"""Ground-station positions on the WGS 84 ellipsoid in the Earth-fixed frame."""

import numpy as np
from scipy.spatial.transform import Rotation


def geodetic_position(latitude_deg, longitude_deg, height_m):
    """Return Cartesian Earth-fixed metres; longitude is east-positive, height ellipsoidal."""
    coordinates = np.asarray((latitude_deg, longitude_deg, height_m), dtype=np.float64)
    if coordinates.shape != (3,) or not np.isfinite(coordinates).all() or abs(coordinates[0]) > 90:
        raise ValueError("Station coordinates must be finite and latitude_deg must lie in [-90, 90]")
    lat, lon = np.deg2rad([coordinates[0], coordinates[1] % 360])
    height = coordinates[2]
    # NGA WGS 84 ellipsoid defining parameters (a in metres, 1/f dimensionless).
    a, f = 6_378_137.0, 1 / 298.257223563
    e2 = f * (2 - f)
    prime_vertical = a / np.sqrt(1 - e2 * np.sin(lat)**2)
    xy = (prime_vertical + height) * np.cos(lat)
    return np.array([xy * np.cos(lon), xy * np.sin(lon), (prime_vertical * (1 - e2) + height) * np.sin(lat)])


class EarthOrientation:
    """Rotate fixed site positions into J2000, interpolating the sampled rotations on SO(3)."""

    def __init__(self, env):
        if env is None or "C_EarthFixed_from_I" not in env:
            raise ValueError("Ground-station pointing needs env['C_EarthFixed_from_I'] from the orbit and environment simulation")
        self.times = np.asarray(env["t_s"], dtype=np.float64)
        if (self.times.ndim != 1 or len(self.times) < 2 or not np.isfinite(self.times).all()
                or np.any(np.diff(self.times) <= 0)):
            raise ValueError("Earth orientation needs at least two finite, increasing environment times")
        self.matrices = np.asarray(env["C_EarthFixed_from_I"], dtype=np.float64)
        if self.matrices.shape != (len(self.times), 3, 3):
            raise ValueError("C_EarthFixed_from_I must contain a 3 by 3 rotation at every environment time")

    def _matrices_at(self, rows):
        matrices = self.matrices[rows]
        if (not np.isfinite(matrices).all()
                or not np.allclose(matrices @ matrices.swapaxes(-1, -2), np.eye(3), rtol=0, atol=1e-10)
                or np.any(np.linalg.det(matrices) <= 0)):
            raise ValueError("C_EarthFixed_from_I must contain right-handed orthonormal rotations")
        return matrices

    def station_position_I(self, position_fixed, times):
        times = np.asarray(times, dtype=np.float64)
        scalar = times.ndim == 0
        times = np.atleast_1d(times)
        if times.ndim != 1 or not np.isfinite(times).all():
            raise ValueError("Station query times must be a finite scalar or one-dimensional array")
        result = np.empty((len(times), 3))
        for start in range(0, len(times), 65_536):
            rows = slice(start, start + 65_536)
            t = times[rows]
            tolerance = 4 * np.spacing(np.maximum(1.0, np.abs(t)))
            if np.any((t < self.times[0] - tolerance) | (t > self.times[-1] + tolerance)):
                raise ValueError("Station query time lies outside the Earth orientation data")
            right = np.clip(np.searchsorted(self.times, t), 1, len(self.times) - 1)
            left = right - 1
            nearest = np.where(abs(t - self.times[left]) < abs(t - self.times[right]), left, right)
            on_grid = abs(t - self.times[nearest]) <= tolerance
            positions = result[rows]
            if np.any(on_grid):
                # C maps inertial components to Earth-fixed, so the inverse maps the site to J2000.
                positions[on_grid] = np.einsum("nji,j->ni", self._matrices_at(nearest[on_grid]), position_fixed)
            if np.any(~on_grid):
                a, b = left[~on_grid], right[~on_grid]
                fraction = (t[~on_grid] - self.times[a]) / (self.times[b] - self.times[a])
                first = Rotation.from_matrix(self._matrices_at(a))
                last = Rotation.from_matrix(self._matrices_at(b))
                arc = (first.inv() * last).as_rotvec()
                orientation = first * Rotation.from_rotvec(fraction[:, None] * arc)
                positions[~on_grid] = orientation.apply(position_fixed, inverse=True)
        return result[0] if scalar else result
