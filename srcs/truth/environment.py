"""Sample the geocentric J2000 field [µT] and position [m] at magnetometer times."""

import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline

if "." in __package__:
    from ..recording.orbit_sampling import ResetArcSampler
else:
    from recording.orbit_sampling import ResetArcSampler


class EnvironmentSampler:
    """Reuse one environment across truth chunks. Treat its arrays as read-only during use."""

    def __init__(self, env):
        self.times = np.asarray(env["t_s"], dtype=np.float64)
        if (self.times.ndim != 1 or self.times.size == 0 or not np.isfinite(self.times).all()
                or np.any(self.times[1:] <= self.times[:-1])):
            raise ValueError("Environment t_s must be a nonempty, finite, strictly increasing time grid")

        self._field = np.asarray(env["B_I_uT"], dtype=np.float64)
        self._position = np.asarray(env["r_I_m"], dtype=np.float64)
        self._velocity = np.asarray(env["v_I_m_s"], dtype=np.float64)
        for name, vector in (("B_I_uT", self._field), ("r_I_m", self._position), ("v_I_m_s", self._velocity)):
            if vector.shape != (self.times.size, 3):
                raise ValueError(f"Environment {name} must have shape (len(t_s), 3)")

        self._field_spline = None
        self._position_spline = None
        self._reset_arcs = ResetArcSampler(env) if len(env.get("tle_reset_t_s", ())) else None

    def sample(self, mag_times):
        """Return independent float64 (N, 3) arrays in the order (field, position)."""
        if self._reset_arcs is not None:
            return self._reset_arcs.field_and_position_at(mag_times)
        times = np.atleast_1d(np.asarray(mag_times, dtype=np.float64))
        if times.ndim != 1 or not np.isfinite(times).all():
            raise ValueError("Magnetometer times must be finite seconds in a one-dimensional array")

        # The environment recorder stores integer nanoseconds multiplied by 1e-9. A nominal integer
        # second on that grid can differ from the sensor timestamp by one ULP.
        tolerance = 4 * np.spacing(np.maximum(1.0, np.abs(times)))
        if np.any((times < self.times[0] - tolerance) | (times > self.times[-1] + tolerance)):
            raise ValueError("Magnetometer times must be inside the environment interval")
        right = np.minimum(np.searchsorted(self.times, times), self.times.size - 1)
        left = np.maximum(right - 1, 0)
        rows = np.where(np.abs(times - self.times[left]) < np.abs(times - self.times[right]), left, right)
        off_grid = np.abs(times - self.times[rows]) > tolerance

        # Advanced indexing returns copies, including for a zero-length chunk.
        field = self._field[rows]
        position = self._position[rows]
        if np.any(off_grid):
            if self._field_spline is None:
                self._field_spline, self._position_spline = (
                    CubicSpline(self.times, self._field, extrapolate=False),
                    CubicHermiteSpline(self.times, self._position, self._velocity, extrapolate=False),
                )
            field[off_grid] = self._field_spline(times[off_grid])
            position[off_grid] = self._position_spline(times[off_grid])
        if not np.isfinite(field).all() or not np.isfinite(position).all():
            raise ValueError("Sampled magnetic field and position must be finite")
        return field, position
