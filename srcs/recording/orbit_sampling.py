"""Interpolate saved J2000 states and fields within individual TLE propagation arcs."""

import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline


def _vectors(env, name, count):
    array = np.asarray(env[name], dtype=np.float64)
    if array.shape != (count, 3):
        raise ValueError(f"{name} must contain {count} three-vectors")
    return array


def _tolerance(seconds):
    return 4 * np.spacing(np.maximum(1.0, np.abs(seconds)))


class ResetArcSampler:
    """Return saved knots directly and keep at most one arc's splines in memory."""

    def __init__(self, env):
        self.times = np.asarray(env["t_s"], dtype=np.float64)
        if (self.times.ndim != 1 or not len(self.times) or not np.isfinite(self.times).all()
                or np.any(np.diff(self.times) <= 0)):
            raise ValueError("Expected strictly increasing environment sample times")
        resets = np.asarray(env["tle_reset_t_s"], dtype=np.float64)
        if resets.ndim != 1 or not np.isfinite(resets).all():
            raise ValueError("Expected finite TLE reset times")
        # The native recorder can represent a timestamp one ULP away from the
        # catalog's microsecond clock, e.g. 0.30000000000000004 for 0.3 s.
        catalog_times = np.rint(resets * 1_000_000) / 1_000_000
        self.resets = np.where(abs(resets - catalog_times) <= _tolerance(resets), catalog_times, resets)
        if (np.any(np.diff(self.resets) <= 0) or np.any(self.resets <= self.times[0])
                or np.any(self.resets > self.times[-1] + _tolerance(self.times[-1]))):
            raise ValueError("TLE resets must increase strictly after the initial sample and within the run")
        # First native row belonging to each new arc. Consecutive resets
        # between two adjacent native rows can have the same cut.
        self.cuts = np.searchsorted(self.times, self.resets - _tolerance(self.resets))
        self.env = env
        self.r = _vectors(env, "r_I_m", len(self.times))
        self.v = _vectors(env, "v_I_m_s", len(self.times))
        self.reset_r = _vectors(env, "tle_reset_r_I_m", len(resets))
        self.reset_v = _vectors(env, "tle_reset_v_I_m_s", len(resets))
        self._cache_key = None
        self._cache = None

    def orbit_at(self, times):
        """Return position and velocity in the arc active at each query time."""
        return self._sample(times, magnetic=False)

    def field_and_position_at(self, times):
        """Return inertial magnetic field and position in the same active arc."""
        return self._sample(times, magnetic=True)

    def _arc(self, arc, field, reset_field):
        key = (arc, field is not None)
        if key == self._cache_key:
            return self._cache
        left = 0 if arc == 0 else self.cuts[arc - 1]
        stop = len(self.times) if arc == len(self.resets) else self.cuts[arc]
        if arc:
            reset = self.resets[arc - 1]
            if left < stop and abs(self.times[left] - reset) <= _tolerance(reset):
                left += 1
        times, r, v = self.times[left:stop], self.r[left:stop], self.v[left:stop]
        b = None if field is None else field[left:stop]
        if arc:
            times = np.r_[reset, times]
            r = np.vstack((self.reset_r[arc - 1], r))
            v = np.vstack((self.reset_v[arc - 1], v))
            if b is not None:
                b = np.vstack((reset_field[arc - 1], b))
        orbit_spline = field_spline = None
        if len(times) > 1:
            orbit_spline = CubicHermiteSpline(times, r, v, extrapolate=False)
            if b is not None:
                field_spline = CubicSpline(times, b, extrapolate=False)
        # The receipt can fall after the last native output in the old arc.
        # Extend only within that final subsecond gap using the last velocity
        # and the local rates of change of velocity and field. With just the
        # reset knot, the spacecraft follows its tangent and the field is held.
        acceleration = (v[-1] - v[-2]) / (times[-1] - times[-2]) if orbit_spline is not None else 0.0
        field_rate = (b[-1] - b[-2]) / (times[-1] - times[-2]) if field_spline is not None else 0.0
        self._cache = (times[-1], r[-1], v[-1], acceleration, None if b is None else b[-1], field_rate,
                       orbit_spline, field_spline)
        self._cache_key = key
        return self._cache

    def _sample(self, times, magnetic):
        times = np.atleast_1d(np.asarray(times, dtype=np.float64))
        if times.ndim != 1 or not np.isfinite(times).all():
            raise ValueError("Query times must be a finite one-dimensional array")
        tolerance = _tolerance(times)
        if np.any(times < self.times[0] - tolerance) or np.any(times > self.times[-1] + tolerance):
            raise ValueError("Query time lies outside the environment interval")
        field = reset_field = None
        if magnetic:
            field = _vectors(self.env, "B_I_uT", len(self.times))
            reset_field = _vectors(self.env, "tle_reset_B_I_uT", len(self.resets))

        arcs = np.searchsorted(self.resets, times, side="right")
        right = np.minimum(np.searchsorted(self.times, times), len(self.times) - 1)
        left = np.maximum(0, right - 1)
        rows = np.where(abs(times - self.times[left]) < abs(times - self.times[right]), left, right)
        native = (abs(times - self.times[rows]) <= tolerance) & (np.searchsorted(self.cuts, rows, side="right") == arcs)
        first, second = (field[rows], self.r[rows]) if magnetic else (self.r[rows], self.v[rows])
        indices = np.flatnonzero(~native)
        if len(indices):
            if np.any(np.diff(arcs[indices]) < 0):
                indices = indices[np.argsort(arcs[indices], kind="stable")]
            cuts = np.flatnonzero(np.diff(arcs[indices])) + 1
            for group in np.split(indices, cuts):
                final, r, v, acceleration, b, field_rate, orbit, mag = self._arc(arcs[group[0]], field, reset_field)
                query = times[group]
                interior = np.minimum(query, final)
                extra = np.maximum(query - final, 0.0)[:, None]
                position = (r if orbit is None else orbit(interior)) + extra * (v + 0.5 * extra * acceleration)
                if magnetic:
                    first[group] = (b if mag is None else mag(interior)) + extra * field_rate
                    second[group] = position
                else:
                    first[group] = position
                    second[group] = (v if orbit is None else orbit(interior, 1)) + extra * acceleration
        if not np.isfinite(first).all() or not np.isfinite(second).all():
            raise ValueError("Interpolated environment vectors must be finite")
        return first, second
