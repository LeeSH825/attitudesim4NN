"""Geometric ground-station elevation and positive-duration access intervals."""

from numbers import Real

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import brentq, minimize_scalar

from .ground_station import EarthOrientation, geodetic_position

if "." in __package__:
    from ..recording.orbit_sampling import ResetArcSampler
else:
    from recording.orbit_sampling import ResetArcSampler


def validate_min_elevation(degrees):
    if isinstance(degrees, bool) or not isinstance(degrees, Real) or not 0 <= degrees <= 90:
        raise ValueError("최소 고도각은 0~90도 범위의 유한한 수여야 합니다.")
    return float(degrees)


def _site_and_up(station):
    lat, lon = station["latitude_deg"], station["longitude_deg"]
    site = geodetic_position(lat, lon, station.get("height_m", 0.0))
    lat, lon = np.deg2rad([lat, lon % 360])
    up = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    return site, up


def _elevation(relative, up):
    vertical = np.sum(relative * up, axis=-1)
    horizontal = np.linalg.norm(np.cross(up, relative), axis=-1)
    if np.any((vertical == 0) & (horizontal == 0)) or not np.isfinite(vertical + horizontal).all():
        raise ValueError("지상국과 위성 사이의 유한한 시선 방향이 필요합니다.")
    return np.rad2deg(np.arctan2(vertical, horizontal))


def elevation_deg(position_fixed_m, station):
    """Spacecraft elevation in degrees above the site's WGS 84 tangent plane."""
    position = np.asarray(position_fixed_m, dtype=np.float64)
    if position.shape[-1:] != (3,):
        raise ValueError("위성 위치는 지구 고정 좌표계의 3성분 벡터여야 합니다.")
    site, up = _site_and_up(station)
    return _elevation(position - site, up)


def orbit_reset_sampler(env, times, positions, velocities):
    """Sampler for continuous orbit arcs, or None for a single smooth trajectory."""
    if len(env.get("tle_reset_t_s", ())):
        return ResetArcSampler(env)
    if "tle_record_index" in env:
        # With per-sample TLE selection the first row of a new record is its reset.
        changes = np.flatnonzero(np.diff(env["tle_record_index"])) + 1
        if len(changes):
            return ResetArcSampler({**env, "tle_reset_t_s": times[changes],
                                    "tle_reset_r_I_m": positions[changes],
                                    "tle_reset_v_I_m_s": velocities[changes]})
    return None


def _margin(elevation, threshold):
    difference = elevation - threshold
    # A tangent-plane vector can have a round-off-sized projection onto the normal.
    return np.where(np.abs(difference) < 1e-12, 0.0, difference)


def _arc_intervals(times, margins, value_at):
    # A grazing pass can rise and set between two grid points. Refine around
    # sampled extrema, including a peak just inside either end of this arc.
    trend = np.diff(margins)
    extras = []
    for sign in (1, -1):
        turns = np.flatnonzero((trend[:-1] * sign > 0) & (trend[1:] * sign <= 0)) + 1
        for i in np.unique(np.r_[0, turns, len(times) - 1]):
            if margins[i] * sign > 0:
                continue
            left, right = times[max(0, i - 1)], times[min(len(times) - 1, i + 1)]
            # Optimize on relative seconds to retain resolution far into a run.
            best = minimize_scalar(lambda offset: -sign * value_at(left + offset),
                                   bounds=(0.0, right - left), method="bounded",
                                   options={"xatol": 1e-9})
            if best.fun < 0:
                extras.append((left + best.x, -sign * best.fun))
    if extras:
        extra_time, extra_margin = np.array(extras).T
        times, first = np.unique(np.r_[times, extra_time], return_index=True)
        margins = np.r_[margins, extra_margin][first]

    visible = margins >= 0
    spans = []
    start = times[0] if visible[0] else None
    for i in np.flatnonzero(visible[:-1] != visible[1:]):
        if margins[i] == 0:
            crossing = times[i]
        elif margins[i + 1] == 0:
            crossing = times[i + 1]
        else:
            crossing = brentq(value_at, times[i], times[i + 1], xtol=1e-8)
        if visible[i + 1]:
            start = crossing
        elif crossing > start:
            spans.append((start, crossing))
    if visible[-1] and times[-1] > start:
        spans.append((start, times[-1]))
    return spans


def visibility_intervals(env, station, min_elevation_deg):
    """Intervals on the mission clock with geometric elevation >= threshold.

    Use native orbit and environment states, Hermite interpolation of the orbit, and rotations
    interpolated on SO(3). A TLE reset starts a new arc at its effective time.
    An isolated threshold touch has zero duration and does not command a slew.
    """
    return station_access(env, station, min_elevation_deg)[0]


def station_access(env, station, min_elevation_deg):
    """Return positive-duration intervals and eligibility of the final native sample."""
    threshold = validate_min_elevation(min_elevation_deg)
    site, up = _site_and_up(station)
    orientation = EarthOrientation(env)
    times = orientation.times
    r = np.asarray(env["r_I_m"], dtype=np.float64)
    v = np.asarray(env["v_I_m_s"], dtype=np.float64)
    if r.shape != (len(times), 3) or v.shape != r.shape or not np.isfinite(v).all():
        raise ValueError("고도각 계산에 환경 시각별 위치와 속도 3성분이 필요합니다.")
    margins = np.empty(len(times))
    for first in range(0, len(times), 65_536):
        rows = slice(first, first + 65_536)
        r_fixed = np.einsum("nij,nj->ni", orientation._matrices_at(rows), r[rows])
        margins[rows] = _margin(_elevation(r_fixed - site, up), threshold)
    sampler = orbit_reset_sampler(env, times, r, v)

    def interpolated_margin(t):
        if sampler is not None:
            position = sampler.orbit_at([t])[0][0]
        else:
            right = np.searchsorted(times, t)
            if right < len(times) and times[right] == t:
                return margins[right]
            rows = slice(right - 1, right + 1)
            position = CubicHermiteSpline(times[rows], r[rows], v[rows])(t)
        relative = position - orientation.station_position_I(site, t)
        return float(_margin(_elevation(relative, orientation.station_position_I(up, t)), threshold))

    final_visible = bool(margins[-1] >= 0)
    if sampler is None:
        return _arc_intervals(times, margins, interpolated_margin), final_visible
    # A native nanosecond recorder and a catalog reset can express the same
    # final instant one ULP apart. The post-reset endpoint has no duration.
    terminal_reset = abs(sampler.resets[-1] - times[-1]) <= 4 * np.spacing(max(1.0, abs(times[-1])))
    boundaries = np.r_[times[0], sampler.resets]
    if not terminal_reset:
        boundaries = np.r_[boundaries, times[-1]]
    intervals = []
    for begin, end in zip(boundaries[:-1], boundaries[1:]):
        end_is_reset = end != times[-1] or terminal_reset

        def arc_margin(t):
            # At an update the position is right-continuous. Evaluate the old
            # trajectory's left limit to find crossings within the previous arc.
            return interpolated_margin(np.nextafter(t, -np.inf) if end_is_reset and t == end else t)

        epsilon = 4 * np.spacing(np.maximum(1.0, np.abs([begin, end])))
        interior = slice(np.searchsorted(times, begin + epsilon[0], side="right"),
                         np.searchsorted(times, end - epsilon[1]))
        knots = np.r_[begin, times[interior], end]
        values = np.r_[arc_margin(begin), margins[interior], arc_margin(end)]
        for start, stop in _arc_intervals(knots, values, arc_margin):
            if intervals and intervals[-1][1] == start:
                intervals[-1] = (intervals[-1][0], stop)
            else:
                intervals.append((start, stop))
    return intervals, final_visible
