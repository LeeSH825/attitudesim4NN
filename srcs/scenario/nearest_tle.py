"""SGP4 states from the closest element epoch on the 1 Hz mission grid."""

from datetime import timedelta
from operator import index as integer_index

import numpy as np
from Basilisk.utilities import tleHandling
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation
from sgp4.api import SGP4_ERRORS, Satrec
from sgp4.conveniences import jday_datetime

from .tle import PROJECT_ROOT, _element_epoch, _grid, _history_pairs, _utc_text


_FRAME_KNOT_S = 300
_CHUNK_SIZE = 32_768
_MICROSECOND = timedelta(microseconds=1)


def nearest_tle_plan(path, *, start_utc, duration_s, _records=None):
    """Resolve one spacecraft's history to inclusive sample ranges with replayable TLEs.

    At a midpoint the earlier epoch wins, and at duplicate epochs the first
    file record wins. Outside the catalog span, the nearest endpoint is used.
    """
    start, duration = _grid(start_utc, duration_s)
    path = (PROJECT_ROOT / path).resolve()
    by_epoch = {}
    satellite_id = None
    count = 0
    with _history_pairs(path, _records) as pairs:
        for index, pair in enumerate(pairs):
            record_id = pair[0][2:7].strip()
            if satellite_id is None:
                satellite_id = record_id
            if record_id != satellite_id:
                raise ValueError("Nearest-TLE history must contain records for a single satellite")
            by_epoch.setdefault(_element_epoch(pair), (index, pair))
            count += 1
    if not by_epoch:
        raise ValueError(f"No TLE records in {path}")

    epochs = sorted(by_epoch)
    offsets_us = [(epoch - start) // _MICROSECOND for epoch in epochs]
    # k must be strictly after the midpoint for the later record to win.
    # Integer microseconds preserve an exact tie on a whole-second sample.
    switches = [(left + right) // 2_000_000 + 1 for left, right in zip(offsets_us, offsets_us[1:])]
    segments = []
    for epoch, left, stop in zip(epochs, [0, *switches], [*switches, duration + 1]):
        first, last = max(0, left), min(duration, stop - 1)
        if first <= last:
            index, pair = by_epoch[epoch]
            segments.append({"start_s": first, "end_s": last, "index": index,
                             "epoch_utc": _utc_text(epoch), "lines": list(pair)})
    return {
        "plan_version": 1, "selection": "nearest_each_sample", "path": str(path),
        "start_utc_iso": _utc_text(start), "duration_s": duration,
        "satellite_id": satellite_id, "catalog_size": count,
        "propagator": "SGP4",
        "frame_transform": {"model": "Basilisk TEME to J2000", "interpolation": "normalized cubic quaternion",
                            "knot_max_s": _FRAME_KNOT_S},
        "segments": segments,
    }


def _frame_spline(start, duration):
    """Interpolate just the slowly varying Basilisk TEME → J2000 rotation.

    Evaluate its precession, nutation, equation of equinoxes and frame bias
    directly at knots spaced at most 300 s apart. Interpolate the four
    quaternion components cubically and normalize when constructing rotations.
    Short sample grids of up to four points use the exact values at each point.
    """
    intervals = min(duration, max(3, (duration + _FRAME_KNOT_S - 1) // _FRAME_KNOT_S))
    knots = np.linspace(0, duration, intervals + 1, dtype=np.int64)
    matrices = np.empty((len(knots), 3, 3))
    unit_x, unit_y = np.eye(3)[:2]
    for i, offset in enumerate(knots):
        utc = start + timedelta(seconds=int(offset))
        x, y = tleHandling._teme2j2000(unit_x, unit_y, utc)
        matrices[i] = np.column_stack((x, y, np.cross(x, y)))
    quaternions = Rotation.from_matrix(matrices).as_quat()
    if duration == 0:
        return lambda times: quaternions
    adjacent_dots = np.einsum("ij,ij->i", quaternions[1:], quaternions[:-1])
    quaternions[1:] *= np.cumprod(np.where(adjacent_dots < 0, -1, 1))[:, None]
    return CubicSpline(knots, quaternions, axis=0)


def nearest_tle_states(plan, *, start_utc, duration_s):
    """Evaluate each recorded TLE at the actual UTCs of its selected samples.

    Return geocentric J2000 position [m], velocity [m/s], and the zero-based
    source-file record index. At a switch the new SGP4 solution takes effect
    immediately, so independent orbit determinations can give a state jump.
    """
    start, duration = _grid(start_utc, duration_s)
    if (plan.get("plan_version") != 1 or plan.get("selection") != "nearest_each_sample"
            or plan.get("start_utc_iso") != _utc_text(start) or plan.get("duration_s") != duration):
        raise ValueError("Nearest-TLE plan does not match the scenario epoch and duration")
    r = np.empty((duration + 1, 3))
    v = np.empty_like(r)
    indices = np.empty(duration + 1, dtype=np.int64)
    frames = _frame_spline(start, duration)
    jd0, fraction0 = jday_datetime(start)
    next_sample = 0
    for segment in plan["segments"]:
        first = integer_index(segment["start_s"])
        last = integer_index(segment["end_s"])
        index = integer_index(segment["index"])
        if first != next_sample or not first <= last <= duration or index < 0:
            raise ValueError("Nearest-TLE segments must cover consecutive samples on the 1 Hz grid")
        satellite = Satrec.twoline2rv(*segment["lines"])
        for left in range(first, last + 1, _CHUNK_SIZE):
            stop = min(left + _CHUNK_SIZE, last + 1)
            times = np.arange(left, stop, dtype=np.int64)
            days, seconds = np.divmod(times, 86_400)
            carry, fractions = np.divmod(fraction0 + seconds / 86_400.0, 1.0)
            errors, positions, velocities = satellite.sgp4_array(jd0 + days + carry, fractions)
            failed = np.flatnonzero(errors)
            if failed.size:
                i = failed[0]
                utc = start + timedelta(seconds=int(times[i]))
                raise ValueError(f"SGP4 failed for TLE #{index} at {_utc_text(utc)}: {SGP4_ERRORS[errors[i]]}")
            rotation = Rotation.from_quat(frames(times))
            r[left:stop] = rotation.apply(positions) * 1000.0
            v[left:stop] = rotation.apply(velocities) * 1000.0
        indices[first:last + 1] = index
        next_sample = last + 1
    if next_sample != duration + 1:
        raise ValueError("Nearest-TLE segments do not cover the full 1 Hz grid")
    return r, v, indices
