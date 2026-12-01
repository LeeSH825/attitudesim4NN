"""Overlay an elevation-selected station on a running attitude timeline."""

import numpy as np
from scipy.spatial.transform import Rotation

from .schedule import PointingSchedule
from .timed import _tolerance, merge_knots


def access_knots(knots, intervals, orbit_times, resets):
    """Resolve moving line-of-sight geometry even when a pass fits between two attitude knots."""
    extras = []
    reset_times = set(resets)
    for rise, setting in intervals:
        first, last = np.searchsorted(orbit_times, [rise, setting])
        extras.extend((rise, rise + (setting - rise) / 2, setting))
        extras.extend(orbit_times[first:last])
        if setting in reset_times:
            # Resolve the left-hand station frame immediately before the
            # discontinuous reset, using a distinguishable clock reading.
            offset = max(1e-6, 16 * np.spacing(max(1.0, abs(setting))))
            extras.append(setting - min(offset, (setting - rise) / 4))
    return merge_knots(knots, extras)


def long_contacts(intervals, start, stop, min_contact_s, final_visible):
    """Split contacts into those used for pointing and those shorter than min_contact_s.

    A contact that covers the whole run needs no slew and is always used. Skipping the
    last contact also drops its final-sample visibility.
    """
    used, skipped = [], []
    for rise, setting in intervals:
        whole = rise <= start and setting >= stop - _tolerance(stop) and final_visible
        (used if whole or setting - rise >= min_contact_s else skipped).append((rise, setting))
    if not used or used[-1] != intervals[-1]:
        final_visible = False
    return used, skipped, final_visible


def access_schedule(intervals, start, stop, slew_s, final_visible):
    """Fit entry/return slews inside each contact; a clipped endpoint needs no slew."""
    transitions = []
    for rise, setting in intervals:
        enter = rise > start
        leave = setting < stop - _tolerance(stop) or not final_visible
        if not enter and not leave:
            continue
        # Short contacts still reach the station frame between the two slews.
        ramp = min(slew_s, (setting - rise) / (int(enter) + int(leave)))
        if enter:
            transitions.append({"start_s": rise, "end_s": rise + ramp, "target": "station"})
        if leave:
            beginning = max(transitions[-1]["end_s"], setting - ramp) if enter else setting - ramp
            transitions.append({"start_s": beginning, "end_s": setting, "target": "base"})
    initial = "station" if intervals[0][0] == start else "base"
    return PointingSchedule({"initial_target": initial, "transitions": transitions})


def station_command_intervals(starts, targets, station, intervals, stop, final_visible):
    """A station wins during access; a command issued during the pass takes effect on exit."""
    rises, settings = np.asarray(intervals, dtype=float).T
    # Keep tracking across a clipped pass, but honor a loss of visibility
    # caused by a TLE reset at the very last sample.
    exits = settings[settings < stop - _tolerance(stop)] if final_visible else np.minimum(settings, stop)
    times = np.unique(np.concatenate((starts, rises, exits)))
    base = np.asarray(targets)[np.searchsorted(starts, times, side="right") - 1]
    active = (np.searchsorted(rises, times, side="right") >
              np.searchsorted(exits, times, side="right"))
    merged = np.where(active, station, base)
    changed = np.r_[True, merged[1:] != merged[:-1]]
    return times[changed], merged[changed].tolist()


def apply_station_frames(quats, geometry, station, schedule):
    """Adjust only contact knots, in-place, keeping one continuous attitude/rate spline."""
    phases = schedule.phase_ids(geometry.knots)
    cuts = np.r_[0, np.flatnonzero(np.diff(phases)) + 1, len(phases)]
    for first, last in zip(cuts[:-1], cuts[1:]):
        phase = phases[first]
        rows = slice(first, last)
        if phase % 2 == 0:
            if schedule.targets[phase // 2] == "station":
                quats[rows] = Rotation.from_matrix(geometry.frames(station, rows)).as_quat()
            continue
        base = Rotation.from_quat(quats[rows])
        destination = Rotation.from_matrix(geometry.frames(station, rows))
        weight = schedule.weights(geometry.knots[rows], target="station")
        # Lift the relative quaternion continuously along this slew. Switching to
        # the shortest arc independently at each sample can flip the turn by 2π
        # when the two moving target frames pass through 180° separation.
        relative = (base.inv() * destination).as_quat()
        signs = np.ones(len(relative))
        signs[0] = -1 if relative[0, 3] < 0 else 1
        signs[1:] = np.where(np.sum(relative[1:] * relative[:-1], axis=1) < 0, -1, 1)
        relative *= np.cumprod(signs)[:, None]
        vector = relative[:, :3]
        norm = np.linalg.norm(vector, axis=1)
        angle = 2 * np.arctan2(norm, relative[:, 3])
        scale = np.divide(angle * weight, norm, out=np.zeros_like(norm), where=norm > 0)
        quats[rows] = (base * Rotation.from_rotvec(vector * scale[:, None])).as_quat()
