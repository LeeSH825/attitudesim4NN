"""Kinematically prescribed transitions between moving body-to-inertial target frames."""

import numpy as np
from scipy.spatial.transform import Rotation, RotationSpline

from .schedule import transition_progress


def _tolerance(t):
    return 4 * np.spacing(np.maximum(1.0, np.abs(t)))


def refine_knots(knots, timeline):
    """Include exact transition boundaries and sample the interior of even short slews.

    Named transitions may start or end on the environment boundaries. A four-time
    Sun→Earth→Sun schedule includes an initial and a final Sun hold.
    """
    knots = np.asarray(knots, dtype=np.float64)
    if knots.ndim != 1 or len(knots) < 2 or not np.isfinite(knots).all() or np.any(np.diff(knots) <= 0):
        raise ValueError("Reference knots must be finite and strictly increasing")
    if not len(timeline.starts):
        return knots
    first, last = knots[0], knots[-1]
    if (timeline.starts[0] < first - _tolerance(first)
            or (not timeline.is_repeated and timeline.ends[-1] > last + _tolerance(last))):
        raise ValueError("All transition windows must lie within the simulated time span")
    if timeline.is_legacy and (timeline.starts[0] <= first + _tolerance(first)
                               or timeline.ends[-1] >= last - _tolerance(last)):
        raise ValueError("The four-time schedule needs a Sun hold before and after its two slews")

    extras = []
    for i, (start, end) in enumerate(zip(timeline.starts, timeline.ends)):
        if not timeline.is_repeated:
            start, end = np.clip([start, end], first, last)
        # A repeated template may end mid-slew. Keep its original interpolation
        # clock and include only knots belonging to the simulated interval.
        extras.extend((start, min(end, last)))
        lo = np.searchsorted(knots, start + _tolerance(start), side="right")
        hi = np.searchsorted(knots, end - _tolerance(end), side="left")
        if hi - lo < 47:
            # Resolve the quintic on short windows, including its flat ends.
            # A few samples of the neighbouring hold at the same local cadence
            # suppress cubic spline overshoot outside the commanded slew.
            local = np.linspace(start, end, 49)
            if np.any(np.diff(local) <= _tolerance(local[:-1])):
                raise ValueError("Transition is too short to resolve on the mission clock")
            extras.extend(local[(local > start) & (local < min(end, last))])
            offsets = (end - start) / 48 * np.arange(1, 5)
            before, after = start - offsets, end + offsets
            previous_end = timeline.ends[i - 1] if i else first
            next_start = timeline.starts[i + 1] if i + 1 < len(timeline.starts) else last
            extras.extend(before[before > previous_end])
            extras.extend(after[after < next_start])

    return merge_knots(knots, extras)


def merge_knots(knots, extras):
    """Keep exact endpoints and extra times, coalescing roundoff in the recorder clock."""
    first, last = knots[0], knots[-1]
    extras = np.unique(extras)
    if not len(extras):
        return knots
    extras = extras[np.r_[True, np.diff(extras) > _tolerance(extras[1:])]]
    extras = extras[(extras - first > np.maximum(_tolerance(first), _tolerance(extras)))
                    & (last - extras > np.maximum(_tolerance(last), _tolerance(extras)))]
    insertion = np.searchsorted(knots, extras)
    if np.all(knots[insertion] == extras):
        return knots
    keep = np.ones(len(knots), dtype=bool)
    for candidates in (insertion - 1, insertion):
        near = np.abs(knots[candidates] - extras) <= _tolerance(extras)
        keep[candidates[near]] = False
    return np.union1d(knots[keep], extras)


def _blended_quats(source, destination, progress):
    """Mix frames by a right-multiplied principal rotation in the source frame."""
    mixed = source.as_quat()
    active = (progress > 0) & (progress < 1)
    if np.any(active):
        left = source[active]
        relative = (left.inv() * destination[active]).as_rotvec()
        if np.any(np.pi - np.linalg.norm(relative, axis=1) < 1e-3):
            raise ValueError("Scheduled target separation is too close to π for a unique slew path")
        if np.any(np.linalg.norm(np.diff(relative, axis=0), axis=1) > 0.5):
            raise ValueError("Relative rotation vector jumps between neighbouring slew knots")
        mixed[active] = (left * Rotation.from_rotvec(progress[active, None] * relative)).as_quat()
    arrived = progress == 1
    if np.any(arrived):
        mixed[arrived] = destination[arrived].as_quat()
    return mixed


class SlewReference:
    """Time-tagged ideal orientation, angular velocity and angular acceleration."""

    def __init__(self, knots, geometry, timeline, station_override=None):
        unknown = set(timeline.targets) - geometry.names
        if unknown:
            raise ValueError(f"Unknown scheduled pointing targets {sorted(unknown)}")
        boundaries = np.column_stack((timeline.starts, timeline.ends)).ravel()
        cuts = np.r_[0, np.searchsorted(knots, boundaries, side="left"), len(knots)]
        quats = np.empty((len(knots), 4))
        for phase, (start, stop) in enumerate(zip(cuts[:-1], cuts[1:])):
            if start == stop:
                continue
            i = phase // 2
            rows = slice(start, stop)
            name = timeline.targets[i]
            source = Rotation.from_matrix(geometry.frames(name, rows))
            if phase % 2 == 0 or name == timeline.targets[i + 1]:
                quats[rows] = source.as_quat()
            else:
                progress = transition_progress(knots[rows], timeline.starts[i], timeline.ends[i])
                dest = Rotation.from_matrix(geometry.frames(timeline.targets[i + 1], rows))
                quats[rows] = _blended_quats(source, dest, progress)
        if station_override is not None:
            from .visibility_guidance import apply_station_frames
            apply_station_frames(quats, geometry, *station_override)
        self.spline = RotationSpline(knots, Rotation.from_quat(quats))
        self._geometry = geometry

    def initial_state(self):
        """Initial physical Sun tracking, including when the timed plan starts at a station."""
        frames = Rotation.from_matrix(self._geometry.frames("sun", slice(0, 2)))
        dt = self.spline.times[1] - self.spline.times[0]
        rate = (frames[0].inv() * frames[1]).as_rotvec() / dt
        return frames[0], rate, np.zeros(3)

    def __call__(self, t):
        t = np.asarray(t, dtype=np.float64)
        times = self.spline.times
        if t.ndim > 1 or not np.isfinite(t).all() or np.any((t < times[0]) | (t > times[-1])):
            raise ValueError("Reference times must lie within the simulated time span")
        return self.spline(t), self.spline(t, 1), self.spline(t, 2)
