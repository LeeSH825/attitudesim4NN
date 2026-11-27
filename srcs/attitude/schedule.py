"""Mission-time phases and quintic weights for transitions between named pointing targets."""

from collections.abc import Mapping
from numbers import Real

import numpy as np

from .repetition import cycle_count, validate_cycle


def _time_s(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError("Transition times must be finite numbers in seconds")
    return float(value)


def _target_name(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("A pointing target must have a nonempty string name")
    return value


def transition_progress(t, start_s, end_s):
    """Quintic progress from 0 at start_s to 1 at end_s, constant outside the window."""
    t = np.asarray(t, dtype=np.float64)
    start = np.asarray(start_s, dtype=np.float64)
    end = np.asarray(end_s, dtype=np.float64)
    if not np.all(np.isfinite(start) & np.isfinite(end) & (end > start)) or not np.isfinite(t).all():
        raise ValueError("Quintic progress needs finite query times and positive-duration windows")
    u = (np.clip(t, start, end) - start) / (end - start)
    # Evaluate about the nearer endpoint to avoid overshooting 1 through cancellation.
    v = np.minimum(u, 1.0 - u)
    f = v**3 * (10.0 + v * (-15.0 + 6.0 * v))
    return np.where(u <= 0.5, f, 1.0 - f)


class PointingSchedule:
    """A sequence of holds and non-overlapping transitions to named targets."""

    def __init__(self, schedule):
        self.is_legacy = False
        self.is_repeated = False
        if isinstance(schedule, Mapping):
            unknown = schedule.keys() - {"initial_target", "transitions"}
            if unknown:
                raise ValueError(f"Unknown pointing schedule fields: {unknown}")
            self.initial_target = _target_name(schedule.get("initial_target", "sun"))
            transitions = schedule.get("transitions", ())
        else:
            self.initial_target = "sun"
            times = () if schedule is None else tuple(_time_s(x) for x in schedule)
            if times and (len(times) != 4 or times[0] <= 0 or not all(a < b for a, b in zip(times, times[1:]))):
                raise ValueError("A numeric schedule must be empty or have four times 0 < a < b < c < d")
            self.is_legacy = bool(times)
            transitions = (
                {"start_s": a, "end_s": b, "target": name}
                for a, b, name in zip(times[::2], times[1::2], ("earth", "sun"))
            )

        targets = [self.initial_target]
        boundaries = []
        for transition in transitions:
            if not isinstance(transition, Mapping) or transition.keys() != {"start_s", "end_s", "target"}:
                raise ValueError("Each transition needs start_s, end_s and target")
            start, end = _time_s(transition["start_s"]), _time_s(transition["end_s"])
            if start < 0 or end <= start or (boundaries and start < boundaries[-1]):
                raise ValueError("Transition windows must be ordered, non-overlapping and have positive duration")
            boundaries.extend((start, end))
            targets.append(_target_name(transition["target"]))
        self.targets = tuple(targets)
        self._boundaries = np.array(boundaries, dtype=np.float64)
        self._boundaries.setflags(write=False)
        self.starts = self._boundaries[::2]
        self.ends = self._boundaries[1::2]

    def repeated_over(self, start, stop, period):
        """Repeat only the transitions which start within this simulated interval."""
        validate_cycle(self, (), period)
        count = cycle_count(stop - start, period, len(self.starts), timed=True)
        offsets = start + np.arange(count) * period
        windows = (offsets[:, None] + self._boundaries).reshape(-1, 2)
        visible = np.searchsorted(windows[:, 0], stop, side="left")
        windows = windows[:visible]
        result = PointingSchedule({"initial_target": self.initial_target})
        result.is_repeated = True
        result._boundaries = windows.ravel()
        result._boundaries.setflags(write=False)
        result.starts, result.ends = result._boundaries[::2], result._boundaries[1::2]
        full, partial = divmod(len(windows), len(self.starts))
        result.targets = (self.initial_target,) + self.targets[1:] * full + self.targets[1:1 + partial]
        return result

    def phase_ids(self, t):
        """For i = phase//2, even phases hold targets[i] and odd phases slew to targets[i+1]."""
        t = np.asarray(t, dtype=np.float64)
        if not np.isfinite(t).all():
            raise ValueError("Schedule query times must be finite")
        return np.searchsorted(self._boundaries, t, side="right")

    def weights(self, t, target=None):
        """Return a target weight, defaulting to the first destination or zero for an empty schedule."""
        t = np.asarray(t, dtype=np.float64)
        phases = self.phase_ids(t.ravel())
        if target is None:
            target = self.targets[1] if len(self.targets) > 1 else None
        else:
            target = _target_name(target)
        matches = np.array([name == target for name in self.targets], dtype=np.float64)
        index = phases // 2
        result = matches[index]
        moving = phases % 2 == 1
        if np.any(moving):
            i = index[moving]
            f = transition_progress(t.ravel()[moving], self.starts[i], self.ends[i])
            result[moving] += f * (matches[i + 1] - matches[i])
        return result.reshape(t.shape)[()]


def schedule_weight(t, schedule, *, target=None):
    """Return a target weight. A four-time Sun→Earth→Sun schedule defaults to the Earth weight."""
    return PointingSchedule(schedule).weights(t, target)


def phase_ids(t, schedule):
    """Return the phase containing each time, assigning each boundary to the phase on its right."""
    return PointingSchedule(schedule).phase_ids(t)
