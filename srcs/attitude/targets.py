"""Moving target frames for Sun, nadir and named ground-station attitude commands."""

from collections.abc import Mapping
from numbers import Real

import numpy as np
from scipy.spatial.transform import Rotation, RotationSpline

from .ground_station import EarthOrientation, geodetic_position
from .pointing import pointing_frames

if "." in __package__:
    from ..configs.attitude import GROUND_STATION_CONFIG
else:
    from configs.attitude import GROUND_STATION_CONFIG


class TargetFrames:
    """Compute body-to-J2000 matrices on selected orbit knots for any configured target."""

    def __init__(self, knots, r, v, sun, *, sun_axis_B, roll_axis_B, earth_axis_B, earth_roll_axis_B,
                 env=None, ground_stations=None):
        self.knots = np.asarray(knots, dtype=np.float64)
        if (self.knots.ndim != 1 or len(self.knots) < 2 or not np.isfinite(self.knots).all()
                or np.any(np.diff(self.knots) <= 0)):
            raise ValueError("Reference knots must be at least two finite, strictly increasing times")
        self.r, self.v, self.sun = (np.asarray(vector, dtype=np.float64) for vector in (r, v, sun))
        if any(vector.shape != (len(self.knots), 3) for vector in (self.r, self.v, self.sun)):
            raise ValueError("r, v and sun must contain one three-vector per reference knot")
        self._axes = {"sun": (sun_axis_B, roll_axis_B), "earth": (earth_axis_B, earth_roll_axis_B)}
        self._env = env
        self._orientation = None
        self._sites = {}
        stations = {} if ground_stations is None else ground_stations
        if not isinstance(stations, Mapping):
            raise ValueError("ground_stations must map station names to geodetic station settings")
        for name, station in stations.items():
            if not isinstance(name, str) or not name.strip() or name in self._axes:
                raise ValueError("A ground-station name must be nonempty and distinct from 'sun' and 'earth'")
            if not isinstance(station, Mapping):
                raise ValueError(f"Station {name!r} needs a mapping with latitude_deg and longitude_deg")
            options = {**GROUND_STATION_CONFIG, **station}
            if not {"latitude_deg", "longitude_deg"} <= options.keys():
                raise ValueError(f"Station {name!r} needs latitude_deg and longitude_deg")
            unknown = options.keys() - {"axis_B", "roll_axis_B", "latitude_deg", "longitude_deg", "height_m"}
            if unknown:
                raise ValueError(f"Unknown ground-station settings for {name!r}: {sorted(unknown)}")
            self._axes[name] = (options.pop("axis_B"), options.pop("roll_axis_B"))
            self._sites[name] = geodetic_position(**options)
        self.names = frozenset(self._axes)

    def frames(self, target, rows=slice(None)):
        """Point the selected body axis along the spacecraft-to-target line of sight."""
        if not isinstance(target, str) or target not in self.names:
            raise ValueError(f"Unknown pointing target {target!r}. Choose from {sorted(self.names)}")
        if target == "sun":
            destination = self.sun[rows]
        elif target == "earth":
            destination = np.zeros(3)
        else:
            if self._orientation is None:
                self._orientation = EarthOrientation(self._env)
            destination = self._orientation.station_position_I(self._sites[target], self.knots[rows])
        primary, roll = self._axes[target]
        return pointing_frames(self.r[rows], self.v[rows], destination, sun_axis_B=primary, roll_axis_B=roll)


def _command_intervals(commands, start, stop, names, initial_target="sun"):
    starts = [start]
    targets = [initial_target]
    previous = None
    for command in commands:
        if not isinstance(command, Mapping) or "time_s" not in command:
            raise ValueError("Each attitude command must specify time_s and target")
        time = command["time_s"]
        if isinstance(time, (bool, np.bool_)) or not isinstance(time, Real) or not np.isfinite(time):
            raise ValueError("Each command time_s must be a finite number in seconds")
        if time < start or time > stop or (previous is not None and time <= previous):
            raise ValueError("Command times must increase strictly within the environment time span")
        previous = time
        target = command.get("target")
        if not isinstance(target, str) or target not in names:
            raise ValueError(f"Unknown command target {target!r}. Choose from {sorted(names)}")
        if time == start:
            targets[0] = target
        elif target != targets[-1]:
            starts.append(float(time))
            targets.append(target)
    return np.asarray(starts), targets


def _state(spline, t):
    return spline(t), spline(t, 1), spline(t, 2)


class _ScheduledReference:
    def __init__(self, starts, stop, splines, initial_tracking):
        self._starts = starts
        self._stop = stop
        self._splines = splines
        self._initial_tracking = initial_tracking

    def initial_state(self):
        """Physical tracking state before applying a command at the first timestamp."""
        return _state(self._initial_tracking, self._starts[0])

    def __call__(self, t):
        """Return body-to-J2000 rotation and reference-frame rate/acceleration in SI units."""
        t = np.asarray(t, dtype=np.float64)
        if t.ndim > 1 or not np.isfinite(t).all() or np.any((t < self._starts[0]) | (t > self._stop)):
            raise ValueError("Reference times must be a scalar or 1-D array inside the environment span")
        # A command changes the demanded attitude at its timestamp. The vehicle
        # orientation and wheel speeds remain states of the dynamics integrator.
        index = np.searchsorted(self._starts, t, side="right") - 1
        if t.ndim == 0:
            return _state(self._splines[index], t)
        if t.size and np.all(index == index[0]):
            return _state(self._splines[index[0]], t)
        quats = np.empty((len(t), 4))
        rates = np.empty((len(t), 3))
        accelerations = np.empty_like(rates)
        for segment in np.unique(index):
            select = index == segment
            rot, omega, alpha = _state(self._splines[segment], t[select])
            quats[select] = rot.as_quat()
            rates[select] = omega
            accelerations[select] = alpha
        return Rotation.from_quat(quats), rates, accelerations


def build_reference(knots, r, v, sun, commands, *, sun_axis_B, roll_axis_B, earth_axis_B, earth_roll_axis_B,
                    env=None, ground_stations=None, initial_target="sun", period_s=None, station_override=None):
    """Build independent target splines and switch between them at the commanded mission times.

    r, v and sun are sampled at knots in geocentric J2000 [m, m/s, m].
    The body initially tracks initial_target. Commands carry time_s and a target name
    ('sun', 'earth' or a ground station), and can change the reference at t=0. The
    returned callable accepts a scalar or vector of times. Both derivatives
    are expressed in the active reference body's axes.
    """
    catalog = TargetFrames(knots, r, v, sun, sun_axis_B=sun_axis_B, roll_axis_B=roll_axis_B,
                           earth_axis_B=earth_axis_B, earth_roll_axis_B=earth_roll_axis_B,
                           env=env, ground_stations=ground_stations)
    knots = catalog.knots
    if period_s is not None:
        from .repetition import repeat_commands, validate_cycle
        _command_intervals(commands, 0, period_s, catalog.names, initial_target)
        validate_cycle(None, commands, period_s)
        commands = repeat_commands(commands, initial_target, knots[0], knots[-1], period_s)
    starts, targets = _command_intervals(commands, knots[0], knots[-1], catalog.names, initial_target)
    access_windows = set()
    reset_times = set()
    if station_override is not None:
        from .visibility_guidance import station_command_intervals
        station, intervals, resets, final_visible = station_override
        starts, targets = station_command_intervals(starts, targets, station, intervals, knots[-1], final_visible)
        access_windows = {(station, rise, setting) for rise, setting in intervals}
        reset_times = set(resets)

    def target_spline(target, start, stop):
        # Include neighbouring knots so a switch between samples is evaluated
        # inside the orbit interpolation, with rates from the same target on both sides.
        first = max(0, np.searchsorted(knots, start, side="right") - 3)
        last = min(len(knots), np.searchsorted(knots, stop, side="left") + 3)
        if (target, start, stop) in access_windows:
            # The access boundaries and interior were sampled explicitly, so
            # the station spline only needs frames from inside the contact.
            tolerance = 4 * np.spacing(np.maximum(1.0, np.abs([start, stop])))
            first, last = np.searchsorted(knots, [start - tolerance[0], stop + tolerance[1]])
            if stop in reset_times and (stop < knots[-1] - tolerance[1] or not final_visible):
                # At a TLE reset the state at stop belongs to the new orbit.
                # Extend the old station reference to its left limit instead.
                last = np.searchsorted(knots, stop - tolerance[1])
        rows = slice(first, last)
        return RotationSpline(knots[rows], Rotation.from_matrix(catalog.frames(target, rows)))

    stops = [*starts[1:], knots[-1]]
    splines = [target_spline(target, start, stop) for target, start, stop in zip(targets, starts, stops)]
    initial_tracking = splines[0] if targets[0] == initial_target else target_spline(initial_target, knots[0], knots[0])
    return _ScheduledReference(starts, knots[-1], splines, initial_tracking)
