"""Public TLE interface for loading elements and computing the initial state."""

from datetime import datetime

if __package__:
    from .scenario.tle import BEE1012_TLE_PATH, PROJECT_ROOT, TLE_CONFIG, read_first_tle, select_tle
    from .scenario.tle import tle_initial_state as _initial_state
else:
    from scenario.tle import BEE1012_TLE_PATH, PROJECT_ROOT, TLE_CONFIG, read_first_tle, select_tle
    from scenario.tle import tle_initial_state as _initial_state

__all__ = ["BEE1012_TLE_PATH", "PROJECT_ROOT", "TLE_CONFIG", "read_first_tle", "select_tle", "tle_initial_state"]


def tle_initial_state(line1, line2, start_utc: datetime):
    """Return geocentric J2000 position [m] and velocity [m/s] at the requested UTC."""
    return _initial_state(line1, line2, start_utc)
