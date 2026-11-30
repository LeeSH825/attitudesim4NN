"""Frozen inputs for the November 2026 BEE-1012 elevation verification report."""

from srcs.configs.orbit import BEE1012_TLE_PATH, PROJECT_ROOT
from srcs.configs.spacecraft import get_spacecraft_profile
from srcs.scenario.builder import scenario_config


def archived_scenario(utc, duration_s, selection):
    # A daily import may add or backfill historical TLEs; the published analysis
    # identifies these exact archived TLE lines and availability metadata by hash.
    return scenario_config(
        duration_s, epoch_utc_iso=utc, tle={"selection": selection, "path": BEE1012_TLE_PATH},
        spacecraft=get_spacecraft_profile("BEE1012", path=PROJECT_ROOT / "config/spacecraft.json"),
        dynamics={"earth_gravity": "j2", "third_bodies": [], "atmospheric_drag": None,
                  "solar_radiation_pressure": False},
        sampling={"integration_step_s": 1},
    )
