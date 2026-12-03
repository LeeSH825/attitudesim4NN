"""Save the orbit and environment data and the settings used to generate them."""

from datetime import date, datetime
from functools import partial
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path
from platform import python_version
from time import sleep

import numpy as np


def check_output_dir(output_dir):
    """Return a new or empty run directory path without creating it."""
    path = Path(output_dir).expanduser()
    if path.exists() or path.is_symlink():
        if not path.is_dir() or any(path.iterdir()):
            raise FileExistsError(f"Choose a new or empty run directory: {path}")
    return path


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, partial):
        return {"partial": value.func, "args": value.args, "kwargs": value.keywords}
    if callable(value):
        module = getattr(value, "__module__", type(value).__module__)
        name = getattr(value, "__qualname__", type(value).__qualname__)
        return {
            "python_callable": f"{module}.{name}",
            "replay_requires": "Original implementation and any external state or bound instance.",
        }
    raise TypeError(f"Cannot record a configuration value of type {type(value).__name__}")


def _unit(name):
    name = name.removeprefix("tle_reset_")
    if name.endswith("_I_m"):
        return "m"
    return {
        "t_s": "s",
        "v_I_m_s": "m/s",
        "C_EarthFixed_from_I": "1",
        "B_I_uT": "µT",
        "tle_record_index": "1",
    }.get(name)


def _publish_file(staged, destination):
    # Reserve the name exclusively even on systems where rename can overwrite.
    with destination.open("xb"):
        pass
    try:
        # On Windows another process (a real-time scanner, say) briefly holding either new file
        # makes the swap fail with WinError 5/32/33. Only those refusals wait, about 10 s in total.
        for delay in (0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 4.0):
            try:
                staged.replace(destination)
                return
            except PermissionError as exc:
                if getattr(exc, "winerror", None) not in (5, 32, 33):
                    raise
                sleep(delay)
        staged.replace(destination)
    except BaseException:
        destination.unlink()
        raise


def save_environment_run(output_dir, cfg, env):
    """Write environment.npz and run.json to a new or empty directory.

    cfg is the resolved configuration passed to the simulation, including the
    selected TLE lines when used. A complete run has a readable run.json.
    """
    folder = check_output_dir(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    staging = folder / ".writing"
    staging.mkdir()
    arrays = staging / "environment.npz"
    manifest = staging / "run.json"
    try:
        if any(entry != staging for entry in folder.iterdir()):
            raise FileExistsError(f"Run directory changed while saving: {folder}")
        metadata = {
            "format_version": 1,
            "config": cfg,
            "initial_state": {
                "epoch_utc_iso": cfg["epoch_utc_iso"],
                "r_I_m": env["r_I_m"][0],
                "v_I_m_s": env["v_I_m_s"][0],
            },
            "frames": {"inertial": "Earth-centered J2000", "earth_fixed": "IAU_EARTH"},
            "arrays": {
                name: {"shape": list(array.shape), "dtype": str(array.dtype), "unit": _unit(name)}
                for name, array in env.items()
            },
            "versions": {
                "python": python_version(), "Basilisk": version("bsk"),
                "numpy": np.__version__, "sgp4": version("sgp4"),
            },
        }
        if "tle_record_index" in env:
            integrates = cfg["tle"]["selection"] == "on_tle_arrival"
            metadata["orbit_propagation"] = {
                "model": "Basilisk with SGP4 state updates at TLE receipt" if integrates else "SGP4",
                "sample_interval_s": 1,
                "uses_basilisk_translation_dynamics": integrates,
                "tle_record_index": "Zero-based input catalog index at each 1 Hz environment timestamp",
            }
            if "tle_reset_t_s" in env:
                metadata["orbit_propagation"]["tle_reset_t_s"] = (
                    "Seconds after scenario start for each in-flight state update. "
                    "The other tle_reset arrays hold the post-update state and field at those times."
                )
        np.savez(arrays, **env)
        with arrays.open("rb") as stream:
            metadata["environment_npz_sha256"] = file_digest(stream, "sha256").hexdigest()
        with manifest.open("w", encoding="utf-8") as stream:
            json.dump(metadata, stream, default=_json_value, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")

        _publish_file(arrays, folder / arrays.name)
        try:
            _publish_file(manifest, folder / manifest.name)
        except BaseException:
            (folder / arrays.name).unlink()
            raise
    finally:
        arrays.unlink(missing_ok=True)
        manifest.unlink(missing_ok=True)
        staging.rmdir()
    return folder
