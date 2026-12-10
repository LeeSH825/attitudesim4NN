"""참값과 센서 측정값을 로컬에 저장하고, 선택한 데이터로 결과 ZIP을 만든다."""

from collections.abc import Callable
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np

from .attitude_preview import read_attitude_preview


def _preview(env):
    times = env["t_s"]
    rows = np.linspace(0, len(times) - 1, min(len(times), 241), dtype=np.intp)
    position = env["r_I_m"][rows]
    fixed = np.einsum("nij,nj->ni", env["C_EarthFixed_from_I"][rows], position)
    x, y, z = fixed.T
    return {
        "t_s": times[rows].tolist(),
        "radius_km": (np.linalg.norm(position, axis=1) / 1000).tolist(),
        "field_uT": np.linalg.norm(env["B_I_uT"][rows], axis=1).tolist(),
        "latitude_deg": np.rad2deg(np.arctan2(z, np.hypot(x, y))).tolist(),
        "longitude_deg": np.rad2deg(np.arctan2(y, x)).tolist(),
    }


def _save_attitude(path, attitude):
    """Save the model's actual knot/control clock, with bounded conversion buffers."""
    times = attitude.times
    with ZipFile(path, "x") as archive:
        with archive.open("t_s.npy", "w", force_zip64=True) as target:
            np.save(target, times, allow_pickle=False)
        for field, width in (("q_B_to_I_wxyz", 4), ("omega_B_rad_s", 3)):
            with archive.open(field + ".npy", "w", force_zip64=True) as target:
                header = {"descr": "<f8", "fortran_order": False, "shape": (len(times), width)}
                np.lib.format.write_array_header_1_0(target, header)
                previous_q = None
                for first in range(0, len(times), 32768):
                    batch = times[first:first + 32768]
                    if field == "q_B_to_I_wxyz":
                        values = attitude(batch).as_quat(scalar_first=True)
                        signs = np.ones(len(values), dtype=np.int8)
                        first_dot = values[0, 0] if previous_q is None else values[0] @ previous_q
                        signs[0] = -1 if first_dot < 0 else 1
                        signs[1:] = np.where(np.einsum("ij,ij->i", values[1:], values[:-1]) < 0, -1, 1)
                        values *= np.cumprod(signs, dtype=np.int8)[:, None]
                        previous_q = values[-1].copy()
                    else:
                        values = attitude(batch, 1)
                    target.write(np.ascontiguousarray(values, dtype="<f8").tobytes())
    return len(times)


def _archive_files(data, manifest_path, include_sensors):
    """ZIP에 넣을 파일을 모은다. 센서 출력이 제외되면 큰 센서 폴더도 순회하지 않는다."""
    files = [(manifest_path, "manifest.json")]
    for entry in sorted(data.iterdir()):
        if entry.name == "manifest.json" or (entry.name == "stage3" and not include_sensors):
            continue
        paths = sorted(entry.rglob("*")) if entry.is_dir() else [entry]
        files.extend((path, path.relative_to(data).as_posix()) for path in paths if path.is_file())
    return files


def _publish_output(source: Path, destination: Path) -> None:
    """Allow short-lived Windows locks to clear while the completed output is still staged."""
    if destination.exists():
        raise FileExistsError(f"결과 경로가 이미 존재합니다: {destination}")
    for delay in (0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 4.0):
        try:
            source.rename(destination)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33) or destination.exists():
                raise
            sleep(delay)
    source.rename(destination)


def run_job(directory: Path, cfg: dict, external_states: tuple[np.ndarray, np.ndarray] | None,
            report: Callable[[str, int], None]) -> dict:
    """Run once in a fresh directory. The server serializes native Basilisk work."""
    from srcs.api import environment_from_states, iter_truth_chunks, make_attitude, propagate_environment

    directory = Path(directory)
    # 센서 출력 선택은 궤도·자세의 물리적 입력과 분리한다. 웹의 전체 선택은 configuration.json에 남는다.
    cfg = cfg.copy()
    sensor_settings = cfg.pop("stage3", None)
    make_sensors = sensor_settings is not None and sensor_settings["enabled"]
    include_sensors = make_sensors and sensor_settings.get("include_in_zip", True)
    duration = int(cfg["duration_s"])
    report("environment", 3)
    # Failed calculations leave no partial scientific data or downloadable ZIP.
    with TemporaryDirectory(prefix=".creating-", dir=directory) as temporary:
        staging = Path(temporary)
        data = staging / "data"
        data.mkdir()
        environment_dir = data / "environment"
        if external_states is None:
            env = propagate_environment(cfg, output_dir=environment_dir)
        else:
            from srcs.environment.propagation import _run_config
            from srcs.recording.run_output import save_environment_run

            cfg = {key: value for key, value in cfg.items() if key not in ("tle_lines", "tle", "orbit", "cartesian")}
            cfg["orbit_source"] = "external_states"
            cfg = _run_config(cfg)
            env = environment_from_states(cfg, *external_states)
            save_environment_run(environment_dir, cfg, env)
        summary = {"duration_s": duration, "environment_samples": len(env["t_s"]), "preview": _preview(env)}

        report("attitude", 35)
        attitude = make_attitude(env, cfg)
        summary["attitude_samples"] = _save_attitude(data / "attitude.npz", attitude)
        telemetry = getattr(attitude, "telemetry", None)
        if telemetry is not None:
            np.savez(data / "wheels.npz", t_s=telemetry["t_s"], wheel_speed_rad_s=telemetry["wheel_speed_rad_s"],
                     wheel_torque_Nm=telemetry["wheel_torque_Nm"])

        report("truth", 55)
        truth_dir = data / "truth"
        truth_dir.mkdir()
        gyro_samples = mag_samples = chunks = 0
        progress = 55
        truth_end = 75 if make_sensors else 90
        for chunks, chunk in enumerate(iter_truth_chunks(attitude, env, cfg=cfg), start=1):
            np.savez(truth_dir / f"chunk-{chunks:05d}.npz", **chunk)
            gyro_samples += len(chunk["omega_true_BI_B"])
            mag_samples += len(chunk["t_mag_s"])
            next_progress = 55 + int((truth_end - 55) * chunk["t_gyro_edges_s"][-1] / duration)
            if next_progress != progress:
                report("truth", next_progress)
                progress = next_progress
            del chunk
        summary.update(gyro_samples=gyro_samples, mag_samples=mag_samples, truth_chunks=chunks)

        manifest = {
            "format_version": 1,
            "counts": {key: value for key, value in summary.items() if key != "preview"},
            "environment": {"data": "environment/environment.npz", "config_and_units": "environment/run.json"},
            "attitude": {"data": "attitude.npz", "t_s": "Mission seconds at attitude knots or control ticks",
                         "q_B_to_I_wxyz": "Scalar-first unit quaternion, body to J2000",
                         "omega_B_rad_s": "Instantaneous body angular rate in body axes [rad/s]"},
            "truth": {
                "files": "truth/chunk-{index:05d}.npz", "first_index": 1, "last_index": chunks,
                "t_gyro_edges_s": "Mission seconds; adjacent chunks share one quaternion edge",
                "q_true_wxyz": "Scalar-first unit quaternion, body to J2000, at each gyro edge",
                "omega_true_BI_B": "Interval-mean body angular rate in body axes [rad/s]",
                "t_mag_s": "Mission seconds in (chunk start, chunk end]",
                "mag_true_B_uT": "Body-frame magnetic field [uT]",
                "B_I_uT": "J2000 magnetic field [uT]",
                "r_I_m": "Geocentric J2000 position [m]",
                "mag_edge_indices_global": "Zero-based gyro edge indices since mission start",
            },
        }
        if hasattr(attitude, "attitude_repeat"):
            summary["attitude_repeat"] = manifest["attitude"]["repeat"] = attitude.attitude_repeat
        if hasattr(attitude, "station_access_intervals_s"):
            visibility = dict(cfg["attitude"]["station_visibility"])
            visibility["intervals_s"] = [[float(start), float(stop)] for start, stop in attitude.station_access_intervals_s]
            # Contacts shorter than min_contact_s keep the base target.
            visibility["skipped_intervals_s"] = [[float(start), float(stop)]
                                                 for start, stop in getattr(attitude, "station_skipped_intervals_s", ())]
            summary["station_visibility"] = manifest["attitude"]["station_visibility"] = visibility
        if external_states is not None:
            manifest["prescribed_states"] = {"file": "environment/environment.npz", "arrays": ["r_I_m", "v_I_m_s"]}
        if telemetry is not None:
            manifest["wheels"] = {"data": "wheels.npz", "t_s": "Mission seconds at control ticks",
                                  "wheel_torque_Nm": "Motor torques [N m]", "wheel_speed_rad_s": "Wheel speeds [rad/s]"}
        archive_manifest = data / "manifest.json"
        if make_sensors and not include_sensors:
            # ZIP에는 실제로 함께 전달하는 파일만 가리키는 목록을 넣는다.
            archive_manifest = staging / "manifest.json"
            archive_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        if make_sensors:
            # 센서 데이터셋에 이 목록의 SHA-256을 기록한다. 상대 경로를 먼저 확정하고 이후 목록을 다시 쓰지 않는다.
            manifest["stage3"] = {"manifest": "stage3/manifest.json"}
        (data / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        del attitude, env, telemetry  # 센서 데이터셋을 생성할 때는 저장된 환경과 참값 청크만 차례로 다시 읽는다.
        summary["attitude_preview"] = read_attitude_preview(data / "attitude.npz")

        if make_sensors:
            from srcs.datasets import write_stage2_dataset
            from .configuration import sensor_choices

            report("sensors", 76)
            selection = sensor_settings.get("sensors")
            sensor_profiles = None
            if selection is not None:
                # 같은 참값에서 센서마다 고른 프로파일을 모두 생성한다. 프로파일별 난수열은 서로 독립이다.
                sensor_profiles = {}
                for kind, choice in sensor_choices(selection):
                    sensor_profiles.setdefault(kind, []).append(choice["profile"])
            if "disturbances" in sensor_settings:
                from srcs.disturbances.dataset import write_stage2_dataset as write_disturbed
                dataset = write_disturbed(
                    data, data / "stage3", window_s=sensor_settings["window_s"], seed=sensor_settings["seed"],
                    noise_scale=sensor_settings["noise_scale"], profiles=sensor_settings["sensor_model"],
                    sensor_profiles=sensor_profiles, window_policy=sensor_settings.get("window_policy", "beacon"),
                    disturbances=sensor_settings["disturbances"], torquer_term=sensor_settings.get("torquer_term"),
                )
            else:
                dataset = write_stage2_dataset(
                    data, data / "stage3", window_s=sensor_settings["window_s"], seed=sensor_settings["seed"],
                    noise_scale=sensor_settings["noise_scale"], profiles=sensor_settings["sensor_model"],
                    sensor_profiles=sensor_profiles, window_policy=sensor_settings.get("window_policy", "beacon"),
                    torquer_term=sensor_settings.get("torquer_term"),
                )
            summary["stage3"] = {
                "window_s": dataset["window_s"], "saved_windows": len(dataset["records"]),
                "profiles": list(dataset["profile_sigmas"]),
            }
            if selection is not None:
                summary["stage3"]["sensors"] = selection
            if "disturbances" in dataset:
                details = dataset["disturbances"]
                summary["stage3"]["disturbances"] = {
                    key: details[key] for key in ("count", "by_kind", "windows", "init_window", "field_injection")
                    if key in details
                }
            del dataset
        report("archive", 91)
        files = _archive_files(data, archive_manifest, include_sensors)
        for name in ("request.json", "configuration.json"):
            file = directory / name
            if file.is_file():
                files.append((file, name))
        total_bytes = sum(file.stat().st_size for file, _ in files)
        packed = 0
        progress = 91
        archive_path = staging / "results.zip"
        with ZipFile(archive_path, "x", allowZip64=True) as archive:
            for file, name in files:
                archive.write(file, name, compress_type=ZIP_DEFLATED if file.suffix == ".json" else ZIP_STORED)
                packed += file.stat().st_size
                next_progress = 91 + int(8 * packed / total_bytes)
                if next_progress != progress:
                    report("archive", next_progress)
                    progress = next_progress
        summary["archive_bytes"] = archive_path.stat().st_size
        final_archive = directory / "results.zip"
        _publish_output(archive_path, final_archive)
        try:
            _publish_output(data, directory / "data")
        except OSError:
            # Downloads are exposed only after the job succeeds. Reclaim our ZIP with the staging tree.
            _publish_output(final_archive, archive_path)
            raise
    return summary
