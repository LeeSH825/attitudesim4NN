"""센서 생성 시점의 3축 가산 바이어스를 원본 시간창에 맞춰 읽는다."""

import numpy as np

from srcs.configs import stage3
from srcs.datasets.windows import profile_filename
from srcs.sensors.common import make_rng
from srcs.sensors.measurements import sensor_rngs
from srcs.sensors.processes import platform_field, slow_bias, sunlit, temperature_series
from srcs.sensors.profiles import SENSOR_MODEL_SCHEMA, resolve_sensor_profile
from srcs.sensors.response import additive_bias, gyro_clean, mag_clean
from .collections import verified_input_file
from .filter_data import saved_file
from .runs import read_json


def _sunlight(root, manifest, stop):
    prefix = "stage2-run-sha256:"
    parent = manifest.get("source_parent_id") or ""
    directory = root.parent / "environment"
    run, env = saved_file(directory / "run.json"), saved_file(directory / "environment.npz")
    if not parent.startswith(prefix) or not run.is_file() or not env.is_file():
        return None
    original = read_json(verified_input_file(run, parent[len(prefix):]))
    protocol = read_json(saved_file(root / "protocol.json"))
    with np.load(verified_input_file(env, original["environment_npz_sha256"]), allow_pickle=False) as z:
        flags = sunlit(z["r_I_m"][:stop+1], z["sun_I_m"][:stop+1],
                       earth_radius_m=protocol.get("earth_radius_m"))
    return flags if len(flags) == stop + 1 else None


def gyro_bias_truth(root, manifest, profile, window_id, *, raw, truth):
    return _bias_truth(root, manifest, profile, window_id, raw, truth, "gyro", "rad_s")


def mag_bias_truth(root, manifest, profile, window_id, *, raw, truth):
    return _bias_truth(root, manifest, profile, window_id, raw, truth, "mag", "uT")


def _bias_truth(root, manifest, profile, window_id, raw, truth, kind, unit):
    """원본 창을 검증한 뒤 호출한다. 구형 모델은 원시 측정까지 재현될 때만 참값을 반환한다."""
    if manifest.get("sensor_model") == "noise_only":
        return np.zeros_like(truth)
    path = root / "windows" / f"{window_id:04d}" / profile_filename(profile)
    with np.load(saved_file(path), allow_pickle=False) as z:
        key = f"{kind}_bias_true_{unit}"
        if key in z:
            bias = z[key]
            if bias.shape != truth.shape or not np.isfinite(bias).all():
                raise ValueError("저장된 바이어스 참값과 센서 표본이 일치하지 않습니다.")
            return bias

    settings_path = saved_file(root / "profiles.json")
    digest = manifest.get("source_profiles_sha256")
    if manifest.get("sensor_model") != SENSOR_MODEL_SCHEMA or not digest or not settings_path.is_file():
        return None
    settings = read_json(verified_input_file(settings_path, digest))
    sensor = settings["profiles"][profile]
    si = resolve_sensor_profile(sensor)
    window = next(w for w in manifest["records"] if w["id"] == window_id)
    start, stop = int(window["start_s"]), int(window["end_s"])
    if start != window["start_s"] or stop != window["end_s"] or not 0 <= start < stop:
        return None
    hz, remainder = divmod(len(raw), stop - start)
    if remainder or hz < 1 or (kind == "mag" and hz != 1):
        return None
    coeffs = si[kind]
    thermal = settings["temperature"]
    reference = settings["reference_C"]
    thermal_response = coeffs.get("use_temperature", True) and (np.any(coeffs["kb"]) or np.any(coeffs["ks"]))
    variable_temp = thermal_response and thermal["sunlit_C"] != thermal["eclipse_C"]
    solar_field = kind == "mag" and np.any(si["platform_sunlit_uT"])
    flags = None
    if variable_temp or solar_field:
        flags = _sunlight(root, manifest, stop)
        if flags is None:
            return None
    if variable_temp:
        previous = temperature_series(flags[:start+1], thermal, gyro_hz=1)[1][-1] if start else None
        gyro_temp, mag_temp = temperature_series(flags[start:], thermal, previous=previous, gyro_hz=hz)
        temperatures = gyro_temp if kind == "gyro" else mag_temp
    else:
        temperatures = np.full(len(raw), thermal["sunlit_C"] if thermal_response else reference)
    seed, rng_id = manifest["seed"], sensor["rng_id"]
    rng = make_rng(seed, rng_id, stage3.GYRO_BIAS_ID if kind == "gyro" else stage3.MAG_BIAS_ID)
    sd, tau = si[f"{kind}_slow_bias_sd_{unit}"], si[f"{kind}_slow_bias_tau_s"]
    previous = None
    # 느린 바이어스는 GUARD를 포함해 임무 전체에서 연속이다. 과거 표본은 한 창씩 버린다.
    for left in range(0, start, stop - start):
        n = min(stop - start, start - left) * hz
        previous = slow_bias(n, 1 / hz, sd, tau, rng, previous=previous)[-1].copy()
    slow = slow_bias(len(raw), 1 / hz, sd, tau, rng, previous=previous)
    gyro_rng, mag_rng = sensor_rngs(seed, rng_id, window_id)
    if kind == "gyro":
        predicted = gyro_clean(truth, temperatures, slow, si, reference_C=reference)
        white_rng = gyro_rng
    else:
        local_flags = flags[start:] if flags is not None else np.zeros(stop - start + 1, dtype=bool)
        platform = platform_field(np.arange(start + 1, stop + 1), local_flags, si, start_s=start)
        predicted = mag_clean(truth, temperatures, slow, platform, si, reference_C=reference)
        white_rng = mag_rng
    predicted += manifest["profile_sigmas"][profile][f"{kind}_{unit}"] * white_rng.standard_normal(raw.shape)
    if not np.allclose(predicted, raw, rtol=1e-12, atol=1e-14):
        return None
    return additive_bias(temperatures, slow, coeffs, reference)
