"""GRACE-FO 조사 설정, 창 목록, 기준 파일과 TRAIN 역산 결과."""

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from .gracefo_flight_archives import (
    extract_archives, inspect_archives, local_input_path, validate_field, validate_source,
)


V3_VERSIONS = {
    "chaosmagpy": "0.16", "astropy": "8.0.3", "astropy-iers-data": "0.2026.12.7.0.34.41",
    "pyerfa": "2.0.1.5", "scipy": "1.18.1", "pandas": "3.1.2", "numpy": "2.5.5",
}
VERSION_PROBE = (
    "from importlib.metadata import version, PackageNotFoundError\nimport json\nversions = {}\n"
    f"for name in {list(V3_VERSIONS)!r}:\n"
    "    try: versions[name] = version(name)\n"
    "    except PackageNotFoundError: versions[name] = None\n"
    "print(json.dumps(versions))"
)
REFERENCES = dict(attitude="SCA1B", orbit="GNI1B",
                  field="CHAOS-7.18 (핵 n ≤ 20, 정적 n ≤ 110, 외부장 RC)")
FIELD_HASHES = {
    "CHAOS-7.18.mat": "ee80f37eebd957f1426d709bc4ec17b31494f123b3488da7293d8cbc93cf119a",
    "RC_1997-2024_June24_v5.dat": "e611d78a6ead809710ecfc26efe4fceafe11ace5e1c9ed2adafded7a58c202cd",
    "eopc04.1962-now": "31bb7f67a30f629ad87562cb2b9c22b86e252767cbdda44e40c0afd39b6dccc7",
}
WRAP_SOURCE = "TRAIN·VAL 되감김 16건에서 이웃 각속도로 추정, 2026-12-09"
READ_RULES = {
    "imu_fraction": "IMU 마이크로초 1,000,000은 다음 초의 0으로 처리 (next_second)",
    "gyro_wrap": f"자이로 1번 11,514.155876°, 3번 11,501.774678°. {WRAP_SOURCE}",
    "gyro_fault": "자이로 시각 결함 비트 6·7 또는 튐 > 1 °/s 제외",
    "gyro_arrival": "L1B available, 네 자이로에서 마지막으로 도착한 시각",
    "late_arrival": "다음 그룹 맨 앞에서 길이가 0인 회전으로 늦은 도착을 보정",
    "attitude": "SCA1B 부호 연속 SLERP 및 구간 평균",
    "orbit": "GNI 위치·속도 3차 에르미트",
    "field": "자기장 정수 초 격자 3차 스플라인",
}
QUALITIES = ("a_one_camera", "b_two_cameras", "c_no_torquer_saturation", "old_kit_reference")
SATELLITES = {"C": "GF1", "D": "GF2"}


def _positive(value, label, *, integer=False):
    if isinstance(value, bool) or not isinstance(value, (str, float, int)):
        raise ValueError(f"{label}에 양수를 입력하세요.")
    try:
        if integer:
            if isinstance(value, float) and not value.is_integer():
                raise ValueError
            number = int(value)
        else:
            number = float(value)
        if number <= 0 or not math.isfinite(number):
            raise ValueError
    except (OverflowError, ValueError):
        kind = "양의 정수" if integer else "유한한 양수"
        raise ValueError(f"{label}에 {kind}를 입력하세요.") from None
    return number


def validate_arw(value):
    return _positive(value, "자이로 제조사 ARW")


def validate_survey(inputs, accepted_dates):
    length = _positive(inputs.get("window_seconds"), "창 길이", integer=True)
    history = _positive(inputs.get("history_seconds"), "창 앞 자이로 이력", integer=True)
    gap = _positive(inputs.get("max_gyro_gap_s"), "IMU 빈틈 상한")
    if inputs.get("quality") not in QUALITIES:
        raise ValueError("품질 기준을 선택하세요.")
    if type(inputs.get("same_time")) is not bool:
        raise ValueError("두 위성의 같은 시각 창 사용 여부를 선택하세요.")
    if inputs.get("placement") != "earliest":
        raise ValueError("창 배치를 선택하세요.")
    if inputs.get("test_saturation") not in ("keep", "drop"):
        raise ValueError("TEST 토커 포화 후보 창을 어떻게 처리할지 선택하세요.")
    dates = inputs.get("dates")
    if (not isinstance(dates, dict) or not dates or set(dates) != set(accepted_dates)
            or any(value not in ("TRAIN", "VALID", "TEST", "omit") for value in dates.values())):
        raise ValueError("확인을 통과한 날짜마다 TRAIN, VALID, TEST 또는 비움을 선택하세요.")
    blocks = {key: sorted(d for d, value in dates.items() if value == label)
              for key, label in (("TRAIN", "TRAIN"), ("VAL", "VALID"), ("TEST", "TEST"))}
    limits = dict(window_seconds=length, history_seconds=history, max_gyro_gap_s=gap,
                  wrap_candidate_deg=1000, wrap_width_deg={"1": 11514.155876, "3": 11501.774678},
                  wrap_width_source=WRAP_SOURCE, wrap_rate_tolerance_deg_s=0.01,
                  imu_fraction_overflow_policy="next_second", gyro_time_flag_bad=True,
                  mag_flag_must_be_zero=True, max_gyro_rate_deg_s=1, reference_gyro_rate_deg_s=0.2,
                  mag_saturation_candidate_mA=109.9, current_step_mA=10)
    return {"blocks": blocks, "limits": limits}


def coefficient_config(expected_train_pairs):
    if type(expected_train_pairs) is not int or expected_train_pairs <= 0:
        raise ValueError("계수 역산에 사용할 TRAIN 공통 창이 없습니다.")
    return dict(threads=4, survey_config_filename="survey_config.json",
                expected_train_pairs=expected_train_pairs, stolle_time_shift_s={"C": 0.95, "D": 0.73},
                shift_scan_s=dict(start=-2.0, stop=2.0, step=0.05), dip_lat_limit_deg=50.0,
                mag_sample_s=1.0, gyro_sample_s=0.125, gyro_one_second_s=1.0, allan_max_s=2048,
                gyro_bias_allan_factor=0.664, gyro_abs_quantile=0.99, gyro_signed_quantiles=[0.005, 0.995],
                moving_average_s=300,
                field=dict(core_nmax=20, static_nmax=110, grid_padding_s=3, validation_count=5000,
                           validation_seed=42170, interpolation_warn_nT=0.05, frame_max_position_m=100,
                           frame_max_direction_rad=0.00001, model_chunk_size=1024,
                           dipole_epoch_utc="2019-01-01", gps_epoch_tai="2000-01-01T12:00:19",
                           mjd2000_origin=51544.0))


def field_hashes(directory):
    hashes = {}
    for name in FIELD_HASHES:
        path = Path(directory) / name
        if not path.is_file():
            raise ValueError(f"기준 자기장 입력 폴더에 {name} 파일이 필요합니다.")
        with path.open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    if hashes != FIELD_HASHES:
        mismatched = ", ".join(name for name, value in hashes.items() if value != FIELD_HASHES[name])
        error = ValueError(f"기준 자기장 입력이 기록된 파일과 다릅니다. {mismatched}")
        error.hashes = hashes
        raise error
    return hashes


def _read_json(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def _write_list(path, rows):
    # 조사 도구의 save_result와 같은 JSON 형식과 줄 끝을 사용한다.
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(rows, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            temporary.replace(path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)
    return path


def select_windows(survey_dir, inputs):
    variant = inputs["quality"]
    if (variant not in QUALITIES or type(inputs.get("same_time")) is not bool
            or inputs.get("test_saturation") not in ("keep", "drop")):
        raise ValueError("구간 조사와 TEST 포화 후보 창 선택을 확인하세요.")
    base = Path(survey_dir) / f"windows_{variant}"
    keep = inputs["test_saturation"] == "keep"
    if inputs["same_time"]:
        both = base.with_name(base.name + "_both.json")
        if not both.is_file():
            raise ValueError("조사에서 만든 공통 창 목록을 찾지 못했습니다.")
        if keep:
            return dict.fromkeys(SATELLITES.values(), both)
        selected = [pair for pair in _read_json(both) if pair["split"] != "TEST"
                    or not any(pair[s]["quality"]["has_torquer_saturation"] for s in SATELLITES)]
        path = _write_list(base.with_name(base.name + "_both_filtered.json"), selected)
        return dict.fromkeys(SATELLITES.values(), path)
    by_sat = {name: [] for name in SATELLITES.values()}
    for record in _read_json(base.with_suffix(".json")):
        if not keep and record["split"] == "TEST" and record["quality"]["has_torquer_saturation"]:
            continue
        satellite = record["satellite"]
        pair = {key: record[key] for key in ("window_id", "split", "variant", "t0_gps", "t1_gps")}
        by_sat[SATELLITES[satellite]].append({**pair, satellite: record})
    suffix = "" if keep else "_filtered"
    return {name: _write_list(base.with_name(f"{base.name}_{name}{suffix}.json"), rows)
            for name, rows in by_sat.items()}


def survey_summary(survey_dir, inputs, windows):
    summary = _read_json(Path(survey_dir) / "summary.json")
    counts = {path: Counter(rec["split"] for rec in _read_json(path)) for path in set(windows.values())}
    variant = inputs["quality"]
    rows = []
    for split, report in summary["splits"].items():
        for code, satellite in SATELLITES.items():
            losses = report["satellites"][code]["variants"][variant]
            row = dict(split=split, satellite=satellite, window_count=counts[windows[satellite]][split],
                       candidate_count=losses["window_count"], same_time_count=report["both"][variant]["window_count"])
            if split != "TEST":
                row.update({key: losses[key] for key in ("used_seconds", "unused_true_seconds", "causes", "groups")})
            rows.append(row)
    return {"rows": rows, "warnings": summary["warnings"]}


def coefficient_table(coeff_dir):
    from srcs.sensors.profiles import GRACEFO_SATELLITES, GRACEFO_SENSOR_MODEL_PATH, load_sensor_config

    report = _read_json(Path(coeff_dir) / "coeff_result.json")
    if report["split"] != "TRAIN":
        raise ValueError("TRAIN에서 역산한 계수 결과가 필요합니다.")
    profiles = load_sensor_config(GRACEFO_SENSOR_MODEL_PATH)["profiles"]
    table = {}
    for code, satellite in SATELLITES.items():
        result = report["satellites"][code]
        model = result["mag"]["models"]["affine_torquer6"]
        rms = model["all"]["vector_rms_nT"]
        densities = result["gyro"]["white_noise_density"]
        estimates = {key: value["deg_per_sqrt_h"] for key, value in densities.items()}
        profile = profiles[next(key for key, value in GRACEFO_SATELLITES.items() if value == satellite)]
        mag, gyro = profile["mag"], profile["gyro"]
        table[satellite] = dict(
            offset_nT=model["o_nT"], matrix=model["A"], torquer_nT_per_mA=model["C_nT_per_mA"],
            vector_rms_nT=rms, mag_sigma_uT=rms / math.sqrt(3) / 1000,
            gyro_arw=estimates["native_sample_std_times_sqrt_mean_dt"], gyro_arw_estimates=estimates,
            profile=dict(offset_nT=[x * 1000 for x in mag["b0_uT"]], matrix=mag["matrix_A"],
                         torquer_nT_per_mA=[[x * 1000 for x in row] for row in mag["torquer_C_uT_per_mA"]],
                         mag_noise_uT=mag["noise_rms_uT"],
                         gyro_arw=gyro["noise_asd_deg_s_sqrt_hz"] * 60 / math.sqrt(2)))
    return table


def filter_noise(table, arw):
    from srcs.datasets.gracefo_import import GYRO_NOMINAL_HZ

    gyro = math.radians(validate_arw(arw) / 60 * math.sqrt(GYRO_NOMINAL_HZ))
    return {sat: dict(gyro_rad_s=gyro, mag_uT=table[sat]["vector_rms_nT"] / math.sqrt(3) / 1000,
                      gyro_source="제조사 ARW 입력", mag_source="TRAIN 보정 후 잔차")
            for sat in SATELLITES.values()}
