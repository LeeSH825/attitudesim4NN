"""GRACE-FO 일별 자료에서 위성별 실측 창과 추출 근거를 저장한다."""
import argparse
from collections import Counter
from datetime import timedelta
from importlib.metadata import version
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

if __name__ == "__main__" and not (sys.flags.isolated and sys.dont_write_bytecode):
    raise SystemExit("원본 추출은 격리 옵션 -I -B로 실행하세요")

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation

if __package__:
    from .field_model import FieldModel, FieldValidation, sha256
    from .native import DailyTables, US, gps_day, gyro_intervals, nominal_start, sca_reference, unit
else:
    # -I는 스크립트 폴더도 제외한다. 검토한 저장소 모듈 두 개만 이 경로에서 가져온다.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from field_model import FieldModel, FieldValidation, sha256
    from native import DailyTables, US, gps_day, gyro_intervals, nominal_start, sca_reference, unit


def json_read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def json_write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def day_list(left, right, allowed):
    start, end = gps_day(left), gps_day(right)
    return [s for i in range((end - start).days + 1)
            if (s := (start + timedelta(days=i)).isoformat()) in allowed]


def interval_summary(x):
    return dict(min_s=float(x.min()), max_s=float(x.max()), mean_s=float(x.mean()))


def one_window(pair, sat, tables, geometry, survey, model):
    rec = pair[sat]
    t0, t1, history = pair["t0_gps"], pair["t1_gps"], rec["history_start_gps"]
    split = pair["split"]
    development = split in ("TRAIN", "VAL")
    limits = survey["limits"]
    if (rec["split"] != split or (rec["t0_gps"], rec["t1_gps"]) != (t0, t1)
            or t1 - t0 != limits["window_seconds"] or t0 - history != limits["history_seconds"]):
        raise ValueError("공통 창과 위성 창의 분할, 시작 또는 길이가 다릅니다")
    allowed = survey["blocks"][split]
    hashes = {}

    def rows(product, satellite, left, right):
        days = set(day_list(left, right, allowed))
        if product != "GNV1B":
            field = product if satellite == sat else "partner_GNI1B_at_t0"
            for name in rec["files"][field]:
                match = re.fullmatch(fr"{product}_(\d{{4}}-\d{{2}}-\d{{2}})_{satellite}_04\.txt", name)
                if not match or match[1] not in allowed:
                    raise ValueError("창 목록의 원본 파일명이나 분할 날짜가 올바르지 않습니다")
                days.add(match[1])
        return tables.window(product, satellite, sorted(days), left * US, right * US, hashes, development)

    imu = rows("IMU1B", sat, history - 1, t1 + 1)
    start, end, arrival, raw = gyro_intervals(imu, history * US, t0 * US, t1 * US,
                                               geometry["H"], geometry["R"], limits, verify_wrap=development)
    mag = rows("MAG1B", sat, t0, t1)
    keep = (mag["t"] > t0 * US) & mag["new"]
    mag_us, observed = mag["t"][keep], mag["b"][keep]
    if (len(mag_us) != t1 - t0 or np.any(np.abs(np.diff(mag_us) - US) > 1000)
            or np.any(mag["flag"][keep] != 0)):
        raise ValueError("자력계 새 관측의 개수, 간격 또는 품질 비트가 올바르지 않습니다")
    sca = rows("SCA1B", sat, history, t1)
    camera = sca["camera"]
    usable = ((camera >= 1) & (camera <= 7)) | ((camera >= 17) & (camera <= 23))
    if not usable.all() or np.any(sca["flag"] & 2):
        raise ValueError("자세 기준에 별 카메라 관측이 없는 구간 또는 IMU 보간이 있습니다")
    query = np.r_[t0 * US, mag_us]
    q, rotations, true_rate = sca_reference(sca["t"], sca["q"], start, end, query)
    gni = rows("GNI1B", sat, t0, t1)
    gni_grid = np.arange(t0, t1 + 1)
    if not np.array_equal(gni["t"], gni_grid * US) or np.any(gni["flag"] & 127):
        raise ValueError("관성 위치에 빈틈 또는 품질 결함이 있습니다")
    other = rows("GNI1B", "D" if sat == "C" else "C", t0, t0)
    if not np.array_equal(other["t"], [t0 * US]) or other["flag"][0] & 127:
        raise ValueError("공칭 시작 자세를 구할 상대 위성 위치가 없습니다")
    q_nom = nominal_start(gni["pos"][0], other["pos"][0])
    mag_t = (mag_us - t0 * US) / US
    r_m = CubicHermiteSpline(gni_grid - t0, gni["pos"], gni["vel"], axis=0)(mag_t)
    pad = model.cfg["grid_padding_s"]
    grid = np.arange(t0 - pad, t1 + pad + 1)
    gnv = rows("GNV1B", sat, int(grid[0]), int(grid[-1]))
    if not np.array_equal(gnv["t"], grid * US) or np.any(gnv["flag"] != 0):
        raise ValueError("지구 고정 위치 격자에 빈틈 또는 품질 결함이 있습니다")
    mag_gps = mag_us / US
    field = model.interpolate(grid, gnv["pos"], mag_gps, gni_grid if development else None, gni["pos"])
    arrays = dict(gyro_start_s=(start - t0 * US) / US, gyro_t_s=(end - t0 * US) / US,
                  gyro_arrival_s=(arrival - t0 * US) / US, gyro_raw_rad_s=raw,
                  mag_t_s=mag_t, mag_raw_uT=observed, mag_torquer_current_mA=mag["current"][keep],
                  q_true_wxyz=q, gyro_true_rad_s=true_rate,
                  mag_true_B_uT=rotations[1:].apply(field, inverse=True), B_I_uT=field, r_I_m=r_m,
                  q_nominal_start_wxyz=q_nom)
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("완성한 창의 배열에 유한하지 않은 값이 있습니다")
    if (end[-1] < mag_us[-1] or np.any(np.diff(arrival) < 0) or np.any(arrival < end)):
        raise ValueError("자이로 구간이나 도착 시각이 관측 시각을 덮지 않습니다")
    metrics = None
    if development:
        current = sca["t"] >= t0 * US
        if not np.array_equal(sca["t"][current], gni["t"]):
            raise ValueError("천저 방향을 비교할 위치와 자세의 시각이 다릅니다")
        measured = Rotation.from_quat(sca["q"][current][:, [1, 2, 3, 0]])
        dot = np.einsum("ij,ij->i", measured.as_matrix()[:, :, 2], unit(-gni["pos"]))
        diff = measured[0].inv() * Rotation.from_quat(q_nom[[1, 2, 3, 0]])
        metrics = dict(body_z_nadir_dot_min=float(dot.min()), gyro_interval=interval_summary((end-start)/US),
                       arrival_delay=interval_summary((arrival-end)/US), q0_sca_error_deg=float(diff.magnitude()*180/np.pi),
                       q0_list_max_abs_diff=float(np.abs(q_nom - rec["metrics"]["q_nom_wxyz"]).max()))
    validation = (mag_gps, grid, gnv["pos"], field) if development else None
    return arrays, hashes, metrics, validation


def extract(args):
    pairs = sorted(json_read(args.windows), key=lambda p: p["t0_gps"])
    if len({p["t0_gps"] for p in pairs}) != len(pairs):
        raise ValueError("창 목록에 같은 시작 시각이 두 번 있습니다")
    survey, kit, cfg = json_read(args.survey), json_read(args.geometry), json_read(args.coefficients)["field"]
    selected = [(i, p) for i, p in enumerate(pairs, 1) if args.train_windows is None or p["split"] == "TRAIN"]
    if args.train_windows is not None:
        if args.train_windows < 1:
            raise ValueError("확인할 TRAIN 창 수는 양수여야 합니다")
        selected = selected[:args.train_windows]
    if not selected:
        raise ValueError("추출할 창이 없습니다")
    if args.output.exists():
        raise ValueError("추출 결과를 둘 새 폴더를 지정하세요")
    if any(args.output.resolve().is_relative_to(p.resolve()) for p in (args.source, args.gnv, args.field_inputs)):
        raise ValueError("원본 자료 폴더 밖에 추출 결과를 저장하세요")
    scripts = {p.name: sha256(p) for p in (Path(__file__), Path(__file__).with_name("native.py"),
                                            Path(__file__).with_name("field_model.py"))}
    model = FieldModel(args.field_inputs, cfg)
    config_hashes = {p.name: sha256(p) for p in [args.geometry, args.survey, args.coefficients, args.windows]}
    packages = {k: version(k) for k in ("chaosmagpy", "astropy", "astropy-iers-data", "pyerfa", "scipy", "pandas", "numpy")}
    common = dict(window_list_sha256=config_hashes[args.windows.name], script_sha256=scripts, packages=packages,
                  rules=dict(gyro="자이로 4 격자와 네 축의 마지막 보간 원본 시각",
                             mag="일별 첫 행 제외, .598초 새 관측", torquer="MAG1B 새 관측 행의 1A·2A·3A·1B·2B·3B 전류(mA)",
                             attitude="부호 연속 SLERP와 구간 평균",
                             orbit="GNI 위치·속도 3차 에르미트", field="정수 초 격자 3차 스플라인"),
                  field_model=dict(name="CHAOS-7.18 + RC", core_nmax=cfg["core_nmax"], static_nmax=cfg["static_nmax"],
                                   input_sha256=model.hashes, spectra_sha256=model.spectra))
    summary = dict(rejected=[], windows={}, interpolation={})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        dest = Path(temp) / "extraction"
        for sat, name in (("C", "GF1"), ("D", "GF2")):
            if getattr(args, "satellite", None) not in (None, sat):
                continue
            directory = dest / name
            directory.mkdir(parents=True)
            tables = DailyTables(args.source, args.gnv)
            samples = {split: FieldValidation(cfg, sat) for split in ("TRAIN", "VAL")}
            counts = Counter()
            for i, pair in selected:
                split = pair["split"]
                try:
                    values, inputs, metrics, validation = one_window(pair, sat, tables, kit[sat], survey, model)
                except (ValueError, OSError, KeyError, IndexError) as error:
                    reason = str(error)
                    if isinstance(error, OSError):
                        reason = "원본 파일을 열거나 읽을 수 없습니다"
                    elif not any("가" <= c <= "힣" for c in reason):
                        reason = "원본의 형식, 열 또는 보간 범위를 확인하세요"
                    summary["rejected"].append(dict(id=i, split=split, satellite=name, reason=reason))
                    continue
                target = directory / f"{i:04d}.npz"
                np.savez_compressed(target, **values)
                rec = dict(common, satellite=name, id=i, split=split, window_name=pair["window_id"],
                           satellite_window_name=pair[sat]["window_id"], t0_gps=pair["t0_gps"],
                           t0_utc=pair[sat]["t0_utc"], start_s=pair["t0_gps"], end_s=pair["t1_gps"],
                           input_sha256={**config_hashes, **inputs, **model.hashes}, npz_sha256=sha256(target))
                if validation is not None:
                    samples[split].add(*validation)
                    rec["checks"] = metrics
                json_write(target.with_suffix(".json"), rec)
                counts[split] += 1
            summary["windows"][name] = counts
            summary["interpolation"][name] = {}
            for split, sample in samples.items():
                if sample.count:
                    result = sample.compare(model)
                    result["exceeds_warning"] = result["max_norm_nT"] > cfg["interpolation_warn_nT"]
                    summary["interpolation"][name][split] = result
        json_write(dest / "extraction.json", {**common, **summary})
        dest.rename(args.output)
    return bool(summary["rejected"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, help_text in (("windows", "창 목록"), ("source", "일별 L1B 폴더"), ("gnv", "일별 GNV 폴더"),
                            ("geometry", "자이로 기하 설정"), ("survey", "구간 조사 설정"),
                            ("field-inputs", "자기장 모형과 RC, EOP 폴더"), ("coefficients", "자기장 계산 설정"),
                            ("output", "새 추출 폴더")):
        parser.add_argument("--" + name, type=Path, required=True, help=help_text)
    parser.add_argument("--train-windows", type=int, help="시간순으로 앞에서부터 추출할 TRAIN 창 수")
    parser.add_argument("--satellite", choices=("C", "D"), help="위성별 창 목록에서 추출할 위성")
    args = parser.parse_args()
    if extract(args):
        parser.exit(1, "거절한 창이 있습니다. extraction.json에서 이유를 확인하세요.\n")


if __name__ == "__main__":
    main()
