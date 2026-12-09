"""검사한 GRACE-FO 추출 파일에서 위성 하나의 고정 분할 묶음을 발행한다."""

import argparse
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from .metadata import sha256_file, write_json, write_receipt
from .writer import _publish

if "." in __package__:
    from ..filters.mekf import sensor_variances
    from ..sensors.timing import window_timing
else:
    from filters.mekf import sensor_variances
    from sensors.timing import window_timing


PROFILE_KEYS = ("gyro_start_s", "gyro_t_s", "gyro_arrival_s", "gyro_raw_rad_s", "mag_t_s", "mag_raw_uT")
TRUTH_KEYS = ("q_true_wxyz", "gyro_true_rad_s", "mag_true_B_uT")
FIELD_KEYS = ("B_I_uT", "r_I_m", "q_nominal_start_wxyz", "mag_torquer_current_mA")
ROW_KEYS = ("id", "split", "window_name", "satellite_window_name", "t0_gps", "t0_utc", "start_s", "end_s")
SPLIT_KEYS = {"TRAIN": "train", "VAL": "valid", "TEST": "test"}
GYRO_NOMINAL_HZ = 8
GYRO_HISTORY_S = 64


class _TestPreparationError(ValueError):
    """TEST 준비 작업이 공개할 수 있는 창 번호·항목 이름만 보관한다."""


@contextmanager
def preparation_item(row, label):
    if row["split"] != "TEST":
        yield
        return
    try:
        yield
    except _TestPreparationError:
        raise
    except Exception:
        pass
    else:
        return
    raise _TestPreparationError(f"TEST 창 {row['id']}의 {label} 항목을 확인하세요.") from None


def _sigmas(noise):
    if noise is None:
        return {"gyro_rad_s": None, "mag_uT": None, "status": "미정"}
    if (not isinstance(noise, dict) or set(noise) != {"gyro_rad_s", "mag_uT", "gyro_source", "mag_source"}
            or any(type(noise[key]) not in (int, float) for key in ("gyro_rad_s", "mag_uT"))
            or any(not isinstance(noise[key], str) or not noise[key].strip() for key in ("gyro_source", "mag_source"))):
        raise ValueError("필터 잡음 파일에는 자이로와 자력계 각각의 표본 표준편차와 출처 문구가 필요합니다.")
    sensor_variances(noise)
    return noise.copy()


def _source_records(source, satellite):
    if satellite not in ("GF1", "GF2"):
        raise ValueError("위성은 GF1 또는 GF2를 지정하세요.")
    entries = []
    records = (p for p in (Path(source) / satellite).glob("*.json") if re.fullmatch(r"[0-9]{4,}", p.stem))
    for path in sorted(records, key=lambda p: int(p.stem)):
        payload = path.read_bytes()
        doc = json.loads(payload)
        if (doc.get("satellite") != satellite or type(doc.get("id")) is not int
                or doc["id"] < 1 or path.stem != f"{doc['id']:04d}"
                or doc.get("split") not in SPLIT_KEYS or any(key not in doc for key in ROW_KEYS)
                or type(doc.get("start_s")) not in (int, float) or type(doc.get("end_s")) not in (int, float)
                or not np.isfinite(doc["end_s"] - doc["start_s"])
                or doc["start_s"] != doc["t0_gps"] or doc["end_s"] <= doc["start_s"]
                or any(not re.fullmatch("[0-9a-f]{64}", str(doc.get(key)))
                       for key in ("window_list_sha256", "npz_sha256"))
                or not isinstance(doc.get("field_model"), dict)):
            raise ValueError(f"추출 기록의 위성, 창 번호, 경계 또는 출처를 확인하세요. {path.name}")
        if entries:
            prev = entries[-1][0]
            if (doc["start_s"] < prev["end_s"] or doc["field_model"] != prev["field_model"]
                    or doc["window_list_sha256"] != prev["window_list_sha256"]
                    or doc["end_s"] - doc["start_s"] != prev["end_s"] - prev["start_s"]):
                raise ValueError("창 순서, 창 길이, 원본 창 목록과 자기장 설정이 서로 맞아야 합니다.")
        entries.append((doc, path.with_suffix(".npz"), sha256(payload).hexdigest()))
    if not entries:
        raise ValueError("이 위성의 추출 기록을 찾지 못했습니다.")
    return entries


def check_window_arrays(arrays, width, window_id):
    """실측에서 물려받는 시각·기준 배열과 저장할 센서 관측의 v2 형식을 검사한다."""
    ng = len(arrays["gyro_t_s"])
    nm = len(arrays["mag_t_s"])
    if nm != width:
        raise ValueError("실측 창 길이와 1 Hz 자력계 표본 수가 다릅니다.")
    shapes = {"gyro_start_s": (ng,), "gyro_t_s": (ng,), "gyro_arrival_s": (ng,),
              "gyro_raw_rad_s": (ng, 3), "mag_t_s": (nm,), "mag_raw_uT": (nm, 3),
              "q_true_wxyz": (nm + 1, 4), "gyro_true_rad_s": (ng, 3), "mag_true_B_uT": (nm, 3),
              "B_I_uT": (nm, 3), "r_I_m": (nm, 3), "q_nominal_start_wxyz": (4,),
              "mag_torquer_current_mA": (nm, 6)}
    for key, shape in shapes.items():
        array = arrays[key]
        if array.dtype != np.float64 or array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"창 {window_id}의 {key} 배열 형식을 확인하세요.")
    window_timing(arrays, GYRO_NOMINAL_HZ, width)
    return ng


def _save_window(root, entry, profile, width, epoch_gps):
    doc, path, digest = entry
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != doc["npz_sha256"]:
        raise ValueError(f"추출 창 {doc['id']}의 배열 SHA-256이 기록과 다릅니다.")
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        keys = PROFILE_KEYS + TRUTH_KEYS + FIELD_KEYS
        if not set(keys).issubset(archive.files):
            raise ValueError(f"추출 창 {doc['id']}에 필요한 배열이 없습니다.")
        arrays = {key: archive[key] for key in keys}
    ng = check_window_arrays(arrays, width, doc["id"])
    folder = root / "windows" / f"{doc['id']:04d}"
    folder.mkdir()
    np.savez_compressed(folder / f"{profile}.npz", **{key: arrays[key] for key in PROFILE_KEYS})
    np.savez_compressed(folder / "truth.npz", **{key: arrays[key] for key in TRUTH_KEYS})
    np.savez_compressed(folder / "field_reference.npz", time_s=arrays["mag_t_s"],
                        **{key: arrays[key] for key in FIELD_KEYS})
    row = {key: doc[key] for key in ROW_KEYS}
    # 묶음 시각에 epoch_utc를 더하면 원래 UTC가 된다. 절대 GPS 시각은 t0_gps에 보관한다.
    row["start_s"] -= epoch_gps
    row["end_s"] -= epoch_gps
    return write_receipt(root, dict(row, gyro_samples=ng, extraction_record_sha256=digest), [profile])


def _write_bundle(entries, destination, satellite, noise):
    sigmas = _sigmas(noise)
    first = entries[0][0]
    extraction = (entries[0][1].parent.parent / "extraction.json").read_bytes()
    report = json.loads(extraction)
    if any(doc["window_list_sha256"] != report.get("window_list_sha256") for doc, _, _ in entries):
        raise ValueError("검토한 창 목록의 SHA-256이 창별 기록과 전체 추출 기록에서 다릅니다.")
    if (any(row["satellite"] == satellite for row in report["rejected"])
            or report["windows"].get(satellite) != Counter(doc["split"] for doc, _, _ in entries)
            or any(doc[key] != report[key] for doc, _, _ in entries
                   for key in ("field_model", "script_sha256", "packages", "rules"))):
        raise ValueError("위성별 창 기록과 전체 추출 기록이 일치하고 거절된 창이 없어야 합니다.")
    dest = Path(destination).absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("실측 묶음을 쓸 새 폴더를 지정하세요.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    width = first["end_s"] - first["start_s"]
    duration = entries[-1][0]["end_s"] - first["start_s"]
    profile = f"GRACE-FO-{satellite}"
    with TemporaryDirectory(prefix=".gracefo-", dir=dest.parent) as temporary:
        root = Path(temporary) / "dataset"
        (root / "windows").mkdir(parents=True)
        records = [_save_window(root, entry, profile, width, first["t0_gps"]) for entry in entries]
        rows = [{key: row[key] for key in ROW_KEYS} for row in records]
        splits = {name: [row["id"] for row in rows if row["split"] == split]
                  for split, name in SPLIT_KEYS.items()}
        parent = f"GRACE-FO:{satellite}:{first['window_list_sha256']}"
        lock = dict(schema="bee-profile-split-v1", **splits, guard=[], validation_selection_ids=splits["valid"],
                    records=rows, window_s=width, duration_s=duration, epoch_utc=first["t0_utc"],
                    physical_parent_id=parent, independent_parent_count=1)
        write_json(root / "split_lock.json", lock)
        channels = {"gyro": [profile], "mag": [profile]}
        protocol = dict(physical_parent_id=parent, duration_s=duration, window_s=width,
                        gyro_rate_hz=GYRO_NOMINAL_HZ, mag_rate_hz=1, sensor_profiles=channels,
                        validation_selection_ids=splits["valid"],
                        counts={key: len(lock[key]) for key in ("train", "valid", "test", "guard")})
        write_json(root / "protocol.json", protocol)
        manifest = dict(schema="bee-profile-data-v2", status="READY", data_kind="실측", satellite=satellite,
                        name=f"GRACE-FO 실측 {satellite} ({first['t0_utc'][:7]}, {width:,g} s)", window_s=width,
                        duration_s=duration, gyro_nominal_hz=GYRO_NOMINAL_HZ, gyro_history_s=GYRO_HISTORY_S,
                        gyro_arrival="L1B available(자이로 4개 시각 중 마지막)", mag_time_shift="시각 이동 없음",
                        mag_torquer_current_mA=dict(channels=["1A", "2A", "3A", "1B", "2B", "3B"],
                                                    unit="mA", source="MAG1B 새 관측 행"),
                        reference=dict(label="기준(SCA1B)", q_true_wxyz="이웃 부호를 연결한 SLERP",
                                       gyro_true_rad_s="SLERP 자세의 구간 평균", mag_true_B_uT="R(q)ᵀ·B_I"),
                        field_model=first["field_model"], window_list_sha256=first["window_list_sha256"],
                        extraction_sha256=sha256(extraction).hexdigest(),
                        generator_files_sha256=report["script_sha256"], source_prepare=Path(__file__).name,
                        prepare_sha256=sha256_file(__file__),
                        extraction_records_sha256={str(row["id"]): row["extraction_record_sha256"] for row in records},
                        source_parent_id=parent, sensor_profiles=channels, profile_sigmas={profile: sigmas},
                        split_sha256=sha256_file(root / "split_lock.json"),
                        protocol_sha256=sha256_file(root / "protocol.json"), records=records)
        write_json(root / "manifest.json", manifest)
        _publish(root, dest)
    return manifest


def _check_reviewed_windows(entries, window_list, satellite):
    payload = Path(window_list).read_bytes()
    if sha256(payload).hexdigest() != entries[0][0]["window_list_sha256"]:
        raise ValueError("검토한 창 목록 파일의 SHA-256이 추출 기록과 다릅니다.")
    try:
        pairs = json.loads(payload)
        if not isinstance(pairs, list) or not all(isinstance(pair, dict) for pair in pairs):
            raise ValueError("검토한 창 목록에는 공통 창의 배열이 필요합니다.")
        ordered = sorted(pairs, key=lambda pair: pair["t0_gps"])
        if len(ordered) != len(entries):
            raise ValueError("검토한 창 목록과 추출 기록의 창 개수가 다릅니다.")
        satellite_key = "C" if satellite == "GF1" else "D"
        for number, (pair, (doc, _, _)) in enumerate(zip(ordered, entries), 1):
            member = pair[satellite_key]
            if any(member[key] != pair[key] for key in ("split", "t0_gps", "t1_gps")):
                raise ValueError(f"검토한 목록에서 {number}번 공통 창과 위성 창의 분할 또는 GPS 시각이 다릅니다.")
            expected = dict(id=number, split=pair["split"], window_name=pair["window_id"],
                            satellite_window_name=member["window_id"], t0_utc=member["t0_utc"],
                            t0_gps=pair["t0_gps"], start_s=pair["t0_gps"], end_s=pair["t1_gps"])
            if any(doc[key] != value for key, value in expected.items()):
                raise ValueError(f"추출 기록과 검토한 창 목록의 {number}번 창 번호·분할·이름 또는 시각이 다릅니다.")
    except (KeyError, TypeError, UnicodeDecodeError, json.JSONDecodeError):
        raise ValueError("검토한 창 목록의 JSON 형식과 위성별 분할·이름·시각 항목을 확인하세요.") from None


def import_gracefo(source, destination, satellite, *, window_list, filter_noise=None):
    """추출에 사용한 검토 목록과 같은 창을 빠짐없이 확인한 뒤 한 위성의 묶음을 발행한다."""
    entries = _source_records(source, satellite)
    _check_reviewed_windows(entries, window_list, satellite)
    return _write_bundle(entries, destination, satellite, filter_noise)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="위성별 추출 폴더의 상위 경로")
    parser.add_argument("destination", type=Path, help="완성된 묶음을 쓸 새 경로")
    parser.add_argument("--satellite", required=True, choices=("GF1", "GF2"), help="묶음에 넣을 위성")
    parser.add_argument("--window-list", type=Path, required=True, help="추출에 사용한 검토 완료 공통 창 목록 JSON")
    parser.add_argument("--filter-noise", type=Path, help="공칭 표본 표준편차와 출처를 담은 JSON 파일")
    args = parser.parse_args()
    try:
        noise = json.loads(args.filter_noise.read_bytes()) if args.filter_noise else None
        import_gracefo(args.source, args.destination, args.satellite, window_list=args.window_list, filter_noise=noise)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"가져오기를 마치지 못했습니다. {exc}\n")


if __name__ == "__main__":
    main()
