"""실측 준비 HTTP 경로를 실행하고 GF1·GF2 창의 바이트를 기존 묶음과 대조한다."""

import argparse
from contextlib import ExitStack, closing, contextmanager
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import sys
from threading import Thread
from time import monotonic, sleep


PROJECT = Path(__file__).resolve().parents[1]
API = "/api/gracefo-flight"
WINDOW_SHA256 = "ba279e9b83f5951562be3eb2dfa231fe6547999e4f156f7cd871c176ddff4e3b"


def isolated_state(path, inputs):
    scratch = PROJECT / ".tmp"
    state = path.absolute()
    if scratch.resolve() != scratch or state.resolve() != state or scratch not in state.parents:
        raise ValueError("상태 폴더는 이 작업 트리의 .tmp 아래 실제 경로로 지정하세요.")
    for source in inputs:
        source = source.resolve(strict=True)
        if source.is_relative_to(state) or state.is_relative_to(source):
            raise ValueError("상태 폴더와 입력 경로가 겹칩니다.")
    if state.exists() and (not state.is_dir() or any(state.iterdir())):
        raise ValueError("검증에는 새 상태 폴더 또는 비어 있는 상태 폴더가 필요합니다.")
    state.mkdir(parents=True, exist_ok=True)
    scratchpad = state / "temp"
    scratchpad.mkdir()
    for key in ("TEMP", "TMP", "TMPDIR", "MPLCONFIGDIR", "TORCH_HOME", "XDG_CACHE_HOME", "BSK_SUPPORT_DATA_CACHE"):
        os.environ[key] = str(scratchpad)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    for key in ("ORBIT_STUDIO_WORKER_LAYOUT", "ORBIT_STUDIO_CLUSTER_CACHE_DIR", "ORBIT_STUDIO_CLUSTER_KEY_DIR",
                "ORBIT_STUDIO_INSTALL_ROOT"):
        os.environ.pop(key, None)
    os.environ.update(ORBIT_STUDIO_STATE_DIR=str(state), ORBIT_STUDIO_CLUSTER_MODE="off",
                      PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    return state


@contextmanager
def application(state, port):
    from checks.stage0_runtime import LocalAPI
    from srcs.configs.paths import set_layout
    from stage2_web.runs import RunStore, own_storage
    from stage2_web.server import Handler, _AppServer
    from stage2_web.storage import StorageSettings

    class VerificationHandler(Handler):
        def log_request(self, *args):
            pass

    runtime = state / "runtime"
    with ExitStack() as stack:
        stack.enter_context(own_storage(runtime))
        storage = stack.enter_context(closing(StorageSettings(runtime)))
        layout = storage.start()
        set_layout(layout)
        store = stack.enter_context(closing(RunStore(runtime, layout=layout)))
        handler = partial(VerificationHandler, store=store, storage=storage)
        service = stack.enter_context(_AppServer(("127.0.0.1", port), handler))
        thread = Thread(target=service.serve_forever)
        thread.start()
        try:
            yield LocalAPI(service.server_port), layout
        finally:
            service.shutdown()
            thread.join()


def request(service, method, path, payload=None):
    code, response = service.request(method, path, payload)
    if not 200 <= code < 300:
        raise RuntimeError(f"HTTP {code} · {response.get('error', '요청 실패')}")
    return response


def run_stage(service, detail_path, stage, inputs, timings):
    started = monotonic()
    try:
        request(service, "POST", f"{detail_path}/{stage}", inputs)
        while True:
            current = request(service, "GET", detail_path)["stages"][stage]
            if current["status"] == "completed":
                return current["result"]
            if current["status"] not in ("queued", "running"):
                raise RuntimeError(f"{stage} · {current['status']} · {current.get('message', '')}")
            sleep(2)
    finally:
        timings[stage] = round(monotonic() - started, 3)


def recommended_dates(inspection):
    accepted = {r["date"] for r in inspection["dates"] if r["accepted"]}
    dates = {date: "omit" for date in sorted(accepted)}
    for split, days in (("TRAIN", range(1, 9)), ("VALID", range(10, 13)), ("TEST", range(14, 18))):
        for day in days:
            date = f"2019-01-{day:02}"
            if date not in dates:
                raise ValueError(f"추천 분할의 {date} 압축 파일이 확인을 통과해야 합니다.")
            dates[date] = split
    return dates


def compare_npz(expected, actual):
    import numpy as np

    with np.load(expected, allow_pickle=False) as reference, np.load(actual, allow_pickle=False) as result:
        if set(reference.files) != set(result.files) or len(reference.files) != len(result.files):
            raise ValueError(f"{actual.name} 배열 키가 다릅니다.")
        for key in reference.files:
            left, right = reference[key], result[key]
            if (left.dtype != right.dtype or left.shape != right.shape
                    or left.flags.f_contiguous != right.flags.f_contiguous
                    or left.tobytes(order="A") != right.tobytes(order="A")):
                raise ValueError(f"{actual.parent.name}/{actual.name}의 {key} 배열 형식·크기·바이트가 다릅니다.")
        return len(reference.files)


def compare_dataset(reference, result, satellite):
    for file in ("split_lock.json", "protocol.json"):
        if (reference / file).read_bytes() != (result / file).read_bytes():
            raise ValueError(f"{satellite} {file}의 바이트가 다릅니다.")
    manifest = json.loads((result / "manifest.json").read_bytes())
    if manifest["satellite"] != satellite or manifest["window_list_sha256"] != WINDOW_SHA256:
        raise ValueError(f"{satellite} 실측 묶음의 위성 또는 창 목록 SHA-256이 다릅니다.")
    profile = f"GRACE-FO-{satellite}"
    sigmas = manifest["profile_sigmas"][profile]
    noise = json.loads((PROJECT / f"scripts/gracefo/filter_noise_{satellite}.json").read_bytes())
    for key in ("gyro_rad_s", "mag_uT"):
        if struct.pack("!d", sigmas[key]) != struct.pack("!d", noise[key]):
            raise ValueError(f"{satellite} {key}의 이진 표현이 다릅니다.")
    names = {"truth.npz", "field_reference.npz", f"{profile}.npz"}
    windows = {Path("windows") / f"{row['id']:04d}" for row in manifest["records"]}
    expected_files = {window / name for window in windows for name in names}
    if not windows:
        raise ValueError(f"{satellite} 실측 창이 없습니다.")
    for directory in (reference, result):
        files = {p.relative_to(directory) for p in (directory / "windows").rglob("*.npz")}
        if files != expected_files:
            raise ValueError(f"{satellite} 창의 파일 목록이 다릅니다.")
    arrays = sum(compare_npz(reference / name, result / name) for name in sorted(expected_files))
    return dict(windows=len(windows), files=len(expected_files), arrays=arrays, equal=True)


def verify(args, state, report):
    with application(state, args.port) as (service, layout):
        doc = request(service, "POST", API, {"name": "GRACE-FO 실측 v3 대조"})
        detail = f"{API}/{doc['id']}"
        timings = report["seconds"]
        try:
            archives = dict(archives=str(args.archives.resolve()), sha_list=str(args.sha_list.resolve()),
                            python=str(args.python.absolute()))
            inspection = run_stage(service, detail, "verify", archives, timings)
            run_stage(service, detail, "extract", {}, timings)
            options = dict(window_seconds=5400, history_seconds=64, quality="a_one_camera", max_gyro_gap_s=.2,
                           same_time=True, placement="earliest", dates=recommended_dates(inspection), test_saturation="keep")
            survey = run_stage(service, detail, "survey", options, timings)
            run_stage(service, detail, "field", {"field_inputs": str(args.field_inputs.resolve())}, timings)
            run_stage(service, detail, "coeff", {}, timings)
            registration = run_stage(service, detail, "register", {"arw": .0016}, timings)
        except BaseException:
            # 종료 요청이 실행 중인 처리 Python에도 전달되도록 먼저 대기열에 알린다.
            service.request("POST", detail + "/cancel", {})
            raise
        started = monotonic()
        try:
            selected = survey["windows"]
            file = layout.flight / doc["id"] / "survey" / "windows_a_one_camera_both.json"
            if (set(selected) != {"GF1", "GF2"} or any(r["sha256"] != WINDOW_SHA256 for r in selected.values())
                    or any(r["filename"] != file.name for r in selected.values())
                    or sha256(file.read_bytes()).hexdigest() != WINDOW_SHA256):
                raise ValueError("조사에서 선택한 창 목록의 SHA-256이 v3 기록과 다릅니다.")
            report["window_list_sha256"] = WINDOW_SHA256
            jobs = registration["jobs"]
            if set(jobs) != {"GF1", "GF2"} or len(set(jobs.values())) != 2:
                raise ValueError("등록이 끝난 GF1과 GF2 묶음이 모두 필요합니다.")
            for sat, key in jobs.items():
                folder = layout.jobs / key
                if json.loads((folder / "job.json").read_bytes())["status"] != "done":
                    raise ValueError(f"{sat} 데이터셋 등록이 완료되지 않았습니다.")
                report["datasets"][sat] = compare_dataset(args.compare / sat, folder / "data/stage3", sat)
        finally:
            timings["compare"] = round(monotonic() - started, 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archives", "sha-list", "python", "field-inputs", "state", "compare"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--port", type=int, default=0, help="0이면 운영체제가 빈 포트를 배정합니다.")
    args = parser.parse_args()
    try:
        state = isolated_state(args.state, [args.archives, args.sha_list, args.python, args.field_inputs, args.compare])
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    report = dict(equal=False, seconds={}, datasets={})
    try:
        verify(args, state, report)
        report["equal"] = True
    except Exception as exc:
        report["error"] = str(exc)
    output = state / "comparison.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(output)
    return int(not report["equal"])


if __name__ == "__main__":
    sys.exit(main())
