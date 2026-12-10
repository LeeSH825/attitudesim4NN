"""GRACE-FO 원자료를 조사하고 검증된 실측 묶음을 앱에 등록한다."""

from contextlib import contextmanager
from hashlib import file_digest
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from . import gracefo_flight_data as data
from .runs import PROJECT, read_json, write_json


SCRIPTS = PROJECT / "scripts/gracefo"
TOOLS = SCRIPTS / "tools"
SURVEY_SCRIPT = TOOLS / "gracefo_survey.py"
COEFF_SCRIPT = TOOLS / "coeff_inversion.py"
EXTRACT_SCRIPT = SCRIPTS / "extract.py"
GEOMETRY = SCRIPTS / "config/analysis.json"
THREADS = {"survey": 4, "coeff": 4, "extract_windows": 1}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def validate_edits(changes, outputs):
    for key in ("archives", "sha_list", "python", "field_inputs"):
        value = changes.get(key)
        if value is None or value == "":
            continue
        if not isinstance(value, str) or not value.strip() or "\x00" in value:
            raise ValueError("입력 경로의 형식을 확인하세요.")
        path = data.local_input_path(value)
        if key in ("archives", "field_inputs") and any(
                out.is_relative_to(path) or path.is_relative_to(out) for out in outputs):
            raise ValueError("원자료와 자기장 입력은 준비 저장 폴더와 분리된 폴더로 지정하세요.")
    for key in ("window_seconds", "history_seconds", "max_gyro_gap_s", "arw"):
        value = changes.get(key)
        if value is None or value == "":
            continue
        if (type(value) not in (int, float) or not math.isfinite(value) or value <= 0
                or key in ("window_seconds", "history_seconds") and type(value) is not int):
            raise ValueError("창 길이와 이력은 양의 정수 초, 빈틈 상한과 ARW는 유한한 양수로 입력하세요.")
    choices = {"same_time": (True, False), "placement": ("earliest",), "test_saturation": ("keep", "drop"),
               "quality": data.QUALITIES}
    for key, allowed in choices.items():
        value = changes.get(key)
        if value is not None and value != "" and (type(value) is not type(allowed[0]) or value not in allowed):
            raise ValueError("구간 조사 선택 항목을 확인하세요.")
    dates = changes.get("dates")
    if dates is not None and (not isinstance(dates, dict) or any(
            not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", k) or v not in ("TRAIN", "VALID", "TEST", "omit")
            for k, v in dates.items())):
        raise ValueError("날짜별 분할 선택을 확인하세요.")


def _accepted(record):
    return [row["date"] for row in record["stages"]["verify"]["result"]["dates"] if row["accepted"]]


def validate_action(stage, record):
    inputs = record["inputs"]
    if stage == "verify":
        data.validate_source(inputs)
    elif stage == "extract" and not _accepted(record):
        raise ValueError("확인을 통과한 원자료 날짜가 없습니다.")
    elif stage == "survey":
        data.validate_survey(inputs, _accepted(record))
    elif stage == "field":
        inputs["field_inputs"] = data.validate_field(inputs)
    elif stage == "coeff":
        if not inputs["same_time"]:
            raise ValueError("계수 도구는 두 위성의 같은 시각 TRAIN 창 쌍이 필요합니다. 위성별 창으로는 역산할 수 없습니다.")
        if not record["stages"]["survey"]["result"]["windows"]["GF1"]["counts"].get("TRAIN"):
            raise ValueError("계수 역산에 필요한 TRAIN 창 쌍이 없습니다.")
    elif stage == "register":
        data.validate_arw(inputs.get("arw"))


def _stop_tree(process):
    if process.poll() is None:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
        else:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if process.poll() is None:
            process.kill()
        process.wait()


@contextmanager
def _windows_job(process):
    # Close this private handle on app exit so the external Python and its workers end together.
    if os.name != "nt":
        yield
        return
    import ctypes
    from .cluster.job_object import KILL_ON_JOB_CLOSE, _Extended, _checked, _kernel
    kernel = _kernel()
    handle = _checked(kernel.CreateJobObjectW(None, None))
    try:
        limits = _Extended()
        limits.BasicLimitInformation.LimitFlags = KILL_ON_JOB_CLOSE
        _checked(kernel.SetInformationJobObject(handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)))
        if not kernel.AssignProcessToJobObject(handle, int(process._handle)) and process.poll() is None:
            raise OSError("원자료 처리 프로세스 트리를 연결할 수 없습니다.")
        yield
    finally:
        kernel.CloseHandle(handle)


def run_process(command, root, log, check, *, threads, progress=None):
    """작업 폴더에서 실행하고 취소나 앱 종료 때 하위 프로세스까지 회수한다."""
    temp = root / "temp"
    temp.mkdir(exist_ok=True)
    env = {**os.environ, **dict.fromkeys(("TMP", "TEMP", "TMPDIR"), str(temp)),
           "MPLCONFIGDIR": str(temp / "matplotlib"), "XDG_CACHE_HOME": str(temp / "cache"),
           "XDG_CONFIG_HOME": str(temp / "config"), "ASTROPY_CACHE_DIR": str(temp / "astropy"),
           "ASTROPY_CONFIG_DIR": str(temp / "astropy-config")}
    for key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "BLIS_NUM_THREADS", "GOTO_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
                "NUMEXPR_MAX_THREADS"):
        env[key] = str(threads)
    options = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
    check()
    with log.open("wb") as output:
        process = subprocess.Popen(list(map(str, command)), cwd=root, env=env, stdin=subprocess.DEVNULL,
                                   stdout=output, stderr=subprocess.STDOUT, **options)
        try:
            with _windows_job(process):
                next_poll = 0.0
                while process.poll() is None:
                    check()
                    if progress and monotonic() >= next_poll:
                        progress()
                        next_poll = monotonic() + 2
                    try:
                        process.wait(timeout=0.25)
                    except subprocess.TimeoutExpired:
                        pass
        finally:
            _stop_tree(process)
    check()
    if process.returncode:
        tail = _tail(log)
        reasons = ((b"ModuleNotFoundError", "처리 Python에 필요한 패키지가 없습니다."),
                   (b"PermissionError", "파일을 읽거나 쓸 권한을 확인하세요."),
                   (b"FileNotFoundError", "필요한 입력 파일을 찾지 못했습니다."),
                   (b"MemoryError", "계산에 필요한 메모리가 부족합니다."),
                   (b"No space left on device", "준비 저장 폴더의 여유 공간이 부족합니다."))
        reason = next((label for marker, label in reasons if marker in tail), "입력 형식과 처리 기록을 확인하세요.")
        raise ValueError(f"{reason} 종료 코드 {process.returncode} · {log.name}")


def _tool_hashes():
    paths = [*TOOLS.glob("*.py"), GEOMETRY]
    return {p.name: digest(p) for p in sorted(paths)}


def _window_info(paths):
    from collections import Counter
    by_path = {}
    for path in set(paths.values()):
        by_path[path] = dict(filename=path.name, sha256=digest(path),
                             counts=dict(Counter(row["split"] for row in read_json(path))))
    return {sat: by_path[p] for sat, p in paths.items()}


def _window_paths(root, result):
    output = {}
    for sat, item in result["windows"].items():
        path = root / "survey" / item["filename"]
        if path.parent != root / "survey" or digest(path) != item["sha256"]:
            raise ValueError("조사에서 선택한 창 목록이 바뀌었습니다. 구간 조사를 다시 실행하세요.")
        output[sat] = path
    return output


def _tail(path):
    if not path.is_file():
        return b""
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 4096))
        return stream.read()


def execute(stage, root, record, progress, check, publish):
    inputs = record["inputs"]
    results = {name: state["result"] for name, state in record["stages"].items()}
    log = root / f"{stage}.log"
    if stage == "verify":
        source = data.validate_source(inputs)
        progress(0, "처리 Python의 패키지 버전을 확인하고 있습니다.")
        run_process([source["python"], "-I", "-B", "-c", data.VERSION_PROBE], root, log, check, threads=1)
        versions = json.loads(log.read_bytes())
        if not isinstance(versions, dict) or versions.keys() != data.V3_VERSIONS.keys():
            raise ValueError("원자료 처리 Python의 패키지 버전 응답을 확인하세요.")
        inspection = data.inspect_archives(source, progress)
        return dict(inspection, source=source, versions=versions, tools_sha256=_tool_hashes(), version_warning=(
            "지난번 데이터셋을 만든 패키지 버전과 달라 같은 결과가 나오지 않을 수 있습니다" if versions != data.V3_VERSIONS else ""))
    if stage == "extract":
        data.extract_archives(root, results["verify"]["source"], results["verify"], progress)
        return {"dates": _accepted(record), "rules": data.READ_RULES}
    if stage == "field":
        progress(0, "자기장 계수와 RC, 지구 자세 파일을 대조하고 있습니다.")
        return {"hashes": data.field_hashes(data.validate_field(inputs)), "references": data.REFERENCES}

    if _tool_hashes() != results["verify"]["tools_sha256"]:
        raise ValueError("원자료 처리 도구가 바뀌었습니다. 원자료 확인을 다시 실행하세요.")
    python = results["verify"]["source"]["python"]
    cmd = [python, "-I", "-B"]
    survey_config = root / "survey_config.json"
    cache = root / "cache"
    if stage == "survey":
        config = data.validate_survey(inputs, _accepted(record))
        write_json(survey_config, config)
        out = root / "survey"
        days = [day for block in config["blocks"].values() for day in block]

        def survey_progress():
            reports = re.findall(rb"^(?:TRAIN|VAL|TEST) (\d{4}-\d{2}-\d{2}) (?:ok|missing_files|md5_failed)",
                                 _tail(log), re.MULTILINE)
            if reports and reports[-1].decode() in days:
                index = days.index(reports[-1].decode()) + 1
                progress(90 * index / len(days), f"날짜 자료 확인 {index}/{len(days)}")

        progress(1, "날짜별 자료와 후보 창을 조사하고 있습니다.")
        run_process([*cmd, SURVEY_SCRIPT, "--extracted-root", root / "l1b", "--config", survey_config,
                     "--kit-analysis-json", GEOMETRY, "--cache-dir", cache, "--out-dir", out, "--threads", "4"],
                    root, log, check, threads=THREADS["survey"], progress=survey_progress)
        paths = data.select_windows(out, inputs)
        return dict(data.survey_summary(out, inputs, paths), windows=_window_info(paths))

    windows = _window_paths(root, results["survey"])
    field = data.validate_field(inputs)
    if data.field_hashes(field) != results["field"]["hashes"]:
        raise ValueError("확인한 자기장 입력 파일이 바뀌었습니다. 기준값을 다시 확인하세요.")
    coeff_config = root / "coeff_config.json"
    if stage == "coeff":
        pairs = results["survey"]["windows"]["GF1"]["counts"]["TRAIN"]
        write_json(coeff_config, data.coefficient_config(pairs))
        out = root / "coeff"

        def coeff_progress():
            # The tool computes the reference field and then fits, for C and then for D.
            matches = re.findall(rb"([CD]) (field windows complete: |fitted windows )(\d+)", _tail(log))
            if matches:
                satellite, kind, done = matches[-1]
                fitting = kind.startswith(b"fitted")
                name = "GF1" if satellite == b"C" else "GF2"
                progress(49 * (satellite == b"D") + 24.5 * (fitting + int(done) / pairs),
                         f"TRAIN {'계수 역산' if fitting else '창의 기준 자기장'} {name} {int(done)}/{pairs}")

        progress(1, "TRAIN 창의 기준 자기장을 계산하고 있습니다.")
        run_process([*cmd, COEFF_SCRIPT, "--windows", windows["GF1"], "--cache-dir", cache,
                     "--gnv-root", root / "gnv", "--field-inputs", field, "--kit-analysis-json", GEOMETRY,
                     "--config", coeff_config, "--survey-config", survey_config, "--out-dir", out],
                    root, log, check, threads=THREADS["coeff"], progress=coeff_progress)
        return {"table": data.coefficient_table(out)}

    return _register(root, record, results, cmd, windows, field, progress, check, publish)


def _register(root, record, results, cmd, windows, field, progress, check, publish):
    from srcs.configs.paths import storage_layout
    from .gracefo_jobs import register_measured
    inputs = record["inputs"]
    noise = data.filter_noise(results["coeff"]["table"], inputs["arw"])
    provenance = dict(name=record["name"], inputs=inputs, source=results["verify"]["source"],
                      archives=results["verify"]["dates"],
                      sha_list_sha256=results["verify"]["sha_list_sha256"], versions=results["verify"]["versions"],
                      tools_sha256=results["verify"]["tools_sha256"], reading_rules=data.READ_RULES,
                      survey_config=read_json(root / "survey_config.json"), coeff_config=read_json(root / "coeff_config.json"),
                      survey_warnings=results["survey"]["warnings"], references=data.REFERENCES,
                      field_sha256=results["field"]["hashes"], coefficients=results["coeff"]["table"],
                      filter_noise=noise, threads=THREADS, windows=results["survey"]["windows"])
    total = sum(sum(item["counts"].values()) for item in results["survey"]["windows"].values())
    with TemporaryDirectory(prefix="build-", dir=root) as temp:
        work = Path(temp)
        extraction = {}
        for sat, path in windows.items():
            if path in extraction:
                continue
            output = work / f"extraction-{sat}"
            args = [] if inputs["same_time"] else ["--satellite", {"GF1": "C", "GF2": "D"}[sat]]

            def extraction_progress():
                count = sum(1 for _ in work.glob("*/extraction/GF*/*.npz"))
                progress(1 + 63 * count / max(total, 1), f"실측 창 추출 {count}/{total}")

            run_process([*cmd, EXTRACT_SCRIPT, "--windows", path, "--source", root / "l1b", "--gnv", root / "gnv",
                         "--geometry", GEOMETRY, "--survey", root / "survey_config.json", "--field-inputs", field,
                         "--coefficients", root / "coeff_config.json", "--output", output, *args],
                        root, root / f"windows-{sat}.log", check, threads=THREADS["extract_windows"],
                        progress=extraction_progress)
            extraction[path] = output

        ids = {}
        staging = root / "registration"
        layout = storage_layout(staging, state=staging)
        try:
            for i, (sat, path) in enumerate(windows.items()):
                progress(65 + i * 16, f"{sat} 실측 창을 가져오고 있습니다.")
                noise_path = root / f"filter_noise_{sat}.json"
                write_json(noise_path, noise[sat])
                destination = work / sat
                # Isolated mode ignores PYTHONPATH. Supply the installed app path explicitly.
                bootstrap = ("import runpy,sys; sys.path.insert(0,sys.argv.pop(1)); "
                             "runpy.run_module('srcs.datasets.gracefo_import',run_name='__main__')")
                run_process([sys.executable, "-I", "-B", "-c", bootstrap, PROJECT, extraction[path], destination,
                             "--satellite", sat, "--window-list", path, "--filter-noise", noise_path],
                            root, root / f"import-{sat}.log", check, threads=1)
                manifest = read_json(destination / "manifest.json")
                manifest.update(gyro_history_s=inputs["history_seconds"], flight_preparation=provenance)
                write_json(destination / "manifest.json", manifest)
                progress(73 + i * 16, f"{sat} 영수증과 고정 분할을 대조하여 등록하고 있습니다.")
                ids[sat] = register_measured(destination, layout, check=check)
            publish(ids)
        finally:
            # A pending publication must keep both verified jobs available to restart recovery.
            if "publication" not in record:
                for key in ids.values():
                    unused = layout.jobs / key
                    if unused.exists() and unused.resolve() == unused:
                        shutil.rmtree(unused)
    return {"jobs": ids}
