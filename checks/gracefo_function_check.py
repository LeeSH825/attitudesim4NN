"""작은 기능 확인 또는 검토자의 GRACE-FO 자료로 로컬 웹 요청을 재생한다."""

import argparse
from contextlib import closing, contextmanager
from functools import partial
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Thread
from time import monotonic, sleep

PROJECT = Path(__file__).resolve().parents[1]


def write_document(path, value):
    temp = path.with_suffix(".pending")
    temp.write_bytes(json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8"))
    temp.replace(path)


def checked_path(path):
    scratch = (PROJECT / ".tmp").resolve()
    folder = Path(path).absolute()
    checkout = PROJECT.parent.parent / "my_filter"
    protected = [checkout / name for name in ("data", "runs", "output")]
    if os.environ.get("LOCALAPPDATA"):
        protected.append(Path(os.environ["LOCALAPPDATA"]) / "OrbitStudio")
    resolved = folder.resolve()
    if (scratch != PROJECT / ".tmp" or folder != resolved or scratch not in folder.parents
            or any(resolved.is_relative_to(path.resolve()) for path in protected)):
        raise ValueError("작업 폴더는 작업 트리 .tmp 안의 연결되지 않은 새 폴더로 지정하세요.")
    return folder


def safe_work(path):
    folder = checked_path(path)
    if folder.exists() and any(folder.iterdir()):
        raise ValueError("기존 결과를 보호하기 위해 비어 있는 작업 폴더를 지정하세요.")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


class Client:
    def __init__(self, port):
        self.port = port

    def _send(self, method, path, payload=None):
        with closing(HTTPConnection("127.0.0.1", self.port, timeout=600)) as connection:
            body = None if payload is None else json.dumps(payload).encode()
            connection.request(method, path, body, {"Content-Type": "application/json"})
            response = connection.getresponse()
            result = response.read()
            if not 200 <= response.status < 300:
                raise RuntimeError(f"HTTP {response.status} {path.split('?')[0]} {result.decode('utf-8', 'replace')[:600]}")
            return result

    def get(self, path):
        return json.loads(self._send("GET", path))

    def post(self, path, payload):
        return json.loads(self._send("POST", path, payload))

    def bytes(self, path):
        return self._send("GET", path)


def serve(work, port):
    work = checked_path(work)
    from stage2_web.runs import RunStore, own_storage
    from stage2_web.server import Handler, _AppServer
    from srcs.configs.paths import RUNTIME_DIR
    if RUNTIME_DIR != work / "state/runtime" or os.environ.get("ORBIT_STUDIO_CLUSTER_MODE") != "off":
        raise ValueError("시험 전용 상태와 로컬 서버 설정을 확인하세요.")
    class LocalHandler(Handler):
        def log_message(self, format_string, *args):
            print(format_string % args, file=sys.stderr, flush=True)

    with own_storage(RUNTIME_DIR), closing(RunStore(RUNTIME_DIR)) as store:
        with _AppServer(("127.0.0.1", port), partial(LocalHandler, store=store)) as server:
            thread = Thread(target=server.serve_forever)
            thread.start()
            try:
                write_document(work / "server-port.json", server.server_port)
                while not (work / "stop").exists():
                    sleep(.1)
            finally:
                server.shutdown()
                thread.join()


@contextmanager
def local_server(work, env, port):
    cmd = [sys.executable, "-B", "-m", "checks.gracefo_function_check", "--serve", str(work), str(port)]
    with (work / "server.log").open("wb") as log, subprocess.Popen(
            cmd, cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT) as proc:
        try:
            deadline = monotonic() + 90
            while not (work / "server-port.json").exists():
                if proc.poll() is not None or monotonic() > deadline:
                    raise RuntimeError("시험 서버를 시작할 수 없습니다. server.log를 확인하세요.")
                sleep(.05)
            yield Client(json.loads((work / "server-port.json").read_bytes()))
        finally:
            (work / "stop").touch()
            proc.wait()


def environment(work, sources, threads):
    audit = work / "audit"
    audit.mkdir()
    temporary = work / "temp"
    temporary.mkdir()
    folders = set()
    for satellite, root in sources.items():
        manifest = json.loads((root / "manifest.json").read_bytes())
        if manifest.get("satellite") != satellite or manifest.get("data_kind") != "실측":
            raise ValueError("GF1·GF2 실측 원본의 순서와 종류를 확인하세요.")
        lock = json.loads((root / "split_lock.json").read_bytes())
        if not lock["test"]:
            raise ValueError("파일 감시를 확인할 수 있도록 TEST 창이 포함된 묶음을 지정하세요.")
        folders.update(f"{i:04d}" for i in lock["test"])
    settings = dict(sources={str(v): k for k, v in sources.items()}, test_folders=sorted(folders), registered=[])
    write_document(audit / "settings.json", settings)
    (audit / "sitecustomize.py").write_bytes(
        b"import os, traceback\ntry:\n    from checks.gracefo_open_audit import install\n    install()\n"
        b"except BaseException:\n    traceback.print_exc()\n    os._exit(73)\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ORBIT_STUDIO_", "ORBIT_STAGE"))}
    env.update(TEMP=str(temporary), TMP=str(temporary), TMPDIR=str(temporary), GRACEFO_CHECK_WORK=str(work),
               ORBIT_STUDIO_STATE_DIR=str(work / "state"), ORBIT_STUDIO_CLUSTER_MODE="off",
               ORBIT_STUDIO_CLUSTER_KEY_DIR=str(work / "cluster-keys"),
               ORBIT_STUDIO_CLUSTER_CACHE_DIR=str(work / "cluster-cache"), PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=os.pathsep.join(map(str, (audit, PROJECT))), PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
               TORCH_HOME=str(work / "torch"), BSK_SUPPORT_DATA_CACHE=str(work / "bsk-support"),
               MPLCONFIGDIR=str(work / "mpl"), OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
               OPENBLAS_NUM_THREADS=str(threads))
    return env, settings


def register(work, env, root):
    # 앱의 등록 진입점은 서버를 시작하기 전에 호출하는 CLI다.
    command = [sys.executable, "-B", "-m", "stage2_web.gracefo_jobs", str(root), "--data-dir", str(work / "state/runtime")]
    result = subprocess.run(command, cwd=PROJECT, env=env, capture_output=True, encoding="utf8", errors="replace")
    if result.returncode:
        raise RuntimeError("실측 등록 실패 " + result.stderr[-800:])
    data = Path(result.stdout.strip().splitlines()[-1])
    if data.parent.parent.parent != work / "state/runtime/jobs" or not (data / "manifest.json").is_file():
        raise ValueError("시험 생성 폴더에서 등록된 묶음을 찾을 수 없습니다.")
    return data.parent.parent.name


def replay(client, source, satellite, row, *, cancel):
    path = "/api/batches/"
    payload = dict(source_id=source, profile=f"GRACE-FO {satellite[-1]} (Astrix 120 · TFM100SH)",
                   seed=11, realizations=1, no_temperature_terms=False, disturbances="none")
    batch = client.post(path + "gracefo-replay", payload)
    endpoint = path + batch["id"]
    row.update(batch_id=batch["id"], request=payload)
    cancelled = False
    while True:
        batch = client.get(endpoint)
        member = batch["jobs"][0]
        if batch["status"] == "done":
            if cancel and not cancelled:
                raise RuntimeError("일부 창 생성 뒤 취소하기 전에 작업이 끝났습니다.")
            row["job_id"] = member["id"]
            return member["id"]
        if batch["status"] == "failed":
            raise RuntimeError("합성 생성 실패 " + str(batch["error"]))
        if cancel and not cancelled and member["id"] and member["status"] == "running":
            state = client.get("/api/jobs/" + member["id"])
            if state.get("stage") == "sensors" and 0 < state.get("progress", 0) < 100:
                result = client.post(endpoint + "/cancel", {})
                if result["status"] != "cancelled":
                    raise ValueError("합성 취소 상태가 기록되지 않았습니다.")
                row.update(cancelled_id=member["id"], progress_at_cancel=state["progress"])
                while client.get(endpoint)["jobs"][0]["status"] in ("queued", "running"):
                    sleep(.05)
                retry = client.post(endpoint + "/retry", {})
                if retry["status"] not in ("running", "queued"):
                    raise ValueError("취소한 합성 작업의 재시도 상태를 확인하세요.")
                row["retry_status"] = retry["status"]
                cancelled = True
        sleep(.02 if cancel and not cancelled else .2)


def summarize_audit(work):
    starts, launches, prepared, forbidden = [], [], {}, []
    for path in (work / "audit").glob("process-*.jsonl"):
        for line in path.read_bytes().splitlines():
            item = json.loads(line)
            if item["event"] == "start":
                starts.append(item)
            elif item["event"] == "spawn":
                launches.append(item)
            elif item["allowed"]:
                key = item["job"]
                prepared[key] = prepared.get(key, 0) + 1
            else:
                forbidden.append(item)
    from collections import Counter
    launched = Counter(tuple(item["child_args"]) for item in launches)
    observed = Counter(item["module"] for item in starts)
    missing = [dict(args=list(args), count=n) for args, n in
               (launched - Counter(tuple(item["child_args"]) for item in starts)).items()]
    return dict(processes=len(starts), spawned=len(launches), modules=dict(observed), preparation_opens=prepared,
                forbidden_count=len(forbidden), forbidden=forbidden, unmonitored_children=missing)


def run(gf1, gf2, work, threads, port):
    if not 1 <= threads <= 6 or not 0 <= port <= 65535:
        raise ValueError("스레드는 1~6, 포트는 0~65535로 지정하세요. 0은 빈 포트를 사용합니다.")
    work = safe_work(work)
    sources = {"GF1": Path(gf1).resolve(), "GF2": Path(gf2).resolve()}
    if any(work.is_relative_to(p) or p.is_relative_to(work) for p in sources.values()):
        raise ValueError("원본 묶음과 시험 작업 폴더를 분리하세요.")
    from checks.gracefo_function_runs import run_checks
    report = dict(threads=threads, passed=False, steps=[])
    started = monotonic()
    @contextmanager
    def step(name):
        row = {"name": name, "passed": False}
        report["steps"].append(row)
        t = monotonic()
        try:
            yield row
            row["passed"] = True
        finally:
            row["elapsed_s"] = monotonic() - t
            write_document(work / "function_check.json", report)
    try:
        env, settings = environment(work, sources, threads)
        ids = {}
        for sat, source in sources.items():
            with step(sat + " 실측 등록") as row:
                row["job_id"] = ids[sat] = register(work, env, source)
        settings["registered"] = list(ids.values())
        write_document(work / "audit/settings.json", settings)
        from unittest.mock import patch
        with patch.dict(os.environ, env, clear=True), local_server(work, env, port) as client:
            with step("GF1 합성 생성") as row:
                synthetic = replay(client, ids["GF1"], "GF1", row, cancel=False)
            with step("GF2 합성 취소·재시도") as row:
                replay(client, ids["GF2"], "GF2", row, cancel=True)
            run_checks(client, work, ids["GF1"], synthetic, threads, report)
        with step("TEST 파일 감시") as row:
            summary = summarize_audit(work)
            row.update(summary)
            if (summary["forbidden_count"] or summary["unmonitored_children"] or
                    not summary["spawned"] or not {"등록-GF1", "등록-GF2", synthetic} <= summary["preparation_opens"].keys()):
                raise ValueError("준비 작업의 TEST 감시 기록 또는 자식 프로세스의 잠금 검사를 확인하세요.")
        report["passed"] = True
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        report["audit"] = summarize_audit(work)
        report["elapsed_s"] = monotonic() - started
        write_document(work / "function_check.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gf1", type=Path)
    parser.add_argument("gf2", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    run(**vars(args))
    print(args.work / "function_check.json")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--serve"]:
        serve(Path(sys.argv[2]), int(sys.argv[3]))
    else:
        main()
