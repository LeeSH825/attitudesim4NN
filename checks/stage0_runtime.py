"""0단계 실계산의 임시 상태, 로컬 HTTP 서버와 공통 생성 요청."""

from contextlib import contextmanager
from functools import partial
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from threading import Thread
from time import monotonic, sleep


PROJECT = Path(__file__).resolve().parents[1]
BASE_COPIES = Path(os.environ.get("ORBIT_STUDIO_TEST_BASES") or PROJECT / ".tmp")
LANE_ROOT = PROJECT / ".tmp" / "stage7-lane"


def _scratch():
    if (os.environ.get("GITHUB_ACTIONS") == "true"
            and os.environ.get("RUNNER_ENVIRONMENT") == "github-hosted"):
        return Path(os.environ["RUNNER_TEMP"]).absolute()
    return PROJECT / ".tmp"


def safe_state(path):
    """상태 및 임시 파일이 전용 시험 폴더를 벗어나면 앱을 열기 전에 중단한다."""
    scratch = _scratch()
    roots = [scratch]
    if scratch != PROJECT / ".tmp":
        # Hosted lane subprocesses keep group state here on both operating systems.
        roots.append(LANE_ROOT)
    base = "작업 트리의 .tmp" if scratch == PROJECT / ".tmp" else "RUNNER_TEMP"
    if any(root.resolve() != root for root in roots):
        raise ValueError("시험 임시 폴더의 실제 경로를 확인하세요.")
    keys = ("TEMP", "TMP", "TMPDIR") if os.environ.get("TMPDIR") else ("TEMP", "TMP")
    for key in keys:
        value = os.environ.get(key)
        location = Path(value).resolve() if value else None
        if (location is None or not any(location.is_relative_to(root) for root in roots)
                or not location.is_dir() or not os.access(location, os.W_OK)):
            raise ValueError(f"{base} 아래에 쓰기 가능한 폴더를 만들고 {key}에 그 경로를 지정하세요.")
    for value in (os.environ.get("ORBIT_STUDIO_STATE_DIR"), path):
        state = Path(value).resolve() if value else None
        if state is None or not any(root in state.parents for root in roots):
            raise ValueError(f"ORBIT_STUDIO_STATE_DIR와 시험 상태 경로를 {base} 아래의 새 폴더로 지정하세요.")
    return state


def new_state():
    safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
    return Path(tempfile.mkdtemp(prefix="stage0-", dir=os.environ["TEMP"]))


def check_runtime_paths(state):
    state = safe_state(state)
    from srcs.configs.paths import RUNTIME_DIR, STATE_ROOT
    from stage2_web.stage9_checkpoints import RUNS

    if (STATE_ROOT != state or RUNTIME_DIR.resolve() != state / "runtime"
            or RUNS.resolve() != state / "runs"):
        raise RuntimeError("앱의 생성·학습 저장 경로가 임시 상태와 일치하지 않습니다.")


def generation_payload(sample=False):
    return {
        "orbit_source": "elements", "epoch_utc_iso": "2026-10-09T02:03:38Z",
        "duration_s": 600 if sample else 640,
        "truth": {"gyro_rate_hz": 10, "mag_rate_hz": 1},
        "stage3": {
            "enabled": True, "include_in_zip": False, "seed": 41,
            "window_s": 600 if sample else 80,
            "window_policy": "scenario_group" if sample else "beacon",
            "sensors": {kind: {"profile": "MTI2_COMMON_SPEC", "use_temperature": False}
                        for kind in ("gyro", "mag")},
        },
    }


def training_generation_payload():
    # 앞 여덟 창의 TRAIN·VALID를 유지하고 마지막 창에 실제 비콘 수신이 있도록 한다.
    return dict(generation_payload(), epoch_utc_iso="2026-10-07T04:48:52Z", duration_s=800)


class LocalAPI:
    def __init__(self, port):
        self.port = port

    def request(self, method, path, payload=None):
        connection = HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            body = None if payload is None else json.dumps(payload).encode("utf-8")
            connection.request(method, path, body, {"Content-Type": "application/json"})
            response = connection.getresponse()
            return response.status, json.load(response)
        finally:
            connection.close()

    def wait(self, path, timeout=1200):
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            code, record = self.request("GET", path)
            if code != 200 or record.get("status") not in ("queued", "running", "done"):
                raise RuntimeError(f"작업 조회 실패 (HTTP {code}, 상태 {record.get('status')}).")
            if record["status"] == "done":
                return record
            sleep(0.25)
        raise TimeoutError("작업 완료를 기다리는 시간이 초과되었습니다.")


def sanitize_diagnostic(content):
    # The runner is Windows. Replace drive/UNC paths (including escaped JSON)
    # and standalone machine/user names before persisting any text.
    absolute_path = re.compile(r"""(?i)(?:[a-z]:[/\\]|\\\\[^\\/\s]+[\\/])[^"'\r\n]*""")
    content = absolute_path.sub("<path>", content)
    identities = [os.getenv("USERNAME"), os.getenv("COMPUTERNAME")]
    if os.name == "posix":
        content = re.sub(r"""(?<![\w/])/(?:home|root|tmp)(?:/[^"'\r\n]*)?(?=/|\b)""", "<path>", content)
        identities.extend([os.getenv("USER"), os.getenv("HOSTNAME")])
    for value in identities:
        if value:
            content = re.sub(re.escape(value), "<local>", content, flags=re.IGNORECASE)
    return content


@contextmanager
def live_server(state):
    state = safe_state(state)
    if state.exists() and any(state.iterdir()):
        raise ValueError("새 서버에는 비어 있는 시험 상태가 필요합니다.")
    env = {**os.environ, "ORBIT_STUDIO_STATE_DIR": str(state), "PYTHONDONTWRITEBYTECODE": "1",
           "BSK_SUPPORT_DATA_CACHE": str(_scratch() / "bsk-support"),
           "TORCH_HOME": str(_scratch() / "torch-cache"), "MPLCONFIGDIR": str(_scratch() / "mpl-cache")}
    if sys.platform == "linux" and os.environ.get("BSK_SUPPORT_DATA_CACHE"):
        env["BSK_SUPPORT_DATA_CACHE"] = str(safe_state(os.environ["BSK_SUPPORT_DATA_CACHE"]))
    with tempfile.TemporaryDirectory(dir=os.environ["TEMP"]) as control:
        port_file = Path(control) / "port"
        command = [sys.executable, "-B", "-m", "checks.stage0_runtime", str(port_file)]
        with subprocess.Popen(command, env=env, cwd=PROJECT, stdin=subprocess.DEVNULL) as process:
            try:
                deadline = monotonic() + 60
                while not port_file.exists():
                    if process.poll() is not None:
                        raise RuntimeError(f"시험 서버 시작 실패 (종료 코드 {process.returncode}).")
                    if monotonic() >= deadline:
                        raise TimeoutError("시험 서버 시작 시간이 초과되었습니다.")
                    sleep(0.05)
                yield LocalAPI(int(port_file.read_text(encoding="ascii")))
            finally:
                port_file.with_suffix(".stop").touch()
                try:
                    process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                    raise
                finally:
                    # Native workers can write absolute source paths in tracebacks on failure.
                    for name in ("worker.log", "error.json"):
                        for file in state.rglob(name):
                            if file.is_file() and state in file.resolve().parents and file.stat().st_size:
                                content = file.read_text(encoding="utf-8", errors="replace")
                                cleaned = sanitize_diagnostic(content)
                                if cleaned != content:
                                    file.write_text(cleaned, encoding="utf-8")
            if process.returncode:
                raise RuntimeError(f"시험 서버 종료 실패 (종료 코드 {process.returncode}).")


def _serve(port_file):
    state = safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
    if Path(os.environ["TEMP"]).resolve() not in port_file.resolve().parents:
        raise ValueError("서버 포트 파일은 시험 임시 폴더에 두세요.")
    if state.exists() and any(state.iterdir()):
        raise ValueError("시험 서버의 상태 폴더가 비어 있어야 합니다.")
    check_runtime_paths(state)
    from http.server import ThreadingHTTPServer
    from srcs.configs.paths import RUNTIME_DIR
    from stage2_web.server import Handler
    from stage2_web.runs import RunStore, own_storage

    with own_storage(RUNTIME_DIR):
        store = RunStore(RUNTIME_DIR)
        try:
            with ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, store=store)) as server:
                thread = Thread(target=server.serve_forever)
                thread.start()
                try:
                    staged = port_file.with_suffix(".tmp")
                    staged.write_text(str(server.server_port), encoding="ascii")
                    staged.replace(port_file)
                    while not port_file.with_suffix(".stop").exists():
                        sleep(0.1)
                finally:
                    server.shutdown()
                    thread.join()
        finally:
            store.close()


if __name__ == "__main__":
    _serve(Path(sys.argv[1]))
