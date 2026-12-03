"""Install and run Orbit Studio from a versioned per-user directory."""

from argparse import ArgumentParser, SUPPRESS
from contextlib import contextmanager
from hashlib import sha256
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile
import threading
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener
import venv
import webbrowser

from . import client, deployment


def configure_output():
    # A redirected Windows stream can default to a code page that cannot represent Korean.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and not stream.isatty():
            stream.reconfigure(encoding="utf-8")


def _save(path, text):
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8", newline="") as stream:
        temp = Path(stream.name)
        try:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        finally:
            stream.close()
    try:
        deployment.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _save_json(path, value):
    _save(path, json.dumps(value, ensure_ascii=False) + "\n")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


class AlreadyRunning(RuntimeError):
    pass


@contextmanager
def _session(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".launcher.lock").open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise AlreadyRunning("이미 Orbit Studio가 실행 중이거나 설치 중입니다.") from exc
        yield


def _version_dir(root, tag):
    if not isinstance(tag, str) or not re.fullmatch(r"v(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)", tag, re.ASCII):
        raise ValueError("올바른 릴리스 버전이 필요합니다.")
    app = root / "versions" / tag / "my_filter"
    if _read(app / "release.json")["tag"] != tag:
        raise ValueError("설치된 버전과 릴리스 정보가 일치하지 않습니다.")
    return app


def _environment(root, app):
    requirements = app / "requirements.txt"
    key = sha256(sys.implementation.cache_tag.encode() + requirements.read_bytes()).hexdigest()
    folder = root / "envs" / key
    python = folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    ready = folder / ".ready"
    if not (ready.is_file() and python.is_file()):
        print("Orbit Studio 실행 환경을 설치합니다. 최초 설치에는 몇 분이 걸릴 수 있습니다.", flush=True)
        started = time.monotonic()
        try:
            venv.EnvBuilder(with_pip=True).create(folder)
            for args in (["install", "-r", str(requirements)], ["check"]):
                subprocess.run([str(python), "-I", "-m", "pip", *args], check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"패키지 설치 또는 검증 실패 (종료 코드 {exc.returncode})") from None
        finally:
            print(f"환경 설치 {time.monotonic()-started:.1f}초 · 패키지 색인 {deployment.pip_hosts()}", flush=True)
        _save(ready, key)
    return python


def _app_env(root):
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.update(ORBIT_STUDIO_INSTALL_ROOT=str(root), ORBIT_STUDIO_STATE_DIR=str(root / "state"),
               PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", PYTHONUTF8="1")
    return env


def _preflight(root, app):
    python = _environment(root, app)
    deployment.preflight(root, app, python, _app_env(root))
    return python


# This tiny entry point remains usable when the active version changes.
_DISPATCHER = """from pathlib import Path
import json, re, sys
root = Path(__file__).resolve().parent
tag = json.loads((root / 'current.json').read_text(encoding='utf-8'))['tag']
if not re.fullmatch(r'v[0-9]+\\.[0-9]+\\.[0-9]+', tag):
    raise SystemExit('Invalid Orbit Studio version')
sys.path.insert(0, str(root / 'versions' / tag / 'my_filter'))
from orbit_update.launcher import main
raise SystemExit(main(root))
"""


def install(root, repository, tag):
    root = Path(root).resolve()
    if root.is_dir() and any(root.iterdir()) and not (root / "install.json").is_file() and not (
        {p.name for p in root.iterdir()} <= {".launcher.lock"}
    ):
        raise ValueError("처음 설치할 때는 새 폴더 또는 빈 폴더를 선택하세요.")
    with _session(root):
        record = root / "install.json"
        if record.exists():
            if _read(record)["repository"].casefold() != repository.casefold():
                raise ValueError("다른 저장소의 Orbit Studio가 이 폴더를 사용 중입니다.")
        else:
            _save_json(record, {"repository": repository})
        pointer = root / "current.json"
        if pointer.is_file():
            # Reopening an older installer must not roll an existing installation back.
            _version_dir(root, _read(pointer)["tag"])
            return
        client.install_release(root, repository, tag)
        app = _version_dir(root, tag)
        _preflight(root, app)
        release = _read(app / "release.json")
        if release["models_asset"] != "my_filter-models.zip":
            raise ValueError("기준 모델 파일 이름을 확인하세요.")
        model_tag = release["models_tag"]
        model_record = root / "models-installed.json"
        if not model_record.is_file():
            client.install_models(repository, model_tag, root / "state" / "runs")
            _save_json(model_record, {"tag": model_tag})
        _save(root / "start.py", _DISPATCHER)
        _save(root / "Start.cmd", '@echo off\r\npy -3.13 -I -X utf8 "%~dp0start.py" %*\r\nif errorlevel 1 pause\r\n')
        _save_json(pointer, {"tag": tag})


def _apply_pending(root):
    pointer = root / "current.json"
    current = _read(pointer)["tag"]
    request = root / "update-request.json"
    if not request.exists():
        return current
    try:
        choice = _read(request)["tag"]
        result = client.stage(root, tag=choice)
        if result["staged"]:
            _preflight(root, _version_dir(root, choice))
            _save_json(pointer, {"tag": choice, "previous": current})
            current = choice
            print(f"Orbit Studio {current} 업데이트를 적용했습니다.", flush=True)
        request.unlink(missing_ok=True)
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        print(f"업데이트를 적용하지 못해 {current} 버전으로 시작합니다. {exc}", file=sys.stderr, flush=True)
    return current


def _open_when_ready(proc, port, root, started_ns, env):
    url = f"http://127.0.0.1:{port}/"
    opener = build_opener(ProxyHandler({}))
    while proc.poll() is None:
        try:
            with opener.open(url, timeout=0.5) as response:
                if response.status == 200 and proc.poll() is None:
                    break
        except (OSError, URLError, HTTPException):
            pass
        time.sleep(0.5)
    else:
        print("서버가 브라우저를 열기 전에 종료되었습니다.", flush=True)
        return

    target = _login_target(opener, url, port, root, env, started_ns, proc)
    if proc.poll() is None:
        webbrowser.open(target)
    else:
        print("서버가 브라우저를 열기 전에 종료되었습니다.", flush=True)


def _login_target(opener, url, port, root, env, started_ns, proc=None):
    """Open the app with the one-time operator login. Network members land on the node page.

    A new server writes its login file shortly after it answers, so a fresh start waits up to
    10 s for it. Opening an app that is already running uses the current file once.
    """
    status = deployment.network_status(opener, url)
    if not status or status.get("enabled") is not True or status.get("key_dir_notice"):
        return url
    member = status.get("role") in ("coordinator", "agent")
    deadline = time.monotonic() + 10
    while proc is None or proc.poll() is None:
        link = deployment.login_url(root, port, started_ns, env)
        if link:
            return link if member else deployment.home_login(link)
        remaining = deadline - time.monotonic()
        if proc is None or remaining <= 0:
            break
        time.sleep(min(0.5, remaining))
    return url


def _open_running(root, port):
    """Open the app that this installation is already serving, logged in when the file allows."""
    url = f"http://127.0.0.1:{port}/"
    opener = build_opener(ProxyHandler({}))
    try:
        with opener.open(url, timeout=1) as response:
            if response.status != 200:
                return False
    except (OSError, URLError, HTTPException):
        # Another program on the port, or one that does not speak HTTP: keep the "already running" error.
        return False
    webbrowser.open(_login_target(opener, url, port, root, _app_env(root), None))
    print("이미 실행 중인 Orbit Studio를 엽니다.", flush=True)
    return True


def main(root):
    configure_output()
    parser = ArgumentParser(description="Orbit Studio 시작")
    parser.add_argument("--port", type=int, default=8012)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--cluster-mode", choices=("on", "off"), help=SUPPRESS)
    parser.add_argument("--sync-tle", action="store_true", help="오늘 예정된 TLE 갱신을 확인하고 종료합니다.")
    args = parser.parse_args()
    try:
        if args.sync_tle:
            # The web process may already hold the launcher lock. The daily
            # TLE operation has its own lock shared with that web process.
            tag = _read(root / "current.json")["tag"]
            app = _version_dir(root, tag)
            python = _environment(root, app)
            # The scheduled task starts the launcher with pythonw. Without a console of its own the
            # sync would open a console window every morning.
            quiet = os.name == "nt" and sys.stdout is None
            return subprocess.run([str(python), "-B", "-m", "stage2_web.tle_sync"], cwd=app, env=_app_env(root),
                                  creationflags=subprocess.CREATE_NO_WINDOW if quiet else 0).returncode
        with _session(root):
            if args.cluster_mode:
                print("--cluster-mode는 v1.1.1부터 쓰지 않습니다. 노드 네트워크는 앱의 «노드 네트워크» 화면에서 만들거나 참가합니다.")
            restarts = 0
            while True:
                tag = _apply_pending(root)
                app = _version_dir(root, tag)
                python = _environment(root, app)
                env = _app_env(root)
                started_ns = time.time_ns()
                with subprocess.Popen([str(python), "-B", "-m", "stage2_web", "--port", str(args.port)],
                                      cwd=app, env=env) as proc:
                    started = time.monotonic()
                    browser = None
                    if not args.no_browser and args.port:
                        browser = threading.Thread(target=_open_when_ready, args=(proc, args.port, root, started_ns, env))
                        browser.start()
                    try:
                        code = proc.wait()
                    except KeyboardInterrupt:
                        # The foreground server receives the same console Ctrl+C and closes its store.
                        code = proc.wait()
                    elapsed = time.monotonic() - started
                    if browser:
                        browser.join()
                if code != 75:
                    return code
                if elapsed > 60:
                    restarts = 0
                if restarts >= 5:
                    print("서버가 다섯 번 연속 다시 시작되어 실행기를 종료합니다.", file=sys.stderr, flush=True)
                    return code
                restarts += 1
    except AlreadyRunning as exc:
        # Starting again while the app runs opens it in the browser, for example after the session expired.
        if not args.no_browser and args.port and _open_running(root, args.port):
            return 0
        print(exc, file=sys.stderr)
        return 1
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        print(exc, file=sys.stderr)
        return 1
