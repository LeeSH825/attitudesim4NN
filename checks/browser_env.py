"""Select the isolated UI driver without importing Playwright in the app process."""
from importlib.util import find_spec
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def browser_python():
    override = os.environ.get("ORBIT_STUDIO_BROWSER_PYTHON")
    if override:
        path = Path(override)
        if path.is_file():
            return path.resolve()
        raise RuntimeError("ORBIT_STUDIO_BROWSER_PYTHON 실행 파일을 확인하세요.")
    if find_spec("playwright") is not None:
        return Path(sys.executable)
    for layout in ("Scripts/python.exe","bin/python"):
        path = ROOT / ".venv-browser" / layout
        if path.is_file():
            return path
    raise RuntimeError("브라우저 시험용 Python에 requirements-dev.txt와 Chromium을 준비하세요.")


def browser_environment():
    from checks.stage0_runtime import safe_state
    path = browser_python().parent.parent / "ms-playwright"
    env = os.environ.copy()
    scratch = safe_state(env["TEMP"])
    env["CHROME_LOG_FILE"] = str(scratch / "chromium.log")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH"))))
    if os.name == "nt":
        # Use the explicitly selected driver path without traversing restricted parent junctions.
        env["NODE_OPTIONS"] = (env.get("NODE_OPTIONS","")+" --preserve-symlinks-main --preserve-symlinks").strip()
    if path.is_dir():
        env.setdefault("PLAYWRIGHT_BROWSERS_PATH",str(path))
    return env
