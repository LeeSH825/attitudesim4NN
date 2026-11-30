"""Launch and collect only the transient user services allocated by this test node."""
import re
import secrets
import subprocess
import sys
import time
import unittest
from pathlib import Path


# Forward these settings by name. Values come from the test's launch environment.
SERVICE_ENV = (
    "ORBIT_TEST_NODE_ROOT", "ORBIT_STUDIO_STATE_DIR", "ORBIT_STUDIO_CLUSTER_KEY_DIR",
    "ORBIT_STUDIO_CLUSTER_MODE", "ORBIT_STUDIO_CLUSTER_HEARTBEAT_S", "ORBIT_STUDIO_CLUSTER_RESCAN_S",
    "ORBIT_STUDIO_CLUSTER_CACHE_DIR", "ORBIT_STUDIO_CLUSTER_PROVIDER_RATE_BYTES_S",
    "ORBIT_STUDIO_CLUSTER_CPU_BUDGET", "ORBIT_STAGE6_HEARTBEATS",
    "PYTHONDONTWRITEBYTECODE", "PYTHONUTF8", "PYTHONUNBUFFERED", "PYTHONPATH",
    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "TEMP", "TMP", "TMPDIR",
    "BSK_SUPPORT_DATA_CACHE", "MPLCONFIGDIR", "TORCH_HOME",
    "GITHUB_ACTIONS", "RUNNER_ENVIRONMENT", "RUNNER_TEMP",
)


def runner_settings(settings, parent):
    # The caller prepares these caches and the hosted runner identity. Other
    # optional node settings must have been set on this particular test node.
    shared = ("BSK_SUPPORT_DATA_CACHE", "MPLCONFIGDIR", "TORCH_HOME",
              "GITHUB_ACTIONS", "RUNNER_ENVIRONMENT", "RUNNER_TEMP")
    return {**{key: parent[key] for key in shared if key in parent}, **settings}


def systemctl(*args):
    return subprocess.run(["systemctl", "--user", *args], stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=25)


NO_USER_MANAGER = "systemctl --user 사용자 관리자에 연결할 수 없습니다."


def require_user_manager():
    try:
        available = systemctl("show", "--property=Version", "--value").returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        available = False
    if not available:
        raise unittest.SkipTest(NO_USER_MANAGER)


class TestUnits:
    def __init__(self):
        self.descriptions = {}
        self.current = None

    def command(self, argv, project, env, *, kill_mode="control-group", wrapper=False):
        require_user_manager()
        name = "orbit-studio-test-" + secrets.token_hex(16) + ".service"
        description = "Orbit Studio test " + secrets.token_hex(16)
        self.descriptions[name] = description
        self.current = name
        if wrapper:
            # The shell must remain the main process until its child returns.
            argv = ["/bin/sh", "-c", '"$@"; result=$?; exit "$result"', "orbit-test-wrapper", *argv]
        exports = [arg for key in SERVICE_ENV if key in env for arg in ("-E", key)]
        if env.get("GITHUB_ACTIONS") == "true" and env.get("RUNNER_ENVIRONMENT") == "github-hosted":
            # setup-python's shared libpython lives under its own installation.
            exports.extend(("-E", "LD_LIBRARY_PATH=" + str(Path(sys.base_prefix) / "lib")))
        return ["systemd-run", "--user", "--pipe", "--quiet", "--wait", "--collect",
                "--expand-environment=no",
                "--unit=" + name, "--description=" + description, "--service-type=exec", "-p", "KillMode=" + kill_mode,
                "-p", "KillSignal=SIGINT", "-p", "SendSIGKILL=yes", "-p", "TimeoutStopSec=15",
                "--working-directory=" + str(project), *exports, "--", *argv]

    def main_pid(self):
        result = systemctl("show", self.current, "--property=Description,MainPID")
        props = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
        if (result.returncode or props.get("Description") != self.descriptions[self.current]
                or not re.fullmatch(r"[1-9][0-9]*", props.get("MainPID", ""))):
            raise AssertionError("시험 단위 MainPID를 확인하지 못했습니다.")
        return int(props["MainPID"])

    def kill(self):
        if self.owns(self.current):
            systemctl("kill", "--kill-whom=main", "--signal=SIGKILL", self.current).check_returncode()

    def _listed(self):
        result = systemctl("list-units", "orbit-studio-test-*", "--all", "--plain",
                           "--no-legend", "--no-pager")
        if result.returncode:
            raise AssertionError("시험 단위 목록 조회 실패")
        return {line.split()[0] for line in result.stdout.splitlines() if line.strip()}

    def owns(self, unit):
        if unit not in self.descriptions:
            return False
        # A failed systemd-run (including a name collision) does not own the
        # existing service. Check the independent launch marker before signaling.
        result = systemctl("show", unit, "--property=Description", "--value")
        if result.returncode:
            if unit in self._listed():
                raise AssertionError("시험 단위의 소유 표식을 조회하지 못했습니다.")
            return False
        return result.stdout.strip() == self.descriptions[unit]

    def remaining(self):
        return {unit for unit in self._listed() & self.descriptions.keys() if self.owns(unit)}

    def wait_for_collection(self):
        deadline = time.monotonic() + 5
        while remaining := self.remaining():
            if time.monotonic() >= deadline:
                return remaining
            time.sleep(.1)
        return set()

    def cleanup(self, *, after_force=False):
        if not self.descriptions:
            return
        remaining = self.wait_for_collection() if after_force else self.remaining()
        intervened = False
        for unit in remaining:
            if self.owns(unit):
                intervened = True
                if systemctl("stop", unit).returncode and self.owns(unit):
                    systemctl("kill", "--kill-whom=all", "--signal=SIGKILL", unit)
        if self.wait_for_collection():
            raise AssertionError("시험이 만든 systemd 단위가 정리 후에도 남았습니다.")
        self.descriptions.clear()
        self.current = None
        if after_force and intervened:
            raise AssertionError("주 프로세스 강제 종료 후 시험 단위를 정리 단계에서 종료했습니다.")
