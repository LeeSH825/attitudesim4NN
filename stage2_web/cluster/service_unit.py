"""Verify the worker tree of a Linux server in its systemd user service."""

import os
from pathlib import Path
import re
import subprocess

import psutil


_PROPERTIES = "Id,ControlGroup,KillMode,MainPID,InvocationID,ActiveState,SendSIGKILL"


def _failed(check):
    return {"ok": False, "reason": "service_unit_unavailable", "check": check}


def _cgroup(pid):
    return Path(f"/proc/{pid}/cgroup").read_text(encoding="utf-8")


def _location(text, uid):
    lines = text.splitlines()
    if len(lines) != 1 or not lines[0].startswith("0::/"):
        return _failed("cgroup_format")
    path = lines[0][3:]
    prefix = f"/user.slice/user-{uid}.slice/user@{uid}.service/"
    if not path.startswith(prefix):
        return _failed("not_service_unit")
    *slices, unit = path[len(prefix):].split("/")
    if any(not re.fullmatch(r"(?:[a-zA-Z0-9_.@:-]|\\x[0-9a-fA-F]{2})+\.slice", name) for name in slices):
        return _failed("not_service_unit")
    if not unit.endswith(".service"):
        return _failed("not_service_unit")
    if not re.fullmatch(r"orbit-studio-(?:node|test-[0-9a-f]+)\.service", unit):
        return _failed("unit_name")
    return {"ok": True, "unit": unit, "control_group": path}


def _current_location():
    try:
        return _location(_cgroup("self"), os.getuid())
    except (OSError, UnicodeError):
        return _failed("cgroup_format")


def _verify(location, output, pid, invocation):
    properties = dict(line.split("=", 1) for line in output.splitlines() if "=" in line)
    for key, expected, check in (
        ("Id", location["unit"], "id"), ("ControlGroup", location["control_group"], "control_group"),
        ("KillMode", "control-group", "kill_mode"), ("SendSIGKILL", "yes", "send_sigkill"),
        ("MainPID", str(pid), "main_pid"), ("InvocationID", invocation, "invocation_id"),
    ):
        if not expected or properties.get(key) != expected:
            return _failed(check)
    if properties.get("ActiveState") not in ("active", "activating"):
        return _failed("active_state")
    return {**location, "mechanism": "systemd_user_service", "kill_mode": "control-group", "main_pid": pid}


def attach():
    location = _current_location()
    if not location["ok"]:
        return location
    try:
        result = subprocess.run(
            ["systemctl", "--user", "show", location["unit"], "--property=" + _PROPERTIES],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            encoding="utf-8", timeout=10, check=True,
        )
    except (OSError, UnicodeError, subprocess.SubprocessError):
        return _failed("systemctl_unavailable")
    return _verify(location, result.stdout, os.getpid(), os.environ.get("INVOCATION_ID"))


def recheck(attached):
    location = _current_location()
    if not location["ok"] or location["control_group"] != attached["control_group"]:
        return _failed("cgroup_changed")
    return attached


def contains(pid):
    try:
        worker = psutil.Process(pid)
        return (_cgroup(pid) == _cgroup("self") and worker.create_time() >= psutil.Process().create_time()
                and worker.is_running())
    except (OSError, UnicodeError, ValueError, psutil.Error):
        return False
