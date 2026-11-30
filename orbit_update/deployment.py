"""Installed mode, operator login and isolated release checks."""
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import time
from urllib.parse import urlsplit


def replace(source, dest):
    for delay in (0.1,0.2,0.4,0.8,1.6,3.2,4.0,None):
        try:
            os.replace(source,dest)
            return
        except OSError as exc:
            if delay is None or getattr(exc,"winerror",None) not in (5,32,33) or dest.exists():
                raise
            time.sleep(delay)


def pip_hosts():
    hosts = []
    for value in (os.environ.get("PIP_INDEX_URL") or "https://pypi.org/simple",
                  os.environ.get("PIP_EXTRA_INDEX_URL","")):
        for url in value.split():
            try:
                host = urlsplit(url).hostname
            except ValueError:
                continue
            if host and re.fullmatch(r"[A-Za-z0-9.:-]+",host):
                hosts.append(host)
    return ", ".join(hosts) or "기본 색인"


def preflight(root,app,python,env):
    with TemporaryDirectory(dir=root,prefix="preflight-") as tmp:
        scratch = Path(tmp) / "state"
        try:
            result = subprocess.run([str(python),"-B","-m","stage2_web.cluster.preflight",str(root / "state")],
                                    env={**env,"ORBIT_STUDIO_STATE_DIR":str(scratch)}, cwd=app,
                                    capture_output=True,timeout=180)
            if result.returncode:
                message = result.stderr.decode("utf-8",errors="replace").strip().splitlines()
                diagnostic = message[-1] if message else ""
                if not re.fullmatch(r"사전 검사 실패 · [가-힣A-Za-z ·]+(?: \([A-Za-z]+\)| 실패|\.)", diagnostic):
                    diagnostic = f"새 버전 사전 검사 실패 (종료 코드 {result.returncode})"
                raise RuntimeError(diagnostic)
        except subprocess.TimeoutExpired:
            raise RuntimeError("새 버전 사전 검사 시간 초과") from None


def has_network_role(opener, url):
    try:
        with opener.open(url + "api/cluster/status", timeout=1) as response:
            status = json.load(response)
        return (isinstance(status, dict) and status.get("enabled") is True
                and status.get("role") in ("coordinator", "agent"))
    except (OSError, HTTPException, ValueError, RecursionError):
        return False


def login_url(root,port,started_ns,env):
    if env.get("ORBIT_STUDIO_CLUSTER_MODE") == "off":
        return None
    key_dir = Path(env.get("ORBIT_STUDIO_CLUSTER_KEY_DIR",root / "state" / "cluster-keys"))
    path = key_dir / "operator-login.txt"
    prefix = f"http://127.0.0.1:{port}/#cluster/login/"
    try:
        with path.open("rb") as stream:
            if os.fstat(stream.fileno()).st_mtime_ns < started_ns:
                return None
            value = stream.read(512).decode("ascii").strip()
        if re.fullmatch(re.escape(prefix)+r"[A-Za-z0-9_-]{43}",value):
            return value
    except (OSError,UnicodeError):
        pass
    return None
