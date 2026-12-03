"""다섯 개의 로컬 웹 서버를 독립 상태로 시작해 실제 등록·폐기·재시작을 검증한다."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
from http.client import HTTPConnection, HTTPSConnection
import json
import os
from pathlib import Path
import re
import shutil
import socket
import sqlite3
import ssl
import subprocess
import sys
import tempfile
from threading import Barrier, Thread
import time
import unittest

from checks.stage0_runtime import PROJECT, safe_state
from stage2_web.cluster.ledger import read_ledger, verify_chain


LOCAL = "127.0.0.1"
PREFIX = "/api/cluster/"
# The network fixtures exercise real workers, with the separate import check covered by its own tests.
READY_TRAINING = """
if any(flag == "-m" and module in ("stage2_web.server", "stage2_web")
       for flag, module in zip(sys.orig_argv, sys.orig_argv[1:])):
    from stage2_web.stage9_jobs import DEFAULT_READINESS
    DEFAULT_READINESS._status = {"state": "ready"}
"""
# sitecustomize runs inside the actual '-m stage2_web.server' interpreter. Failing
# preflight must stop Python, since Python normally ignores a sitecustomize exception.
CHILD_SETUP = """
import _thread, os, pathlib, sys, threading, time
try:
    if sys.platform == "linux":
        import signal
        if signal.getsignal(signal.SIGINT) == signal.SIG_IGN:
            signal.signal(signal.SIGINT, signal.default_int_handler)
    from checks.stage0_runtime import PROJECT, check_runtime_paths, safe_state
    root = safe_state(os.environ["ORBIT_TEST_NODE_ROOT"])
    state = safe_state(os.environ["ORBIT_STUDIO_STATE_DIR"])
    keys = safe_state(os.environ["ORBIT_STUDIO_CLUSTER_KEY_DIR"])
    temp = safe_state(os.environ["TEMP"])
    if (state != root / "state" or keys != root / "keys" or temp != root / "temp"
            or any(pathlib.Path(os.environ[k]).resolve() != temp for k in ("TMP", "TMPDIR"))):
        raise ValueError("시험 노드 경로 불일치")
    check_runtime_paths(state)
    if sys.platform == "linux" and "stage2_web.server" in sys.orig_argv:
        (root / "server-pid").write_text(str(os.getpid()), encoding="ascii")
    if keys.is_relative_to(PROJECT):
        # An installed app and its keys have disjoint roots. Simulate this
        # layout only in the isolated test process under a source tree's .tmp.
        from stage2_web.cluster import config
        config.PROJECT_ROOT = root / "app"
    if os.environ.get("ORBIT_STAGE6_HEARTBEATS") and "stage2_web.server" in sys.orig_argv:
        from checks.stage6_heartbeat_probe import install
        install(os.environ["ORBIT_STAGE6_HEARTBEATS"], int(root.name))
    def interrupt():
        while not (root / "stop").exists():
            time.sleep(.1)
        _thread.interrupt_main()
    if "stage2_web.server" in sys.orig_argv:
        threading.Thread(target=interrupt, daemon=True).start()
except BaseException:
    os.write(2, b"cluster test child preflight failed\\n")
    os._exit(74)
""" + READY_TRAINING


def wait_for(name, probe, timeout=12):
    deadline = time.monotonic() + timeout
    while True:
        result = probe()
        if result:
            return result
        if time.monotonic() >= deadline:
            raise AssertionError(name + " 시간 초과")
        time.sleep(0.08)


def hashes(folder):
    return {p.relative_to(folder): hashlib.sha256(p.read_bytes()).digest()
            for p in folder.rglob("*") if p.is_file()}


def http(connection, method, path, data=None, headers=None):
    try:
        body = None if data is None else json.dumps(data, ensure_ascii=False).encode("utf-8")
        connection.request(method, path, body, headers or {})
        response = connection.getresponse()
        return response.status, json.load(response), response.getheader("Set-Cookie", "")
    finally:
        connection.close()


def safe_reason(body):
    value = body.get("reason")
    return value if isinstance(value, str) and re.fullmatch(r"[a-z_]{1,64}", value) else "unknown"


class Node:
    def __init__(self, parent, number, secrets):
        self.number = number
        self.root = safe_state(parent / str(number))
        self.state = safe_state(self.root / "state")
        self.keys = safe_state(self.root / "keys")
        self.temp = safe_state(self.root / "temp")
        self.temp.mkdir(parents=True)
        (self.temp / "sitecustomize.py").write_text(CHILD_SETUP, encoding="utf-8")
        self.cluster = self.state / "runtime" / "cluster"
        self.secrets = secrets
        self.extra_env = {}
        self.logs = []
        self.process = None
        self.port = None
        self.cookie = self.csrf = ""
        self.units = None
        if sys.platform == "linux":
            from checks.stage7_test_units import TestUnits
            self.units = TestUnits()

    def start(self, mode="on", *, port=0, direct_python=False, separate_console_group=False,
              outside_unit=False, kill_mode="control-group", wrapper=False):
        (self.root / "stop").unlink(missing_ok=True)
        self.cookie = self.csrf = ""
        self.port = None
        settings = {"ORBIT_TEST_NODE_ROOT": str(self.root),
               "ORBIT_STUDIO_STATE_DIR": str(self.state), "ORBIT_STUDIO_CLUSTER_KEY_DIR": str(self.keys),
               "ORBIT_STUDIO_CLUSTER_HEARTBEAT_S": "0.5",
               "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1",
               "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
               "PYTHONPATH": os.pathsep.join(map(str, (self.temp, PROJECT))),
               **dict.fromkeys(("TEMP", "TMP", "TMPDIR"), str(self.temp)), **self.extra_env}
        if mode is not None:
            settings["ORBIT_STUDIO_CLUSTER_MODE"] = mode
        env = {**os.environ, **settings}
        if mode is None:
            env.pop("ORBIT_STUDIO_CLUSTER_MODE", None)
        env.pop("ORBIT_STUDIO_INSTALL_ROOT", None)
        command = [sys.executable, "-B", "-m", "stage2_web.server", "--port", str(port)]
        if self.units and mode != "off" and not outside_unit:
            from checks.stage7_test_units import runner_settings
            if mode is None:
                # A user service can inherit the user manager's environment independently of this shell.
                command = ["/usr/bin/env", "-u", "ORBIT_STUDIO_CLUSTER_MODE", *command]
            command = self.units.command(command, PROJECT, runner_settings(settings, os.environ),
                                         kill_mode=kill_mode, wrapper=wrapper)
        elif direct_python and os.name == "nt":
            command[0] = sys._base_executable
            env["__PYVENV_LAUNCHER__"] = sys.executable
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" and separate_console_group else 0
        self.process = subprocess.Popen(command, cwd=PROJECT, env=env, stdin=subprocess.DEVNULL, creationflags=flags,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        pipe = self.process.stdout

        def drain():
            with pipe:
                for line in pipe:
                    self.logs.append(line)
                    match = re.fullmatch(rb"Orbit Studio: http://127\.0\.0\.1:(\d+)/", line.strip())
                    if match:
                        self.port = int(match[1])

        self.reader = Thread(target=drain, daemon=True)
        self.reader.start()

        def ready():
            if self.process.poll() is not None:
                raise AssertionError(f"{self.number}번 종료 ({self.process.returncode})")
            if self.port is None:
                return False
            try:
                status, data = self.raw("status")
                return status == 200 and data.get("enabled") == (mode != "off")
            except (OSError, ValueError):
                return False

        wait_for(f"{self.number}번 시작", ready, 90)
        if self.units and self.units.current and not wrapper:
            if self.server_pid() != self.units.main_pid():
                raise AssertionError("시험 서버 PID가 이 단위의 MainPID와 다릅니다.")
        if mode != "off":
            self.login()
            status = self.ok("status")
            if (Path(status["state_dir"]).resolve() != self.cluster
                    or Path(status["key_dir"]).resolve() != self.keys):
                raise AssertionError("서버의 실제 상태와 키 경로가 시험 격리 경로를 벗어났습니다.")

    def remember_login(self):
        link = (self.keys / "operator-login.txt").read_text(encoding="utf-8").strip()
        prefix = f"http://{LOCAL}:{self.port}/#cluster/login/"
        if not link.startswith(prefix):
            raise AssertionError("운영자 로그인 파일 형식 불일치")
        code = link[len(prefix):]
        self.secrets.add(code)
        return code

    def login(self):
        self.csrf = self.ok("session", {"code": self.remember_login()})["csrf"]
        self.secrets.update((self.csrf, self.cookie.split("=", 1)[1]))
        self.remember_login()  # The replacement code must also be absent from logs and databases.

    def raw(self, action, data=None, csrf=True, *, timeout=6):
        path = action if action.startswith("/") else PREFIX + action
        headers = {"Content-Type": "application/json", "Origin": f"http://{LOCAL}:{self.port}"}
        if self.cookie:
            headers["Cookie"] = self.cookie
        if csrf and self.csrf:
            headers["X-Orbit-CSRF"] = self.csrf
        code, body, cookie = http(HTTPConnection(LOCAL, self.port, timeout=timeout),
                                  "GET" if data is None else "POST", path, data, headers)
        if b"PRIVATE KEY" in json.dumps(body).encode():
            raise AssertionError("로컬 웹 응답에 개인 키가 포함되었습니다.")
        if cookie:
            self.cookie = cookie.split(";", 1)[0]
        return code, body

    def ok(self, action, data=None):
        code, body = self.raw(action, data)
        if not 200 <= code < 300:
            raise AssertionError(f"{self.number}번 {action}, HTTP {code}, {safe_reason(body)}")
        return body

    def invite(self, ttl=86400):
        result = self.ok("invite", {"ttl_s": ttl, "memo": "등록 시험"})
        self.secrets.add(result["invite_code"])
        return result

    def agent(self):
        uri = (self.cluster / "agent.sqlite3").as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            return json.loads(db.execute("SELECT document FROM agent_state WHERE id=1").fetchone()[0])

    def client_context(self):
        identity = self.agent()
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.load_verify_locations(cadata=identity["ca_certificate"])
        name = identity["key_name"]
        context.load_cert_chain(self.cluster / (name + ".crt"), self.keys / name)
        return context

    def server_pid(self):
        if self.units:
            return int((self.root / "server-pid").read_text(encoding="ascii"))
        return self.process.pid

    def stop(self, force=False):
        if self.units and self.units.current:
            try:
                if self.process and self.process.poll() is None:
                    if force:
                        self.units.kill()
                    else:
                        (self.root / "stop").touch()
                    self.process.wait(25)
                    if not force and self.process.returncode:
                        raise AssertionError(f"{self.number}번 정상 종료 실패 ({self.process.returncode})")
            finally:
                try:
                    self.units.cleanup(after_force=force)
                finally:
                    if self.process:
                        self.process.wait(10)
                        if getattr(self, "reader", None) and self.reader.ident is not None:
                            self.reader.join(timeout=4)
                        self.process = None
            return
        if not self.process:
            return
        try:
            if self.process.poll() is None:
                if force:
                    self.process.kill()
                else:
                    (self.root / "stop").touch()
                self.process.wait(10)
                if not force and self.process.returncode != 0:
                    raise AssertionError(f"{self.number}번 정상 종료 실패 ({self.process.returncode})")
        finally:
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait(5)
            if getattr(self, "reader", None) and self.reader.ident is not None:
                self.reader.join(timeout=4)
            self.process = None


class ClusterProcessesTest(unittest.TestCase):
    def test_registration_with_five_independent_web_servers(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        if "ORBIT_STUDIO_CLUSTER_KEY_DIR" in os.environ:
            safe_state(os.environ["ORBIT_STUDIO_CLUSTER_KEY_DIR"])
        root = Path(tempfile.mkdtemp(prefix="stage1-e2e-", dir=safe_state(os.environ["TEMP"])))
        secrets = set()
        nodes = []
        try:
            for number in range(1, 6):
                nodes.append(Node(root, number, secrets))
            self.exercise(*nodes)
        except BaseException:
            # Only fixed protocol paths, status codes, and known startup labels
            # are diagnostic. Withhold all other output, including unknown tokens.
            for node in nodes:
                tail = []
                for raw in node.logs[-12:]:
                    line = raw.decode("utf-8", "replace").strip()
                    if re.fullmatch(r"cluster (GET|POST) /(?:v1/[a-z/]+|unknown) [1-5][0-9]{2}", line):
                        tail.append(line)
                    elif line.startswith("Orbit Studio:"):
                        tail.append("로컬 웹 시작")
                    elif match := re.match(r'^File ".*[/\\]([a-zA-Z_]+\.py)", line (\d+)', line):
                        tail.append(f"{match[1]} {match[2]}행")
                    elif match := re.match(r"^(\w+(?:Error|Exception)):(?: \[(WinError \d+)\])?", line):
                        tail.append(" ".join(part for part in match.groups() if part))
                    elif match := re.search(r'"(GET|POST) /api/cluster/ (\d{3})"', line):
                        tail.append("로컬 " + " ".join(match.groups()))
                    else:
                        tail.append("[비공개 로그 행]")
                print(f"{node.number}번 로그 꼬리 " + " | ".join(tail), file=sys.stderr)
            raise
        finally:
            for node in nodes:
                node.stop(force=True)
            deadline = time.monotonic() + 5
            while True:
                try:
                    shutil.rmtree(root)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(.1)

    def exercise(self, first, second, third, fourth, fifth):
        nodes = (first, second, third, fourth, fifth)
        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(Node.start, nodes))
        first.ok("network", {"name": "시험", "label": "1번", "advertise_host": LOCAL, "bind_host": LOCAL, "port": 0})
        status = first.ok("status")
        endpoint, fingerprint = status["endpoint"], status["ca_fingerprint"]
        self.assertRegex(fingerprint, r"^[a-f0-9]{64}$")
        host, port = endpoint.split(":")
        self.assertEqual(host, LOCAL)
        port = int(port)
        self.assertGreater(port, 0)

        def node_row(node):
            return next((n for n in first.ok("nodes")["nodes"] if n["label"] == f"{node.number}번"), {})

        def online(node):
            def observed():
                row = node_row(node)
                return row if row.get("state") == "online" else None
            return wait_for(f"{node.number}번 heartbeat", observed)

        def join(node, code, ca=fingerprint, success=True):
            data = {"label": f"{node.number}번", "invite_code": code, "endpoint": endpoint, "ca_fingerprint": ca}
            return node.ok("join", data) if success else node.raw("join", data)

        def reason(response, expected, status=None):
            code, data = response
            self.assertGreaterEqual(code, 400)
            if status:
                self.assertEqual(code, status)
            self.assertEqual(safe_reason(data), expected)

        def wire(context, path, data=None):
            return http(HTTPSConnection(LOCAL, port, timeout=5, context=context),
                        "GET" if data is None else "POST", path, data, {"Content-Type": "application/json"})[:2]

        self.assertEqual(online(first)["node_id"], first.ok("status")["node_id"])
        original = first.invite()
        wrong_pin = ("0" if fingerprint[0] != "0" else "1") + fingerprint[1:]
        mismatch = join(second, original["invite_code"], wrong_pin, False)
        reason(mismatch, "ca_fingerprint_mismatch")
        self.assertEqual(mismatch[1]["ca_fingerprint"], fingerprint)
        self.assertEqual({f.name for f in second.keys.iterdir()}, {"operator-login.txt"})
        self.assertEqual(first.ok("enrollments")["enrollments"], [])

        request = join(second, original["invite_code"])
        pending = first.ok("enrollments")["enrollments"]
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["public_key_sha256"], request["public_key_sha256"])
        self.assertEqual(second.ok("status")["public_key_sha256"], pending[0]["public_key_sha256"])
        first.ok("approve", {"enrollment_id": request["enrollment_id"], "permissions": ["read"]})
        second_id = online(second)["node_id"]
        self.assertEqual(second.ok("status")["node_id"], second_id)
        reason(join(third, original["invite_code"], success=False), "invite_consumed")
        expired = first.invite(1)
        time.sleep(1.1)
        reason(join(third, expired["invite_code"], success=False), "invite_expired")
        request = join(third, first.invite()["invite_code"])
        first.ok("approve", {"enrollment_id": request["enrollment_id"], "permissions": ["read", "submit"]})
        third_id = online(third)["node_id"]
        first_id = first.ok("status")["node_id"]
        self.assertEqual(len({first_id, second_id, third_id}), 3)

        reason(second.raw("jobs", {}), "permission_denied", 403)
        reason(third.raw("jobs", {}), "invalid_request", 400)
        def remote_submissions():
            return sum(b"cluster POST /v1/jobs " in line for line in first.logs)
        self.assertEqual(remote_submissions(), 0)  # Local permission and document checks precede relay.
        submissions = remote_submissions()
        reason(second.raw("jobs", {}, csrf=False), "csrf_failed", 403)
        self.assertEqual(remote_submissions(), submissions)
        for node in nodes:
            self.assertEqual(node.ok("/api/jobs")["jobs"], [])
            self.assertEqual(node.ok("/api/stage9")["jobs"], [])
            self.assertEqual(node.ok("/api/stage9/groups")["groups"], [])

        shared = first.invite()
        barrier = Barrier(2, timeout=5)
        def join_together(node):
            barrier.wait()
            return join(node, shared["invite_code"])
        def approve_together(request):
            barrier.wait()
            return first.raw("approve", {"enrollment_id": request["enrollment_id"], "permissions": ["read"]})
        with ThreadPoolExecutor(max_workers=2) as pool:
            requests = list(pool.map(join_together, (fourth, fifth)))
            self.assertEqual(len(first.ok("enrollments")["enrollments"]), 2)
            approvals = list(pool.map(approve_together, requests))
        first.stop(force=True)  # Immediately after both responses, before any ledger inspection.
        success = [index for index, (code, _) in enumerate(approvals) if 200 <= code < 300]
        self.assertEqual(len(success), 1)
        winner = (fourth, fifth)[success[0]]
        loser = (fourth, fifth)[1 - success[0]]
        reason(approvals[1 - success[0]], "invite_consumed")
        first.start()
        db = first.cluster / "coordinator.sqlite3"
        rows = read_ledger(db)
        self.assertTrue(verify_chain(rows)["ok"])
        records = [json.loads(row["entry_json"]) for row in rows]
        self.assertEqual(sum(e["kind"] == "invite_consumed" and e["subject"] == shared["invite_id"] for e in records), 1)
        winner_id = online(winner)["node_id"]
        self.assertEqual(sum(e["kind"] == "certificate_issued" and e["data"].get("node_id") == winner_id for e in records), 1)
        wait_for("진 가입 요청의 거절 통지", lambda: loser.ok("status").get("reason") == "enrollment_rejected")
        self.assertIsNone(loser.agent().get("certificate"))

        old_cert = second.agent()["certificate"]
        second.stop()
        second.start()
        self.assertEqual(online(second)["node_id"], second_id)
        self.assertEqual(second.agent()["certificate"], old_cert)
        first.stop()
        first.start()
        self.assertEqual(first.ok("status")["endpoint"], endpoint)
        self.assertEqual(online(first)["node_id"], first_id)
        online(second)
        online(third)
        self.assertEqual({n["node_id"] for n in first.ok("nodes")["nodes"]},
                         {first_id, second_id, third_id, winner_id})

        first.ok("revoke", {"node_id": third_id})
        revoked = node_row(third)
        wait_for("폐기 통지", lambda: third.ok("status").get("state") == "revoked")
        self.assertEqual(third.ok("status")["reason"], "certificate_revoked")
        self.assertEqual(node_row(third)["last_seen"], revoked["last_seen"])
        self.assertIsNotNone(revoked["last_seen"])
        self.assertTrue(revoked["capabilities"])
        self.assertEqual(wire(second.client_context(), "/v1/nodes")[0], 200)
        recs = [json.loads(row["entry_json"]) for row in read_ledger(db)]
        revocation_seq = next(e["seq"] for e in recs if e["kind"] == "node_revoked" and e["subject"] == third_id)
        wait_for("증인의 폐기 순번", lambda: second.agent()["witness"]["head"]["seq"] >= revocation_seq)

        old_context = second.client_context()
        old_key = second.keys / second.agent()["key_name"]
        second.ok("renew", {})
        wait_for("갱신 확인과 이전 키 삭제", lambda: second.agent()["certificate"] != old_cert and not old_key.exists())
        self.assertEqual(online(second)["node_id"], second_id)
        self.assertEqual(wire(second.client_context(), "/v1/nodes")[0], 200)
        reason(wire(old_context, "/v1/nodes"), "certificate_revoked")
        recs = [json.loads(row["entry_json"]) for row in read_ledger(db)]
        self.assertTrue(any(e["kind"] == "certificate_revoked" and e["data"].get("reason") == "superseded"
                            for e in recs))

        maximum = second.agent()["witness"]["head"]["seq"]
        second.stop()
        second.start()
        online(second)
        identity = second.agent()
        self.assertGreaterEqual(identity["witness"]["head"]["seq"], maximum)
        wait_for("조정자의 최신 증인 저장", lambda: node_row(second)["witness_seq"] == len(read_ledger(db)))
        old_row = node_row(second)
        forged = identity["witness"]
        forged["head"]["seq"] += 100
        capabilities = old_row["capabilities"]
        reason(wire(second.client_context(), "/v1/heartbeat", {"protocol_version": 1,
                    "app_version": capabilities["app_version"], "capabilities": capabilities,
                    "witness": forged}), "invalid_witness", 400)
        self.assertEqual(node_row(second)["witness_seq"], old_row["witness_seq"])

        second.stop(force=True)
        last = node_row(second)
        wait_for("오프라인 판정", lambda: node_row(second)["state"] == "offline")
        offline = node_row(second)
        self.assertEqual(offline["last_seen"], last["last_seen"])
        self.assertEqual(offline["capabilities"], last["capabilities"])
        for node in (third, fourth, fifth, first):
            node.stop()
        before = hashes(first.cluster)
        key_hashes = hashes(first.keys)
        first.start(mode="off")
        self.assertEqual(first.ok("status"), {"enabled": False})
        with socket.socket() as socket_check:
            socket_check.settimeout(.25)
            self.assertNotEqual(socket_check.connect_ex((LOCAL, port)), 0)
        first.stop()
        self.assertTrue(before)
        self.assertEqual(hashes(first.cluster), before)
        self.assertEqual(hashes(first.keys), key_hashes)
        for node in nodes:
            needles = [s.encode() for s in node.secrets] + [b"PRIVATE KEY"]
            def assert_clean(data):
                self.assertFalse(any(needle in data for needle in needles), "비밀 값이 상태 또는 로그에 남았습니다.")
            assert_clean(b"".join(node.logs))
            for path in node.root.rglob("*"):
                if path.is_file() and not path.is_relative_to(node.keys):
                    assert_clean(path.read_bytes())


if __name__ == "__main__":
    unittest.main()
