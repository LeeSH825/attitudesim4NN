"""Run one acceptance round against the reviewer's dedicated Linux service and UI tunnel."""

import argparse
from base64 import b64decode
from contextlib import contextmanager, ExitStack
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
from http.client import HTTPConnection
import ipaddress
import json
from pathlib import Path
import re
import secrets
import shlex
import subprocess
import sys
import tempfile
from threading import Lock
import time

from checks.cluster_harness import (
    Network, PrivateDiagnostics, TrainingNode, audit_outputs, preflight, report_destination, write_report,
)
from checks.stage0_runtime import generation_payload, safe_state
from checks.stage6_results import read_part
from checks.test_stage1_cluster_e2e import LOCAL, PREFIX, http, safe_reason
from checks.test_stage2_inventory_e2e import completed, isolate_caches, support_source
from checks.test_stage4_jobs_e2e import cleanup_tree, short_generation


CODE_SHA256 = "0f0f7877adbb623937542ce823febff507e6723b492a9fa13a47381e777fd058"
ID = r"[a-f0-9]{32}"
DIGEST = r"[a-f0-9]{64}"
COMPONENT = r"[A-Za-z0-9_][A-Za-z0-9._-]*"
NODE_ID = r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}"


class RoundError(Exception):
    """Messages are fixed driver diagnostics, never shell, HTTP or credential contents."""


def require(ok, message):
    if not ok:
        raise RoundError(message)


def identifier(value, pattern=ID):
    require(isinstance(value, str) and re.fullmatch(pattern, value), "식별자 형식 불일치")
    return value


def shell_args(value):
    try:
        args = json.loads(value)
    except ValueError:
        args = None
    if not isinstance(args, list) or not args or not all(
        isinstance(a, str) and a and not any(c in a for c in "\0\r\n") for a in args
    ):
        raise argparse.ArgumentTypeError("원격 셸은 비어 있지 않은 JSON 문자열 목록이어야 합니다.")
    return [*args, "bash", "-s"]


def poll(title, probe, seconds=120):
    deadline = time.monotonic() + seconds
    while True:
        result = probe()
        if result:
            return result
        if time.monotonic() >= deadline:
            raise RoundError(title + " 시간 초과")
        time.sleep(.5)


class Remote:
    """Only fixed operations use the shell. Output is consumed in memory even on failure."""
    def __init__(self, args):
        self.command = args.remote_shell
        self.unit = identifier(args.remote_unit, r"orbit-studio-(?:node|test-[a-f0-9]+)\.service")
        label = identifier(args.run_label, COMPONENT)
        root = args.remote_root
        if root.startswith("~/"):
            prefix, suffix = '"$HOME"/', root[2:]
        else:
            require(root.startswith("/"), "원격 루트는 절대 경로나 ~/ 아래여야 합니다.")
            prefix, suffix = "/", root[1:]
        require(all(re.fullmatch(COMPONENT, s) for s in suffix.split("/")), "잘못된 원격 루트")
        self.header = (
            "set -eu\numask 077\nexport LC_ALL=C TZ=UTC0\n"
            f"root={prefix}{shlex.quote(suffix)}\nunit={shlex.quote(self.unit)}\n"
            f'run="$root/runs/{label}"\n'
            '[[ "$(cd -P -- "$root" && pwd -P)" == "$root" ]]\n'
        )
        self.run_path = None

    def call(self, operation, *, timeout=30):
        try:
            result = subprocess.run(self.command, input=(self.header + operation + "\n").encode(),
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
        except (OSError, subprocess.SubprocessError):
            raise RoundError("원격 셸 호출 실패") from None
        require(result.returncode == 0, "원격 셸의 단계 조건 또는 명령 실패")
        try:
            return result.stdout.decode("utf-8").strip()
        except UnicodeError:
            raise RoundError("원격 응답 형식 불일치") from None

    def prepare(self):
        # Read the simple EnvironmentFile as data. No sourcing or local copying of its contents.
        self.run_path = self.call("""
[[ "$(systemctl --user show "$unit" -p LoadState --value)" == loaded ]]
[[ "$(systemctl --user show "$unit" -p ActiveState --value)" == inactive ]]
[[ -f "$root/node.env" && ! -L "$root/node.env" && ! -L "$root/runs" ]]
[[ ! -L "$run" && ( ! -e "$run" || -d "$run" ) ]]
[[ ! -e "$run/state" && ! -L "$run/state" && ! -e "$run/keys" && ! -L "$run/keys" ]]
lines=()
state=0
keys=0
while IFS= read -r line || [[ -n "$line" ]]; do
    case "$line" in
        ORBIT_STUDIO_STATE_DIR=*) line="ORBIT_STUDIO_STATE_DIR=$run/state"; ((state+=1)) ;;
        ORBIT_STUDIO_CLUSTER_KEY_DIR=*) line="ORBIT_STUDIO_CLUSTER_KEY_DIR=$run/keys"; ((keys+=1)) ;;
    esac
    lines+=("$line")
done < "$root/node.env"
[[ "$state" == 1 && "$keys" == 1 ]]
mkdir -p -- "$run"
printf '%s\\n' "${lines[@]}" > "$root/node.env"
printf '%s\\n' "$run"
""")
        require(self.run_path.startswith("/") and "\n" not in self.run_path, "원격 회차 경로 불일치")

    def control(self, action):
        require(action in ("start", "stop"), "알 수 없는 단위 동작")
        # A cleanup/retry must still refer to the dedicated state for this round.
        self.call("""
envfile=$(cat -- "$root/node.env")
[[ $'\\n'"$envfile"$'\\n' == *$'\\n'"ORBIT_STUDIO_STATE_DIR=$run/state"$'\\n'* ]]
[[ $'\\n'"$envfile"$'\\n' == *$'\\n'"ORBIT_STUDIO_CLUSTER_KEY_DIR=$run/keys"$'\\n'* ]]
""" + f'systemctl --user {action} "$unit"', timeout=50)

    def properties(self):
        text = self.call('systemctl --user show "$unit" -p ActiveState -p MainPID -p ControlGroup -p InvocationID')
        return dict(line.split("=", 1) for line in text.splitlines() if "=" in line)

    def login_link(self):
        return self.call('cat -- "$run/keys/operator-login.txt"')

    def original_sha(self, local, filename):
        identifier(local)
        require(filename in ("results.zip", "best.pt", "pretrain_selected.pt"), "잘못된 결과 파일 종류")
        folder = "runtime/jobs" if filename == "results.zip" else "runs/web_stage9"
        output = self.call(f'sha256sum -- "$run/state/{folder}/{local}/{filename}"')
        return identifier(output.partition(" ")[0], DIGEST)

    def processes(self, group, pids=None):
        identifier(group, r"/user\.slice/(?:[a-zA-Z0-9@_.:-]+/)*orbit-studio-[a-z0-9-]+\.service")
        path = shlex.quote("/sys/fs/cgroup" + group + "/cgroup.procs")
        if pids is None:
            select = f'[[ -e {path} ]] || exit 0\nmapfile -t pids < {path}\n'
        else:
            require(pids and all(type(p) is int and p > 1 for p in pids), "잘못된 PID 집합")
            select = "pids=(" + " ".join(map(str, sorted(pids))) + ")\n"
        return parse_processes(self.call(select + '''
[[ ${#pids[@]} -gt 0 ]] || exit 0
IFS=,
status=0
COLUMNS=131072 ps -o pid=,lstart=,args= -p "${pids[*]}" || status=$?
[[ $status == 0 || $status == 1 ]]
'''))

    def kill_main(self, unit_data, invocation):
        pid = unit_data["main_pid"]
        require(type(pid) is int and pid > 1 and unit_data["unit"] == self.unit, "시험 단위 MainPID 불일치")
        identifier(invocation)
        self.call(f'''
[[ "$(systemctl --user show "$unit" -p InvocationID --value)" == {invocation} ]]
[[ "$(systemctl --user show "$unit" -p MainPID --value)" == {pid} ]]
kill -9 {pid}
''')


def parse_processes(text):
    rows = {}
    for line in text.splitlines():
        parts = line.split(None, 6)
        require(len(parts) == 7 and parts[0].isdigit(), "원격 프로세스 표 형식 불일치")
        rows[int(parts[0])] = (" ".join(parts[1:6]), parts[6])
    return rows


def worker_pids(rows, directory):
    # The remote path may have a space. ps emits a flat command line, so match the
    # exact Python module invocation and its complete, known final argument.
    suffix = " -B -m stage2_web.stage9_worker " + directory
    return {pid for pid, (_, args) in rows.items() if args.endswith(suffix)}


class RemoteUI:
    def __init__(self, forwarded_port, remote, credentials):
        self.port = forwarded_port
        self.remote = remote
        self.credentials = credentials
        self.cookie = self.csrf = ""

    def login(self):
        def link_ready():
            try:
                return self.remote.login_link()
            except RoundError:
                return None
        link = poll("운영자 로그인 파일", link_ready)
        match = re.fullmatch(r"http://127\.0\.0\.1:(\d+)/#cluster/login/([A-Za-z0-9_-]+)", link)
        require(match and 0 < int(match[1]) <= 65535, "운영자 로그인 파일 형식 불일치")
        self.authority = f"{LOCAL}:{int(match[1])}"
        self.cookie = self.csrf = ""

        def listening():
            try:
                return self.raw("status")[0] == 200
            except (OSError, ValueError):
                return False
        poll("원격 UI", listening)
        # On restart the old login file can outlive the old server briefly.
        prefix = "http://" + self.authority + "/#cluster/login/"
        fresh = self.remote.login_link()
        require(fresh.startswith(prefix), "원격 로그인 주소 변경")
        code = identifier(fresh[len(prefix):], r"[A-Za-z0-9_-]+")
        self.credentials.add(code)
        self.csrf = self.ok("session", {"code": code})["csrf"]
        require(self.cookie.startswith("orbit_operator=") and self.csrf, "원격 운영자 세션 실패")
        self.credentials.update((self.cookie.partition("=")[2], self.csrf))
        rotated = self.remote.login_link().partition("/#cluster/login/")[2]
        require(rotated and rotated != code, "운영자 로그인 코드가 갱신되지 않았습니다.")
        self.credentials.add(rotated)
        status = self.ok("status")
        require(status.get("state_dir") == self.remote.run_path + "/state/runtime/cluster"
                and status.get("key_dir") == self.remote.run_path + "/keys", "원격 서버가 다른 회차 경로를 사용합니다.")

    def raw(self, action, data=None):
        headers = {"Content-Type": "application/json", "Host": self.authority,
                   "Origin": "http://" + self.authority}
        if self.cookie:
            headers["Cookie"] = self.cookie
        if self.csrf:
            headers["X-Orbit-CSRF"] = self.csrf
        path = action if action.startswith("/") else PREFIX + action
        status, body, cookie = http(HTTPConnection(LOCAL, self.port, timeout=12),
                                    "GET" if data is None else "POST", path, data, headers)
        if cookie:
            self.cookie = cookie.split(";", 1)[0]
        return status, body

    def ok(self, action, data=None):
        status, body = self.raw(action, data)
        require(200 <= status < 300, f"원격 UI HTTP {status} ({safe_reason(body)})")
        return body

    def protection(self):
        def attached():
            execution = self.ok("execution")
            require(execution.get("state") != "blocked", "원격 실행 큐 차단")
            if execution.get("state") != "open":
                return None
            job = execution["job_object"]
            require(job.get("ok") is True and job.get("mechanism") == "systemd_user_service"
                    and job.get("kill_mode") == "control-group" and job.get("unit") == self.remote.unit,
                    "원격 서버의 systemd 단위 판정 불일치")
            require(job.get("control_group") == "비공개", "원격 API의 cgroup 경로 가림 불일치")
            require(type(job.get("main_pid")) is int and job["main_pid"] > 1, "원격 API의 MainPID 불일치")
            return {k: job[k] for k in ("mechanism", "unit", "kill_mode", "main_pid")}
        return poll("원격 실행 큐", attached)


def apply_permissions(first, remote, info):
    invited = first.invite()
    joined = remote.ok("join", dict(label="Linux 실행 노드", endpoint=info["endpoint"],
                                    invite_code=invited["invite_code"], ca_fingerprint=info["ca_fingerprint"]))
    enrollment = identifier(joined["enrollment_id"], r"[A-Za-z0-9_-]{43}")
    pending = [e for e in first.ok("enrollments")["enrollments"] if e["enrollment_id"] == enrollment]
    fingerprint = identifier(remote.ok("status")["public_key_sha256"], DIGEST)
    require(len(pending) == 1 and pending[0]["public_key_sha256"] == joined["public_key_sha256"] == fingerprint,
            "가입 공개 키 지문 불일치")
    first.ok("approve", dict(enrollment_id=enrollment, permissions=["read", "serve", "execute"]))
    return identifier(poll("원격 노드 승인", lambda: remote.ok("status").get("node_id")), NODE_ID)


def listener(address, port):
    return dict(bind_host=address, advertise_host=address, port=port)


def online(first, remote_id, seen_after=0):
    return poll("원격 노드 heartbeat", lambda: next((
        n for n in first.ok("nodes")["nodes"] if n["node_id"] == remote_id and n["state"] == "online"
        and n["last_seen"] > seen_after), None))


def terminal(first, jid, expected):
    def detail():
        doc = first.ok("jobs/" + jid)
        if doc["status"] in ("succeeded", "failed", "cancelled"):
            require(doc["status"] == expected, "원격 작업이 예상과 다른 종료 상태에 도달했습니다.")
            return doc
    return poll("원격 작업 완료", detail, seconds=1800)


def one_attempt(doc):
    rows = doc["attempts"]
    require(len(rows) == 1, "조정자 시도 수 불일치")
    attempt = rows[0]
    return dict(attempt_id=identifier(attempt["attempt_id"]), local_id=identifier(attempt["local_id"]),
                fence=attempt["fence"])


def submit(first, body):
    return identifier(first.ok("jobs", body)["job_id"])


def job_evidence(doc):
    return dict(job_id=identifier(doc["job_id"]), request_id=identifier(doc["request_id"]),
                kind=doc["kind"], status=doc["status"], **one_attempt(doc))


def generate(first, remote, target):
    body = dict(kind="generate", target_node_id=target, request_id=secrets.token_hex(16),
                params=dict(name="원격 생성", document=short_generation()))
    jid = submit(first, body)
    job = terminal(first, jid, "succeeded")
    local = one_attempt(job)["local_id"]
    require(job["result"]["node_id"] == target and job["result"]["local_id"] == local, "생성 결과 노드 불일치")
    path = "jobs/" + jid + "/result"
    require(read_part(first, path + "/summary", 120) and read_part(first, path + "/settings", 120)["configuration"],
            "생성 요약 또는 설정 누락")
    digest = sha256(read_part(first, path + "/download", 120)).hexdigest()
    require(digest == remote.original_sha(local, "results.zip"), "생성 결과 ZIP SHA 불일치")
    return dict(**job_evidence(job), asset_id=job["result"]["assets"]["generation_result"], zip_sha256=digest)


def share_input(first, net):
    key = identifier(first.ok("/api/jobs", dict(generation_payload(), name="2대 학습 입력 A"))["id"])
    completed(first, "/api/jobs/" + key)
    first.ok("shares", dict(selected=[dict(scope="generation", local_id=key)]))
    first.ok("rescan", {})
    row = poll("학습 입력 게시", lambda: next((
        a for a in net.catalog(first, "dataset") if any(alias["local_id"] == key and alias["origin_node_id"] == net.ids[1]
                                                       for alias in a["aliases"])), None))
    asset = identifier(row["asset_id"], DIGEST)
    net.sources[asset] = ("dataset", key)
    return dict(asset_id=asset, local_id=key, origin=net.ids[1])


def transfer_evidence(first, ui, net, aid, previous=None):
    expected = "local" if previous else "verified"
    prior_ids = set(previous["requests"]) if previous else set()

    def counts():
        received_status = ui.ok("transfers")
        totals = []
        for status, direction, peer in [(first.ok("transfers"), "sent", net.ids[2]),
                                        (received_status, "received", net.ids[1])]:
            rows = status["metrics"]
            totals.append(sum(r["bytes"] for r in rows if r["asset_id"] == aid and r["kind"] == "payload"
                              and r["direction"] == direction and r["peer_node_id"] == peer))
        asset = next((r for r in received_status["transfers"] if r["asset_id"] == aid and r["state"] == expected), None)
        requests = {r["request_id"]: r["state"] for r in received_status["requests"] if r["asset_id"] == aid}
        new_ids = sorted(requests.keys() - prior_ids)
        if not (asset and new_ids and prior_ids <= requests.keys() and all(requests[k] == expected for k in new_ids)):
            return None
        if totals[0] <= 0 or totals[0] != totals[1]:
            return None
        sent_delta = totals[0] - (previous["sent_bytes"] if previous else 0)
        received_delta = totals[1] - (previous["received_bytes"] if previous else 0)
        require(not previous or sent_delta == received_delta == 0, "캐시된 학습 입력 본문이 재전송되었습니다.")
        return dict(asset_id=aid, provider=net.ids[1], receiver=net.ids[2], sent_bytes=totals[0],
                    received_bytes=totals[1], verified_bytes=asset["received_bytes"], state=expected,
                    additional_sent_bytes=sent_delta, additional_received_bytes=received_delta,
                    requests=sorted(requests), new_requests=new_ids)
    return poll("원격 학습 입력 송수신량 대조", counts)


def train(first, remote, net, aid, kind):
    jid = submit(first, net.body(kind, aid, target=2))
    job = terminal(first, jid, "succeeded")
    result = job["result"]
    require(result["node_id"] == net.ids[2] and result["local_id"] == one_attempt(job)["local_id"],
            "학습 결과 노드 또는 로컬 ID 불일치")
    group = kind == "train_group"
    runs = result["children"] if group else [dict(result["run"], local_id=result["local_id"])]
    if group:
        require(sorted(r["method"] for r in runs) == ["c2", "c4", "c5"], "그룹 학습 자식 구성 불일치")
    models = []
    for run in runs:
        local = identifier(run["local_id"])
        path = "jobs/" + jid + "/result" + ("/" + local if group else "")
        config = read_part(first, path + "/config", 120)["config"]
        curve = read_part(first, path + "/curve", 120)
        require(curve.get("validation") or curve.get("pretrain"), "학습 곡선 누락")
        require(config.get("code_sha256") == CODE_SHA256, "학습 코드 SHA 불일치")
        digest = sha256(read_part(first, path + "/model", 120)).hexdigest()
        filename = "best.pt" if "sensor_nn" in config else "pretrain_selected.pt"
        require(digest == remote.original_sha(local, filename) == run["checkpoint_sha256"], "학습 모델 SHA 불일치")
        models.append(dict(local_id=local, method=run.get("method"), asset_id=run["result_asset_id"],
                           selected_sha256=digest, code_sha256=config["code_sha256"]))
    return dict(**job_evidence(job), models=models)


def matches_recovery(before, after, records):
    require(after["status"] == "failed" and one_attempt(after) == before, "복구 시도 식별자 또는 종료 상태 불일치")
    require(after["attempts"][0]["reason"] == "training_failed", "원격 학습 중단 사유 불일치")
    matches = [r for r in records if (r.get("cluster") or {}).get("job_id") == after["job_id"]]
    require(len(matches) == 1 and matches[0]["id"] == before["local_id"] and matches[0]["status"] == "failed"
            and matches[0].get("error") == "서버가 학습 중 종료되었습니다.", "원격 로컬 학습 중단 기록 불일치")


def departure_evidence(remote, group, old, invocation, directory):
    if remote.processes(group, old.keys()):
        return None
    before = remote.properties()
    remaining = remote.processes(group)
    if not remaining:
        return "empty_cgroup"
    if old.keys() & remaining.keys():
        return None
    if (before.get("ActiveState") != "active" or before.get("ControlGroup") != group
            or not re.fullmatch(ID, before.get("InvocationID", "")) or before["InvocationID"] == invocation):
        return None
    main = int(before["MainPID"])
    if main not in remaining or remote.properties() != before:
        return None
    # lstart is in UTC and has whole-second precision. An ambiguous same-second
    # secondary PID cannot prove that an earlier invocation has fully exited.
    main_start = parsedate_to_datetime(remaining[main][0])
    if any(parsedate_to_datetime(start) >= main_start for start, _ in old.values()):
        return None
    if any(parsedate_to_datetime(row[0]) <= main_start for pid, row in remaining.items() if pid != main):
        return None
    require(not worker_pids(remaining, directory), "종료된 학습 워커 재시작 발견")
    return "new_invocation"


def service_properties(remote, unit):
    props = remote.properties()
    require(props.get("MainPID") == str(unit["main_pid"])
            and props.get("ControlGroup", "").endswith("/" + unit["unit"]), "MainPID 또는 cgroup 불일치")
    return props


def crash_round(first, ui, remote, net, aid):
    # A long CPU schedule. Require the observed worker to actually survive a full minute.
    jid = submit(first, net.body("train_single", aid, target=2, passes=2000, rounds=10000, validate_every=100))
    def running():
        doc = first.ok("jobs/" + jid)
        require(doc["status"] not in ("failed", "cancelled", "succeeded"), "강제 종료 전 학습 조기 종료")
        return doc if doc["status"] == "running" else None
    attempt = one_attempt(poll("긴 학습 시작", running, 600))
    local = attempt["local_id"]
    unit = ui.protection()
    props = service_properties(remote, unit)
    group = props["ControlGroup"]
    main = unit["main_pid"]
    invocation = identifier(props["InvocationID"])
    directory = remote.run_path + "/state/runtime/stage9/" + local
    def workers():
        rows = remote.processes(group)
        return rows if main in rows and worker_pids(rows, directory) else None
    original = poll("단위 안의 학습 워커", workers)
    sampled = time.monotonic()
    time.sleep(60)
    old = workers()
    require(old and all(p in old and old[p] == original[p] for p in {main, *worker_pids(original, directory)}),
            "학습 워커가 60초 동안 실행되지 않았습니다.")
    observed = time.monotonic() - sampled
    last_seen = online(first, net.ids[2])["last_seen"]
    started = time.monotonic()
    remote.kill_main(unit, invocation)
    evidence = poll("이전 단위 프로세스 종료", lambda: departure_evidence(remote, group, old, invocation, directory), 30)
    elapsed = time.monotonic() - started
    require(elapsed <= 30, "이전 단위 프로세스 종료가 30초를 넘겼습니다.")

    def no_worker_restart():
        require(not worker_pids(remote.processes(group), directory), "종료된 학습 워커 재시작 발견")

    def restarted():
        no_worker_restart()
        props = remote.properties()
        if props["ActiveState"] == "inactive" or props["ActiveState"] == "failed":
            remote.control("start")
            return None
        return (props["ActiveState"] == "active" and int(props["MainPID"]) > 1
                and re.fullmatch(ID, props["InvocationID"]) and props["InvocationID"] != invocation)
    poll("단위 재시작", restarted)
    ui.login()
    new = ui.protection()
    require(service_properties(remote, new)["ControlGroup"] == group, "재시작 뒤 단위 경로 불일치")
    online(first, net.ids[2], last_seen)
    def reconciled():
        no_worker_restart()
        detail = first.ok("jobs/" + jid)
        require(detail["status"] not in ("cancelled", "succeeded"), "중단된 시도 종료 상태 불일치")
        return detail if detail["status"] == "failed" else None
    after = poll("원격 학습 중단 대조", reconciled, 600)
    observed_from = time.monotonic()
    while True:
        matches_recovery(attempt, first.ok("jobs/" + jid), ui.ok("/api/stage9")["jobs"])
        no_worker_restart()
        if time.monotonic() - observed_from >= 60:
            break
        time.sleep(.5)
    return dict(**job_evidence(after), attempts=1, local_records=1, old_cgroup_remaining=0, departure_evidence=evidence,
                worker_restarts_observed=0,
                before=attempt, previous_unit_pids=sorted(old), previous_worker_pids=sorted(worker_pids(old, directory)),
                before_kill_seconds=observed, old_pids_gone_seconds=elapsed, new_main_pid=new["main_pid"],
                observation_seconds=time.monotonic() - observed_from)


@contextmanager
def phase(report, name):
    now = time.monotonic()
    entry = dict(name=name, started_at=datetime.now(timezone.utc).isoformat(), passed=False)
    report["steps"].append(entry)
    try:
        yield
        entry["passed"] = True
    finally:
        entry.update(finished_at=datetime.now(timezone.utc).isoformat(), seconds=time.monotonic() - now)


def audit_report(nodes, report, credentials):
    # This also covers failures before the local coordinator exists.
    encoded = json.dumps(report, ensure_ascii=False).encode()
    if (any(value.encode() in encoded for value in credentials if value)
            or re.search(rb'PRIVATE KEY-----|orbit-studio-transfer-grant/1|"(?:csrf|invite_code|login_code|'
                         rb'cookie|challenge|signature|grant)"\s*:', encoded, re.I)):
        raise PrivateDiagnostics("비밀 값 감사 실패로 보고서를 저장하지 않았습니다.")
    audit_outputs(nodes, report, None)


def observe_incoming_credentials(root):
    """Child-only hooks on the local coordinator/provider. Only hashes leave this process."""
    from checks.stage5_privacy import PROOFS, observe_enrollment
    from stage2_web.cluster import pki, provider

    observe_enrollment(root)
    folder = safe_state(root / "temp")
    verify = pki.verify_challenge
    serve = provider._Handler._serve
    lock = Lock()
    seen = set()

    def checked(key, enrollment_id, challenge, signature):
        valid = verify(key, enrollment_id, challenge, signature)
        if valid:
            with lock, (folder / PROOFS).open("a", encoding="ascii") as stream:
                for kind, raw in (("signature", signature.encode("ascii")),
                                  ("signature_der", b64decode(signature, validate=True))):
                    entry = dict(kind=kind, size=len(raw), sha256=sha256(raw).hexdigest())
                    stream.write(json.dumps(entry) + "\n")
        return valid

    def received(handler, aid, index):
        digests = {sha256(value.encode("latin-1")).hexdigest()
                   for key in ("X-Orbit-Grant", "X-Orbit-Grant-Signature")
                   for value in handler.headers.get_all(key, ())}
        with lock:
            new = digests - seen
            if new:
                with (folder / "secret-digests").open("a", encoding="ascii") as stream:
                    for digest in new:
                        stream.write(digest + "\n")
                seen.update(new)
        return serve(handler, aid, index)

    pki.verify_challenge = checked
    provider._Handler._serve = received


def run(args):
    destination = report_destination(args.report)
    remote = Remote(args)
    parent = Path(tempfile.mkdtemp(dir=preflight(), prefix="two-machine-"))
    credentials = set()
    local_nodes = []
    started = time.monotonic()
    report = {"run_label": args.run_label, "started_at": datetime.now(timezone.utc).isoformat(),
              "passed": False, "steps": []}
    ui = RemoteUI(args.remote_ui_port, remote, credentials)
    net = Network("real", "single", 41, report)
    try:
        with ExitStack() as cleanup:
            try:
                with phase(report, "원격 단위 준비"):
                    remote.prepare()
                    cleanup.callback(remote.control, "stop")
                    remote.control("start")
                    ui.login()
                    report["remote_unit"] = ui.protection()
                with phase(report, "조정자와 공급자 시작"):
                    first = TrainingNode(parent, 1, credentials, local_nodes)
                    local_nodes.append(first)
                    isolate_caches(first, support_source())
                    first.extra_env.update(ORBIT_STUDIO_CLUSTER_HEARTBEAT_S="10",
                                           ORBIT_STUDIO_CLUSTER_CACHE_DIR=str(safe_state(first.cluster / "cache")))
                    with (first.temp / "sitecustomize.py").open("a", encoding="utf-8", newline="\n") as setup:
                        setup.write('\nif "stage2_web.server" in sys.orig_argv:\n'
                                    '    from checks.stage7_two_machine import observe_incoming_credentials\n'
                                    '    observe_incoming_credentials(root)\n')
                    cleanup.callback(first.stop)
                    first.start()
                    info = first.ok("network", dict(listener(args.local_address, args.coordinator_port),
                                                    name="2대 실제 시험", label="1번"))
                    net.ids[1] = identifier(first.ok("status")["node_id"], NODE_ID)
                    provider = first.ok("provider", listener(args.local_address, args.local_provider_port))
                    require(provider.get("listening"), "1번 공급자 시작 실패")
                with phase(report, "공개 키 대조와 가입 승인"):
                    net.ids[2] = apply_permissions(first, ui, info)
                    provider = ui.ok("provider", listener(args.remote_address, args.remote_provider_port))
                    require(provider.get("listening"), "원격 공급자 시작 실패")
                    roster = online(first, net.ids[2])
                    require({"read", "serve", "execute"} <= set(roster["permissions"]), "원격 실행 권한 불일치")
                    report["nodes"] = dict(local=net.ids[1], remote=net.ids[2], coordinator=info["endpoint"],
                                           local_provider_port=args.local_provider_port,
                                           remote_provider_port=args.remote_provider_port)
                with phase(report, "원격 생성과 ZIP 대조"):
                    report["generation"] = generate(first, remote, net.ids[2])
                with phase(report, "1번 학습 입력 발행"):
                    report["input"] = share_input(first, net)
                    aid = report["input"]["asset_id"]
                previous_transfer = None
                for kind in ("train_single", "train_group"):
                    with phase(report, kind):
                        report[kind] = train(first, remote, net, aid, kind)
                        previous_transfer = transfer_evidence(first, ui, net, aid, previous_transfer)
                        report[kind]["input_transfer"] = previous_transfer
                with phase(report, "강제 종료와 재시작 대조"):
                    report["recovery"] = crash_round(first, ui, remote, net, aid)
            finally:
                with phase(report, "1번과 원격 단위 정지"):
                    cleanup.close()
        report["passed"] = True
    except Exception as error:
        report["failure"] = str(error) if isinstance(error, RoundError) else type(error).__name__
    finally:
        try:
            report.update(finished_at=datetime.now(timezone.utc).isoformat(), seconds=time.monotonic() - started)
            audit_report(local_nodes, report, credentials)
        finally:
            cleanup_tree(parent)
    write_report(destination, report)
    return report["passed"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote-shell", type=shell_args, required=True)
    parser.add_argument("--remote-ui-port", type=int, required=True)
    parser.add_argument("--remote-root", default="~/orbit_studio_node")
    parser.add_argument("--remote-unit", default="orbit-studio-node.service")
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--local-address", type=ipaddress.IPv4Address, required=True)
    parser.add_argument("--remote-address", type=ipaddress.IPv4Address, required=True)
    parser.add_argument("--coordinator-port", type=int, default=8443)
    parser.add_argument("--local-provider-port", type=int, default=8444)
    parser.add_argument("--remote-provider-port", type=int, default=8444)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        require(all(0 < port <= 65535 for port in (args.remote_ui_port, args.coordinator_port,
                    args.local_provider_port, args.remote_provider_port)), "포트 범위 오류")
        require(args.local_address != args.remote_address and args.coordinator_port != args.local_provider_port,
                "조정자·공급자의 주소 또는 포트 충돌")
        args.local_address, args.remote_address = str(args.local_address), str(args.remote_address)
        return 0 if run(args) else 1
    except Exception as error:
        print(str(error) if isinstance(error, (RoundError, PrivateDiagnostics)) else "2대 시험 준비 또는 감사 실패",
              file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
