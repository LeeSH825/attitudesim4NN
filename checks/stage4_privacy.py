"""Check the local responses, child output and durable state of the stage 4 nodes."""
from hashlib import sha256
import re

from checks.test_stage1_cluster_e2e import Node
from checks.test_stage2_inventory_e2e import canonical
from checks.test_stage3_transfer_e2e import GRANT_HEADER_AUDIT


class AuditedNode(Node):
    def __init__(self, parent, number, secrets, peers):
        super().__init__(parent, number, secrets)
        self.peers = peers
        self.job_responses = set()
        with (self.temp / "sitecustomize.py").open("a", encoding="utf8", newline="\n") as setup:
            setup.write(GRANT_HEADER_AUDIT)

    def needles(self):
        values = {b"PRIVATE KEY-----", b"orbit-studio-transfer-grant/1"}
        values.update(secret.encode() for secret in self.secrets.copy())
        for other in self.peers:
            if other is not self:
                path = str(other.state)
                values.update(p.encode() for p in (path, other.state.as_posix(), path.replace("\\", "\\\\")))
        return values

    def inspect(self, payload, needles, location, grant_hashes=()):
        if any(value in payload for value in needles):
            raise AssertionError(f"{self.number}번 {location}에 비공개 값 또는 다른 노드의 상태 경로가 있습니다.")

        if grant_hashes:
            for match in re.finditer(rb"[A-Za-z0-9+/_-]{80,1024}={0,2}", payload):
                if sha256(match.group()).hexdigest() in grant_hashes:
                    raise AssertionError(f"{self.number}번 {location}에 전송권 또는 서명이 있습니다.")

    def raw(self, action, data=None, csrf=True):
        code, body = super().raw(action, data, csrf)
        visible = body
        if isinstance(body, dict) and action in ("session", "invite"):
            # These two endpoints intentionally deliver a new credential to the local operator.
            issued = "csrf" if action == "session" else "invite_code"
            visible = {k: v for k, v in body.items() if k != issued}
        payload = canonical(visible)
        self.inspect(payload, self.needles(), "웹 응답")
        if action.split("?")[0] in ("jobs", "execution") or action.startswith(("jobs/", "submissions/")):
            if any(field in payload for field in (b'"grant":', b'"signature":', b'"challenge":')):
                raise AssertionError("작업·실행 웹 응답에 인증 필드가 있습니다.")
            self.job_responses.add(payload)
        return code, body

    def inspect_state(self):
        needles = self.needles()
        grant_hashes = set()
        for peer in self.peers:
            digests = peer.temp / "secret-digests"
            if digests.is_file():
                grant_hashes.update(digests.read_text("ascii").split())
        for response in self.job_responses:
            self.inspect(response, needles, "작업·실행 웹 응답", grant_hashes)
        self.inspect(b"".join(self.logs), needles, "자식 출력", grant_hashes)
        overlap = max(1026, max(map(len, needles))) - 1
        for path in self.state.rglob("*"):
            if path.is_file() and not path.is_relative_to(self.keys):
                with path.open("rb") as stream:
                    tail = b""
                    for block in iter(lambda: stream.read(1 << 20), b""):
                        chunk = tail + block
                        self.inspect(chunk, needles, path.name, grant_hashes)
                        tail = chunk[-overlap:]


def inspect_live_jobs(nodes):
    """Exercise list/detail and the execution receipt projection before stopping live servers."""
    for node in nodes:
        if node.process is None or node.process.poll() is not None:
            continue
        status = node.ok("status")
        if status.get("enabled"):
            node.ok("execution")
            if status.get("node_id") and status.get("execution_state") != "clone_suspected":
                for job in node.ok("jobs")["jobs"]:
                    node.ok("jobs/" + job["job_id"])
