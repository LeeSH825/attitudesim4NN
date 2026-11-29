"""Detect disclosure of ephemeral enrollment challenges and proof signatures in harness evidence."""
from base64 import b64decode
from functools import lru_cache
from hashlib import sha256
import json
import re
from threading import Lock

from checks.stage0_runtime import safe_state


PROOFS = "enrollment-digests.jsonl"
TEXT = re.compile(rb"[a-zA-Z0-9+/_=\-]{43,}")
WIDE_TEXT = re.compile(rb"[a-zA-Z0-9+/_=\-](?:\x00[a-zA-Z0-9+/_=\-]){42,}")


def observe_enrollment(root):
    """Child-only hooks. Only the encoding, size and SHA-256 leave memory."""
    from stage2_web.cluster import pki
    from stage2_web.cluster.coordinator import Coordinator

    path = safe_state(root / "temp" / PROOFS)
    lock = Lock()
    def remember(kind, raw):
        record = {"kind": kind, "size": len(raw), "sha256": sha256(raw).hexdigest()}
        with lock, path.open("a", encoding="ascii", newline="\n") as stream:
            stream.write(json.dumps(record) + "\n")

    pickup = Coordinator._pickup
    def issued(instance, conn, cfg, route, body):
        result = pickup(instance, conn, cfg, route, body)
        if route == "/v1/enroll/status" and result.get("state") == "approved":
            remember("challenge", result["challenge"].encode("ascii"))
        return result

    sign = pki.sign_challenge
    def signed(key, enrollment_id, challenge):
        signature = sign(key, enrollment_id, challenge)
        remember("signature", signature.encode("ascii"))
        remember("signature_der", b64decode(signature, validate=True))
        return signature
    Coordinator._pickup = issued
    pki.sign_challenge = signed


@lru_cache(maxsize=24)
def _read_digests(path, size, mtime):
    # A second request may arrive during append. The next stat observes the completed line.
    records = [json.loads(line) for line in path.read_bytes().split(b"\n")[:-1]]
    return tuple((r["kind"], r["size"], bytes.fromhex(r["sha256"])) for r in records)


def credential_digests(nodes):
    digests = {}
    for node in nodes:
        path = node.temp / PROOFS
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue
        for kind, size, digest in _read_digests(path, stat.st_size, stat.st_mtime_ns):
            digests.setdefault(kind, {}).setdefault(size, set()).add(digest)
    return digests


def assert_observed(nodes):
    if len(set().union(*credential_digests(nodes[:1]).get("challenge", {}).values())) < len(nodes) - 1:
        raise AssertionError("조정자가 발급한 가입 challenge 감사 기록이 누락되었습니다.")
    for node in nodes[1:]:
        if not {"signature", "signature_der"} <= credential_digests([node]).keys():
            raise AssertionError("가입 노드의 서명 감사 기록이 누락되었습니다.")


def inspect_credentials(payload, digests, location):
    if not digests:
        return

    def leaked():
        # A file name or exception label can itself contain the offending value.
        raise AssertionError("공개 응답 또는 시험 증거에서 가입 인증 값을 검출했습니다.")

    text_digests = {**digests.get("challenge", {}), **digests.get("signature", {})}
    def inspect_run(run):
        for width, hashes in text_digests.items():
            # Also detect the token when a log or binary field adjoins other base64 characters.
            for start in range(len(run) - width + 1):
                if sha256(run[start:start+width]).digest() in hashes:
                    leaked()
    for field in (payload, location.encode("utf-8")):
        for match in TEXT.finditer(field):
            inspect_run(match.group())
    if b"\0" in payload:
        for match in WIDE_TEXT.finditer(payload):
            inspect_run(match.group()[::2])
    for width, hashes in digests.get("signature_der", {}).items():
        # The signed P-256 proof may be stored in a SQLite BLOB in its original DER encoding.
        prefix = bytes((0x30, width - 2, 0x02))
        index = payload.find(prefix)
        while index != -1:
            if sha256(payload[index:index+width]).digest() in hashes:
                leaked()
            index = payload.find(prefix, index + 1)
