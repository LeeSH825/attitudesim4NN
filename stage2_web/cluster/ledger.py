"""N-02 보안 원장 형식과 백업 검증. 서명은 DER ECDSA를 표준 base64로 인코딩한다."""
import base64
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import re
import sqlite3

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec

from .db import read_only
from .pki import load_cert

ENTRY = "orbit-studio-ledger-entry/1"
HEAD = "orbit-studio-ledger-head/1"
PREFIX = b"orbit-studio-ledger-head/1\n"
GENESIS = "00" * 32
HASH = re.compile("[a-f0-9]{64}")
KINDS = frozenset(("network_created", "invite_created", "invite_consumed", "invite_revoked",
                   "certificate_issued", "certificate_revoked", "node_registered",
                   "permissions_changed", "node_revoked", "recovery_resumed", "trust_reset"))
SCHEMA = """CREATE TABLE security_ledger(
    seq INTEGER PRIMARY KEY, entry_json BLOB NOT NULL,
    entry_sha256 TEXT NOT NULL, chain_sha256 TEXT NOT NULL);"""


def _validate_numbers(value):
    if isinstance(value, float):
        raise ValueError("원장 JSON의 숫자는 정수여야 합니다.")
    if isinstance(value, dict):
        for key, child in value.items():
            if not isinstance(key, str):
                raise ValueError("원장 JSON 객체의 키는 문자열이어야 합니다.")
            _validate_numbers(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _validate_numbers(child)


def canonical_json(value):
    """키 정렬, 공백 없는 UTF-8 JSON. 기록 시각은 UTC 문자열, 숫자는 정수다."""
    _validate_numbers(value)
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def utc(now):
    return datetime.fromtimestamp(now, timezone.utc).isoformat().replace("+00:00", "Z")


def _chain(previous, digest):
    return hashlib.sha256(bytes.fromhex(previous) + bytes.fromhex(digest)).hexdigest()


def tip(db):
    row = db.execute("SELECT seq, chain_sha256 FROM security_ledger ORDER BY seq DESC LIMIT 1").fetchone()
    return tuple(row) if row else (0, GENESIS)


def append(db, network_id, generation, kind, subject, data, now):
    """호출자의 상태 변경 트랜잭션에 entry_json 원본 바이트와 두 SHA-256을 추가한다."""
    if not db.in_transaction or kind not in KINDS:
        raise ValueError("원장 트랜잭션과 항목 종류를 확인하세요.")
    seq, previous = tip(db)
    entry = canonical_json(dict(format=ENTRY, network_id=network_id, generation=generation,
                                seq=seq + 1, kind=kind, subject=subject, data=data, recorded_at=utc(now)))
    digest = hashlib.sha256(entry).hexdigest()
    db.execute("INSERT INTO security_ledger VALUES(?,?,?,?)",
               (seq + 1, entry, digest, _chain(previous, digest)))


def read_ledger(path_or_connection, *, backup=False):
    """경로는 읽기 전용으로, 열린 DB는 연결로 받아 seq 순 행(dict, entry_json은 bytes)을 반환한다.

    SQLite backup으로 만든 완결 사본에는 backup=True를 지정해 WAL/SHM 생성을 막는다.
    라이브 경로의 기본값은 SQLite 잠금을 사용해 커밋된 WAL까지 일관되게 읽는다.
    """
    if not isinstance(path_or_connection, sqlite3.Connection):
        with closing(read_only(path_or_connection, backup=backup)) as db:
            return read_ledger(db)
    columns = ("seq", "entry_json", "entry_sha256", "chain_sha256")
    rows = path_or_connection.execute("SELECT seq,entry_json,entry_sha256,chain_sha256 FROM security_ledger ORDER BY seq")
    return [dict(zip(columns, row)) for row in rows]


def _timestamp(value):
    return (isinstance(value, str) and value.endswith("Z")
            and datetime.fromisoformat(value).utcoffset().total_seconds() == 0)


def _positive(value):
    return type(value) is int and value > 0


def _domain(value):
    return (isinstance(value["network_id"], str) and bool(value["network_id"])
            and _positive(value["generation"]))


def verify_chain(entries):
    """연속 seq, 항목의 정규 바이트/형식, 항목·누적 해시를 확인한다. {ok,seq,reason}을 반환한다."""
    previous = GENESIS
    domain = None
    seq = 0
    for seq, row in enumerate(entries, 1):
        def fail(reason):
            return {"ok": False, "seq": seq, "reason": reason}
        try:
            if row["seq"] != seq:
                return fail("missing_sequence")
            raw = row["entry_json"]
            digest = hashlib.sha256(raw).hexdigest()
            if digest != row["entry_sha256"]:
                return fail("entry_hash")
            entry = json.loads(raw)
            if (set(entry) != {"format", "network_id", "generation", "seq", "kind", "recorded_at", "subject", "data"}
                    or canonical_json(entry) != raw or entry["format"] != ENTRY
                    or not _domain(entry) or not _positive(entry["seq"]) or entry["seq"] != seq
                    or entry["kind"] not in KINDS or not _timestamp(entry["recorded_at"])
                    or not isinstance(entry["data"], dict) or not isinstance(entry["subject"], str)):
                return fail("invalid_entry")
            entry_domain = (entry["network_id"], entry["generation"])
            if domain and entry_domain != domain:
                if (entry["kind"] not in ("recovery_resumed", "trust_reset")
                        or entry_domain[0] != domain[0] or entry_domain[1] <= domain[1]
                        or (entry["kind"] == "recovery_resumed" and entry_domain[1] != domain[1] + 1)
                        or entry["data"].get("previous_generation") != domain[1]):
                    return fail("network_or_generation")
            domain = entry_domain
            previous = _chain(previous, digest)
            if previous != row["chain_sha256"]:
                return fail("chain_hash")
        except (ValueError, TypeError, KeyError, AttributeError):
            return fail("invalid_entry")
    return {"ok": True, "seq": seq, "reason": None}


def sign_head(ca_key, network_id, generation, seq, chain_sha256, now):
    """{head:{format,network_id,generation,seq,chain_sha256,signed_at}, signature:base64}을 발급한다."""
    head = dict(format=HEAD, network_id=network_id, generation=generation, seq=seq,
                chain_sha256=chain_sha256, signed_at=utc(now))
    sig = ca_key.sign(PREFIX + canonical_json(head), ec.ECDSA(hashes.SHA256()))
    return {"head": head, "signature": base64.b64encode(sig).decode("ascii")}


def verify_head(head, signature, ca_certificate, network_id, generation):
    """고정 CA로 도메인 접두사 + 정규 head를 검증하며 형식·네트워크·세대 불일치는 False다."""
    try:
        if (set(head) != {"format", "network_id", "generation", "seq", "chain_sha256", "signed_at"}
                or head["format"] != HEAD or not _domain(head) or head["network_id"] != network_id
                or head["generation"] != generation or not _positive(head["seq"])
                or not HASH.fullmatch(head["chain_sha256"]) or not _timestamp(head["signed_at"])):
            return False
        cert = load_cert(ca_certificate) if isinstance(ca_certificate, (str, bytes)) else ca_certificate
        cert.public_key().verify(base64.b64decode(signature, validate=True),
                                 PREFIX + canonical_json(head), ec.ECDSA(hashes.SHA256()))
        return True
    except (ValueError, TypeError, KeyError, AttributeError, InvalidSignature):
        return False


def compare_with_witness(entries, witness_heads):
    """verify_head로 검증한 증인 head와 해당 seq의 체인을 대조한다. {ok,seq,reason}을 반환한다."""
    entries = list(entries)
    result = verify_chain(entries)
    if not result["ok"]:
        return result
    for item in witness_heads:
        head = item.get("head", item)
        seq = head["seq"]
        if seq < 1 or seq > len(entries):
            return {"ok": False, "seq": seq, "reason": "witness_ahead"}
        entry = json.loads(entries[seq - 1]["entry_json"])
        if (entry["network_id"] != head["network_id"] or entry["generation"] != head["generation"]
                or entries[seq - 1]["chain_sha256"] != head["chain_sha256"]):
            return {"ok": False, "seq": seq, "reason": "witness_conflict"}
    return result
