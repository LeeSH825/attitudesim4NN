"""Consistent coordinator snapshots and their public verification metadata."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import uuid

from . import db, ledger


FORMAT = "orbit-studio-coordinator-backup/1"


def copy_database(source, target, *, complete=False):
    with closing(db.read_only(source, backup=complete)) as src, closing(sqlite3.connect(target)) as dst:
        src.backup(dst)
        # Close as a single-file snapshot without WAL sidecars.
        dst.execute("PRAGMA journal_mode=DELETE")


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def metadata(path):
    from .coordinator import COORDINATOR_MIGRATIONS
    with closing(db.read_only(path, backup=True)) as conn:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if not 1 <= version <= len(COORDINATOR_MIGRATIONS):
            raise ValueError("지원하지 않는 백업 스키마입니다.")
        if list(conn.execute("PRAGMA integrity_check")) != [("ok",)]:
            raise ValueError("백업 무결성 검사에 실패했습니다.")
        if not ledger.verify_chain(ledger.read_ledger(conn))["ok"]:
            raise ValueError("백업 보안 원장이 손상되었습니다.")
        seq, chain = ledger.tip(conn)
        network_id, generation = conn.execute("SELECT network_id,generation FROM network").fetchone()
    return dict(format=FORMAT, schema_version=version, seq=seq, chain_sha256=chain,
                sha256=file_sha256(path), network_id=network_id, generation=generation)


def utc_name():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def create_backup(folder):
    from stage2_web.jobs import _publish_output
    cluster = Path(folder) / "cluster"
    destination = cluster / "backups"
    destination.mkdir(parents=True, exist_ok=True)
    name = "coordinator-" + utc_name() + ".sqlite3"
    target = destination / name
    staged = destination / (uuid.uuid4().hex + ".tmp")
    side = staged.with_suffix(".json.tmp")
    try:
        copy_database(cluster / "coordinator.sqlite3", staged)
        with closing(db.read_only(staged, backup=True)) as conn:
            has_marker = conn.execute("SELECT 1 FROM sqlite_master WHERE name='recovery_state'").fetchone()
            if has_marker and conn.execute("SELECT 1 FROM recovery_state WHERE state IN ('recovering','retired_authority')").fetchone():
                from .errors import ClusterError
                raise ClusterError("coordinator_recovering", 503)
        info = dict(metadata(staged), name=name, created_at=datetime.now(timezone.utc).isoformat())
        with side.open("xb") as stream:
            stream.write(ledger.canonical_json(info))
            stream.flush()
            os.fsync(stream.fileno())
        _publish_output(staged, target)
        _publish_output(side, target.with_suffix(".json"))
        return info
    finally:
        staged.unlink(missing_ok=True)
        side.unlink(missing_ok=True)


def list_backups(folder):
    backups = []
    for path in sorted((Path(folder) / "cluster" / "backups").glob("coordinator-*.json"), reverse=True):
        try:
            if not re.fullmatch(r"coordinator-[0-9]{8}T[0-9]{12}Z\.json", path.name) or path.stat().st_size > 4096:
                continue
            info = json.loads(path.read_bytes())
            if (info["format"] == FORMAT and info["name"] == path.with_suffix(".sqlite3").name
                    and all(type(info[k]) is int and info[k] > 0 for k in ("schema_version", "generation", "seq"))
                    and all(re.fullmatch("[0-9a-f]{64}", info[k]) for k in ("sha256", "chain_sha256"))
                    and isinstance(info["network_id"], str) and str(uuid.UUID(info["network_id"])) == info["network_id"]
                    and datetime.fromisoformat(info["created_at"]).isoformat() == info["created_at"]):
                backups.append({k: info[k] for k in ("name", "created_at", "schema_version", "seq",
                    "chain_sha256", "sha256", "network_id", "generation")})
        except (OSError, KeyError, TypeError, ValueError):
            continue
    return {"backups": backups}


def main():
    from srcs.configs.paths import RUNTIME_DIR
    parser = argparse.ArgumentParser(description="조정자 SQLite 온라인 백업")
    parser.add_argument("--data-dir", type=Path, default=RUNTIME_DIR)
    print(create_backup(parser.parse_args().data_dir)["name"])


if __name__ == "__main__":
    main()
