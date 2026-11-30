"""Offline coordinator restore. Only a fully marked database replaces the active one."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import sqlite3
import time
import uuid

from . import backup, db, ledger, pki


def surviving_identity(folder, network):
    """Prove this installation owns the matching CA, TLS and self identity before replacing a lost DB."""
    from srcs.configs.paths import STATE_ROOT
    from .preflight import key_for
    path = folder / "agent.sqlite3"
    if not path.is_file():
        raise ValueError("조정자 DB 복원에 필요한 에이전트 신원이 없습니다.")
    with closing(db.read_only(path)) as conn:
        identity = json.loads(conn.execute("SELECT document FROM agent_state WHERE id=1").fetchone()[0])
    if (identity.get("role") != "coordinator" or identity.get("network_id") != network["network_id"]
            or identity.get("ca_fingerprint") != network["ca_fingerprint"]
            or identity.get("ca_certificate") != network["ca_certificate"]):
        raise ValueError("남아 있는 조정자 신원과 백업 CA가 일치하지 않습니다.")
    keys = Path(os.environ.get("ORBIT_STUDIO_CLUSTER_KEY_DIR") or STATE_ROOT / "cluster-keys")
    cert = pki.load_cert(identity["certificate"])
    ca = pki.load_cert(network["ca_certificate"])
    if pki.cert_fingerprint(network["ca_certificate"]) != network["ca_fingerprint"]:
        raise ValueError("백업 CA 지문이 일치하지 않습니다.")
    cert.verify_directly_issued_by(ca)
    pki.load_cert(network["server_certificate"]).verify_directly_issued_by(ca)
    if not pki.matches_node(cert, identity["node_id"]):
        raise ValueError("남아 있는 조정자 노드 인증서를 확인하세요.")
    key_for(keys, identity["ca_key_name"], network["ca_certificate"])
    key_for(keys, identity["server_key_name"], network["server_certificate"])
    key_for(keys, identity["key_name"], identity["certificate"])
    return identity


def replace_database(source, destination):
    for delay in (0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 4.0):
        try:
            os.replace(source, destination)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33) or destination.exists():
                raise
            time.sleep(delay)
    os.replace(source, destination)


def restore(folder, snapshot):
    from stage2_web.runs import own_storage
    from stage2_web.jobs import _publish_output
    from .coordinator import COORDINATOR_MIGRATIONS
    folder, snapshot = Path(folder), Path(snapshot)
    cluster = folder / "cluster"
    current = cluster / "coordinator.sqlite3"
    info = json.loads(snapshot.with_suffix(".json").read_bytes())
    if not cluster.is_dir() or snapshot.resolve() == current.resolve():
        raise ValueError("복원 대상 조정자와 별도의 백업을 지정하세요.")
    with own_storage(folder):
        if any(snapshot.with_name(snapshot.name + suffix).exists() for suffix in ("-wal", "-journal")):
            raise ValueError("완결된 온라인 백업을 지정하세요.")
        staged = cluster / ("restore-" + uuid.uuid4().hex + ".tmp")
        verified_source = staged.with_suffix(".snapshot")
        preserved_tmp = staged.with_suffix(".previous")
        preserved = cluster / ("coordinator-before-restore-" + backup.utc_name() + ".sqlite3")
        try:
            shutil.copyfile(snapshot, verified_source)
            calculated = backup.metadata(verified_source)
            if any(info.get(key) != value for key, value in calculated.items()):
                raise ValueError("백업 사이드카가 일치하지 않습니다.")
            backup.copy_database(verified_source, staged, complete=True)
            db.migrate(staged, COORDINATOR_MIGRATIONS)
            with db.transaction(staged) as conn:
                if ledger.tip(conn) != (info["seq"], info["chain_sha256"]):
                    raise ValueError("복제한 원장이 일치하지 않습니다.")
                conn.execute("DELETE FROM recovery_reports")
                conn.execute("DELETE FROM recovery_packets")
                conn.execute("DELETE FROM recovery_receipts")
                conn.execute("DELETE FROM recovery_issues WHERE state NOT IN ('discarded','resubmit_allowed')")
                conn.execute("DELETE FROM recovery_state")
                network = dict(conn.execute("SELECT * FROM network").fetchone())
                active = None
                if current.is_file():
                    try:
                        with closing(db.read_only(current)) as original:
                            active = original.execute("SELECT network_id,ca_fingerprint FROM network").fetchone()
                    except sqlite3.DatabaseError as exc:
                        if getattr(exc, "sqlite_errorcode", 0) & 255 not in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB):
                            raise
                if active:
                    if active[0] != info["network_id"]:
                        raise ValueError("다른 네트워크의 백업입니다.")
                    state = "recovering" if network["ca_fingerprint"] == active[1] else "retired_authority"
                else:
                    identity = surviving_identity(cluster, network)
                    first = conn.execute("SELECT node_id FROM nodes WHERE display_no=1").fetchone()
                    if not first or first[0] != identity["node_id"]:
                        raise ValueError("백업의 조정자 노드 ID가 일치하지 않습니다.")
                    state = "retired_authority" if identity["generation"] > info["generation"] else "recovering"
                    if identity.get("witness"):
                        from cryptography.hazmat.primitives.serialization import Encoding
                        from .recovery import receive_witness
                        der = pki.load_cert(identity["certificate"]).public_bytes(Encoding.DER)
                        receive_witness(conn, network, der, identity["witness"], time.time())
                conn.execute("INSERT INTO recovery_state VALUES(1,?,?,?,?,?)",
                             (state, time.time(), info["seq"], info["chain_sha256"], info["generation"]))
            # A closed WAL database can have crash residue. Checkpoint before
            # keeping its exact bytes and replacing the live filename.
            for path in (staged, current) if active else (staged,):
                with closing(sqlite3.connect(path)) as conn:
                    if conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
                        raise ValueError("사용 중인 데이터베이스를 복원할 수 없습니다.")
            if any(current.with_name(current.name + suffix).exists() for suffix in ("-shm","-wal","-journal")):
                raise ValueError("조정자 데이터베이스를 읽는 작업을 마친 뒤 복원하세요.")
            had_original = current.is_file()
            if had_original:
                with current.open("rb") as source, preserved_tmp.open("xb") as dest:
                    shutil.copyfileobj(source, dest)
                    dest.flush()
                    os.fsync(dest.fileno())
                _publish_output(preserved_tmp, preserved)
            replace_database(staged, current)
            return preserved.name if had_original else None
        finally:
            preserved_tmp.unlink(missing_ok=True)
            verified_source.unlink(missing_ok=True)
            for suffix in ("", "-wal", "-shm", "-journal"):
                staged.with_name(staged.name + suffix).unlink(missing_ok=True)


def main():
    from srcs.configs.paths import RUNTIME_DIR
    parser = argparse.ArgumentParser(description="서버 종료 뒤 백업을 복구 상태로 엽니다.")
    parser.add_argument("backup", type=Path)
    parser.add_argument("--data-dir", type=Path, default=RUNTIME_DIR)
    args = parser.parse_args()
    print(restore(args.data_dir, args.backup) or "조정자 DB를 복구 상태로 복원했습니다.")


if __name__ == "__main__":
    main()
