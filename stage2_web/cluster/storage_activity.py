"""저장 위치를 바꾸기 전에 이 PC가 처리할 네트워크 작업을 확인한다."""

from contextlib import closing
from pathlib import Path
import sqlite3

from . import db


TRANSFER = "자료 전송"
LEASE = "이 PC가 맡은 원격 작업"
CLEANUP = "캐시 정리"


def disk_busy(runtime, *, live=False):
    folder = Path(runtime) / "cluster"
    busy = [CLEANUP] if (folder / "cache-cleanup.pending").exists() else []
    path = folder / "agent.sqlite3"
    if not path.exists():
        return busy
    try:
        snapshot = not live and not any(path.with_name(path.name + suffix).exists()
                                        for suffix in ("-wal", "-journal"))
        with closing(db.read_only(path, backup=snapshot)) as conn:
            conn.execute("PRAGMA busy_timeout=150")
            conn.execute("PRAGMA busy_timeout=100")
            tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "transfer_requests" in tables and conn.execute("""
                    SELECT 1 FROM transfer_requests WHERE state NOT IN ('verified','local','failed') LIMIT 1
                    """).fetchone():
                busy.append(TRANSFER)
            if TRANSFER not in busy and "home_copies" in tables and conn.execute(
                    "SELECT 1 FROM home_copies WHERE asset_id IS NOT NULL AND state IN ('pending','transferring') LIMIT 1").fetchone():
                busy.append(TRANSFER)
            if "execution_inbox" in tables and conn.execute("""
                    SELECT 1 FROM execution_inbox WHERE state NOT IN ('succeeded','failed','cancelled','stale') LIMIT 1
                    """).fetchone():
                busy.append(LEASE)
    except (OSError, ValueError, sqlite3.Error):
        busy.append("노드의 남은 작업을 확인할 수 없습니다.")
    return busy


def live_busy(cluster):
    if cluster is None:
        return []
    busy = disk_busy(cluster.store.folder, live=bool(cluster.agent))
    agent = cluster.agent
    if agent and (agent.active_views or (agent.provider and agent.provider.connections())) and TRANSFER not in busy:
        busy.append(TRANSFER)
    if cluster.cache and cluster.cache.cleaning and CLEANUP not in busy:
        busy.append(CLEANUP)
    return busy
