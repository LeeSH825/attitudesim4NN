"""Inspect durable membership before opening cluster storage or using any key."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3

from .db import read_only


def _exists(path):
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    return True


def in_network(data_dir):
    folder = Path(data_dir) / "cluster"
    agent = folder / "agent.sqlite3"
    try:
        if _exists(folder / "coordinator.sqlite3"):
            return True
        if not _exists(agent):
            return False
        # A closed WAL database would create sidecars even in mode=ro. An
        # existing live WAL must be read with its index so committed roles count.
        wal = _exists(folder / "agent.sqlite3-wal")
        if (wal and not _exists(folder / "agent.sqlite3-shm")) or _exists(folder / "agent.sqlite3-journal"):
            return True
        with closing(read_only(agent, backup=not wal)) as conn:
            row = conn.execute("SELECT document FROM agent_state WHERE id=1").fetchone()
        state = json.loads(row[0])
        # A missing or malformed state field is a damaged document.
        if not isinstance(state["state"], str):
            return True
        return state["role"] != "unconfigured"
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, RecursionError):
        return True
