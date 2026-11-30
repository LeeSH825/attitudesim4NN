"""Exercise real keys and SQLite backups without connecting a copied identity to its peers."""
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from checks.stage0_runtime import safe_state
from checks.stage6_test_paths import check_paths
from checks.test_stage6_update_e2e import snapshot


class PreflightCases(unittest.TestCase):
    def test_migrate_copy_key_match_tls_and_original_bytes_and_times(self):
        from stage2_web.cluster import db, pki, preflight
        from stage2_web.cluster.agent import Agent
        from stage2_web.cluster.coordinator import Coordinator
        with TemporaryDirectory(dir=check_paths()) as tmp:
            base = safe_state(tmp)
            source = safe_state(base/"original")
            folder = safe_state(source/"runtime/cluster")
            keys = safe_state(source/"cluster-keys")
            agent = Agent(folder,keys,lambda: {})
            ca,ca_name = agent.create_key("ca")
            server,server_name = agent.create_key("server")
            node,node_name = agent.create_key("node")
            coordinator = Coordinator(folder/"coordinator.sqlite3",ca)
            record = coordinator.create("시험","127.0.0.1","127.0.0.1",0,server,pki.make_csr(node),"노드")
            agent.store.update(role="coordinator",state="active",ca_key_name=ca_name,server_key_name=server_name,
                               key_name=node_name,certificate=record["certificate"],ca_certificate=record["ca_certificate"],
                               node_id=record["node_id"])
            before = snapshot(source)
            with patch.object(preflight.subprocess,"run") as restart:
                preflight.check(source,base/"copy",keys)
                restart.assert_called_once()
                self.assertEqual(restart.call_args.kwargs["env"]["ORBIT_STUDIO_STATE_DIR"], str(base/"copy"))
            self.assertEqual(snapshot(source),before)
            self.assertFalse(list((base/"copy").rglob("*.pem")))
            agent.store.update(key_name=ca_name)
            invalid = snapshot(source)
            with self.assertRaises(ValueError),patch.object(preflight.subprocess,"run") as restart:
                preflight.check(source,base/"bad",keys)
            restart.assert_not_called()
            self.assertEqual(snapshot(source),invalid)

    def test_live_wal_commit_is_present_in_backup(self):
        from stage2_web.cluster.preflight import database_copy, PreflightError
        with TemporaryDirectory(dir=check_paths()) as tmp:
            base = safe_state(tmp)
            live = base / "live"
            live.mkdir()
            with closing(sqlite3.connect(live/"wal.db")) as active:
                active.execute("PRAGMA journal_mode=WAL")
                active.execute("CREATE TABLE evidence(id)")
                active.execute("PRAGMA user_version=1")
                active.execute("INSERT INTO evidence VALUES(17)")
                active.commit()
                before = snapshot(live)
                if os.name != "nt":
                    with self.assertRaisesRegex(PreflightError, "POSIX.*라이브 WAL"):
                        database_copy(live/"wal.db",base/"copy.db",("CREATE TABLE evidence(id)",))
                    self.assertEqual(snapshot(live),before)
                    self.assertFalse((base/"copy.db").exists())
                    return
                database_copy(live/"wal.db",base/"copy.db",("CREATE TABLE evidence(id)",))
                self.assertEqual(snapshot(live),before)
                with closing(sqlite3.connect(base/"copy.db")) as copied:
                    self.assertEqual(copied.execute("SELECT * FROM evidence").fetchall(),[(17,)])
