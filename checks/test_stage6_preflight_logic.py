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
    @classmethod
    def setUpClass(cls):
        # Import scientific libraries before mocking subprocess.run. NumPy queries Windows with it on import.
        from stage2_web import runs

    def test_storage_is_validated_without_writing_to_user_folders(self):
        from stage2_web.cluster import preflight
        from srcs.configs.paths import storage_layout
        with TemporaryDirectory(dir=check_paths()) as tmp:
            base = safe_state(tmp)
            source = safe_state(base / "state")
            settings = source / "settings"
            settings.mkdir(parents=True)
            paths = {kind: safe_state(base / kind) for kind in ("generation", "training", "analysis")}
            for path in paths.values():
                path.mkdir()
                (path / "fixture").write_bytes(b"unchanged")
            active = {kind: str(path) for kind, path in paths.items()}
            config = settings / "storage.json"
            config.write_text(json.dumps({"format": 1, "active": active}), encoding="utf-8")
            def signatures():
                return {path: [(p.relative_to(path), p.stat().st_mtime_ns)
                               for p in sorted([path, *path.rglob("*")])] for path in (source, *paths.values())}
            before = signatures()
            inherited = storage_layout(source / "runtime", active=active, state=source).worker_env()["ORBIT_STUDIO_WORKER_LAYOUT"]
            with patch.dict(os.environ, ORBIT_STUDIO_WORKER_LAYOUT=inherited), \
                    patch.object(preflight.subprocess, "run", wraps=preflight.subprocess.run) as restart:
                dest = base / "trial"
                preflight.check(source, dest, source / "cluster-keys")
                self.assertEqual(signatures(), before)
                self.assertFalse((dest / "settings/storage.json").exists())
                self.assertEqual(restart.call_args.kwargs["env"]["ORBIT_STUDIO_STATE_DIR"], str(dest))
                self.assertNotIn("ORBIT_STUDIO_WORKER_LAYOUT", restart.call_args.kwargs["env"])
            for invalid, expected in (("{", "설정 파일"),
                                      (json.dumps({"format": 1, "active": dict(active, analysis=str(base / "absent"))}),
                                       "저장 위치가 없습니다")):
                config.write_text(invalid, encoding="utf-8")
                before = signatures()
                with self.assertRaisesRegex(preflight.PreflightError, expected), patch.object(preflight.subprocess, "run") as probe:
                    preflight.check(source, base / "rejected", source / "cluster-keys")
                probe.assert_not_called()
                self.assertFalse((base / "absent").exists())
                self.assertEqual(signatures(), before)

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

    def test_state_folder_reached_through_a_link(self):
        # An installation may link its state folder elsewhere. The app resolves that link, so
        # the preflight must check the keys at the resolved path, while a linked key folder
        # itself is still refused.
        from stage2_web.cluster import preflight
        from stage2_web.cluster.agent import Agent

        def link(target, path):
            if os.name == "nt":
                import _winapi
                _winapi.CreateJunction(str(target), str(path))
            else:
                os.symlink(target, path, target_is_directory=True)

        with TemporaryDirectory(dir=check_paths()) as tmp:
            base = safe_state(tmp)
            real = safe_state(base/"real")
            keys = safe_state(real/"cluster-keys")
            Agent(safe_state(real/"runtime/cluster"), keys, lambda: {}).create_key("node")
            install = base/"install"
            install.mkdir()
            link(real, install/"state")
            with patch.dict(os.environ, {"ORBIT_STUDIO_STATE_DIR": str(base/"copy")}), \
                    patch.object(preflight.subprocess, "run") as restart:
                os.environ.pop("ORBIT_STUDIO_CLUSTER_KEY_DIR", None)
                preflight.main([str(install/"state")])
                restart.assert_called_once()
            other = safe_state(base/"other-keys")
            other.mkdir()
            for item in keys.iterdir():
                os.replace(item, other/item.name)
            keys.rmdir()
            link(other, keys)
            with patch.dict(os.environ, {"ORBIT_STUDIO_STATE_DIR": str(base/"copy-2")}), \
                    patch.object(preflight.subprocess, "run") as restart, self.assertRaises(SystemExit) as refused:
                os.environ.pop("ORBIT_STUDIO_CLUSTER_KEY_DIR", None)
                preflight.main([str(install/"state")])
            self.assertIn("키 폴더 접근 권한", str(refused.exception))
            restart.assert_not_called()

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
