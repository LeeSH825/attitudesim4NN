"""Importing a shared collection or model adds a local entry that points at the verified files."""
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from checks.stage0_runtime import safe_state


class ImportCases(unittest.TestCase):
    def setUp(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        tmp = tempfile.TemporaryDirectory(dir=os.environ["TEMP"])
        self.addCleanup(tmp.cleanup)
        self.root = safe_state(tmp.name)

    def test_collection_members_point_at_the_cached_datasets(self):
        from srcs.datasets.collection_store import read_version
        from stage2_web.cluster import imports

        cached = self.root / "cache"
        cached.mkdir()
        origin, members = "1" * 32, ["a" * 32, "b" * 32]
        doc = {"schema": "scenario-collection-v1", "id": origin, "name": "원격 묶음", "version": 3,
               "created_at": "2026-12-01T00:00:00Z", "preview_token": "p", "counts": {},
               "members": [{"id": key, "split": split, "windows": [{"id": 0}]} for key, split in zip(members, ("TRAIN", "VALID"))],
               "groups": [{"id": "g", "dataset_ids": members, "split": "TRAIN"}],
               "assignments": dict(zip(members, ("TRAIN", "VALID")))}
        (cached / "manifest.json").write_text(json.dumps(doc), encoding="utf-8")
        dependencies = {members[0]: "c" * 64, members[1]: "d" * 64}
        store = SimpleNamespace(folder=self.root / "state", inventory_hook=None)
        runtime = SimpleNamespace(store=store)
        info = {"source": "cluster_cache", "origin": {"local_id": origin}}
        aid = "e" * 64
        local = imports._collection(runtime, aid, cached, info, dependencies)
        self.assertEqual(local, imports.local_collection_id(aid))
        saved = read_version(store.folder, local)
        self.assertEqual([m["id"] for m in saved["members"]], ["asset:" + "c" * 64, "asset:" + "d" * 64])
        self.assertEqual(saved["groups"][0]["dataset_ids"], [m["id"] for m in saved["members"]])
        self.assertEqual(saved["assignments"], {"asset:" + "c" * 64: "TRAIN", "asset:" + "d" * 64: "VALID"})
        self.assertEqual((saved["name"], saved["version"], saved["source_asset_id"]), ("원격 묶음 · 가져옴", 3, aid))
        # Importing again finds the same local version.
        (cached / "manifest.json").write_text(json.dumps({**doc, "name": "바뀐 이름"}), encoding="utf-8")
        self.assertEqual(imports._collection(runtime, aid, cached, info, dependencies), local)
        self.assertEqual(read_version(store.folder, local)["name"], "원격 묶음 · 가져옴")

    def test_model_files_are_copied_into_runs_once(self):
        from stage2_web import stage9_checkpoints
        from stage2_web.cluster import imports

        cached = self.root / "model"
        cached.mkdir()
        files = {"config.json": b'{"sensor_nn": true}', "best.pt": b"weights", "web_result.json": b"{}"}
        for name, body in files.items():
            (cached / name).write_bytes(body)
        aid = "f" * 64
        info = {"origin": {"run_id": "web_stage9/x", "web": True, "sha256": "s" * 64}}
        runs = self.root / "runs"
        with patch.object(stage9_checkpoints, "RUNS", runs), \
                patch.object(stage9_checkpoints, "inspect_checkpoint") as inspected, \
                patch.object(stage9_checkpoints, "get_stage9_run") as reread:
            identifier = imports._model(aid, cached, info)
            self.assertEqual(identifier, "cluster/" + "f" * 32)
            target = runs / "cluster" / ("f" * 32)
            self.assertEqual({p.name: p.read_bytes() for p in target.iterdir()}, files)
            (cached / "best.pt").write_bytes(b"changed")
            imports._model(aid, cached, info)
            self.assertEqual((target / "best.pt").read_bytes(), b"weights")
        self.assertEqual(inspected.call_count, 1)
        reread.assert_called_with(identifier, "s" * 64, recover_width=False)
        self.assertFalse([p for p in (runs / "cluster").iterdir() if p.name.startswith(".")])

    def test_failed_transfer_is_reported_and_asked_again_only_on_retry(self):
        from contextlib import contextmanager
        import sqlite3
        from stage2_web.cluster import imports

        from contextlib import closing
        path = self.root / "agent.sqlite3"
        with closing(sqlite3.connect(path)) as conn:
            conn.executescript(imports.SCHEMA + """
                CREATE TABLE transfer_assets(asset_id TEXT PRIMARY KEY, received_bytes INTEGER, total_bytes INTEGER);
                CREATE TABLE transfer_members(request_id TEXT, asset_id TEXT, position INTEGER);""")

        class Cache:
            @contextmanager
            def lease(self, *args, **kwargs):
                raise FileNotFoundError
                yield

            def verified(self, ids):
                return set()

        class Transfers:
            def __init__(self):
                self.states = {}

            def request(self, asset_id):
                key = f"{len(self.states):032x}"
                self.states[key] = ("queued", None)
                return key

            def get_request(self, key):
                state, reason = self.states[key]
                return {"state": state, "reason": reason}

        transfers = Transfers()
        runtime = SimpleNamespace(cache=Cache(), transfers=transfers,
                                  agent=SimpleNamespace(store=SimpleNamespace(path=path)))
        body = {"asset_id": "e" * 64, "kind": "collection"}
        self.assertEqual(imports.bring(runtime, body)["state"], "transferring")
        first = next(iter(transfers.states))
        transfers.states[first] = ("failed", "limit_exceeded")
        for _ in range(2):
            self.assertEqual(imports.bring(runtime, body), {"state": "failed", "kind": "collection",
                                                           "reason": "limit_exceeded"})
        self.assertEqual(len(transfers.states), 1)
        self.assertEqual(imports.bring(runtime, {**body, "retry": True})["state"], "transferring")
        self.assertEqual(len(transfers.states), 2)
        # A finished transfer whose files are gone is fetched again.
        second = list(transfers.states)[-1]
        transfers.states[second] = ("verified", None)
        self.assertEqual(imports.bring(runtime, body)["state"], "transferring")
        self.assertEqual(len(transfers.states), 3)

    def test_malformed_shared_collection_is_refused(self):
        from stage2_web.cluster import imports
        cached = self.root / "bad"
        cached.mkdir()
        doc = {"schema": "scenario-collection-v1", "id": "1" * 32, "name": "x", "version": "1",
               "created_at": 5, "counts": {}, "members": [], "groups": [], "assignments": {}}
        (cached / "manifest.json").write_text(json.dumps(doc), encoding="utf-8")
        runtime = SimpleNamespace(store=SimpleNamespace(folder=self.root / "state", inventory_hook=None))
        with self.assertRaises(ValueError):
            imports._collection(runtime, "e" * 64, cached, {"origin": {"local_id": "1" * 32}}, {})
        self.assertFalse((self.root / "state" / "collections").exists())

    def test_dataset_import_pins_and_releases_the_verified_input(self):
        from contextlib import closing, nullcontext
        import sqlite3
        from stage2_web.cluster import cache, imports

        asset = "a" * 64
        db_path = self.root / "agent.sqlite3"
        conn = self.enterContext(closing(sqlite3.connect(db_path)))
        conn.executescript(cache.CACHE_SCHEMA + imports.SCHEMA)

        def lease(key, kind, *, members):
            self.assertEqual((key, kind, members), (asset, "dataset", False))
            return nullcontext((self.root, {"source": "cluster_cache"}, {}))

        runtime = SimpleNamespace(cache=SimpleNamespace(lease=lease), transfers=object(),
                                  agent=SimpleNamespace(store=SimpleNamespace(path=db_path)))
        body = {"asset_id": asset, "kind": "dataset"}
        self.assertEqual(imports.bring(runtime, body),
                         {"state": "imported", "kind": "dataset", "local_id": "asset:" + asset})
        self.assertEqual(conn.execute(cache.IMPORTED + "SELECT id FROM imported").fetchall(), [(asset,)])
        imports.remove(runtime, {"asset_id": asset})
        self.assertEqual(conn.execute(cache.IMPORTED + "SELECT id FROM imported").fetchall(), [])

    def test_request_shape(self):
        from stage2_web.cluster import imports
        from stage2_web.cluster.errors import ClusterError

        runtime = SimpleNamespace(cache=object(), transfers=object())
        for body in ({"asset_id": "e" * 64}, {"asset_id": "e" * 64, "kind": "trajectory"},
                     {"asset_id": "nothex", "kind": "collection"}):
            with self.subTest(body=body), self.assertRaises(ClusterError):
                imports.bring(runtime, body)
