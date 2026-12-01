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
               "created_at": "2026-12-01T00:00:00Z", "preview_token": "p",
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

    def test_request_shape(self):
        from stage2_web.cluster import imports
        from stage2_web.cluster.errors import ClusterError

        runtime = SimpleNamespace(cache=object(), transfers=object())
        for body in ({"asset_id": "e" * 64}, {"asset_id": "e" * 64, "kind": "dataset"},
                     {"asset_id": "nothex", "kind": "collection"}):
            with self.subTest(body=body), self.assertRaises(ClusterError):
                imports.bring(runtime, body)
