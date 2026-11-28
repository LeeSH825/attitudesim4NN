"""Run Stage 2 scanner, inventory, synchronization and optional local-hook regressions."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from checks.stage0_runtime import safe_state
from checks.stage2_artifact_cases import ArtifactCases, dataset, json_file, test_context
from checks.stage2_catalog_cases import CatalogCases
from checks.stage2_inventory_cases import InventoryCases
from stage2_web.cluster.config import ClusterSettings
from stage2_web.cluster.runtime import Runtime
from stage2_web.collections import create_collection
from stage2_web.runs import RunStore


class LocalHookCases(unittest.TestCase):
    def setUp(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        if "ORBIT_STUDIO_CLUSTER_KEY_DIR" in os.environ:
            safe_state(os.environ["ORBIT_STUDIO_CLUSTER_KEY_DIR"])
        temp = TemporaryDirectory(dir=os.environ["TEMP"])
        self.addCleanup(temp.cleanup)
        self.root = safe_state(Path(temp.name))
        self.key = "a" * 32
        self.train = "b" * 32
        self.group = "c" * 32

    def local_store(self, name):
        ctx = test_context(self.root / name)
        dataset(ctx, self.key)
        train = dict(id=self.train, name="시험 학습", status="done", created_at="2026-01-01T00:00:00Z")
        json_file(ctx.store.folder / "stage9" / self.train / "job.json", train)
        store = RunStore(ctx.store.folder)
        self.addCleanup(store.close)
        return store

    def mutate(self, store):
        store._update(self.key, status="done", progress=100)
        store.training._update(self.train, status="cancelled")
        group_record = dict(id=self.group, jobs=[], created_at="2026-01-01T00:00:00Z")
        store.training._save_group(group_record)
        version = create_collection(store, dict(name="고정 버전", dataset_ids=[self.key],
                                    ratios={"TRAIN": 100, "VALID": 0, "TEST": 0}))
        job = store.jobs / self.key / "job.json"
        train = store.training.folder / self.train / "job.json"
        group = store.training.group_folder / (self.group + ".json")
        captured = job.read_bytes(), train.read_bytes(), group.read_bytes()
        self.assertEqual(json.loads(captured[0])["progress"], 100)
        self.assertEqual(json.loads(captured[1])["status"], "cancelled")
        self.assertEqual(json.loads(captured[2]), group_record)
        return captured, store.delete(self.key), version["id"]

    def test_mode_on_connects_hooks_to_inventory_queue(self):
        from stage2_web.cluster.inventory import Inventory

        store = self.local_store("enabled")
        keys = safe_state(self.root / "keys")
        rt = Runtime(ClusterSettings(True, keys, 1), store, store.training)
        with patch.object(Inventory, "enqueue", autospec=True) as enqueue:
            rt.start()
            try:
                self.assertIsNone(rt.failure)
                _, _, version = self.mutate(store)
                self.assertEqual([(args[1], args[2]) for args, _ in enqueue.call_args_list],
                                 [("generation", self.key), ("training", self.train), ("training", self.group),
                                  ("collection", version), ("generation", self.key)])
            finally:
                rt.close()

    def test_disabled_and_broken_hooks_preserve_local_files_and_responses(self):
        observed = []
        def broken(scope, key):
            observed.append((scope, key))
            raise OSError("hook failed")

        off = self.local_store("off")
        self.assertIsNone(off.inventory_hook)
        expected = self.mutate(off)
        self.assertEqual(expected[1], {"id": self.key})
        self.assertFalse((off.folder / "cluster").exists())
        throwing = self.local_store("throwing")
        throwing.inventory_hook = broken
        self.assertEqual(self.mutate(throwing), expected)
        self.assertEqual(len(observed), 5)
        self.assertFalse((throwing.folder / "cluster").exists())

    def test_individually_shared_group_child_is_notified_on_state_change(self):
        store = self.local_store("group")
        manager = store.training
        child_id = "d" * 32
        sibling_id = "e" * 32
        child = dict(id=child_id, group_id=self.group, status="queued", depends_on=None)
        sibling = dict(child, id=sibling_id, depends_on=child_id)
        manager._save_group(dict(id=self.group, jobs=[child, sibling]))
        calls = []
        store.inventory_hook = lambda scope, key: calls.append((scope, key))
        manager._update(child_id, status="failed")
        self.assertEqual(calls, [("training", self.group), ("training", child_id), ("training", sibling_id)])


if __name__ == "__main__":
    unittest.main()
