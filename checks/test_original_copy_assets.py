"""원본 사본의 파일 경계, 실행 지문과 묶음 의존성을 수신 쪽에서 확인한다."""
from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from checks.stage0_runtime import safe_state
from checks.stage2_artifact_cases import dataset, digest, json_file, test_context
from stage2_web.cluster import artifacts, cache_validation, original_assets, provider


class OriginalCopyAssetTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory(dir=safe_state(os.environ["TEMP"]))
        self.addCleanup(scratch.cleanup)
        self.base = Path(scratch.name)
        self.ctx = test_context(self.base / "source")
        self.ctx._named_root = lambda _: ("test", self.base)
        self.ctx.layout = SimpleNamespace(collections=self.base / "collections", batches=self.base / "batches")

    def run_item(self, key):
        stage = dataset(self.ctx, key, source_parent="parent-" + key)
        data = stage.parent
        json_file(data / "manifest.json", {"wheels": {"data": "wheels.npz"}})
        json_file(data / "environment/run.json", {})
        for name in ("attitude.npz", "wheels.npz", "environment/environment.npz"):
            np.savez(data / name, t_s=np.array([0, 1], dtype=np.int64))
        json_file(data / "truth/not-copied.json", {})
        return original_assets.scan_run(self.ctx, key)

    def receive(self, item, source):
        aid = item["asset"]["asset_id"]
        root = self.base / "received" / aid
        wire = (self.ctx.exports / "manifests" / (aid + ".json")).read_bytes()
        manifest = artifacts.read_asset_manifest(wire, aid)
        for row in manifest["files"]:
            path = provider._file_path(self.ctx, source, item, row)
            target = root / row["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        return root, manifest

    def test_run_tree_and_rejections(self):
        key = "1" * 32
        item = self.run_item(key)
        root, manifest = self.receive(item, self.ctx.store.jobs / key)
        cache_validation.verify_tree(root, manifest, None)
        print(f"original run payload {item['asset']['bytes']} bytes ({len(manifest['files'])} files)")
        names = {r["path"] for r in manifest["files"]}
        self.assertIn("data/stage3/windows/0003/truth.npz", names)
        self.assertTrue({"data/wheels.npz", "data/attitude.npz"} <= names)
        self.assertTrue(names.isdisjoint({"job.json", "results.zip", "data/truth/not-copied.json"}))
        self.assertEqual(item["summary"], {name + "_sha256": digest(root / "data/stage3" / filename)
                                          for name, filename in (("manifest", "manifest.json"), ("split", "split_lock.json"))})
        extra = root / "data/stage3/unlisted.json"
        json_file(extra, {})
        changed = deepcopy(manifest)
        changed["files"].append(dict(path="data/stage3/unlisted.json", bytes=extra.stat().st_size, sha256=digest(extra)))
        with self.assertRaises(cache_validation.CacheValidationError):
            cache_validation.verify_tree(root, changed, None)
        extra.unlink()
        changed = deepcopy(manifest)
        changed["files"][0]["sha256"] = "a" * 64
        with self.assertRaisesRegex(cache_validation.CacheValidationError, "hash_mismatch"):
            cache_validation.verify_tree(root, changed, None)
        changed = deepcopy(manifest)
        changed["files"][0]["path"] = "../outside.json"
        with self.assertRaises(artifacts.UnsupportedPath):
            artifacts.asset_manifest("original_copy", artifacts.ORIGINAL_RUN, changed["files"])
        name = "data/stage3/windows/0003/receipt.json"
        (root / name).unlink()
        changed = {**manifest, "files": [r for r in manifest["files"] if r["path"] != name]}
        with self.assertRaises(cache_validation.CacheValidationError):
            cache_validation.verify_tree(root, changed, None)

    def test_collection_requires_all_runs_and_preserves_batch_manifest(self):
        key, batch = "1" * 32, "2" * 32
        members = []
        received = {}
        for role, run_id in (("TRAIN", "3" * 32), ("TEST", "4" * 32)):
            item = self.run_item(run_id)
            received[item["asset"]["asset_id"]] = self.receive(item, self.ctx.store.jobs / run_id)[0]
            members.append({"id": run_id, "split": role, **item["summary"]})
        path = self.ctx.layout.collections / key / "manifest.json"
        json_file(path, {"schema": "scenario-collection-v1", "name": "묶음", "id": key,
                         "source_batch_id": batch, "members": members})
        batch_record = {"id": batch, "collection_id": key, "status": "done", "cluster": {"job_id": "5" * 32}}
        json_file(self.ctx.layout.batches / batch / "batch.json", batch_record)
        item = original_assets.scan_collection(self.ctx, key, batch)[-1]
        root, manifest = self.receive(item, path.parent)
        self.assertEqual((root / "manifest.json").read_bytes(), path.read_bytes())
        self.assertNotIn("cluster", json.loads((root / "batch.json").read_bytes()))
        self.assertEqual(manifest["dependencies"].keys(), {m["id"] for m in members})
        print(f"original collection payload {item['asset']['bytes']} bytes ({len(manifest['files'])} files)")

        @contextmanager
        def lease(aid, kind):
            self.assertEqual(kind, "original_copy")
            if aid not in received:
                raise FileNotFoundError
            yield received[aid], {}, {}

        cache_validation.verify_tree(root, manifest, lease)
        changed = deepcopy(manifest)
        changed["dependencies"].pop(members[1]["id"])
        with self.assertRaisesRegex(cache_validation.CacheValidationError, "missing_dependency"):
            cache_validation.verify_tree(root, changed, lease)
        received.pop(manifest["dependencies"][members[1]["id"]])
        with self.assertRaisesRegex(cache_validation.CacheValidationError, "missing_dependency"):
            cache_validation.verify_tree(root, manifest, lease)
