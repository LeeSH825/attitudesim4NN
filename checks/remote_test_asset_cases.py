"""별도 TEST 창 자산과 결과 자산의 파일 경계, 해시, 의존 모델을 검증한다."""
from contextlib import ExitStack, nullcontext
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from uuid import UUID

from checks.stage0_runtime import safe_state
from checks.stage2_artifact_cases import dataset, digest, json_file, test_context
from stage2_web.cluster import artifact_scanners, artifacts, cache_validation as validation, provider
from stage2_web.heldout_evaluation import _directory


class RemoteTestAssetCases(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory(dir=safe_state(os.environ["TEMP"]))
        self.addCleanup(scratch.cleanup)
        self.base = Path(scratch.name)
        self.ctx = test_context(self.base / "sender")
        self.ctx._named_root = lambda _: ("state", self.base)
        self.ctx.layout = type("Layout", (), {"collections": self.ctx.store.folder / "collections"})()
        self.receiver = self.base / "receiver"
        self.model = "a" * 64
        self.checkpoint = "b" * 64

    def stage(self, item, source):
        key = item["asset"]["asset_id"]
        manifest = artifacts.read_asset_manifest((self.ctx.exports / "manifests" / (key + ".json")).read_bytes(), key)
        for row in manifest["files"]:
            path = provider._file_path(self.ctx, source, item, row)
            dest = self.receiver / row["path"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
        return manifest

    def verify(self, manifest):
        def lease(key, kind):
            if kind == "test_evaluation_result":
                self.assertEqual(key, self.summary_id)
                return nullcontext((self.summary_root, {}, {}))
            self.assertEqual((key, kind), (self.model, "training_result"))
            return nullcontext((None, {"origin": {"sha256": self.checkpoint}}, {}))
        return validation.verify_tree(self.receiver, manifest, lease)

    def reject(self, manifest, name, data):
        path = self.receiver / name
        before = path.read_bytes() if path.is_file() else None
        changed = deepcopy(manifest)
        changed["files"] = [r for r in changed["files"] if r["path"] != name]
        try:
            if data is None:
                path.unlink()
            else:
                if isinstance(data, dict):
                    data = json.dumps(data).encode()
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                changed["files"].append(dict(path=name, bytes=len(data), sha256=digest(path)))
            with self.subTest(name=name), self.assertRaises(validation.CacheValidationError):
                self.verify(changed)
        finally:
            if before is not None:
                path.write_bytes(before)
            else:
                path.unlink()

    def test_generation_scope_publishes_and_withdraws_its_test_windows(self):
        from zipfile import ZipFile
        from checks.stage2_catalog_cases import CatalogCases
        from srcs.configs.paths import storage_layout
        from stage2_web.cluster import training_spec
        from stage2_web.cluster.agent import AgentStore
        from stage2_web.cluster.inventory import Inventory
        from stage2_web.runs import RunBusyError, RunStore

        key = "1" * 32
        original = dataset(self.ctx, key)
        with ZipFile(original.parent.parent / "results.zip", "a") as archive:
            archive.write(original / "windows/0003/truth.npz", "windows/0003/truth.npz")
        layout = storage_layout(self.ctx.store.folder, state=self.ctx.state_root)
        store = RunStore(layout.runtime, layout=layout, start=False)
        self.addCleanup(store.close)
        agent = SimpleNamespace(store=AgentStore(layout.runtime / "cluster" / "agent.sqlite3"))
        inv = Inventory(agent, store, store.training)
        store.inventory_hook = inv.enqueue
        inv.set_shares({"selected": [{"scope": "generation", "local_id": key}]})
        inv.scan({("generation", key)})
        source = inv.lookup_item("dataset", key)
        item = inv.lookup_item("test_windows", key)
        self.assertTrue(source["usable_for_training"])
        self.assertFalse(item["usable_for_training"])
        self.assertEqual((item["scope"], item["local_id"], item["display_name"]), ("generation", key, "A · TEST 창"))
        self.assertEqual(item["summary"], dict(source_kind="dataset", source_asset_id=source["asset"]["asset_id"],
                         test_windows=1, manifest_sha256=digest(original / "manifest.json"),
                         split_sha256=digest(original / "split_lock.json")))
        self.assertEqual(inv.lookup_item("generation", key)["reason"], "heldout_files")
        _, _, train_manifest = provider._source(inv, source, source["asset"]["asset_id"])
        self.assertFalse(any(r["path"].startswith("windows/0003/") for r in train_manifest["files"]))
        aid = item["asset"]["asset_id"]
        with ExitStack() as pins:
            pins.enter_context(provider._source_lease(store, item))
            with self.assertRaises(RunBusyError):
                store.delete(key)
            root, _, manifest = provider._source(inv, item, aid)
            self.assertEqual(root, original)
            paths = {r["path"] for r in manifest["files"]}
            self.assertIn("windows/0003/truth.npz", paths)
            self.assertNotIn("orbit_export/provenance.json", paths)
            for row in manifest["files"]:
                name = row["path"]
                self.assertTrue(not name.startswith("windows/") or name.startswith("windows/0003/"))
                path = provider._file_path(inv, root, item, row)
                self.assertEqual(path, original / name)
                dest = self.receiver / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dest)
            self.assertEqual(provider.verified_origin(inv, aid, leases=pins)[0], original)
            self.verify(manifest)

        catalog = CatalogCases()
        self.addCleanup(catalog.doCleanups)
        catalog.setUp()
        state, rows, _ = inv.snapshot()
        catalog.snapshot(rows, seq=state["seq"])
        runtime = SimpleNamespace(agent=SimpleNamespace(relay=lambda path: catalog.co.dispatch("GET", path, {}, catalog.der)))
        source_id = source["asset"]["asset_id"]
        _, origin = training_spec.catalog_training_source(runtime, dict(kind="dataset", asset_id=source_id))
        self.assertEqual(origin["local_id"], key)
        self.assertEqual(training_spec._test_windows(runtime, source_id, origin), aid)

        with (original / "windows/0003/receipt.json").open("ab") as receipt:
            receipt.write(b" ")
        inv.scan({("generation", key)})
        self.assertEqual(inv.lookup_asset("dataset", key), source_id)
        revised = inv.lookup_asset("test_windows", key)
        self.assertTrue(revised and revised != aid)
        self.assertIsNone(provider.verified_origin(inv, aid))
        inv.dirty.clear()
        store.delete(key)
        self.assertIn(("generation", key), inv.dirty)
        inv.scan(inv.dirty)
        self.assertIsNone(inv.lookup_item("dataset", key))
        self.assertIsNone(inv.lookup_item("test_windows", key))
        self.assertIsNone(provider.verified_origin(inv, revised))

    def test_dataset_verifies_only_the_locked_test_files(self):
        key = "1" * 32
        root = dataset(self.ctx, key)
        source, item = artifacts.scan_item(self.ctx, "project_dataset", key)
        self.assertEqual(item["summary"], dict(source_kind="dataset", source_asset_id=source["asset"]["asset_id"],
                         test_windows=1, manifest_sha256=digest(root / "manifest.json"),
                         split_sha256=digest(root / "split_lock.json")))
        manifest = self.stage(item, root)
        self.verify(manifest)
        paths = {r["path"] for r in manifest["files"]}
        self.assertIn("windows/0003/receipt.json", paths)
        self.assertNotIn("orbit_export/provenance.json", paths)
        truth = "windows/0003/truth.npz"
        self.reject(manifest, truth, None)
        self.reject(manifest, truth, (root / "windows/0000/truth.npz").read_bytes())
        self.reject(manifest, "windows/0000/truth.npz", (root / truth).read_bytes())
        self.reject(manifest, "extra.json", {})
        doc = json.loads((root / "manifest.json").read_bytes())
        doc.pop("split_sha256")
        doc["records"][3]["split"] = "VALID"
        self.reject(manifest, "manifest.json", doc)
        (self.receiver / truth).write_bytes(b"changed")
        with self.assertRaisesRegex(validation.CacheValidationError, "hash_mismatch"):
            self.verify(manifest)

    def test_collection_resolves_original_members_and_checks_their_identity(self):
        members = []
        for symbol, role in zip("123", ("TRAIN", "VALID", "TEST")):
            key = symbol * 32
            root = dataset(self.ctx, key, source_parent=key, policy="scenario_group")
            members.append(dict(id=key, split=role, windows=[dict(id=0, start_s=0, end_s=80)],
                                manifest_sha256=digest(root / "manifest.json"), window_s=80,
                                protocol_sha256=digest(root / "protocol.json"), split_sha256=digest(root / "split_lock.json")))
        cid = "4" * 32
        original = self.ctx.layout.collections / cid
        collection = dict(id=cid, schema="scenario-collection-v1", name="묶음", preview_token="fixed", members=members)
        json_file(original / "manifest.json", collection)
        scanned = artifacts.scan_item(self.ctx, "collection", cid)
        source = next(r for r in scanned if r["kind"] == "collection")
        item = next(r for r in scanned if r["kind"] == "test_windows")
        manifest = self.stage(item, original)
        self.assertEqual(item["summary"]["source_asset_id"], source["asset"]["asset_id"])
        self.assertEqual(item["summary"]["collection_sha256"], digest(self.receiver / "collection.json"))
        self.assertEqual((self.receiver / "collection.json").read_bytes(), (original / "manifest.json").read_bytes())
        self.assertEqual(set(source["asset"]["dependencies"]), {m["id"] for m in members[:2]})
        self.verify(manifest)
        prefix = f"members/{members[-1]['id']}/"
        truth = prefix + "windows/0000/truth.npz"
        self.reject(manifest, truth, None)
        self.reject(manifest, prefix + "windows/0002/truth.npz", (self.receiver / truth).read_bytes())
        self.reject(manifest, "members/" + members[0]["id"] + "/manifest.json", {})
        for field in ("manifest_sha256", "protocol_sha256", "split_sha256"):
            wrong = deepcopy(collection)
            wrong["members"][-1][field] = "c" * 64
            self.reject(manifest, "collection.json", wrong)
        self.reject(manifest, prefix + "manifest.json", (self.receiver / (prefix + "manifest.json")).read_bytes() + b" ")

    def local_cache(self, scopes):
        from srcs.configs.paths import storage_layout
        from stage2_web.cluster.agent import AgentStore
        from stage2_web.cluster.cache import VerifiedCache
        from stage2_web.cluster.inventory import Inventory

        store = self.ctx.store
        store.layout = storage_layout(store.folder, state=self.ctx.state_root)
        store.read_record = lambda key: nullcontext(json.loads((store.jobs / key / "job.json").read_bytes()))
        agent = SimpleNamespace(store=AgentStore(store.folder / "cluster" / "agent.sqlite3"))
        agent.store.update(node_id=str(UUID(int=1)))
        inv = Inventory(agent, store, SimpleNamespace())
        inv.set_shares({"selected": [dict(scope=scope, local_id=key) for scope, key in scopes]})
        inv.scan(changes=scopes)
        cache = VerifiedCache(store, agent, inv, self.base / "keys", root=self.base / "cache")
        store.asset_resolver = cache
        cache.start()
        return cache

    def test_local_test_copy_reserves_space_against_another_transfer(self):
        from unittest.mock import patch
        from stage2_web.cluster.errors import ClusterError
        from stage2_web.cluster.transfer import TransferManager

        key = "project-600s"
        shutil.copytree(dataset(self.ctx, "1" * 32), self.ctx.state_root / "data/sensor_600s")
        cache = self.local_cache([("project_dataset", key)])
        test_asset = cache.inventory.lookup_item("test_windows", key)["asset"]
        limit = test_asset["bytes"] + 40
        cache.settings(limit)
        receiver = TransferManager(cache.agent, cache, .2)
        self.addCleanup(receiver.close)
        other = "f" * 64

        def interrupt_copy(*args, **kwargs):
            self.assertEqual(receiver.available("dataset"), 40)
            with self.assertRaises(ClusterError) as caught:
                receiver._reserve(other, 41, "dataset")
            self.assertEqual(caught.exception.reason, "insufficient_space")
            raise InterruptedError("시험용 복사 중단")

        with (patch.object(shutil, "copyfileobj", side_effect=interrupt_copy),
              self.assertRaisesRegex(InterruptedError, "시험용 복사 중단")):
            with cache.lease_test_windows(test_asset["asset_id"]):
                self.fail("중단된 사본에 임대가 생성되었습니다.")
        self.assertEqual(receiver.available("dataset"), limit)
        receiver._reserve(other, limit, "dataset")
        self.assertEqual(receiver.available("dataset"), 0)

    def test_local_provider_materializes_only_the_declared_inputs(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        from unittest.mock import patch

        from checks.compare_options_fixture import make_runtime
        from stage2_web.cluster.errors import ClusterError
        from stage2_web.stage9_jobs import TrainingJobs
        from stage2_web.stage9_sources import training_source

        store = self.ctx.store
        dataset_key = "project-600s"
        original = self.ctx.state_root / "data" / "sensor_600s"
        shutil.copytree(dataset(self.ctx, "1" * 32), original)
        collection_key = make_runtime(store.folder, duration=70)
        cache = self.local_cache([("project_dataset", dataset_key), ("collection", collection_key)])
        inv = cache.inventory
        collection = store.layout.collections / collection_key
        training = TrainingJobs(store, start=False)
        self.addCleanup(training.close)
        for kind, key, root in (("dataset", dataset_key, original), ("collection", collection_key, collection)):
            with self.subTest(kind=kind):
                asset = inv.lookup_item(kind, key)["asset"]
                source, deps = asset["asset_id"], asset["dependencies"]
                heldout = inv.lookup_item("test_windows", key)["asset"]["asset_id"]
                wire = (inv.exports / "manifests" / (heldout + ".json")).read_bytes()
                files = artifacts.read_asset_manifest(wire, heldout)["files"]
                training.records[key] = dict(status="running", request={}, source=dict(kind=kind, asset_id=source),
                                             cluster=dict(test_windows=heldout))

                def lease_source():
                    with cache.lease(source, kind) as (path, info, _):
                        self.assertEqual((path, info["source"]), (root, "cluster_origin"))

                copying, release = Event(), Event()
                copy = shutil.copyfileobj

                def wait_before_copy(*args, **kwargs):
                    copying.set()
                    if not release.wait(30):
                        raise AssertionError("TEST 파일 복사 대기가 끝나지 않았습니다.")
                    return copy(*args, **kwargs)

                with ThreadPoolExecutor(2) as workers, patch.object(shutil, "copyfileobj", side_effect=wait_before_copy):
                    pending = workers.submit(training._recover_input_leases, key, cache)
                    try:
                        self.assertTrue(copying.wait(15), "TEST 파일 복사를 시작하지 않았습니다.")
                        workers.submit(lease_source).result(timeout=10)
                    finally:
                        release.set()
                    self.assertTrue(pending.result(timeout=30))

                self.assertEqual(cache.verified([source, *deps.values(), heldout]), {heldout})
                with self.assertRaises(ClusterError) as busy:
                    cache.remove(heldout)
                self.assertEqual(busy.exception.reason, "asset_in_use")
                self.assertFalse((cache.root_for(kind) / "objects" / source).exists())
                for dep in deps.values():
                    self.assertFalse((cache.root_for("dataset") / "objects" / dep).exists())
                test_root = cache.root_for("test_windows") / "objects" / heldout
                self.assertEqual({p.relative_to(test_root).as_posix(): digest(p)
                                  for p in test_root.rglob("*") if p.is_file()},
                                 {entry["path"]: entry["sha256"] for entry in files})
                stage = self.base / ("worker-" + kind)
                stage.mkdir()
                with training_source(store, kind, "asset:" + source, stage=stage) as (_, train, members):
                    if kind == "dataset":
                        self.assertEqual(train, original)
                        self.assertTrue((test_root / "windows/0003/truth.npz").is_file())
                        self.assertFalse((test_root / "windows/0000").exists())
                    else:
                        self.assertEqual(members, {k: str(store.jobs / k / "data/stage3") for k in deps})
                        doc = json.loads((collection / "manifest.json").read_bytes())
                        test_member, = (m for m in doc["members"] if m["split"] == "TEST")
                        self.assertNotIn(test_member["id"], members)
                        self.assertTrue((test_root / "members" / test_member["id"] / "windows/0000/truth.npz").is_file())
                        self.assertEqual((test_root / "collection.json").read_bytes(), (root / "manifest.json").read_bytes())
                with patch.object(shutil, "copyfileobj", side_effect=AssertionError("검증된 TEST 자산을 다시 복사했습니다.")):
                    with cache.lease_test_windows(heldout) as (path, info, _):
                        self.assertEqual((path, info["source"]), (test_root, "cluster_cache"))

    def test_local_test_lease_reuses_racing_download_at_capacity(self):
        from unittest.mock import patch
        from stage2_web.cluster.errors import ClusterError

        key = "project-600s"
        original = self.ctx.state_root / "data" / "sensor_600s"
        shutil.copytree(dataset(self.ctx, "1" * 32), original)
        cache = self.local_cache([("project_dataset", key)])
        asset = cache.inventory.lookup_asset("test_windows", key)
        wire = (cache.inventory.exports / "manifests" / (asset + ".json")).read_bytes()
        files = artifacts.read_asset_manifest(wire, asset)["files"]
        size = sum(row["bytes"] for row in files)
        cache.agent.store.update(cache_max_bytes=size)
        self.assertEqual(cache.available("test_windows"), size)
        for index, row in enumerate(files):
            shutil.copyfile(original / row["path"], cache.file_path(asset, index, "test_windows"))

        peer = dict(node_id=str(UUID(int=2)), local_id=key)
        copy_tree = cache._copy_test_windows
        with ExitStack() as download:
            def publish_then_copy(asset_id, local_id, pins):
                cache.publish(asset_id, wire, peer)
                download.enter_context(cache.lease(asset_id, "test_windows"))
                self.assertEqual(cache.available("test_windows"), 0)
                return copy_tree(asset_id, local_id, pins)

            with (patch.object(cache, "_copy_test_windows", side_effect=publish_then_copy),
                  patch.object(cache, "trim", wraps=cache.trim) as trim,
                  patch.object(shutil, "copyfileobj", side_effect=AssertionError("게시된 TEST 사본을 다시 복사했습니다."))):
                with cache.lease_test_windows(asset) as (root, info, _):
                    download.close()
                    self.assertEqual((info["source"], info["origin"]), ("cluster_cache", peer))
                    self.assertEqual({p.relative_to(root).as_posix(): digest(p) for p in root.rglob("*") if p.is_file()},
                                     {row["path"]: row["sha256"] for row in files})
                    with self.assertRaises(ClusterError) as busy:
                        cache.remove(asset)
                    self.assertEqual(busy.exception.reason, "asset_in_use")
                trim.assert_not_called()

    def test_result_output_hashes_and_model_dependency(self):
        import numpy as np
        from stage2_web.test_evaluation_worker import _save_identity

        key = "8" * 32
        root = _directory(self.ctx.store) / key
        (root / "member-0").mkdir(parents=True)
        np.savez(root / "member-0/attitude.npz", window_id=np.array([1]))
        node = str(UUID(int=1))
        member_id = "1" * 32
        member = dict(directory="member-0", dataset_id=member_id, window_ids=[1],
                      output_sha256={"attitude.npz": digest(root / "member-0/attitude.npz")})
        cache = self.base / "test-windows"
        collection = dict(id="4" * 32, schema="scenario-collection-v1", members=[dict(id=member_id, split="TEST")])
        json_file(cache / "collection.json", collection)
        prefix = "members/" + member_id + "/"
        for name in ("manifest.json", "split_lock.json", "protocol.json", "profiles.json"):
            json_file(cache / (prefix + name), {})
        rows = [dict(path=p.relative_to(cache).as_posix(), bytes=p.stat().st_size, sha256=digest(p))
                for p in cache.rglob("*.json")]
        wire = artifacts.asset_manifest("test_windows", artifacts.TEST_COLLECTION, rows)
        saved_manifest = self.base / "cached-manifest.json"
        saved_manifest.write_bytes(wire)
        _save_identity(cache, "collection", root, saved_manifest)
        shutil.rmtree(cache)
        doc = dict(id=key, state="complete", split="TEST", source_kind="collection", members=[member],
                   evaluated_by=dict(node_id=node), windows=1, manifest_sha256="c" * 64,
                   checkpoint_sha256=self.checkpoint, rms_deg=1., split_rms_deg=1., mekf_rms_deg=2.)
        json_file(root / "result.json", doc)
        model = dict(summary=dict(sha256=self.checkpoint), asset=dict(asset_id=self.model), display_name="시험")
        summary, arrays = artifact_scanners._test_result(self.ctx, dict(id=key), model)
        self.assertEqual(summary["asset"]["schema"], artifacts.TEST_RESULT)
        self.assertEqual(summary["asset"]["dependencies"], {"training_result": self.model})
        self.summary_id = summary["asset"]["asset_id"]
        self.assertEqual(arrays["asset"]["dependencies"], {"test_evaluation_result": self.summary_id})
        self.summary_root = self.receiver
        manifest = self.stage(summary, root)
        self.assertEqual({r["path"] for r in manifest["files"]}, {"result.json", "identity/collection.json",
                         "identity/test_windows.asset.json",
                         *("identity/" + prefix + n for n in ("manifest.json", "split_lock.json", "protocol.json"))})
        self.assertEqual((self.receiver / "identity/test_windows.asset.json").read_bytes(), wire)
        self.verify(manifest)
        self.reject(manifest, "unexpected.json", {})
        self.reject(manifest, "member-0/attitude.npz", (root / "member-0/attitude.npz").read_bytes())
        self.reject(manifest, "identity/collection.json", None)
        self.reject(manifest, "result.json", dict(doc, checkpoint_sha256="c"*64))
        self.reject(manifest, "result.json", dict(doc, state="running"))
        self.reject(manifest, "result.json", dict(doc, members=[dict(member, directory="member-1")]))
        self.reject(manifest, "result.json", dict(doc, members=[dict(member, output_sha256={"attitude.npz": "bad"})]))
        old = dict(manifest, schema="orbit-studio-test-evaluation/1")
        with self.assertRaisesRegex(validation.CacheValidationError, "protocol_error"):
            validation.check_limits(old)
        with self.assertRaisesRegex(ValueError, "asset_schema"):
            artifacts.asset_manifest(old["kind"], old["schema"], manifest["files"], old["dependencies"])
        self.receiver = self.base / "receiver-arrays"
        array_manifest = self.stage(arrays, root)
        self.assertEqual([r["path"] for r in array_manifest["files"]], ["member-0/attitude.npz"])
        self.verify(array_manifest)
        self.reject(array_manifest, "result.json", {})
        wrong = dict(doc, members=[dict(member, output_sha256={"attitude.npz": "0"*64})])
        json_file(self.summary_root / "result.json", wrong)
        with self.assertRaisesRegex(validation.CacheValidationError, "source_mismatch"):
            self.verify(array_manifest)
        json_file(root / "result.json", wrong)
        self.assertEqual(artifact_scanners._test_result(self.ctx, dict(id=key), model), [])
