"""On-disk cache publication, input fidelity, confinement and crash-recovery tests."""
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Timer
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from checks.stage0_runtime import safe_state
from checks.stage2_artifact_cases import dataset, digest, json_file, test_context
from stage2_web.cluster import artifacts, cache_validation, db
from stage2_web.cluster.agent import AgentStore
from stage2_web.cluster.cache import VerifiedCache
from stage2_web.cluster.cache_validation import CacheValidationError
from stage2_web.cluster.errors import ClusterError
from stage2_web.collections import CollectionConflictError, preview_collection
from stage2_web.filter_data import open_dataset
from stage2_web.runs import RunStore
from stage2_web.stage9_sources import training_source


def scientific_files(ctx, local_id, parent="mission-1", day=9):
    root = dataset(ctx, local_id, source_parent=parent)
    doc = json.loads((root / "manifest.json").read_bytes())
    lock = json.loads((root / "split_lock.json").read_bytes())
    lock.update(epoch_utc=f"2026-10-{day:02d}T02:03:38Z", valid=[2], guard=[1], test=[3], window_s=80)
    json_file(root / "split_lock.json", lock)
    doc.update(split_sha256=digest(root / "split_lock.json"),
               profile_sigmas={k: {"gyro_rad_s": 0.01, "mag_uT": 0.2} for k in ("common", "other")})
    for row in doc["records"]:
        if row["split"] == "GUARD":
            continue
        if row["split"] == "VALID":
            row["split"] = "VAL"
        folder = root / "windows" / f"{row['id']:04d}"
        gyro = np.arange(800 * 3).reshape(800, 3) / 100
        mag = np.arange(80 * 3).reshape(80, 3) / 100
        t = row["start_s"] + np.arange(1, 81)
        np.savez(root / row["truth"], q_true_wxyz=np.tile([1., 0, 0, 0], (81, 1)),
                 gyro_true_rad_s=gyro, mag_true_B_uT=mag)
        np.savez(root / row["field"], B_I_uT=mag, time_s=t)
        for k in ("truth", "field"):
            row[k + "_sha256"] = digest(root / row[k])
        for profile in doc["profile_sigmas"]:
            target = folder / (profile + ".npz")
            np.savez(target, gyro_raw_rad_s=gyro, mag_raw_uT=mag, mag_t_s=t,
                     gyro_t_s=row["start_s"] + np.arange(1, 801) / 10)
            row["profiles"][profile] = {"path": target.relative_to(root).as_posix(), "sha256": digest(target)}
        json_file(folder / "receipt.json", row)
    json_file(root / "manifest.json", doc)
    files = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*")
             if p.is_file() and not p.is_relative_to(root / "windows" / "0003")}
    files["orbit_export/provenance.json"] = artifacts.provenance_bytes(root, doc, lock, "workbench")
    return root, files


class CacheCases(unittest.TestCase):
    def setUp(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        for variable in ("ORBIT_STUDIO_CLUSTER_KEY_DIR", "ORBIT_STUDIO_CLUSTER_CACHE_DIR"):
            if os.environ.get(variable):
                safe_state(os.environ[variable])
        temp = TemporaryDirectory(dir=os.environ["TEMP"])
        self.addCleanup(temp.cleanup)
        self.base = safe_state(Path(temp.name))
        self.sender = test_context(self.base / "sender")
        self.local_id = "a" * 32
        self.root, self.files = scientific_files(self.sender, self.local_id)
        self.store = RunStore(self.base / "receiver/runtime")
        self.addCleanup(self.store.close)
        self.agent = SimpleNamespace(store=AgentStore(self.store.folder / "cluster/agent.sqlite3"))
        self.key_dir = safe_state(self.base / "receiver/keys")
        self.cache = VerifiedCache(self.store, self.agent, None, self.key_dir)
        self.cache.start()
        self.store.asset_resolver = self.cache

    def stage(self, files, *, deps=None, local_id=None):
        kind, schema = ("dataset", "bee-profile-data-v1") if deps is None else ("collection", "scenario-collection-v1")
        data = artifacts.asset_manifest(kind, schema, [dict(path=p, bytes=len(v), sha256=sha256(v).hexdigest())
                                                       for p, v in files.items()], deps)
        key = sha256(data).hexdigest()
        for index, row in enumerate(json.loads(data)["files"]):
            self.cache.file_path(key, index).write_bytes(files[row["path"]])
        return key, data, dict(node_id="5", local_id=local_id or self.local_id, display_name="A")

    def test_partial_is_hidden_and_verified_input_matches_real_training_data(self):
        from srcs.training.data import TrainingData
        key, data, origin = self.stage(self.files)
        for ctx in (open_dataset(self.store, "asset:" + key), training_source(self.store, "dataset", "asset:" + key),
                    training_source(self.store, "collection", "asset:" + key)):
            with self.assertRaises(FileNotFoundError), ctx:
                pass
        with self.assertRaises(FileNotFoundError):
            TrainingData(self.cache.root / "objects" / key, "common")
        self.cache.publish(key, data, origin)
        with training_source(self.store, "dataset", "asset:" + key) as (summary, root, _):
            self.assertEqual(summary["asset_id"], key)
            self.assertEqual(summary["manifest_sha256"], digest(self.root / "manifest.json"))
            self.assertEqual(summary["split_sha256"], digest(self.root / "split_lock.json"))
            a, b = TrainingData(root, "common"), TrainingData(self.root, "common")
            for name in ("TRAIN", "VAL", "TEST", "GUARD"):
                self.assertEqual(a.ids(name), b.ids(name))
            np.testing.assert_array_equal(a.window(0)["gyro_raw_rad_s"], b.window(0)["gyro_raw_rad_s"])
            with self.assertRaises(PermissionError):
                a.window(1)
            with self.assertRaises(ClusterError) as caught:
                self.cache.remove(key)
            self.assertEqual(caught.exception.reason, "asset_in_use")
        self.cache.remove(key)
        self.assertFalse(self.cache.is_local(key))

    def test_receiver_signatures_and_recovery_rehash_every_file(self):
        key, data, origin = self.stage(self.files)
        with patch.object(self.cache, "_register", side_effect=RuntimeError("injected")), self.assertRaises(RuntimeError):
            self.cache.publish(key, data, origin)
        self.assertFalse(self.cache.is_local(key))
        self.cache.start()
        self.assertTrue(self.cache.is_local(key))
        item = self.cache.status()["items"][0]
        self.assertEqual(item["origin"], origin)
        path = self.cache.root / "objects" / key / "manifest.json"
        path.write_bytes(path.read_bytes() + b" ")
        self.assertIn(key, self.cache.candidate_ids())
        self.assertNotIn(key, self.cache.local_ids())
        with self.assertRaises(FileNotFoundError), open_dataset(self.store, "asset:" + key):
            pass
        self.assertEqual(self.cache.status()["items"][0]["state"], "invalid")
        self.cache.start()
        self.assertEqual(self.cache.status()["items"][0]["state"], "quarantined")
        self.assertFalse(path.exists())
        other_key = "f" * 64
        (self.cache.root / "objects" / other_key).mkdir()
        (self.cache.root / "partial" / other_key).mkdir()
        self.cache.start()
        self.assertFalse((self.cache.root / "objects" / other_key).exists())
        self.assertFalse((self.cache.root / "partial" / other_key).exists())
        self.assertFalse(self.cache.is_local(other_key))
        # Quarantine retained the rejected copy and sidecar. A fresh good download repairs it.
        args = self.stage(self.files)
        self.cache.publish(*args)
        self.assertTrue(self.cache.is_local(key))
        path.write_bytes(path.read_bytes() + b"changed")
        self.assertFalse(self.cache.is_local(key))
        self.cache.publish(*self.stage(self.files))
        self.assertTrue(self.cache.is_local(key))
        with db.transaction(self.cache.db_path) as conn:
            conn.execute("UPDATE cache_entries SET state='publishing' WHERE asset_id=?", (key,))
        (self.cache.root / "manifests" / (key + ".json")).write_bytes(b"invalid")
        self.cache.start()
        self.assertFalse(self.cache.is_local(key))
        self.cache.publish(*self.stage(self.files))
        self.assertTrue(self.cache.is_local(key))
        self.cache.remove(key)
        self.assertFalse(list((self.cache.root / "quarantine").glob(key + "-*")))

    def test_wire_paths_rejected_before_materializing_files(self):
        args = self.stage(self.files)
        good = json.loads(args[1])
        sentinel = self.base / "sentinel"
        sentinel.write_bytes(b"unchanged")
        for name in ("../escape", "/absolute", "bad\\path", "C:/bad", "CON", "NUL.txt", "MANIFEST.JSON"):
            manifest = dict(good, files=[*good["files"], dict(path=name, bytes=1, sha256="f"*64)])
            manifest["files"].sort(key=lambda f: f["path"])
            data = artifacts.canonical_json(manifest)
            key = sha256(data).hexdigest()
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.cache.publish(key, data, args[2])
            self.assertFalse(self.cache.is_local(key))
            self.assertFalse((self.cache.root / "partial" / key).exists())
        self.assertEqual(sentinel.read_bytes(), b"unchanged")
        self.cache.publish(*args)

    def test_unverified_record_with_intact_files_is_invisible(self):
        args = self.stage(self.files)
        self.cache.publish(*args)
        key = args[0]
        self.assertTrue(self.cache.is_local(key))
        for state in ("publishing", "missing", "invalid", "quarantined"):
            with db.transaction(self.cache.db_path) as conn:
                conn.execute("UPDATE cache_entries SET state=? WHERE asset_id=?", (state, key))
            with self.subTest(state=state), self.assertRaises(FileNotFoundError), open_dataset(self.store, "asset:"+key):
                pass

    def test_internal_legacy_reference_must_exist_even_without_original_digest(self):
        files = dict(self.files)
        doc = json.loads(files["manifest.json"])
        row = doc["records"][0]
        row.pop("truth_sha256")
        row["truth"] = "unlisted.npz"
        files["manifest.json"] = json.dumps(doc).encode()
        files["windows/0000/receipt.json"] = json.dumps(row).encode()
        args = self.stage(files)
        with self.assertRaises(ValueError):
            self.cache.publish(*args)
        self.assertFalse(self.cache.is_local(args[0]))
        self.cache.publish(*self.stage(self.files))

    def test_guard_without_arrays_validates_every_declared_receipt(self):
        doc = json.loads(self.files["manifest.json"])
        guard = next(row for row in doc["records"] if row["split"] == "GUARD")
        self.assertTrue({"truth", "field", "profiles", "receipt"}.isdisjoint(guard))
        self.cache.publish(*self.stage(self.files))
        for name in ("../escape.json", "windows/0001/not-listed.json"):
            guard["receipt"] = name
            args = self.stage(dict(self.files, **{"manifest.json": json.dumps(doc).encode()}))
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.cache.publish(*args)
            self.assertFalse(self.cache.is_local(args[0]))
        name = guard["receipt"] = "windows/0001/receipt.json"
        for receipt in ({"truth": "../escape.npz"}, {"id": 1, "split": "GUARD"}):
            content = json.dumps(receipt).encode()
            guard["receipt_sha256"] = sha256(content).hexdigest()
            files = dict(self.files, **{name: content, "manifest.json": json.dumps(doc).encode()})
            args = self.stage(files)
            if "truth" in receipt:
                with self.assertRaises(ValueError):
                    self.cache.publish(*args)
                self.assertFalse(self.cache.is_local(args[0]))
            else:
                self.cache.publish(*args)
                self.assertTrue(self.cache.is_local(args[0]))

    def test_unscanned_cache_directory_and_missing_object(self):
        from stage2_web.cluster.inventory import Inventory, SHARE_SCOPES
        key, data, origin = self.stage(self.files)
        self.cache.publish(key, data, origin)
        inventory = Inventory(self.agent, self.store, self.store.training, state_root=self.base / "receiver")
        inventory.set_shares({"selected": [{"scope": scope} for scope in SHARE_SCOPES]})
        inventory.scan()
        with db.transaction(inventory.path, write=False) as conn:
            self.assertIsNone(conn.execute("SELECT 1 FROM inventory_items WHERE last_asset_id=?", (key,)).fetchone())
        candidates = inventory.shares()
        self.assertNotIn(key, json.dumps(candidates))
        (self.cache.root / "objects" / key).rename(self.base / "offline-object")
        self.cache.start()
        self.assertFalse(self.cache.is_local(key))
        self.assertEqual(self.cache.status()["items"][0]["state"], "missing")

    def test_internal_paths_and_receipt_must_designate_exact_listed_bytes(self):
        doc = json.loads(self.files["manifest.json"])
        for bad in ("../bad", "/abs", "C:/bad", "C:bad", "NUL.txt", "a\\b", "unlisted.npz",
                    doc["records"][0]["truth"].upper(), doc["records"][0]["field"]):
            for name in ("manifest.json", "windows/0000/receipt.json"):
                with self.subTest(name=name, bad=bad):
                    encoded = json.loads(self.files[name])
                    row = encoded["records"][0] if name == "manifest.json" else encoded
                    row["truth"] = bad
                    args = self.stage(dict(self.files, **{name: json.dumps(encoded).encode()}))
                    with self.assertRaises(ValueError):
                        self.cache.publish(*args)
                    self.assertFalse(self.cache.is_local(args[0]))
        doc["records"][0]["receipt"] = "../escape"
        args = self.stage(dict(self.files, **{"manifest.json": json.dumps(doc).encode()}))
        with self.assertRaises(ValueError):
            self.cache.publish(*args)
        self.cache.publish(*self.stage(self.files))

    @unittest.skipUnless(os.name == "nt", "Windows junction")
    def test_junction_in_staging_does_not_change_external_file(self):
        import _winapi
        args = self.stage(self.files)
        tree = self.cache.root / "partial" / args[0] / "tree"
        tree.mkdir()
        outside = self.base / "outside"
        outside.mkdir()
        sentinel = outside / "do-not-modify"
        sentinel.write_bytes(b"unchanged")
        _winapi.CreateJunction(str(outside), str(tree / "windows"))
        with self.assertRaises(ValueError):
            self.cache.publish(*args)
        self.assertEqual(list(outside.iterdir()), [sentinel])
        self.assertEqual(sentinel.read_bytes(), b"unchanged")
        self.assertFalse(self.cache.is_local(args[0]))
        (tree / "windows").rmdir()
        try:
            (tree / "unused").symlink_to(outside, target_is_directory=True)
        except OSError:
            pass
        else:
            with self.assertRaises(ValueError):
                self.cache.publish(*args)
            (tree / "unused").unlink()
        self.cache.publish(*args)
        self.assertTrue(self.cache.is_local(args[0]))

    def test_npz_header_limits_reject_unbounded_expansion_and_unsupported_entries(self):
        buffers = []
        header = BytesIO()
        np.lib.format.write_array_header_1_0(header, dict(shape=(2**40,), fortran_order=False, descr="<f8"))
        for payload in ({"huge.npy": header.getvalue()}, {"readme": b"data"},
                        {f"{i}.npy": b"x" for i in range(cache_validation.MAX_NPY_ENTRIES + 1)}):
            data = BytesIO()
            with ZipFile(data, "w") as archive:
                for name, value in payload.items():
                    archive.writestr(name, value)
            buffers.append(data.getvalue())
        data = BytesIO()
        np.savez(data, object=np.array([None], dtype=object))
        buffers.append(data.getvalue())
        for bad in buffers:
            args = self.stage(dict(self.files, **{"extra.npz": bad}))
            with self.subTest(size=len(bad)), self.assertRaisesRegex(CacheValidationError, "limit_exceeded"):
                self.cache.publish(*args)
            self.assertFalse(self.cache.is_local(args[0]))
        args = self.stage(self.files)
        self.cache.publish(*args)
        self.assertTrue(self.cache.is_local(args[0]))

    def test_byte_limits_and_reserved_space(self):
        for values, field in (([1, 2], "MAX_FILES"), ([2, 2], "MAX_BYTES"), ([4], "MAX_FILE"), ([4], "MAX_JSON")):
            name = "receipt.json" if field == "MAX_JSON" else "file.npz"
            doc = {"files": [dict(bytes=n, path=name) for n in values]}
            with self.subTest(field=field), patch.object(cache_validation, field, 1), self.assertRaisesRegex(
                    CacheValidationError, "limit_exceeded"):
                cache_validation.check_limits(doc)
            cache_validation.check_limits(doc)
        self.cache.settings(100)
        self.assertEqual(self.cache.available(), 100)
        self.cache.publish(*self.stage(self.files))
        self.assertEqual(self.cache.available(), 0)

    @unittest.skipUnless(os.name == "nt", "Windows directory publication")
    def test_publication_retries_while_file_is_open_and_stops_at_limit(self):
        from stage2_web.cluster import cache
        from checks.stage2_inventory_cases import deny_read
        args = self.stage(self.files)
        _, other_files = scientific_files(self.sender, "f"*32, parent="still-open")
        working = self.stage(other_files)
        self.cache.publish(*working)
        original = cache._rename
        def lock_before_rename(source, target):
            if source.name != "tree":
                return original(source, target)
            with ExitStack() as handles:
                handles.enter_context(deny_read(source / "manifest.json"))
                self.assertTrue(self.cache.is_local(working[0]))
                timer = Timer(0.3, handles.close)
                timer.start()
                try:
                    return original(source, target)
                finally:
                    timer.join()
        with patch.object(cache, "_rename", side_effect=lock_before_rename), patch.object(cache, "LOCK_DELAYS", ()):
            with self.assertRaisesRegex(ClusterError, ".") as caught:
                self.cache.publish(*args)
            self.assertEqual(caught.exception.reason, "cache_busy")
        self.assertFalse(self.cache.is_local(args[0]))
        with patch.object(cache, "_rename", side_effect=lock_before_rename):
            self.cache.publish(*args)
        self.assertTrue(self.cache.is_local(args[0]))

    def test_origin_provenance_preserves_preview_and_restrictions(self):
        originals, copies = [], []
        # Two sensor realizations share their physical parent. Another spacecraft timeline
        # overlaps them, and two independent dates make three physical groups.
        for idx, (parent, day) in enumerate((("same", 9), ("same", 9), ("other", 9), ("later", 10), ("last", 11))):
            key = f"{idx+1:032x}"
            root, files = scientific_files(self.sender, key, parent, day)
            # Distinct display names make order-sensitive warning text observable.
            config = json.loads((root.parent.parent / "job.json").read_bytes())
            config["name"] = "member " + str(idx)
            json_file(root.parent.parent / "job.json", config)
            doc = json.loads(files["manifest.json"])
            doc["seed"] = idx
            files["manifest.json"] = json.dumps(doc).encode()
            (root / "manifest.json").write_bytes(files["manifest.json"])
            args = self.stage(files, local_id=key)
            args[2]["display_name"] = config["name"]
            self.cache.publish(*args)
            originals.append(key)
            copies.append("asset:" + args[0])
        sender = RunStore(self.sender.store.folder)
        self.addCleanup(sender.close)
        for seed in (41, 67):
            options = dict(seed=seed, ratios=dict(TRAIN=34, VALID=33, TEST=33))
            a = preview_collection(sender, dict(options, dataset_ids=originals))
            b = preview_collection(self.store, dict(options, dataset_ids=copies))
            for field in ("warnings", "counts"):
                self.assertEqual(a[field], b[field])
            for g, h in zip(a["groups"], b["groups"]):
                self.assertEqual((g["id"], g["split"]), (h["id"], h["split"]))
            back = {m["origin"]["local_id"]: m for m in b["members"]}
            for m in a["members"]:
                for field in ("scenario_id", "spacecraft", "satellite_id", "epoch_utc", "end_utc", "split"):
                    self.assertEqual(m[field], back[m["id"]][field])
        for reason in ("absent", "provenance_missing", "provenance_conflict"):
            files = dict(self.files)
            prov = json.loads(files.pop("orbit_export/provenance.json"))
            if reason != "absent":
                prov.update(physical_parent_id=None, output_fingerprint=None, scenario_id=None, restrictions=[reason])
                files["orbit_export/provenance.json"] = artifacts.canonical_json(prov)
            args = self.stage(files)
            self.cache.publish(*args)
            expected = "provenance_missing" if reason == "absent" else reason
            with self.assertRaisesRegex(ValueError, "새 묶음 구성 제한.*" + expected + ".*" + args[0]):
                preview_collection(self.store, dict(dataset_ids=["asset:" + args[0]]))
            self.assertIn((args[0], expected), [(x["asset_id"], x["restriction"]) for x in self.cache.status()["items"]])

    def test_collection_dep_mapping_original_split_and_projection_recheck(self):
        members, deps = [], {}
        legacy_files = {}
        for idx, role in enumerate(("TRAIN", "VALID", "TEST")):
            local = f"{idx+1:032x}"
            root, files = scientific_files(self.sender, local, str(idx), 10 + idx)
            if role == "VALID":
                # Legacy dataset: the saved collection is the only evidence for its original lock hash.
                legacy_manifest = json.loads(files["manifest.json"])
                del legacy_manifest["split_sha256"]
                files["manifest.json"] = json.dumps(legacy_manifest).encode()
                (root / "manifest.json").write_bytes(files["manifest.json"])
                legacy_files = files
            if role != "TEST":
                args = self.stage(files, local_id=local)
                self.cache.publish(*args)
                deps[local] = args[0]
            members.append(dict(id=local, split=role, window_s=80, windows=[dict(id=0, start_s=0, end_s=80)],
                                manifest_sha256=sha256(files["manifest.json"]).hexdigest(),
                                protocol_sha256=sha256(files["protocol.json"]).hexdigest(),
                                split_sha256=sha256(files["split_lock.json"]).hexdigest()))
        cid = "e" * 32
        doc = dict(schema="scenario-collection-v1", id=cid, preview_token="original-token", version=1,
                   name="collection", members=members)
        raw = {"manifest.json": json.dumps(doc).encode()}
        args = self.stage(raw, deps=deps, local_id=cid)
        self.cache.publish(*args)
        json_file(self.sender.store.folder / "collections" / cid / "manifest.json", doc)
        sender = RunStore(self.sender.store.folder)
        self.addCleanup(sender.close)
        # Same local ID, different scientific bytes on receiver.
        dataset(test_context(self.base / "receiver"), members[0]["id"], source_parent="wrong-parent")
        project = self.base / "projection"
        project.mkdir()
        with training_source(sender, "collection", cid) as (a, _, _), training_source(
                self.store, "collection", "asset:" + args[0], stage=project) as (b, _, roots):
            self.assertEqual(a["fingerprint"], b["fingerprint"])
            self.assertEqual(b["asset_id"], args[0])
            self.assertEqual(roots[members[0]["id"]], str(self.cache.root / "objects" / deps[members[0]["id"]]))
            with self.assertRaises(ClusterError):
                self.cache.remove(deps[members[1]["id"]])
            self.assertNotIn(members[-1]["id"], roots)
        wrong_member = members[1]
        original_lock = legacy_files["split_lock.json"]
        changed_lock = original_lock.replace(b" ", b"\t", 1)
        self.assertEqual(sum(a != b for a,b in zip(original_lock, changed_lock, strict=True)), 1)
        self.assertEqual(json.loads(original_lock), json.loads(changed_lock))
        self.assertEqual(sha256(original_lock).hexdigest(), wrong_member["split_sha256"])
        changed = self.stage(dict(legacy_files, **{"split_lock.json": changed_lock}), local_id=wrong_member["id"])
        self.cache.publish(*changed)
        self.assertNotEqual(changed[0], deps[wrong_member["id"]])
        bad = self.stage(raw, deps={**deps, wrong_member["id"]: changed[0]}, local_id=cid)
        with self.assertRaisesRegex(CacheValidationError, "split_mismatch") as caught:
            self.cache.publish(*bad)
        self.assertEqual(caught.exception.member_id, wrong_member["id"])
        self.assertFalse(self.cache.is_local(bad[0]))
        # Simulate an older publisher that skipped this check: projection still refuses.
        from stage2_web.cluster import cache
        actual = cache.verify_tree
        def bypass(root, manifest, lease):
            if manifest["kind"] == "collection":
                path = root / "manifest.json"
                st = path.stat()
                return [("manifest.json", st.st_size, st.st_mtime_ns)], None
            return actual(root, manifest, lease)
        with patch.object(cache, "verify_tree", bypass):
            self.cache.publish(*bad)
        stage = self.base / "must-not-project"
        stage.mkdir()
        with self.assertRaisesRegex(CollectionConflictError, "split_mismatch.*" + wrong_member["id"]), training_source(
                self.store, "collection", "asset:" + bad[0], stage=stage):
            pass
        self.assertEqual(list(stage.iterdir()), [])


class PublicationLockCases(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "Windows directory publication")
    def test_worker_waits_cache_busy_after_default_retry_budget_then_finishes_same_request(self):
        from threading import Event
        from time import monotonic, sleep
        from checks.stage2_inventory_cases import deny_read
        from checks.stage3_receiver_cases import ReceiverCases
        from stage2_web.cluster import cache

        # Reuse the receiver's isolated agent, real TLS file server and durable progress DB.
        fixture = ReceiverCases()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        receiver, store = fixture.rx, fixture.cache.store
        store.asset_resolver = fixture.cache
        receiver._download(fixture.item)
        healthy = fixture.asset
        fixture._set_asset({"manifest.json": fixture.server.files[0], "second.bin": b"next object"})
        pending = fixture.asset
        rename = cache._rename
        locked = Event()
        locked_at = None

        def plan(path, body):
            self.assertEqual(path, "/v1/transfers")
            return {"plan": [fixture.item], "witness": None}

        with ExitStack() as handles:
            def lock_on_publish(source, target):
                nonlocal locked_at
                if source.name == "tree" and target.name == pending and not locked.is_set():
                    handles.enter_context(deny_read(source / "second.bin"))
                    locked_at = monotonic()
                    locked.set()
                return rename(source, target)

            with (patch.object(cache, "_rename", side_effect=lock_on_publish),
                  patch.object(fixture.agent, "relay", side_effect=plan),
                  patch.object(fixture.agent.store, "accept_witness")):
                receiver.start()
                try:
                    request = receiver.request(pending)
                    self.assertTrue(locked.wait(15))
                    with open_dataset(store, "asset:" + healthy) as (_, _, info):
                        self.assertEqual(info["asset_id"], healthy)
                    # Read request and asset state from a single DB snapshot, including during retries.
                    deadline = monotonic() + 35
                    while monotonic() < deadline:
                        status = receiver.status()
                        request_row = next(r for r in status["requests"] if r["request_id"] == request)
                        asset_row = next(r for r in status["transfers"] if r["asset_id"] == pending)
                        if all(r["state"] == "waiting" and r["reason"] == "cache_busy"
                               for r in (request_row, asset_row)):
                            break
                        sleep(.05)
                    else:
                        self.fail("잠긴 자산과 요청이 cache_busy 대기로 바뀌지 않았습니다.")
                    self.assertGreaterEqual(monotonic() - locked_at, 10.3)
                    self.assertFalse((fixture.cache.root / "objects" / pending).exists())
                    with self.assertRaises(FileNotFoundError), open_dataset(store, "asset:" + pending):
                        pass
                    with open_dataset(store, "asset:" + healthy) as (_, _, info):
                        self.assertEqual(info["asset_id"], healthy)
                    sent = fixture.server.sent
                    handles.close()
                    receiver.wake()
                    fixture._wait(request, "verified", timeout=20)
                    self.assertEqual(fixture.server.sent, sent)
                    with open_dataset(store, "asset:" + pending) as (_, _, info):
                        self.assertEqual(info["asset_id"], pending)
                finally:
                    handles.close()
                    receiver.close()
