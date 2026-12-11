"""Selected local source trees, real SQLite generations and portable snapshot/delta recovery."""

from contextlib import closing, contextmanager
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import ctypes
import json
import os
from pathlib import Path
import shutil
import sqlite3
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from checks.stage0_runtime import safe_state
from checks.stage1_coordinator_cases import CoordinatorCases
from checks.stage2_artifact_cases import dataset, json_file, test_context
from stage2_web.cluster import db
from stage2_web.cluster.agent import AgentStore
from stage2_web.cluster.inventory import Inventory


@contextmanager
def deny_read(path):
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    open_file = kernel.CreateFileW
    open_file.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                          wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    open_file.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    close.restype = wintypes.BOOL
    handle = open_file(str(path), 0x80000000, 0, None, 3, 0x80, None)
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        yield
    finally:
        close(handle)


class InventoryCases(unittest.TestCase):
    beat = CoordinatorCases.beat
    a = "1" * 32
    b = "2" * 32
    group = "3" * 32

    def setUp(self):
        CoordinatorCases.setUp(self)
        self.state = safe_state(self.folder / "state")
        ctx = test_context(self.state)
        self.store = ctx.store
        self.store.jobs.mkdir(parents=True)
        self.store.inventory_candidates = lambda: []
        stage9 = self.store.folder / "stage9"
        self.training = SimpleNamespace(folder=stage9, group_folder=stage9 / "groups",
                                        list=lambda: [], list_groups=lambda: [])
        agent = SimpleNamespace(store=AgentStore(self.store.folder / "cluster" / "agent.sqlite3"))
        self.inv = Inventory(agent, self.store, self.training, clock=lambda: self.now, state_root=self.state)

    def select(self, scope, *ids):
        self.inv.set_shares({"selected": [{"scope": scope, "local_id": key} for key in ids]})

    def catalog(self):
        return self.co.dispatch("GET", "/v1/catalog", {}, self.der)

    def post(self, body):
        return self.co.dispatch("POST", "/v1/inventory", body, self.der)

    def sync(self, cursor, post=None):
        self.inv.scan()
        self.inv.completed = self.inv.full
        updated = self.inv.synchronize(cursor, post or self.post)
        if updated is None:
            self.inv.scan()
            self.inv.completed = self.inv.full
            updated = self.inv.synchronize(cursor, post or self.post)
        return updated

    def events(self, after):
        with db.transaction(self.inv.path, write=False) as conn:
            return [json.loads(r[0]) for r in conn.execute("SELECT body FROM inventory_events WHERE seq>? ORDER BY seq",
                                                         (after,))]

    def test_selected_only_and_unshare_preserves_local_sources(self):
        first = dataset(self.inv, self.a)
        dataset(self.inv, self.b)
        def tree():
            return {f.relative_to(self.store.jobs).as_posix(): sha256(f.read_bytes()).hexdigest()
                    for f in self.store.jobs.rglob("*") if f.is_file()}
        before = tree()
        self.inv.scan()
        self.assertEqual((0, []), (self.inv.file_hashes, self.inv.snapshot()[1]))
        self.select("generation", self.a)
        with patch.object(self.inv, "hash_file", wraps=self.inv.hash_file) as counted:
            cursor = self.sync(None)
        self.assertTrue(any(first in call.args[0].parents for call in counted.call_args_list))
        self.assertFalse(any(self.b in call.args[0].parts for call in counted.call_args_list))
        page = self.catalog()
        self.assertEqual([self.a], [r["local_run_id"] for r in page["histories"]])
        self.assertNotIn(self.b, json.dumps(page))
        self.inv.set_shares({"selected": []})
        self.sync(cursor)
        self.assertEqual([], self.catalog()["histories"])
        self.assertEqual([], self.catalog()["assets"])
        self.assertEqual({"delete"}, {e["op"] for e in self.events(cursor["seq"])})
        self.assertEqual(before, tree())

    def test_generation_scope_excludes_individual_before_hash_and_withdraws_published_aliases(self):
        from stage2_web.runs import RunStore

        dataset(self.inv, self.a)
        dataset(self.inv, self.b)
        store = RunStore(self.store.folder)
        self.addCleanup(store.close)
        self.inv.store = store
        selected = [{"scope": "generation"}, {"scope": "generation", "local_id": self.b, "enabled": False}]
        self.inv.set_shares({"selected": selected})
        with patch.object(self.inv, "hash_file", wraps=self.inv.hash_file) as digest:
            cursor = self.sync(None)
        hashed = {c.args[0].relative_to(store.jobs).parts[0] for c in digest.call_args_list}
        self.assertEqual({self.a}, hashed)
        self.assertEqual({self.a}, {i["local_id"] for i in self.inv.snapshot()[1]})
        self.assertNotIn(self.b, json.dumps(self.catalog()))
        self.assertEqual([self.a], [i["local_run_id"] for i in self.catalog()["histories"]])

        self.select("generation", None)
        cursor = self.sync(cursor)
        self.assertIn(self.b, {i["local_run_id"] for i in self.catalog()["histories"]})
        def originals():
            folder = store.jobs / self.b
            return (store.get(self.b, summary=False),
                    {p.relative_to(folder): sha256(p.read_bytes()).digest() for p in folder.rglob("*") if p.is_file()})
        before = originals()
        self.inv.set_shares({"selected": selected})
        self.sync(cursor)
        self.assertEqual({("dataset", self.b), ("generation", self.b), ("test_windows", self.b)},
                         {(e["kind"], e["local_id"]) for e in self.events(cursor["seq"]) if e["op"] == "delete"})
        self.assertNotIn(self.b, json.dumps(self.catalog()))
        self.assertEqual(before, originals())

    def test_stage9_model_scope_excludes_individual_before_validation(self):
        import torch
        from stage2_web import stage9_checkpoints as checkpoints

        runs = self.state / "runs"
        keep, omit = "archive/one", "archive/two"
        json_file(runs / keep / "config.json", {"dataset": {"profile": "common", "manifest_sha256": "e"*64,
                  "split_sha256": "f"*64}, "sensor_nn": False, "features": False, "joint": False,
                  "rounds": 1, "window_s": 80})
        torch.save({"gain": {}, "sensor": None, "round": 1}, runs / keep / "best.pt")
        shutil.copytree(runs / keep, runs / omit)
        self.inv.set_shares({"selected": [{"scope": "stage9_model"},
                             {"scope": "stage9_model", "local_id": omit, "enabled": False}]})
        with patch.object(checkpoints, "RUNS", runs), patch.object(checkpoints, "get_stage9_run",
                wraps=checkpoints.get_stage9_run) as load_model:
            self.sync(None)
        self.assertEqual([keep], [call.args[0] for call in load_model.call_args_list])
        self.assertEqual([keep], [i["local_id"] for i in self.inv.snapshot()[1]])
        page = self.catalog()
        self.assertTrue(next(h for h in page["histories"] if h["local_run_id"] == keep)["result_asset_id"])
        self.assertNotIn(omit, json.dumps(page))

    def test_large_legacy_manifest_publishes_bounded_path_lists_alongside_other_items(self):
        cursor = self.sync(None)
        root = dataset(self.inv, self.a, legacy=True)
        normal = dataset(self.inv, self.b, legacy=True)
        for folder, count, complete in ((root, 20_000, False), (normal, 30, True)):
            doc = json.loads((folder / "manifest.json").read_bytes())
            first = max(row["id"] for row in doc["records"]) + 1
            for idx in range(first, count + first):
                prefix = f"windows/{idx:04d}/"
                row = dict(id=idx, split="TRAIN", truth=prefix+"truth.npz", field=prefix+"field.npz",
                           profiles={}, start_s=idx*80, end_s=(idx+1)*80)
                doc["records"].append(row)
                if complete:
                    (folder / prefix).mkdir()
                    for field in ("truth", "field"):
                        shutil.copyfile(folder / doc["records"][0][field], folder / row[field])
            json_file(folder / "manifest.json", doc)
        self.select("generation", None)
        self.sync(cursor)
        page = self.catalog()
        incomplete, = [i for i in page["items"] if i["kind"] == "dataset"]
        self.assertEqual((self.a, "missing_input", 50, 40_000),
                         (incomplete["local_id"], incomplete["reason"], len(incomplete["files"]), incomplete["files_total"]))
        self.assertEqual(incomplete["files"], sorted(incomplete["files"]))
        ready, = [a for a in page["assets"] if a["kind"] == "dataset"]
        alias, = ready["aliases"]
        self.assertEqual((self.b, "partial", 50, 69), (alias["local_id"], alias["source_verification"],
                         len(alias["unverified_files"]), alias["unverified_files_total"]))
        self.assertEqual({self.a, self.b}, {h["local_run_id"] for h in page["histories"]})

    def test_oversize_metadata_does_not_block_snapshot_or_delta(self):
        from stage2_web.cluster.inventory import MAX_BODY

        dataset(self.inv, self.a)
        dataset(self.inv, self.b)
        record = self.store.jobs / self.a / "job.json"
        job = json.loads(record.read_bytes())
        def rename(name):
            json_file(record, {**job, "name": name})
        modes = []
        def post(body):
            self.assertLessEqual(len(json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()), MAX_BODY)
            modes.append(body["mode"])
            return self.post(body)
        def check():
            page = self.catalog()
            histories = {h["local_run_id"]: h for h in page["histories"]}
            self.assertIsNone(histories[self.a]["result_asset_id"])
            self.assertEqual("metadata_too_large", histories[self.a]["reason"])
            self.assertTrue(histories[self.b]["result_asset_id"])
        rename("x" * MAX_BODY)
        self.select("generation", None)
        cursor = self.sync(None, post)
        self.assertIn("snapshot", modes)
        check()
        rename("A")
        cursor = self.sync(cursor, post)
        self.assertTrue(self.inv.lookup_asset("generation", self.a))
        modes.clear()
        rename("y" * MAX_BODY)
        cursor = self.sync(cursor, post)
        self.assertEqual(["delta"], modes)
        self.assertEqual(cursor["seq"], self.inv.status()["seq"])
        check()

        # Replay a row persisted by an older inventory, before previews and
        # size limits were enforced at scan time. Its name fits the schema.
        rename("A")
        cursor = self.sync(cursor, post)
        with db.transaction(self.inv.path) as conn:
            item = self.inv.lookup_item("generation", self.a)
            item["history"]["metrics"] = {"val_rms": {f"window_{i:055}": i for i in range(18_000)}}
            encoded = json.dumps(item, separators=(",", ":"))
            self.assertGreater(len(encoded), MAX_BODY)
            conn.execute("UPDATE inventory_items SET item=? WHERE kind='generation' AND local_id=?", (encoded, self.a))
            seq = conn.execute("UPDATE inventory_state SET seq=seq+1 RETURNING seq").fetchone()[0]
            conn.execute("INSERT INTO inventory_events VALUES(?,?)",
                         (seq, json.dumps({"seq": seq, "op": "upsert", "item": item})))
        modes.clear()
        self.assertEqual(seq, self.inv.synchronize(cursor, post)["seq"])
        self.assertEqual(["delta"], modes)
        check()
        self.inv._post_snapshot(post)
        self.assertIn("snapshot", modes)
        check()

    def test_cache_new_mtime_same_size_and_changed_during_hash_retries(self):
        dataset(self.inv, self.a)
        self.select("generation", self.a)
        self.inv.scan()
        seq, count = self.inv.status()["seq"], self.inv.file_hashes
        aid = self.inv.lookup_asset("generation", self.a)
        self.inv.scan()
        self.assertEqual((seq, count), (self.inv.status()["seq"], self.inv.file_hashes))
        result = self.store.jobs / self.a / "results.zip"
        stamp = result.stat().st_mtime_ns
        with ZipFile(result, "a") as archive:
            archive.comment = b"second"
        os.utime(result, ns=(stamp+1_000_000_000, stamp+1_000_000_000))
        self.inv.scan()
        self.assertEqual(count+1, self.inv.file_hashes)
        item = self.inv.lookup_item("generation", self.a)
        self.assertNotEqual(aid, item["asset"]["asset_id"])
        self.assertEqual(2, item["revision"])
        with ZipFile(result, "a") as archive:
            archive.comment = b"third!"
        base = self.inv._hash_stream
        def change(source):
            digest = base(source)
            if Path(source.name) == result:
                with ZipFile(result, "a") as archive:
                    archive.comment = b"fourth"
                now = result.stat().st_mtime_ns + 100_000_000
                os.utime(result, ns=(now, now))
            return digest
        with patch.object(self.inv, "_hash_stream", side_effect=change):
            self.inv.scan()
        self.assertIn(("generation", self.a), self.inv.dirty)
        self.assertEqual(item, self.inv.lookup_item("generation", self.a))
        self.inv.scan(self.inv.dirty)
        self.assertEqual(3, self.inv.lookup_item("generation", self.a)["revision"])

    def test_first_hash_exposes_member_alias_without_asset_id(self):
        dataset(self.inv, self.a)
        path = self.store.folder / "collections" / self.group / "manifest.json"
        json_file(path, {"schema": "scenario-collection-v1", "id": self.group, "name": "group",
                         "preview_token": "preview", "members": [{"id": self.a, "split": "TRAIN", "windows": [{"id": 0}], "window_s": 80}]})
        self.select("collection", self.group)
        started, release = threading.Event(), threading.Event()
        hash_stream = self.inv._hash_stream

        def pause(stream):
            if Path(stream.name).suffix == ".npz" and not started.is_set():
                started.set()
                if not release.wait(15):
                    raise TimeoutError
            return hash_stream(stream)

        with ThreadPoolExecutor(max_workers=1) as pool, patch.object(self.inv, "_hash_stream", side_effect=pause):
            pending = pool.submit(self.inv.scan)
            try:
                self.assertTrue(started.wait(15))
                status = self.inv.status()
                self.assertEqual(1, status["hash_active"])
                self.assertEqual([{"scope": "collection", "kind": "dataset", "local_id": self.a,
                                   "status": "hashing", "asset_id": None}], status["hashing"])
                self.assertIsNone(self.inv.lookup_asset("dataset", self.a))
            finally:
                release.set()
            pending.result(timeout=15)
        self.assertEqual(0, self.inv.status()["hash_active"])
        self.assertIsNotNone(self.inv.lookup_asset("dataset", self.a))

    def test_rescan_interval_finite_and_bounded(self):
        from stage2_web.cluster.inventory import _rescan_interval

        for configured, expected in (("inf", 600), ("nan", 600), ("no", 600), ("0", 1), ("1.5", 1.5)):
            with patch.dict(os.environ, ORBIT_STUDIO_CLUSTER_RESCAN_S=configured), self.subTest(configured=configured):
                self.assertEqual(expected, _rescan_interval())

    @unittest.skipUnless(os.name=="nt", "Windows exclusive read handle")
    def test_member_os_read_failure_recovery_and_confirmed_removal(self):
        first = dataset(self.inv, self.a)
        second = dataset(self.inv, self.b, source_parent="second")
        path = self.store.folder / "collections" / self.group / "manifest.json"
        json_file(path, {"schema": "scenario-collection-v1", "id": self.group, "name": "two", "preview_token": "original",
                         "members": [{"id": self.a, "split": "TRAIN", "windows": [{"id": 0}], "window_s": 80}, {"id": self.b, "split": "TRAIN", "windows": [{"id": 0}], "window_s": 80}]})
        self.select("collection", self.group)
        cursor = self.sync(None)
        prior = self.inv.lookup_item("dataset", self.a)
        other = self.inv.lookup_asset("dataset", self.b)
        asset = self.inv.lookup_item("collection", self.group)["asset"]
        self.assertEqual({self.a: prior["asset"]["asset_id"], self.b: other}, asset["dependencies"])
        initial = self.inv.lookup_item("collection", self.group)
        seq = cursor["seq"]
        self.now += 10
        with deny_read(first / "manifest.json"):
            for change_sibling in (False, True):
                if change_sibling:
                    with (second / "manifest.json").open("ab") as stream:
                        stream.write(b" ")
                self.inv.rescan()
                cursor = self.sync(cursor)
                assets = {a["asset_id"]: a for a in self.catalog()["assets"]}
                self.assertIn(asset["asset_id"], assets)
                bundle = assets[asset["asset_id"]]
                alias, = bundle["aliases"]
                replica, = bundle["replicas"]
                self.assertEqual(("confirmed", initial["verified_at"]), (replica["availability"], replica["verified_at"]))
                self.assertEqual((asset["dependencies"], initial["revision"], False),
                                 (bundle["dependencies"], alias["revision"], bundle["downloadable"]))
                member = next(m for m in alias["members"] if m["local_id"] == self.a)
                self.assertEqual(("read_failed", "read_failed", prior["last_success_at"]),
                                 (member["status"], member["reason"], member["last_success_at"]))
                failed, = assets[prior["asset"]["asset_id"]]["replicas"]
                self.assertEqual(("read_failed", "read_failed", prior["last_success_at"]),
                                 (failed["availability"], failed["error"], failed["last_success_at"]))
                self.assertEqual(change_sibling, other != self.inv.lookup_asset("dataset", self.b))
                events = self.events(seq)
                self.assertFalse(any(e["op"] == "delete" for e in events))
                self.assertFalse(any(e["item"]["kind"] == "collection" and e["item"]["asset"] is None for e in events))
        self.now += 10
        cursor = self.sync(cursor)
        bundle, = [a for a in self.catalog()["assets"] if a["kind"] == "collection"]
        self.assertNotEqual(asset["asset_id"], bundle["asset_id"])
        self.assertEqual(initial["revision"] + 1, bundle["aliases"][0]["revision"])
        self.assertEqual(self.inv.lookup_asset("dataset", self.b), bundle["dependencies"][self.b])
        self.assertTrue(bundle["downloadable"])
        recovered = self.inv.lookup_item("dataset", self.a)
        self.assertEqual("confirmed", recovered["availability"])
        self.assertGreater(recovered["last_success_at"], prior["last_success_at"])
        shutil.rmtree(self.store.jobs / self.a)
        self.sync(cursor)
        page = self.catalog()
        self.assertFalse(any(a["kind"] == "collection" for a in page["assets"]))
        missing, = [i for i in page["items"] if i["kind"] == "collection"]
        self.assertEqual("missing_dependency", missing["reason"])
        self.assertIsNone(self.inv.lookup_asset("collection", self.group))
        self.assertIsNone(self.inv.lookup_item("dataset", self.a))
        self.assertTrue(any(e["op"]=="delete" and e["local_id"]==self.a for e in self.events(seq)))
        self.assertEqual("absent", self.inv.lookup_item("collection", self.group)["members"][0]["status"])

    def test_collection_rescan_updates_direct_alias_and_unsharing_an_owner_cannot_revert_it(self):
        first = dataset(self.inv, self.a)
        path = self.store.folder / "collections" / self.group / "manifest.json"
        json_file(path, {"schema": "scenario-collection-v1", "id": self.group, "name": "shared",
                         "preview_token": "preview", "members": [{"id": self.a, "split": "TRAIN", "windows": [{"id": 0}], "window_s": 80}]})
        self.inv.set_shares({"selected": [{"scope": "generation", "local_id": self.a},
                                          {"scope": "collection", "local_id": self.group}]})
        self.inv.scan()
        prior = self.inv.lookup_asset("dataset", self.a)
        with (first / "manifest.json").open("ab") as stream:
            stream.write(b" ")
        self.inv.scan({("collection", self.group)})
        current = self.inv.lookup_item("dataset", self.a)
        self.assertNotEqual(prior, current["asset"]["asset_id"])
        self.assertEqual(self.inv.lookup_item("collection", self.group)["asset"]["dependencies"][self.a],
                         current["asset"]["asset_id"])
        self.assertNotIn("via", current)
        self.select("generation", self.a)
        retained = self.inv.lookup_item("dataset", self.a)
        self.assertEqual(current["asset"], retained["asset"])
        self.assertEqual(current["revision"], retained["revision"])
        self.assertEqual(["generation"], retained["scopes"])

    def test_unreadable_parent_preserves_scope_until_successful_reconciliation(self):
        dataset(self.inv, self.a)
        self.select("generation", None)
        cursor = self.sync(None)
        aid = self.inv.lookup_asset("dataset", self.a)
        shutil.rmtree(self.store.jobs / self.a)
        with patch("stage2_web.cluster.inventory._directories", side_effect=PermissionError):
            self.inv.rescan()
            cursor = self.sync(cursor)
        self.assertEqual("read_failed", self.inv.status()["scopes"][0]["status"])
        self.assertEqual(aid, self.inv.lookup_asset("dataset", self.a))
        self.assertEqual(aid, next(a["asset_id"] for a in self.catalog()["assets"] if a["kind"]=="dataset"))
        self.sync(cursor)
        self.assertEqual([], self.catalog()["assets"])

    def test_snapshot_concurrent_change_and_both_database_recoveries(self):
        dataset(self.inv, self.a)
        snapshot = self.folder / "backup.sqlite3"
        self.select("generation", self.a)
        modes = []
        def receive(body):
            modes.append(body["mode"])
            response = self.post(body)
            if body["mode"] == "snapshot":
                path = self.store.jobs / self.a / "results.zip"
                with ZipFile(path, "a") as archive:
                    archive.comment = b"between snapshot pages and end"
                self.inv.scan()
            return response
        cursor = self.sync(None, receive)
        self.assertEqual(["snapshot", "snapshot_end", "delta"], modes)
        self.assertEqual(self.inv.status()["seq"], cursor["seq"])
        self.assertEqual(self.inv.lookup_asset("generation", self.a), self.catalog()["histories"][0]["result_asset_id"])
        with closing(sqlite3.connect(self.inv.path)) as source, closing(sqlite3.connect(snapshot)) as target:
            source.backup(target)
        self.inv.set_shares({"selected": []})
        cursor = self.sync(cursor)
        # Restore an older agent DB for this same identity. The coordinator is ahead.
        with closing(sqlite3.connect(snapshot)) as source, closing(sqlite3.connect(self.inv.path)) as target:
            source.backup(target)
        old = self.inv.status()["epoch"]
        peer_cursor = self.beat()["inventory_cursor"]
        self.assertEqual(old, peer_cursor["epoch"])
        self.assertGreater(peer_cursor["seq"], self.inv.status()["seq"])
        cursor = self.sync(self.beat()["inventory_cursor"])
        self.assertNotEqual(cursor["epoch"], old)
        self.assertEqual(self.a, self.catalog()["histories"][0]["local_run_id"])
        # Create an empty coordinator inventory (registration is stage 1 state).
        from stage2_web.cluster.coordinator import Coordinator
        fresh = self.folder / "fresh.sqlite3"
        self.co = Coordinator(fresh, self.ca_key, clock=lambda:self.now, interval=0.5)
        from stage2_web.cluster import pki
        from cryptography.hazmat.primitives.serialization import Encoding
        self.net = self.co.create("빈 목록", "127.0.0.1", "127.0.0.1", 8443, pki.new_key(),
                                  pki.make_csr(self.key), "1번")
        self.der = pki.load_cert(self.net["certificate"]).public_bytes(Encoding.DER)
        self.assertIsNone(self.beat()["inventory_cursor"])
        self.select("generation", self.a)
        next_cursor = self.sync(None)
        self.assertNotEqual(cursor["epoch"], next_cursor["epoch"])
        self.assertEqual(self.a, self.catalog()["histories"][0]["local_run_id"])

    def test_catalog_shares_status_never_hash_or_validate_models(self):
        import torch
        from stage2_web import stage9_checkpoints as checkpoints
        dataset(self.inv, self.a)
        folder = self.state / "runs" / "archive" / "old"
        json_file(folder / "config.json", {"dataset": {"profile": "common", "manifest_sha256": "e"*64, "split_sha256": "f"*64},
                                          "sensor_nn": False, "features": False, "joint": False, "rounds": 1, "window_s": 80})
        torch.save({"gain": {}, "sensor": None, "round": 1}, folder / "best.pt")
        self.inv.set_shares({"selected": [{"scope": "stage9_model"}, {"scope": "generation", "local_id": self.a}]})
        with patch.object(checkpoints, "RUNS", self.state / "runs"), \
                patch.object(checkpoints, "get_stage9_run", wraps=checkpoints.get_stage9_run) as model, \
                patch.object(torch, "load", wraps=torch.load) as load, \
                patch.object(self.inv, "_hash_stream", wraps=self.inv._hash_stream) as digest:
            self.sync(None)
            self.assertEqual(1, model.call_count)
            self.assertEqual(1, load.call_count)
            self.assertTrue(self.inv.lookup_asset("training", "archive/old"))
            self.assertGreater(digest.call_count, 0)
            model.reset_mock()
            load.reset_mock()
            digest.reset_mock()
            for _ in range(3):
                for value in (self.catalog(), self.inv.shares(), self.inv.status()):
                    self.assertNotIn(str(self.state), json.dumps(value, ensure_ascii=False))
            self.inv.scan()
            self.assertEqual((0, 0, 0), (model.call_count, load.call_count, digest.call_count))
            # Denying a single model marker must not freeze the other model's new bytes.
            other = folder.with_name("second")
            shutil.copytree(folder, other)
            self.inv.scan()
            old_asset = self.inv.lookup_asset("training", "archive/second")
            self.assertIsNotNone(old_asset)
            with (other / "config.json").open("ab") as out:
                out.write(b" ")
            from stage2_web.cluster import inventory
            stat_file = inventory._is_file
            def deny_one(path):
                if path == folder / "best.pt":
                    raise PermissionError
                return stat_file(path)
            with patch.object(inventory, "_is_file", side_effect=deny_one):
                self.inv.scan()
            self.assertEqual("read_failed", self.inv.lookup_item("training", "archive/old")["availability"])
            self.assertNotEqual(old_asset, self.inv.lookup_asset("training", "archive/second"))
