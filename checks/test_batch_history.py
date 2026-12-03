"""Grouped history, old attempts and the original sources exposed to the UI."""
from contextlib import ExitStack
from threading import Event, current_thread
from time import monotonic
from unittest import TestCase
from unittest.mock import patch

from checks.batch_fixtures import batch, isolated_layout, job, run_id
from stage2_web.batches import _member_name
from stage2_web.collections import create_collection, list_collections, list_sources
from stage2_web.runs import RunStore


class BatchHistory(TestCase):
    def test_interrupted_legacy_member_is_recovered_before_upgrade(self):
        from checks.batch_fixtures import document
        from stage2_web.runs import read_json

        layout = self.enterContext(isolated_layout())
        key = "c" * 32
        member = run_id(key, 0)
        batch(layout, key, 1, children=[member], status="failed")
        path = layout.jobs / member / "job.json"
        document(path, dict(read_json(path), status="running"))
        store = RunStore(layout.runtime, start=True, layout=layout)
        self.addCleanup(store.close)
        record = store.batches.records[key]
        self.assertEqual((record["active"], record["failed"]), (None, [0]))
        self.assertTrue(read_json(path)["interrupted"])

    def setUp(self):
        stack = self.enterContext(ExitStack())
        self.layout = stack.enter_context(isolated_layout())
        self.key = "c" * 32
        self.override = "d" * 32
        self.batch = batch(self.layout, self.key, 22, ready=True,
                           attempts={"20": 1}, ids={"21": self.override})
        self.old = job(self.layout, run_id(self.key, 20), batch=self.key, name=_member_name(self.batch, 20))
        self.new = job(self.layout, "a" * 32, created="2026-11-01T00:00:00.100+00:00", ready=True)
        self.orphan = job(self.layout, "b" * 32, batch="e" * 32, created="2026-11-01T01:00:00+01:00", ready=True)
        self.store = RunStore(self.layout.runtime, start=False, layout=self.layout)
        self.addCleanup(self.store.close)

    def test_limit_counts_rows_and_only_opens_visible_single_runs(self):
        manager = self.store.batches
        with patch.object(self.store, "get", wraps=self.store.get) as opened:
            result = manager.history(2)
        self.assertEqual(result["total"], 3)
        self.assertEqual([(e["kind"], e["id"]) for e in result["entries"]], [("job", self.new), ("batch", self.key)])
        opened.assert_called_once_with(self.new, summary=False)
        self.assertEqual(result["entries"][0], dict(self.store.get(self.new, summary=False), kind="job"))
        row = result["entries"][1]
        self.assertEqual(row["counts"]["done"], 22)
        self.assertEqual(row["plan_summary"], dict(count=22, replicas=1, total_runs=22, duration_s=120, window_s=60))
        self.assertEqual(manager.history()["entries"][-1]["id"], self.orphan)

    def test_member_current_overridden_and_older_attempt(self):
        for key, index in ((self.old, 20), (run_id(self.key, 20, 1), 20), (self.override, 21)):
            with self.subTest(member=key):
                response = self.store.batches.get(self.key, member=key)
                self.assertEqual((response["member_index"], response["page"]["index"]), (index, 1))
                self.assertEqual(response["jobs"][0]["id"], run_id(self.key, 20, 1))
        with self.assertRaises(FileNotFoundError):
            self.store.batches.get(self.key, member=self.orphan)

    def test_legacy_retry_after_the_last_nonempty_child(self):
        from stage2_web.batches import _upgrade
        legacy = {**self.batch, "children": [None] * 22}
        record = _upgrade(legacy, {})
        self.assertEqual(record["next"], 0)
        with patch.dict(self.store.batches.records, {self.key: record}):
            found = self.store.batches.get(self.key, member=self.old)
            self.assertEqual((found["member_index"], found["page"]["index"]), (20, 1))

    def test_size_is_measured_off_thread_and_invalidated_by_actual_members(self):
        manager = self.store.batches
        entered, finish = Event(), Event()
        caller = current_thread()
        sizes = []

        def measure(store, ids, pause=None):
            self.assertIsNot(current_thread(), caller)
            sizes.append(frozenset(ids))
            entered.set()
            if not finish.wait(3):
                return -1
            return len(ids)

        with patch("stage2_web.batch_delete.run_bytes", side_effect=measure):
            first = manager.list()[0]
            self.assertTrue(entered.wait(2))
            try:
                self.assertIsNone(first["bytes"])
                self.assertEqual(manager.list(), [first])
                worker = manager._size_thread
            finally:
                finish.set()
            worker.join(3)
            self.assertFalse(worker.is_alive())
            self.assertEqual(manager.list()[0]["bytes"], 23)
            with self.store._lock:
                del self.store._records[self.old]
            self.assertIsNone(manager.list()[0]["bytes"])
            with manager.lock:
                worker = manager._size_thread
            if worker:
                worker.join(3)
            self.assertEqual(manager.list()[0]["bytes"], 22)
            self.assertEqual(len(sizes), 2)
            self.assertEqual(sizes[0] - sizes[1], {self.old})

    def test_size_measurement_waits_while_sources_are_listed(self):
        manager = self.store.batches
        with patch("stage2_web.collections._sources", side_effect=lambda store: [store._source_listings]):
            self.assertEqual(list_sources(self.store), [1])
        self.assertEqual(self.store._source_listings, 0)
        with self.store.source_listing():
            self.assertIsNone(manager.list()[0]["bytes"])
            worker = manager._size_thread
            worker.join(0.6)
            self.assertTrue(worker.is_alive())  # waits for the listing instead of measuring
            self.assertIsNone(manager.list()[0]["bytes"])
        worker.join(5)
        self.assertFalse(worker.is_alive())
        self.assertGreater(manager.list()[0]["bytes"], 0)
        # Closing does not wait for a listing that is still in progress.
        with self.store._lock:
            del self.store._records[self.old]
        with self.store.source_listing():
            manager.list()
            worker = manager._size_thread
            started = monotonic()
            manager.close()
            self.assertLess(monotonic() - started, 2)
            self.assertFalse(worker.is_alive())

    def test_source_fields_and_version_origin(self):
        sources = {s["id"]: s for s in list_sources(self.store)}
        for key, index in ((run_id(self.key, 0), 0), (self.override, 21)):
            self.assertEqual([sources[key][k] for k in ("batch_id", "batch_name", "batch_index")],
                             [self.key, self.batch["name"], index])
        for key in (self.new, self.orphan):
            self.assertFalse({"batch_id", "batch_name", "batch_index"} & sources[key].keys())
        version = create_collection(self.store, {"name": "버전", "dataset_ids": [run_id(self.key, i) for i in range(3)],
                                                 "ratios": {"TRAIN": 70, "VALID": 15, "TEST": 15}},
                                    source_batch_id=self.key)
        self.assertEqual([(r["id"], r["source_batch_id"]) for r in list_collections(self.store)],
                         [(version["id"], self.key)])


class BatchInventory(TestCase):
    def test_hidden_owners_withdraw_previous_scan_results(self):
        from types import SimpleNamespace

        from stage2_web.cluster import artifacts
        from stage2_web.cluster.agent import AgentStore
        from stage2_web.cluster.inventory import Inventory

        layout = self.enterContext(isolated_layout())
        key = "a" * 32
        batch(layout, key, 3, ready=True)
        ids = [run_id(key, n) for n in range(3)]
        single = job(layout, "b" * 32, ready=True)
        store = RunStore(layout.runtime, start=False, layout=layout)
        self.addCleanup(store.close)
        version = create_collection(store, {"name": "공유할 버전", "dataset_ids": ids},
                                    source_batch_id=key)["id"]
        agent = SimpleNamespace(store=AgentStore(layout.runtime / "cluster" / "agent.sqlite3"))
        inv = Inventory(agent, store, store.training)
        inv.set_shares({"selected": [{"scope": "generation"}, {"scope": "collection"}]})
        inv.scan()
        self.assertTrue(set(ids + [version, single]) <= {r["local_id"] for r in inv.snapshot()[1]})
        with store._lock:
            store.deleting_runs.update(ids)
            store.deleting_versions.add(version)
        candidates = inv.shares()["candidates"]
        self.assertEqual({single}, {r["local_id"] for r in candidates if r["scope"] in ("generation", "collection")})
        with patch.object(artifacts, "scan_item", wraps=artifacts.scan_item) as scanned:
            inv.scan()
        self.assertEqual([single], [c.args[2] for c in scanned.call_args_list])
        self.assertEqual({single}, {r["local_id"] for r in inv.snapshot()[1]})

    def test_reused_version_id_does_not_retain_individual_share(self):
        from types import SimpleNamespace

        from stage2_web.batch_delete import check_delete
        from stage2_web.cluster.agent import AgentStore
        from stage2_web.cluster.inventory import Inventory

        layout = self.enterContext(isolated_layout())
        key = "a" * 32
        batch(layout, key, 1, ready=True)
        member = run_id(key, 0)
        single = job(layout, "b" * 32, ready=True)
        store = RunStore(layout.runtime, start=False, layout=layout)
        self.addCleanup(store.close)
        params = {"name": "같은 이름", "ratios": {"TRAIN": 100, "VALID": 0, "TEST": 0}}
        version = create_collection(store, dict(params, dataset_ids=[member]), source_batch_id=key)
        agent = SimpleNamespace(store=AgentStore(layout.runtime / "cluster" / "agent.sqlite3"))
        inv = store.inventory = Inventory(agent, store, store.training)
        store.inventory_many_hook = inv.withdraw_many
        inv.set_shares({"selected": [{"scope": "collection", "local_id": version["id"]}]})
        inv.scan()
        self.assertIn(version["id"], {r["local_id"] for r in inv.snapshot()[1]})
        with patch.object(inv, "enqueue_many", wraps=inv.enqueue_many) as notified:
            check_delete(store, key, delete=True)
        notified.assert_called_once()
        replacement = create_collection(store, dict(params, dataset_ids=[single]))
        self.assertEqual(replacement["id"], version["id"])
        self.assertNotEqual(replacement["preview_token"], version["preview_token"])
        inv.scan()
        self.assertFalse(inv.shares()["selected"])
        self.assertFalse(inv.snapshot()[1])

    def test_provider_stream_and_origin_cache_lease_hold_version(self):
        from threading import Event
        from srcs.configs.paths import storage_layout
        from checks.stage3_provider_cases import ProviderCases
        from stage2_web.cluster.cache import VerifiedCache
        from stage2_web.cluster.provider import _Handler
        from stage2_web.cluster.transfer import TransferManager
        from types import SimpleNamespace

        fixture = ProviderCases()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        layout = storage_layout(fixture.store.folder)
        owner = batch(layout, "c" * 32, 1)
        store = RunStore(fixture.store.folder, start=False, layout=layout)
        self.addCleanup(store.close)
        fixture.inv.store = store
        sent = []
        returned = Event()
        serve = _Handler._serve
        send = _Handler._send_body

        def finish(handler, *args):
            try:
                return serve(handler, *args)
            finally:
                returned.set()

        def observe(handler, *args):
            with store._lock:
                sent.append(store._collection_readers[fixture.key])
            return send(handler, *args)

        with patch.object(_Handler, "_serve", finish), patch.object(_Handler, "_send_body", observe):
            status, _, body = fixture.fetch()
            self.assertTrue(returned.wait(3))
        self.assertEqual((status, body, sent), (200, fixture.data, [1]))
        cache = VerifiedCache(store, fixture.agent, fixture.inv, fixture.agent.keys)
        with cache.lease(fixture.aid, "collection") as (_, info, _):
            self.assertEqual(info["source"], "cluster_origin")
            self.assertEqual(store._collection_readers[fixture.key], 1)
        self.assertFalse(store._collection_readers)
        with store.batches.lock, store._lock:
            member = run_id(owner["id"], 0)
            store.batches._save(dict(owner, deleting=dict(started_at=owner["created_at"],
                                                          runs=[member], versions=[fixture.key])))
            store.deleting_runs.add(member)
            store.deleting_versions.add(fixture.key)
        with self.assertRaises(FileNotFoundError):
            with cache.lease(fixture.aid, "collection"):
                self.fail("삭제 중인 버전이 임대되었습니다.")
        self.assertFalse(cache.is_local(fixture.aid))
        with ExitStack() as leases:
            self.assertFalse(TransferManager._pin(SimpleNamespace(cache=cache), leases, fixture.aid))
        status, _, body = fixture.fetch()
        self.assertEqual(status, 409)
        self.assertEqual(body, "asset_changed")
