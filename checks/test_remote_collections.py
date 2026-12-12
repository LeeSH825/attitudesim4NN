"""Check node-owned collection previews, version recovery and slot-independent delivery."""
import json
import secrets
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from checks.batch_fixtures import batch, document, isolated_layout
from checks import test_stage4_ledger as ledger
from stage2_web import collections
from stage2_web.cluster import collection_exec, jobs
from stage2_web.cluster.errors import ClusterError
from stage2_web.runs import RunStore


NODE = "aaaaaaaa-0000-0000-0000-000000000001"
OTHER = "bbbbbbbb-0000-0000-0000-000000000002"


def settings(sources, *, node=NODE):
    return dict(action="preview", name="묶음", ratios=dict(TRAIN=70, VALID=15, TEST=15),
                seed=42, split_order="seeded", group_overlaps=True,
                members=[dict(origin_node_id=node, local_id=s["id"], manifest_sha256=s["manifest_sha256"],
                              split_sha256=s["split_sha256"]) for s in sources])


def spec(params):
    return dict(format=jobs.FORMAT, target_node_id=NODE, kind="collection", inputs={}, params=params)


class CollectionActions(unittest.TestCase):
    def setup_store(self, count):
        layout = self.enterContext(isolated_layout())
        key = "b" * 32
        batch(layout, key, count, ready=True)
        store = RunStore(layout.runtime, start=False, layout=layout)
        self.addCleanup(store.close)
        inventory = SimpleNamespace(lookup_item=lambda kind, lid: None)
        return SimpleNamespace(store=store, inventory=inventory), key

    def test_list_preview_and_public_envelope_at_135_members(self):
        runtime, batch_id = self.setup_store(135)
        keys = sorted(runtime.store._records)
        labels = [r"Z:\private", "공개 실행"]
        for key, label in zip(keys, labels):
            runtime.store._records[key]["name"] = label
        runtime.inventory.lookup_item = lambda kind, key: (dict(asset={"asset_id": "9"*64}, availability="confirmed")
                                                          if key == keys[1] else None)
        runtime.store.asset_resolver = Mock()
        rows = collection_exec.sources(runtime, NODE)
        self.assertEqual({s["id"] for s in rows}, set(keys))
        self.assertTrue(all(s["batch_id"] == batch_id and s["window_count"] == 2 for s in rows))
        self.assertEqual(len({s["batch_index"] for s in rows}), len(rows))
        by_id = {s["id"]: s for s in rows}
        self.assertNotIn("label", by_id[keys[0]])
        self.assertNotIn("asset_id", by_id[keys[0]])
        self.assertEqual(by_id[keys[1]]["asset_id"], "9"*64)
        runtime.store.asset_resolver.lease.assert_not_called()
        params = settings(rows)
        preview = collection_exec.compact_preview(runtime, params)
        local = collections.preview_collection(runtime.store, {**params, "dataset_ids": keys})
        for key in ("assignments", "groups", "counts", "can_save", "preview_token"):
            self.assertEqual(preview[key], local[key])
        self.assertTrue(preview["can_save"])
        self.assertTrue(all("windows" not in member for member in preview["members"]))
        sizes = {}
        for action, field, value in (("list", "sources", rows), ("preview", "preview", preview)):
            result = dict(node_id=NODE, local_id="a"*32, **{field: value})
            sizes[action] = len(jobs.canonical_bytes(result))
            self.assertLess(sizes[action], jobs.MAX_COLLECTION_RESULT_BYTES)
            jobs._event_payload(dict(seq=2, state="succeeded", result=result), "collection", collection_action=action)
        print(f"135 members: list={sizes['list']} bytes, preview={sizes['preview']} bytes")
        with self.assertRaises(ClusterError) as trapped:
            collection_exec.validate_result(dict(node_id=NODE, local_id=keys[0], sources=rows * 16), "list")
        self.assertEqual(trapped.exception.reason, "collection_result_too_large")

    def test_saved_split_and_request_recovery(self):
        runtime, _ = self.setup_store(3)
        rows = collection_exec.sources(runtime, NODE)
        params = settings(rows)
        local_inputs = dict(params, dataset_ids=[s["id"] for s in rows])
        local = collections.create_collection(runtime.store, local_inputs)
        preview = collection_exec.compact_preview(runtime, params)
        test_members = {m["id"] for m in local["members"] if m["split"] == "TEST"}
        self.assertTrue(test_members.issubset({s["id"] for s in collection_exec.sources(runtime, NODE)}))
        opposite = dict(local_inputs, name="기존 학습 묶음", ratios=dict(TRAIN=100, VALID=0, TEST=0))
        collections.create_collection(runtime.store, opposite)
        revised = collection_exec.compact_preview(runtime, params)
        self.assertTrue(any("기존 학습 묶음" in w and "학습 입력" in w for w in revised["warnings"]))
        self.assertEqual(preview["preview_token"], revised["preview_token"])
        params.update(action="create", preview_token=preview["preview_token"])
        attempt = dict(local_id="c"*32, attempt_id="a"*32, issuer_node_id=OTHER, job_id="2"*32)
        key = collection_exec._saved_version(runtime, attempt, params)
        remote = collections.get_collection(runtime.store, key)
        for field in ("members", "assignments", "preview_token"):
            self.assertEqual(local[field], remote[field])
        self.assertTrue(collections.collection_display(runtime.store, remote)["remote"])
        self.assertTrue(next(v["remote"] for v in collections.list_collections(runtime.store) if v["id"] == key))
        marker = runtime.store.layout.collections / ".requests" / remote["publication_id"]
        data = json.loads(marker.read_bytes())
        data.pop("collection_id")
        document(marker, data)
        self.assertEqual(collection_exec._saved_version(runtime, attempt, params), key)
        retry = dict(attempt, local_id="d"*32, attempt_id="e"*32)
        self.assertEqual(collection_exec._saved_version(runtime, retry, params), key)
        self.assertEqual(len(collections.list_collections(runtime.store)), 3)

    def test_verified_cache_is_readable_but_not_a_remote_collection_source(self):
        from checks.stage3_cache_cases import CacheCases, digest
        from stage2_web.filter_data import open_dataset

        fixture = CacheCases()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        asset, manifest, origin = fixture.stage(fixture.files)
        fixture.cache.publish(asset, manifest, dict(origin, node_id=OTHER))
        cache_id = "asset:" + asset
        with open_dataset(fixture.store, cache_id) as (root, document, info):
            self.assertEqual((info["source"], document["status"]), ("cluster_cache", "READY"))
            row = dict(id=cache_id, manifest_sha256=digest(root / "manifest.json"),
                       split_sha256=digest(root / "split_lock.json"))
        runtime = SimpleNamespace(store=fixture.store, inventory=SimpleNamespace(lookup_item=lambda *_: None))
        ids = {s["id"] for s in collection_exec.sources(runtime, NODE)}
        self.assertTrue(ids.isdisjoint({cache_id, fixture.local_id}))
        params = settings([row])
        for function, args in ((jobs.validate_spec, (spec(params),)), (collection_exec.compact_preview, (runtime, params))):
            with self.subTest(function=function.__name__), self.assertRaises(ClusterError) as caught:
                function(*args)
            self.assertEqual(caught.exception.reason, "collection_source_mismatch")

    def test_source_hashes_token_and_origin_rejections(self):
        runtime, _ = self.setup_store(3)
        params = settings(collection_exec.sources(runtime, NODE))
        preview = collection_exec.compact_preview(runtime, params)
        for change in (dict(origin_node_id=OTHER), dict(origin_node_id="local"), dict(local_id="asset:"+"1"*64)):
            members = [dict(params["members"][0], **change), *params["members"][1:]]
            with self.subTest(change=change), self.assertRaises(ClusterError) as trapped:
                jobs.validate_spec(spec(dict(params, members=members)))
            self.assertEqual(trapped.exception.reason, "collection_source_mismatch")
        attempt = dict(local_id="c"*32, attempt_id="a"*32, issuer_node_id=OTHER, job_id="2"*32)
        with self.assertRaisesRegex(collections.CollectionConflictError, "다시 미리보세요"):
            collection_exec._saved_version(runtime, attempt, dict(params, action="create", preview_token="9"*64))
        for filename in ("manifest.json", "split_lock.json"):
            path = runtime.store.jobs / params["members"][0]["local_id"] / "data/stage3" / filename
            before = path.read_bytes()
            path.write_bytes(before+b" ")
            try:
                with self.subTest(file=filename), self.assertRaises(ClusterError) as trapped:
                    collection_exec._saved_version(runtime, attempt, dict(params, action="create",
                                                                          preview_token=preview["preview_token"]))
                self.assertEqual(trapped.exception.reason, "collection_hash_mismatch")
            finally:
                path.write_bytes(before)
        self.assertEqual(collections.list_collections(runtime.store), [])

    def test_unshareable_split_is_refused_before_version_publication(self):
        runtime, _ = self.setup_store(3)
        rows = collection_exec.sources(runtime, NODE)
        params = settings(rows)
        local = dict(params, dataset_ids=[r["id"] for r in rows])
        proposed = collection_exec.compact_preview(runtime, params)
        self.assertTrue(proposed["can_save"])
        # The original node commits another version after the remote preview.
        first_training = next(key for key, split in proposed["assignments"].items() if split == "TRAIN")
        collections.create_collection(runtime.store, dict(local, dataset_ids=[first_training], name="기존 TEST",
                                                          ratios=dict(TRAIN=0, VALID=0, TEST=100)))
        attempt = dict(local_id="c"*32, attempt_id="a"*32, issuer_node_id=OTHER, job_id="2"*32)
        for options, warning in ((params, "기존 TEST"), (dict(params, ratios=dict(TRAIN=0, VALID=0, TEST=100)), "없어")):
            with self.subTest(warning=warning):
                preview = collection_exec.compact_preview(runtime, options)
                self.assertFalse(preview["can_save"])
                self.assertTrue(any(warning in w for w in preview["warnings"]))
                with self.assertRaises(ClusterError) as trapped:
                    collection_exec._saved_version(runtime, attempt, dict(options, action="create",
                                                                          preview_token=preview["preview_token"]))
                self.assertIn(warning, trapped.exception.details["error"])
                self.assertEqual(len(collections.list_collections(runtime.store)), 1)


class CollectionDelivery(unittest.TestCase):
    def test_capability_permissions_busy_slots_and_compact_job_list(self):
        case = ledger.JobLedgerCases()
        self.addCleanup(case.doCleanups)
        case.setUp()
        case.beat(kinds=["generate_batch"])
        source = dict(id="1"*32, origin_node_id=case.target, source="workbench", window_count=2,
                      manifest_sha256="1"*64, split_sha256="2"*64)
        body = dict(case.body, kind="collection", params={"action": "list"}, inputs={})
        case.reject("target_no_collection", 409, case.post, "jobs", body)
        case.beat(kinds=["generate_batch", "collection"])
        case.reject("target_not_permitted", 409, case.post, "jobs", body)
        case.co.admin("permissions", dict(node_id=case.target, permissions=["read", "execute", "serve"]))
        batch_body = dict(case.body, request_id=secrets.token_hex(16), inputs={}, kind="generate_batch",
                          params=dict(name="일괄 생성", request={"base_config": {}}, plan_token="3"*64,
                                      total_runs=8, references={}))
        case.post("jobs", batch_body)
        active, = case.claim()["attempts"]
        case.report(active, dict(seq=1, state="accepted"), dict(seq=2, state="running"))
        jid = case.post("jobs", body)["job_id"]
        case.beat(kinds=["generate_batch"], used=1)
        self.assertEqual(case.get("jobs/"+jid)["wait_reason"], "target_no_collection")
        self.assertEqual(case.claim(free=0, cursor=active["delivery_seq"])["attempts"], [])
        case.beat(kinds=["generate_batch", "collection"], used=1)
        picked, = case.claim(free=0, cursor=active["delivery_seq"])["attempts"]
        self.assertEqual(picked["job_id"], jid)
        result = dict(node_id=case.target, local_id=case.lid, sources=[source])
        case.report(picked, dict(seq=1, state="accepted"), dict(seq=2, state="succeeded", result=result))
        self.assertEqual(case.get("jobs/"+jid)["result"], result)
        listed = next(item for item in case.get("jobs")["jobs"] if item["job_id"] == jid)
        self.assertEqual(listed["collection_action"], "list")
        self.assertNotIn("sources", listed["result"])
