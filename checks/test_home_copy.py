"""Local registration, retries and ID conflict checks for a verified node result."""
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from checks.batch_fixtures import document, isolated_layout
from stage2_web.cluster import artifacts, db, home_copy
from stage2_web.cluster.agent import AgentStore
from stage2_web.cluster.cache_validation import file_digest
from stage2_web.cluster.errors import ClusterError
from stage2_web.runs import RunStore


class HomeCopyTests(unittest.TestCase):
    def setUp(self):
        layout = self.enterContext(isolated_layout())
        self.store = RunStore(layout.runtime, start=False, layout=layout)
        self.addCleanup(self.store.close)
        self.folder = Path(self.enterContext(TemporaryDirectory(dir=layout.runtime)))
        self.objects = {}
        self.wires = {}
        cache = SimpleNamespace(root_for=lambda kind: self.folder, _folder=lambda name, root: root / name,
                                lease=lambda key, kind, members: nullcontext(self.objects[key]),
                                _read_manifest=lambda key, root: self.wires[key])
        self.runtime = SimpleNamespace(store=self.store, cache=cache, agent=SimpleNamespace(
            store=AgentStore(layout.runtime / "cluster/agent.sqlite3")), transfers=Mock(), stop=Event(), wake=Event())

    def asset(self, index, schema, docs, deps=None):
        root = self.folder / str(index)
        root.mkdir()
        for key, doc in docs.items():
            document(root / key, doc)
        rows = [dict(path=k, bytes=(root / k).stat().st_size, sha256=file_digest(root / k)) for k in docs]
        wire = artifacts.asset_manifest("original_copy", schema, rows, deps or {})
        key = hashlib.sha256(wire).hexdigest()
        self.objects[key] = (root, {}, deps or {})
        self.wires[key] = wire
        return key, root

    def run_copy(self, i):
        cfg = dict(orbit_source="cartesian", attitude={"model": "rotation"}, duration_s=100)
        key, root = self.asset(i, artifacts.ORIGINAL_RUN, {"configuration.json": cfg,
            "request.json": {"name": "실행 " + str(i)}, "summary.json": {}, "data/stage3/manifest.json": {"index": i},
            "data/stage3/split_lock.json": {"index": i, "test_ids": [3]}})
        hashes = {k + "_sha256": file_digest(root / "data/stage3" / f) for k, f in (
            ("manifest", "manifest.json"), ("split", "split_lock.json"))}
        meta = dict(schema=artifacts.ORIGINAL_RUN, local_id=format(i, "032x"), name="실행 " + str(i),
                    dependencies={}, node="original", summary=hashes)
        return key, meta

    def test_retry_registers_live_and_repeat_transfers_nothing(self):
        r = self.runtime
        job = "a" * 32
        asset, meta = self.run_copy(1)
        r.agent.relay = Mock(return_value=dict(kind="generate", job_id=job, status="succeeded",
                                               result={"assets": {"original_copy": asset}}))
        with db.transaction(r.agent.store.path) as conn:
            conn.execute("INSERT INTO home_copies(job_id,asset_id,state,metadata) VALUES(?,?,'pending',?)",
                         (job, asset, json.dumps(meta)))
        def step():
            with db.transaction(r.agent.store.path, write=False) as conn:
                row = conn.execute("SELECT * FROM home_copies WHERE job_id=?", (job,)).fetchone()
            home_copy._work(r, [row])
            return home_copy._status(r, job)
        r.transfers.request.side_effect = ["first", "next"]
        r.transfers.get_request.side_effect = [{"state": "transferring"}, {"state": "failed", "reason": "transfer_failed"},
                                               {"state": "verified"}]
        self.assertEqual(step()["state"], "transferring")
        with db.transaction(r.agent.store.path) as conn:
            conn.execute("INSERT INTO transfer_requests VALUES('first',?,'preparing',NULL,0)", (asset,))
            conn.execute("INSERT INTO transfer_members VALUES('first',?,0)", (asset,))
            conn.execute("INSERT INTO transfer_assets(asset_id,received_bytes,total_bytes) VALUES(?,17,23)", (asset,))
        self.assertEqual(home_copy._status(r, job)["received_bytes"], 17)
        self.assertEqual(step()["state"], "failed")
        self.assertEqual(home_copy.start(r, job)["state"], "pending")
        self.assertEqual(step()["state"], "complete")
        record = self.store.get(meta["local_id"])
        self.assertEqual(record["imported_from"], meta["node"])
        self.assertNotIn("cluster", record)
        self.assertNotIn("download_url", record)
        self.assertEqual(self.store.list()[0]["name"], meta["name"])
        r.transfers.request.reset_mock()
        home_copy.start(r, job)
        self.assertEqual(step()["state"], "complete")
        r.transfers.request.assert_not_called()

    def test_bad_second_member_and_d2_publish_no_runs(self):
        versions = [self.run_copy(i) for i in (1, 2)]
        members = [dict(id=m["local_id"], **m["summary"]) for _, m in versions]
        deps = {m["local_id"]: key for key, m in versions}
        members[-1]["split_sha256"] = "c" * 64
        local = "3" * 32
        key, root = self.asset(3, artifacts.ORIGINAL_COLLECTION, {"manifest.json": dict(
            schema="scenario-collection-v1", id=local, members=members, name="묶음", version=1,
            created_at="2026-01-01T00:00:00Z", counts={}, assignments={}, groups=[])}, deps)
        meta = dict(local_id=local, schema=artifacts.ORIGINAL_COLLECTION, dependencies=deps,
                    summary=dict(manifest_sha256=file_digest(root / "manifest.json")), node="original")
        with self.assertRaisesRegex(ValueError, home_copy.MISMATCH):
            home_copy._register(self.runtime, meta, key)
        self.assertEqual(self.store.count(), 0)
        document(self.store.layout.collections / local / "manifest.json", {"id": local, "different": True})
        with self.assertRaisesRegex(ValueError, home_copy.COLLISION):
            home_copy._register(self.runtime, meta, key)
        self.assertEqual(self.store.count(), 0)
        for field in ("manifest_sha256", "split_sha256"):
            aid, run = versions[0]
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, home_copy.MISMATCH):
                home_copy._register(self.runtime, {**run, "summary": {**run["summary"], field: "f" * 64}}, aid)
        self.assertEqual(self.store.count(), 0)

    def test_existing_member_with_different_copy_files_is_not_downloaded(self):
        runtime = self.runtime
        aid, run = self.run_copy(1)
        home_copy._register(runtime, run, aid)
        local = self.store.jobs / run["local_id"]
        document(local / "summary.json", {"local_note": "보존"})
        collection, job = "3" * 32, "4" * 32
        member = dict(id=run["local_id"], split="TRAIN", **run["summary"])
        deps = {member["id"]: aid}
        key, root = self.asset(2, artifacts.ORIGINAL_COLLECTION, {"manifest.json": dict(
            schema="scenario-collection-v1", id=collection, members=[member], name="묶음", version=1,
            created_at="2026-01-01T00:00:00Z", counts={}, assignments={}, groups=[])}, deps)
        meta = dict(local_id=collection, schema=artifacts.ORIGINAL_COLLECTION, dependencies=deps,
                    summary=dict(manifest_sha256=file_digest(root / "manifest.json")), node="original")
        with db.transaction(runtime.agent.store.path) as conn:
            conn.execute("INSERT INTO home_copies(job_id,asset_id,state,metadata) VALUES(?,?,'pending',?)",
                         (job, key, json.dumps(meta)))
        runtime.cache.verified = lambda keys: set(keys) & {key}
        row = {"job_id": job}
        split = local / "data/stage3/split_lock.json"
        original = split.read_bytes()
        document(split, {"changed": True})
        with self.assertRaisesRegex(ValueError, home_copy.RUN_COLLISION):
            home_copy._mixed_collection(runtime, row, meta, key)
        split.write_bytes(original)
        bad_root = dict(asset_id=key, schema=artifacts.ORIGINAL_COLLECTION, state="granted", dependencies=deps)
        runtime.transfers._plan.return_value = [bad_root]
        with self.assertRaises(ClusterError) as caught:
            home_copy._document_plan(runtime, key, meta)
        self.assertEqual(caught.exception.reason, "missing_dependency")
        runtime.agent.relay = Mock(return_value=dict(assets=[]))
        with self.assertRaisesRegex(ValueError, "원본 노드의 멤버 사본"):
            home_copy._mixed_collection(runtime, row, meta, key)
        runtime.transfers.request.assert_not_called()
        runtime.agent.relay.return_value = dict(assets=[dict(asset_id=aid, schema=artifacts.ORIGINAL_RUN,
            dependencies={}, aliases=[dict(local_id=run["local_id"], origin_node_id=meta["node"],
            availability="confirmed", summary=run["summary"])])])
        home_copy._mixed_collection(runtime, row, meta, key)
        self.assertEqual(home_copy._status(runtime, job)["state"], "complete")
        runtime.transfers.request.assert_not_called()
        self.assertEqual(json.loads((local / "summary.json").read_bytes()), {"local_note": "보존"})
        self.assertEqual((self.store.layout.collections / collection / "manifest.json").read_bytes(),
                         (root / "manifest.json").read_bytes())
