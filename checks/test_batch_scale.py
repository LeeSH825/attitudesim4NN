"""Large scenario batches: compact records, ordered members, retries and paged views."""
import json
import os
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import patch
from uuid import NAMESPACE_URL, uuid5

from checks.stage0_runtime import safe_state


def _plan(total, replicas=1):
    return {"name": "큰 묶음", "count": total // replicas, "replicas": replicas, "total_runs": total,
            "sensor_seed": 11, "estimated_bytes": total, "upload_id": None, "external_sha256": None,
            "estimated_split_groups": {"TRAIN": 1, "VALID": 1, "TEST": 1}, "ratios": {"TRAIN": 70, "VALID": 15, "TEST": 15},
            "split_seed": 42, "split_order": "seeded", "group_overlaps": True, "can_create": True, "warnings": [],
            "preview_token": "t"}


class FakeStore:
    def __init__(self, folder):
        self.folder = folder
        self.jobs_changed = Event()
        self.runs = {}
        self.lookups = []

    def submit(self, name, request, cfg, *, job_id, batch_id):
        self.runs[job_id] = {"id": job_id, "name": name, "status": "queued", "batch_id": batch_id,
                             "seed": cfg["stage3"]["seed"]}
        return dict(self.runs[job_id])

    def batch_job_states(self, job_ids):
        self.lookups.append(len(job_ids))
        return {key: dict(self.runs[key]) for key in job_ids if key in self.runs}

    def resume_cluster(self, local_ids):
        pass

    def cancel_queued(self, key):
        if self.runs.get(key, {}).get("status") != "queued":
            return False
        self.runs[key].update(status="failed", cancelled=True)
        return True


def run_id(batch, index, attempt=0):
    return uuid5(NAMESPACE_URL, f"stage2-batch:{batch}:{index}:{attempt}").hex


class BatchScaleCases(unittest.TestCase):
    def setUp(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        tmp = tempfile.TemporaryDirectory(dir=os.environ["TEMP"])
        self.addCleanup(tmp.cleanup)
        self.root = safe_state(tmp.name)
        self.store = FakeStore(self.root)
        self.published = []
        patcher = patch("stage2_web.batches.create_collection", side_effect=self.collection)
        patcher.start()
        self.addCleanup(patcher.stop)

    def collection(self, store, payload, *, source_batch_id):
        self.published.append(payload["dataset_ids"])
        return {"id": "c" * 32}

    def manager(self):
        from stage2_web.batches import BatchManager
        return BatchManager(self.store)

    def create(self, manager, total, replicas=1):
        def plan(store, payload, *, directory, **_):
            for index in range(total // replicas):
                (directory / f"scenario-{index}.json").write_text(json.dumps(
                    {"epoch_utc_iso": "2026-01-01T00:00:00Z", "stage3": {"seed": 0}}), encoding="utf-8")
            (directory / "template.json").write_text(json.dumps({"stage3": {"seed": 0}}), encoding="utf-8")
            return _plan(total, replicas)
        with patch("stage2_web.batches.build_batch_plan", side_effect=plan):
            return manager.create({"request_id": "b" * 32})

    def finish_active(self, manager, batch, status="done", **extra):
        record = manager.records[batch]
        from stage2_web.batches import _job_id
        self.store.runs[_job_id(record, record["active"])].update(status=status, **extra)

    def drive(self, manager, batch):
        manager._advance(batch)
        while manager.records[batch]["status"] == "running" and manager.records[batch]["active"] is not None:
            self.finish_active(manager, batch)
            manager._advance(batch)

    def test_record_stays_small_and_members_run_in_order(self):
        manager = self.manager()
        batch = self.create(manager, 3000, replicas=2)["id"]
        self.drive(manager, batch)
        record = manager.records[batch]
        self.assertEqual((record["status"], record["collection_id"]), ("done", "c" * 32))
        self.assertEqual(self.published, [[run_id(batch, i) for i in range(3000)]])
        self.assertLess((self.root / "batches" / batch / "batch.json").stat().st_size, 8192)
        seeds = sorted(run["seed"] for run in self.store.runs.values())
        self.assertEqual(seeds, list(range(11, 3011)))
        # Each step looks up only the running member; the full check runs once before publishing.
        self.assertEqual(max(self.store.lookups[:-1]), 1)
        self.assertEqual(sum(n for n in self.store.lookups if n > 1), 3000)

    def test_interrupted_member_runs_again_with_a_new_attempt(self):
        manager = self.manager()
        batch = self.create(manager, 3)["id"]
        manager._advance(batch)
        self.finish_active(manager, batch, "failed", interrupted=True, error="중단")
        manager._advance(batch)
        record = manager.records[batch]
        self.assertEqual((record["active"], record["attempts"]), (0, {"0": 1}))
        self.assertIn(run_id(batch, 0, 1), self.store.runs)
        self.drive(manager, batch)
        self.assertEqual(self.published[-1], [run_id(batch, 0, 1), run_id(batch, 1), run_id(batch, 2)])

    def test_failed_member_fails_the_batch_and_retry_runs_it_again(self):
        manager = self.manager()
        batch = self.create(manager, 3)["id"]
        manager._advance(batch)
        self.finish_active(manager, batch)
        manager._advance(batch)
        self.finish_active(manager, batch, "failed", error="수치 오류")
        manager.store.jobs_changed.set()
        with self.assertRaisesRegex(ValueError, "수치 오류"):
            manager._advance(batch)
        manager.records[batch] = {**manager.records[batch], "status": "failed"}
        self.assertEqual(manager.get(batch)["counts"]["failed"], 1)
        manager.transition(batch, "retry")
        self.assertEqual(manager.records[batch]["redo"], [1])
        self.drive(manager, batch)
        self.assertEqual(self.published[-1], [run_id(batch, 0), run_id(batch, 1, 1), run_id(batch, 2)])

    def test_member_deleted_after_it_finished_is_found_before_publishing(self):
        manager = self.manager()
        batch = self.create(manager, 4)["id"]
        manager._advance(batch)
        for _ in range(3):
            self.finish_active(manager, batch)
            manager._advance(batch)
        del self.store.runs[run_id(batch, 1)]
        self.finish_active(manager, batch)
        with self.assertRaisesRegex(ValueError, "원본 실행을 찾을 수 없습니다"):
            manager._advance(batch)
        self.assertEqual(manager.records[batch]["failed"], [1])
        manager.records[batch] = {**manager.records[batch], "status": "failed"}
        counts = manager.get(batch)["counts"]
        self.assertEqual((counts["done"], counts["failed"]), (3, 1))
        manager.transition(batch, "retry")
        self.drive(manager, batch)
        self.assertEqual(self.published[-1][1], run_id(batch, 1, 1))

    def test_record_listing_every_member_is_read_in_the_compact_form(self):
        batch = "d" * 32
        folder = self.root / "batches" / batch
        folder.mkdir(parents=True)
        children = [run_id(batch, 0), None, run_id(batch, 2, 1), None]
        record = {"id": batch, "name": "이전 묶음", "request_digest": "x", "created_at": "2026-01-01T00:00:00Z",
                  "status": "running", "collection_id": None, "error": None, "plan": _plan(4),
                  "children": children, "attempts": {"1": 1, "2": 1}}
        (folder / "batch.json").write_text(json.dumps(record), encoding="utf-8")
        for key in children[:3:2]:
            self.store.runs[key] = {"id": key, "status": "done"}
        manager = self.manager()
        upgraded = manager.records[batch]
        # Both submitted runs finished, so none is in flight; the reset member waits to run again.
        self.assertEqual((upgraded["next"], upgraded["redo"], upgraded["active"], upgraded["failed"]),
                         (3, [1], None, []))
        self.assertNotIn("ids", upgraded)
        counts = manager.get(batch)["counts"]
        self.assertEqual((counts["done"], counts["pending"], counts["total"]), (2, 2, 4))
        rows = manager.get(batch)["jobs"]
        self.assertEqual([r["id"] for r in rows], children)

    def test_create_reuses_the_previewed_configurations(self):
        manager = self.manager()
        built = []

        def plan(store, payload, *, directory, **_):
            built.append(directory)
            (directory / "scenario-0.json").write_text(json.dumps(
                {"epoch_utc_iso": "2026-01-01T00:00:00Z", "stage3": {"seed": 0}}), encoding="utf-8")
            (directory / "template.json").write_text(json.dumps({"stage3": {"seed": 0}}), encoding="utf-8")
            return {**_plan(1), "preview_token": "a" * 64, "edge_digests": ["first", "last"]}

        edges = ["first", "last"]
        spec = {"name": "미리보기", "count": 1}
        with patch("stage2_web.batches.build_batch_plan", side_effect=plan), \
                patch("stage2_web.batches.edge_digests", side_effect=lambda *a, **k: list(edges)):
            preview = manager.preview(spec)
            self.assertTrue((self.root / "batches" / (".preview-" + "a" * 64) / "scenario-0.json").is_file())
            created = manager.create({**spec, "preview_token": preview["preview_token"], "request_id": "e" * 32})
            self.assertEqual(len(built), 1)
            self.assertTrue((self.root / "batches" / created["id"] / "scenario-0.json").is_file())
            self.assertFalse(list((self.root / "batches").glob(".preview-*")))
            # A changed request does not take the kept configurations.
            manager.preview(spec)
            manager.create({**spec, "count": 2, "preview_token": "a" * 64, "request_id": "f" * 32})
            self.assertEqual(len(built), 3)
            # Settings that changed after the preview (a TLE sync, a sensor-model edit) build again.
            manager.preview(spec)
            edges[1] = "changed"
            manager.create({**spec, "preview_token": "a" * 64, "request_id": "9" * 32})
            self.assertEqual(len(built), 5)

    def test_cancel_also_cancels_a_member_still_in_the_queue(self):
        manager = self.manager()
        batch = self.create(manager, 3)["id"]
        manager._advance(batch)
        from stage2_web.batches import _job_id
        member = _job_id(manager.records[batch], 0)
        manager.transition(batch, "cancel")
        self.assertEqual((manager.records[batch]["status"], self.store.runs[member]["status"]), ("cancelled", "failed"))
        manager._advance(batch)
        self.assertEqual(len(self.store.runs), 1)

    def test_older_record_tracks_the_member_still_in_flight(self):
        batch = "c" * 32
        folder = self.root / "batches" / batch
        folder.mkdir(parents=True)
        # Member 1 was reset and resubmitted after member 2 had finished; it is still running.
        children = [run_id(batch, 0), run_id(batch, 1, 1), run_id(batch, 2), None]
        record = {"id": batch, "name": "이전 묶음", "request_digest": "x", "created_at": "2026-01-01T00:00:00Z",
                  "status": "running", "collection_id": None, "error": None, "plan": _plan(4),
                  "children": children, "attempts": {"1": 1}}
        (folder / "batch.json").write_text(json.dumps(record), encoding="utf-8")
        for index in range(4):
            (folder / f"scenario-{index}.json").write_text(json.dumps(
                {"epoch_utc_iso": "2026-01-01T00:00:00Z", "stage3": {"seed": 0}}), encoding="utf-8")
        (folder / "template.json").write_text(json.dumps({"stage3": {"seed": 0}}), encoding="utf-8")
        self.store.runs[children[0]] = {"id": children[0], "status": "done"}
        self.store.runs[children[1]] = {"id": children[1], "status": "running"}
        self.store.runs[children[2]] = {"id": children[2], "status": "done"}
        manager = self.manager()
        self.assertEqual((manager.records[batch]["active"], manager.records[batch]["failed"]), (1, []))
        manager._advance(batch)  # member 1 still running: nothing new is submitted
        self.assertEqual(len(self.store.runs), 3)
        self.store.runs[children[1]]["status"] = "done"
        self.drive(manager, batch)
        self.assertEqual(self.published[-1], children[:3] + [run_id(batch, 3)])

    def test_member_list_is_paged(self):
        manager = self.manager()
        batch = self.create(manager, 45)["id"]
        first = manager.get(batch)
        self.assertEqual((len(first["jobs"]), first["page"]), (20, {"index": 0, "size": 20, "pages": 3}))
        last = manager.get(batch, 9)
        self.assertEqual((last["page"]["index"], [r["scenario_index"] for r in last["jobs"]]), (2, [41, 42, 43, 44, 45]))
        self.assertEqual(sum(v for k, v in first["counts"].items() if k != "total"), 45)


NODE = "11111111-1111-4111-8111-111111111111"


class RemoteBatchSpecCases(unittest.TestCase):
    def spec(self, **params):
        base = {"orbit_source": "elements", "duration_s": 80}
        return {"format": "orbit-studio-job/1", "target_node_id": NODE, "kind": "generate_batch", "inputs": {},
                "params": {"name": "묶음", "request": {"base_config": base, "count": 2}, "plan_token": "a" * 64,
                           "total_runs": 2, "references": {"sensor.jsonc": "b" * 64}, **params}}

    def test_batch_spec_and_events(self):
        from stage2_web.cluster import jobs
        from stage2_web.cluster.errors import ClusterError
        jobs.validate_spec(self.spec())
        for bad in ({"plan_token": "x"}, {"total_runs": 0}, {"request": {"count": 2}}):
            with self.subTest(bad=bad), self.assertRaises(ClusterError):
                jobs.validate_spec(self.spec(**bad))
        external = self.spec()
        external["params"]["request"]["base_config"]["orbit_source"] = "external"
        with self.assertRaises(ClusterError):
            jobs.validate_spec(external)
        counts = {"total": 4, "done": 1, "failed": 0}
        jobs._event_payload({"seq": 3, "state": "running", "progress": 25, "summary": {"batch": counts}}, "generate_batch")
        with self.assertRaises(ClusterError):
            jobs._event_payload({"seq": 3, "state": "running", "summary": {"batch": {**counts, "done": 5}}},
                                "generate_batch")
        result = {"node_id": NODE, "local_id": "2" * 32, "assets": {"collection": "c" * 64}}
        jobs._event_payload({"seq": 6, "state": "succeeded", "result": result}, "generate_batch")
        with self.assertRaises(ClusterError):
            jobs._event_payload({"seq": 6, "state": "succeeded",
                                 "result": {**result, "assets": {"generation_result": "c" * 64}}}, "generate_batch")

    def test_heartbeat_accepts_a_kind_this_version_does_not_know(self):
        from stage2_web.cluster.coordinator import _capabilities
        from stage2_web.cluster.errors import ClusterError
        caps = {"protocol_version": 1, "app_version": "1", "job_kinds": ["generate", "generate_batch", "later_kind"],
                "slots": {"generate": {"total": 1, "used": 0}, "train": {"total": 1, "used": 0}},
                "evaluation": {"used": 0, "reserved": 0}, "cpu_count": 4, "cpu_percent": 1.0,
                "memory_available": 1, "disk_free": 1, "reference_data": {"state": "ready", "reason": ""}}
        _capabilities({"app_version": "1", "capabilities": caps})
        with self.assertRaises(ClusterError):
            _capabilities({"app_version": "1", "capabilities": {**caps, "job_kinds": ["Bad Kind"]}})


class BatchPlanCases(unittest.TestCase):
    def test_no_cap_on_the_number_of_runs(self):
        from stage2_web import batch_plan

        def config(base, **_):
            return {"duration_s": base["duration_s"], "epoch_utc_iso": base["epoch_utc_iso"],
                    "truth": {"gyro_rate_hz": 1, "mag_rate_hz": 1},
                    "stage3": {**base["stage3"], "profiles": ["p"]}, "attitude": {"knot_step_s": 1, "model": "sun"}}

        class Store:
            folder = Path(os.environ["TEMP"])

        with patch.object(batch_plan, "build_config", side_effect=config), \
                patch.object(batch_plan, "host_memory_capacity", return_value=1):
            plan = batch_plan.build_batch_plan(Store(), {
                "name": "많은 실행", "count": 1500, "replicas": 2, "duration_s": 60, "spacing_s": 60,
                "start_utc": "2026-01-01T00:00:00Z", "base_config": {"stage3": {}}})
        self.assertEqual((plan["total_runs"], plan["last_sensor_seed"]), (3000, 11 + 2999))
        with self.assertRaisesRegex(ValueError, "4294967295"):
            with patch.object(batch_plan, "build_config", side_effect=config), \
                    patch.object(batch_plan, "host_memory_capacity", return_value=1):
                batch_plan.build_batch_plan(Store(), {
                    "name": "x", "count": 2, "replicas": 1, "duration_s": 60, "sensor_seed": 2**32 - 1,
                    "start_utc": "2026-01-01T00:00:00Z", "base_config": {"stage3": {}}})
