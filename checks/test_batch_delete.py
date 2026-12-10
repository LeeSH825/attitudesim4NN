"""Reference checks, read leases and restart-safe deletion on isolated layouts."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import replace
from hashlib import sha256
import json
import os
import sqlite3
import subprocess
import sys
from threading import Event
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from checks.batch_fixtures import batch, document, isolated_layout, job, run_id, serve
from checks.stage0_runtime import PROJECT, safe_state
from stage2_web import batch_delete, collections, runs, stage9_jobs
from stage2_web.filter_data import open_dataset
from stage2_web.stage9_sources import training_sources


BATCH = "a" * 32
OTHER = "b" * 32
SINGLE = "c" * 32
MEMBER = run_id(BATCH, 0)
PREVIOUS = run_id(BATCH, 1)
SECOND = run_id(BATCH, 1, 1)
RUN_IDS = {MEMBER, PREVIOUS, SECOND}
SPLIT = dict(name="시험 분할", dataset_ids=[MEMBER, SECOND], group_overlaps=False,
             ratios=dict(TRAIN=50, VALID=50, TEST=0))
TRAIN = dict(name="시험 학습", source_kind="dataset", source_id=MEMBER, mode="raw", features=False, start="raw60",
             profile="MTI2_COMMON_SPEC", batch=1, threads=1, cache_mib=0, passes=1, rounds=1,
             validate_every=1, pretrain_updates=1)


@contextmanager
def fixture(custom=False):
    with isolated_layout() as layout:
        if custom:
            paths = {kind: safe_state(layout.state / kind) for kind in ("generation", "training", "analysis")}
            for path in paths.values():
                path.mkdir(parents=True)
            layout = replace(layout, **paths)
        batch(layout, BATCH, 2, ready=True, attempts={"1": 1})
        batch(layout, OTHER, 1)
        job(layout, SINGLE, ready=True)
        job(layout, PREVIOUS, batch=BATCH)
        for key in (MEMBER, SECOND):
            path = layout.jobs / key / "data" / "stage3" / "manifest.json"
            manifest = runs.read_json(path)
            manifest["records"].append(dict(id=2, split="TEST"))
            lock_path = path.with_name("split_lock.json")
            document(lock_path, dict(runs.read_json(lock_path), valid=[1], test=[2]))
            for index, row in enumerate(manifest["records"]):
                row.update(start_s=index * 80, end_s=(index + 1) * 80)
            document(path, dict(manifest, window_s=80, duration_s=240))
            document(path.with_name("protocol.json"), {"gyro_rate_hz": 10, "mag_rate_hz": 1})
        yield layout


def open_store(layout, *, start=False):
    return runs.RunStore(safe_state(layout.runtime), layout=layout, start=start)


def snapshot(store):
    """Include file contents and write times to catch even a rewritten deletion marker."""
    roots = (store.layout.jobs, store.layout.collections, store.layout.batches, store.layout.training_jobs)
    files = {path: (path.stat().st_mtime_ns, sha256(path.read_bytes()).digest()) if path.is_file() else None
             for root in roots for path in root.rglob("*")}
    return files, tuple(store._records), tuple(store.batches.records)


class DeletionTests(unittest.TestCase):
    def refused(self, store, kind, *, key=None, link=None):
        before = snapshot(store)
        check = batch_delete.check_delete(store, BATCH)
        self.assertEqual(before, snapshot(store))
        self.assertFalse(check["can_delete"])
        reasons = [r for r in check["blockers"] if r["kind"] == kind and (key is None or r["id"] == key)]
        self.assertTrue(reasons, check)
        self.assertEqual(set(reasons[0]), {"kind", "id", "name", "link"})
        if link:
            self.assertEqual(reasons[0]["link"], link)
        with self.assertRaises(batch_delete.BatchDeleteConflict) as exc:
            batch_delete.check_delete(store, BATCH, delete=True)
        self.assertEqual(check, exc.exception.result)
        self.assertEqual(before, snapshot(store))
        return reasons[0]

    def test_blockers_and_reader_counts(self):
        for custom in (False, True):
            with self.subTest(custom=custom), fixture(custom) as layout, closing(open_store(layout)) as store:
                record = store.batches.records[BATCH]
                for state in ("queued", "running", "paused"):
                    with self.subTest(state=state), patch.dict(record, status=state):
                        reason = self.refused(store, "generating", key=BATCH)
                        if state == "paused":
                            self.assertIn("먼저 생성 중단을 누르세요", reason["name"])
                with patch.dict(store._records[PREVIOUS], status="running"):
                    self.refused(store, "generating")
                with patch.dict(record, cluster={}):
                    self.refused(store, "remote_batch")
                version = collections.create_collection(store, SPLIT, source_batch_id=BATCH)["id"]
                with store.read_record(PREVIOUS):
                    self.refused(store, "reading")
                with open_dataset(store, MEMBER):
                    self.refused(store, "reading")
                with collections.read_collection(store, version):
                    self.refused(store, "reading")
                foreign = collections.create_collection(store, {**SPLIT, "name": "추가 분할"})["id"]
                self.refused(store, "version", key=foreign, link=f"#collections/version/{foreign}")
                source = dict(kind="collection", id=version)
                group = dict(id="group", name="학습 그룹", source=source, jobs=[])
                with patch.dict(store.training.groups, group=group):
                    self.refused(store, "training", key="group", link="#filters/group/group")
                with (patch.dict(store.training.groups, legacy={"name": "이전 그룹"}),
                      patch.dict(store.training.records, child={"group_id": "legacy", "request": {
                          "source_kind": "dataset", "source_id": PREVIOUS}}, old={"status": "done"})):
                    self.refused(store, "training", key="legacy", link="#filters/group/legacy")
                for kind, key, link in (("dataset", PREVIOUS, f"#filter/{PREVIOUS}"),
                                        ("collection", version, f"#filter/collection/{version}")):
                    training = dict(name="학습", status="failed", source=dict(kind=kind, id=key))
                    with patch.dict(store.training.records, one=training):
                        self.refused(store, "training", key="one", link=link)
                with store.experiments.db as db:
                    db.execute("INSERT INTO experiments(id, spec, status) VALUES(?,?,?)",
                               ("experiment", json.dumps(dict(collection_id=version, name="분석")), "done"))
                self.refused(store, "experiment", key="experiment", link="#experiments/run/experiment")

    def test_success_same_name_republication_and_single_delete(self):
        for custom in (False, True):
            with self.subTest(custom=custom), fixture(custom) as layout, closing(open_store(layout)) as store:
                version = collections.create_collection(store, SPLIT, source_batch_id=BATCH)
                collections.list_collections(store)
                before = snapshot(store)
                with self.assertRaisesRegex(runs.RunBusyError, "일괄 생성 묶음의 실행은 묶음 단위로 지웁니다"):
                    store.delete(PREVIOUS)
                result = batch_delete.check_delete(store, BATCH)
                self.assertEqual(snapshot(store), before)
                self.assertTrue(result["can_delete"])
                self.assertEqual(result["runs"], len(RUN_IDS))
                self.assertGreater(result["bytes"], 0)
                self.assertEqual(result["versions"], [{k: version[k] for k in ("id", "name", "version")}])
                store.inventory_many_hook = Mock()
                store.inventory_hook = Mock()
                with patch.object(runs, "inventory_changed_many", wraps=runs.inventory_changed_many) as changed:
                    result = batch_delete.check_delete(store, BATCH, delete=True)
                changed.assert_called_once()
                store.inventory_many_hook.assert_called_once()
                store.inventory_hook.assert_not_called()
                self.assertEqual(set(store.inventory_many_hook.call_args.args[0]),
                                 {("generation", k) for k in RUN_IDS} | {("collection", version["id"])})
                self.assertEqual(result, {"id": BATCH, "deleted_runs": 3, "deleted_versions": 1})
                self.assertRemoved(store, version["id"])
                with closing(open_store(layout)) as reopened:
                    for action in ("pause", "resume", "retry", "cancel"):
                        with self.assertRaises(FileNotFoundError):
                            reopened.batches.transition(BATCH, action)
                    with self.assertRaises(FileNotFoundError):
                        reopened.batches.transition("0" * 32, "pause")
                self.assertEqual(set(store._records), {SINGLE, run_id(OTHER, 0)})
                self.assertIn(OTHER, store.batches.records)
                self.assertEqual(collections.list_collections(store), [])
                newer = collections.create_collection(store, {**SPLIT, "dataset_ids": [SINGLE],
                                                      "ratios": dict(TRAIN=100, VALID=0, TEST=0)})
                self.assertEqual(newer["id"], version["id"])
                self.assertEqual(collections.get_collection(store, newer["id"])["members"][0]["id"], SINGLE)
                self.assertEqual(store.delete(SINGLE), {"id": SINGLE})

    def assertRemoved(self, store, version):
        self.assertNotIn(BATCH, store.batches.records)
        self.assertTrue(RUN_IDS.isdisjoint(store._records))
        self.assertFalse((store.layout.collections / version).exists())
        self.assertFalse((store.layout.batches / BATCH).exists())
        self.assertFalse(any((store.jobs / key).exists() for key in RUN_IDS))
        store._cleanup_pool.submit(lambda: None).result(timeout=10)
        for root in (store.jobs, store.layout.collections, store.layout.batches):
            self.assertEqual(list(root.glob(".deleting-*")), [])

    def test_interrupted_rename_can_resume_on_live_server(self):
        for custom in (False, True):
            with self.subTest(custom=custom), fixture(custom) as layout, closing(open_store(layout)) as store, serve(store) as api:
                owned = collections.create_collection(store, SPLIT, source_batch_id=BATCH)["id"]
                other = collections.create_collection(store, dict(SPLIT, name="다른 분할", dataset_ids=[SINGLE],
                                                      ratios=dict(TRAIN=100, VALID=0, TEST=0)))["id"]
                path = "/api/batches/" + BATCH
                rename = store._rename_run
                calls = []
                entered, release = Event(), Event()

                def interrupted(job, **kwargs):
                    calls.append(job)
                    if len(calls) == 2:
                        entered.set()
                        self.assertTrue(release.wait(10))
                        raise runs.RunBusyError("사용 중")
                    return rename(job, **kwargs)

                with patch.object(store, "_rename_run", interrupted), ThreadPoolExecutor(max_workers=1) as pool:
                    first = pool.submit(api.request, "DELETE", path)
                    try:
                        self.assertTrue(entered.wait(5))
                        self.assertEqual(api.request("DELETE", path)[0], 409)
                        self.assertFalse(api.request("GET", path + "/delete-check")[1]["can_delete"])
                        for url, field in (("/api/batches", "batches"), ("/api/history", "entries")):
                            self.assertNotIn(BATCH, [r["id"] for r in api.request("GET", url)[1][field]])
                    finally:
                        release.set()
                    self.assertEqual(first.result(timeout=5)[0], 409)
                self.assertEqual(len(calls), 2)
                self.assertFalse((layout.jobs / calls[0]).exists())
                for url, field in (("/api/batches", "batches"), ("/api/history", "entries")):
                    rows = {row["id"]: row for row in api.request("GET", url)[1][field]}
                    self.assertTrue(rows[BATCH]["deleting"])
                    self.assertTrue(RUN_IDS.isdisjoint(rows))
                self.assertEqual(api.request("GET", path)[0], 404)
                self.assertEqual(api.request("POST", path + "/cancel", {})[0], 409)
                before = snapshot(store)
                with patch.object(batch_delete, "_references", side_effect=AssertionError("중복 점검")):
                    code, check = api.request("GET", path + "/delete-check")
                    self.assertEqual((code, check["can_delete"], check["resuming"]), (200, True, True))
                    self.assertEqual(check["versions"], [dict(id=owned, name=SPLIT["name"], version=1)])
                    self.assertEqual(before, snapshot(store))
                    self.assertEqual(api.request("DELETE", path),
                                     (200, dict(id=BATCH, deleted_runs=3, deleted_versions=1)))
                self.assertRemoved(store, owned)
                self.assertEqual(collections.get_collection(store, other)["members"][0]["id"], SINGLE)
                self.assertEqual(set(store._records), {SINGLE, run_id(OTHER, 0)})
                self.assertIn(OTHER, store.batches.records)

    def test_remote_training_submission_and_pretraining_input(self):
        with fixture() as layout, closing(open_store(layout)) as store:
            version = collections.create_collection(store, SPLIT, source_batch_id=BATCH)["id"]
            store.inventory = SimpleNamespace(path=safe_state(layout.state / "agent-test.sqlite3"))
            asset = "a" * 64
            with closing(sqlite3.connect(store.inventory.path)) as conn:
                conn.executescript("""
                    CREATE TABLE inventory_items(kind,local_id,last_asset_id,item);
                    CREATE TABLE submissions(kind,request_id,job_id,spec,status);
                    """)
                for kind, local_id, field in (("collection", version, "source"), ("dataset", MEMBER, "pretrained")):
                    conn.execute("DELETE FROM inventory_items")
                    conn.execute("DELETE FROM submissions")
                    conn.execute("INSERT INTO inventory_items VALUES(?,?,?,?)", (kind, local_id, asset, "{}"))
                    conn.commit()
                    self.assertEqual(batch_delete.check_delete(store, BATCH)["shared"], 1)
                    for job_kind, status in (("train_single", "failed"), ("train_group", "done")):
                        inputs = {"source": "b" * 64, field: asset}
                        spec = json.dumps(dict(inputs=inputs, params=dict(name="원격 학습")))
                        conn.execute("DELETE FROM submissions")
                        conn.execute("INSERT INTO submissions VALUES(?,?,?,?,?)", (job_kind, "request", "remote", spec, status))
                        conn.commit()
                        self.refused(store, "training", key="remote", link="#cluster/jobs/remote")

    def test_interrupted_after_each_rename_stage(self):
        for custom in (False, True):
            for step in (1, 2, 3, 4):
                with self.subTest(custom=custom, step=step), fixture(custom) as layout:
                    with closing(open_store(layout)) as store:
                        version = collections.create_collection(store, SPLIT, source_batch_id=BATCH)["id"]
                        record = store.batches.records[BATCH]
                        marker = dict(started_at=record["created_at"], runs=sorted(RUN_IDS), versions=[version])
                        document(layout.batches / BATCH / "batch.json", dict(record, deleting=marker))
                    for edge, root, ids in ((2, layout.collections, [version]), (3, layout.jobs, RUN_IDS),
                                             (4, layout.batches, [BATCH])):
                        if step >= edge:
                            for key in ids:
                                (root / key).rename(root / (".deleting-" + key))
                    # The update probe only inspects the interrupted store. The cluster startup reconciles later.
                    with closing(open_store(layout)) as probe:
                        self.assertTrue(batch_delete.deletion_on_disk(layout))
                        self.assertEqual(BATCH in probe.batches.records, step < 4)
                        if step == 1:
                            self.assertMarked(probe, version)
                        if step % 2 == 0:
                            probe.inventory_many_hook = Mock()
                            probe.reconcile()
                            probe.inventory_many_hook.assert_called_once()
                            self.assertRemoved(probe, version)
                    if step % 2:
                        with closing(open_store(layout, start=True)) as recovered:
                            self.assertRemoved(recovered, version)
                    self.assertFalse(batch_delete.deletion_on_disk(layout))

    def assertMarked(self, store, version):
        self.assertIn("일괄 생성 데이터 삭제", store.storage_busy(None))
        for operation in (lambda: store.training.submit(TRAIN),
                          lambda: store.training.create_group({**TRAIN, "methods": ["c3"]}),
                          lambda: collections.create_collection(store, SPLIT),
                          lambda: collections.preview_collection(store, SPLIT),
                          lambda: collections.get_collection(store, version)):
            with self.assertRaisesRegex(collections.CollectionConflictError, "삭제 중인 묶음입니다"):
                operation()
        with serve(store) as api:
            code, body = api.request("POST", "/api/experiments", dict(collection_id=version, split="TEST"))
            self.assertEqual(code, 409)
            self.assertIn("삭제 중인 묶음입니다", str(body))
            for path, field in (("history", "entries"), ("batches", "batches"), ("collections/sources", "sources"),
                                ("collections", "collections"), ("filter/datasets", "datasets")):
                with self.subTest(list=path):
                    code, body = api.request("GET", "/api/" + path)
                    self.assertEqual(code, 200)
                    listed = {row["id"] for row in body[field]}
                    self.assertTrue(listed.isdisjoint(RUN_IDS | {BATCH, version}))
                    if path != "collections":
                        self.assertIn(OTHER if path == "batches" else SINGLE, listed)
        self.assertTrue((RUN_IDS | {version}).isdisjoint(x["id"] for x in training_sources(store)))

    def test_failed_resume_remains_visible_and_only_exact_quarantines_are_removed(self):
        with fixture() as layout, closing(open_store(layout)) as store:
            key = collections.create_collection(store, SPLIT, source_batch_id=BATCH)["id"]
            r = store.batches.records[BATCH]
            marker = dict(started_at=r["created_at"], runs=sorted(RUN_IDS), versions=[key])
            document(layout.batches / BATCH / "batch.json", dict(r, deleting=marker))
            for root in (layout.collections, layout.jobs, layout.batches):
                document(root / ".deleting-unrelated" / "keep", {})
            with patch.object(batch_delete, "_quarantine", side_effect=PermissionError), closing(open_store(layout)) as retry:
                retry.reconcile()
                self.assertIn(BATCH, retry.failed_deletions)
                self.assertTrue(next(x for x in retry.batches.list() if x["id"] == BATCH)["deleting"])
                with self.assertRaises(FileNotFoundError):
                    retry.batches.get(BATCH)
            with closing(open_store(layout)) as retry:
                retry.reconcile()
                for root in (layout.collections, layout.jobs, layout.batches):
                    self.assertTrue((root / ".deleting-unrelated" / "keep").is_file())
                self.assertTrue(RUN_IDS.isdisjoint(retry._records))

    def test_malformed_marker_stops_before_any_rename(self):
        for broken in (None, {}, {"runs": ["../outside"], "versions": []},
                       {"runs": [MEMBER, SINGLE], "versions": []}, {"runs": [MEMBER], "versions": []}):
            with self.subTest(marker=broken), fixture() as layout:
                with closing(open_store(layout)) as original:
                    record = original.batches.records[BATCH]
                    marker = dict(started_at=record["created_at"], **broken) if broken is not None else None
                    document(layout.batches / BATCH / "batch.json", dict(record, deleting=marker))
                with closing(open_store(layout)) as probe:
                    before = snapshot(probe)
                    probe.reconcile()
                    self.assertEqual(snapshot(probe), before)
                    self.assertIn(BATCH, probe.failed_deletions)
                    with self.assertRaises(batch_delete.BatchDeleteConflict):
                        batch_delete.check_delete(probe, BATCH, delete=True)
                    self.assertEqual(snapshot(probe), before)
                    self.assertEqual(probe.get(SINGLE)["id"], SINGLE)
                    with self.assertRaisesRegex(collections.CollectionConflictError, "삭제 중인"):
                        probe.get(MEMBER)

    def test_recovery_keeps_reissued_version_and_ignores_linked_quarantines(self):
        with fixture() as layout:
            with closing(open_store(layout)) as initial:
                version = collections.create_collection(initial, SPLIT, source_batch_id=BATCH)["id"]
                record = initial.batches.records[BATCH]
                marker = dict(started_at=record["created_at"], runs=sorted(RUN_IDS), versions=[version])
                document(layout.batches / BATCH / "batch.json", dict(record, deleting=marker))
                (layout.collections / version).rename(layout.collections / (".deleting-" + version))
                # Simulate a version issued by an older process after the original was quarantined.
                newer = collections.create_collection(initial, {**SPLIT, "dataset_ids": [SINGLE],
                                                      "ratios": dict(TRAIN=100, VALID=0, TEST=0)})
                self.assertEqual(newer["id"], version)
            keep = safe_state(layout.state / "preserve")
            document(keep / "keep", {})
            links = []
            for root in (layout.jobs, layout.collections, layout.batches):
                link = root / (".deleting-" + SINGLE)
                if os.name == "nt":
                    import _winapi
                    _winapi.CreateJunction(str(keep), str(link))
                else:
                    link.symlink_to(keep, target_is_directory=True)
                links.append(link)
            try:
                with closing(open_store(layout)) as restarted:
                    restarted.reconcile()
                    self.assertEqual(collections.get_collection(restarted, version)["members"][0]["id"], SINGLE)
                    self.assertNotIn(BATCH, restarted.batches.records)
                    self.assertTrue((keep / "keep").exists())
                    self.assertTrue(all(path.is_dir() for path in links))
            finally:
                for link in links:
                    if os.name == "nt":
                        link.rmdir()
                    else:
                        link.unlink()

    def test_storage_is_busy_while_removing_committed_files(self):
        with fixture() as layout, closing(open_store(layout)) as store:
            collections.create_collection(store, SPLIT, source_batch_id=BATCH)
            during = []
            purge = store._purge

            entered, release = Event(), Event()

            def observed(path):
                entered.set()
                self.assertTrue(release.wait(5))
                during.append(store.storage_busy(None))
                return purge(path)

            with patch.object(store, "_purge", observed):
                try:
                    batch_delete.check_delete(store, BATCH, delete=True)
                    self.assertTrue(entered.wait(3))
                    self.assertIn("일괄 생성 데이터 삭제", store.storage_busy(None))
                    self.assertNotIn(BATCH, store.batches.records)
                finally:
                    release.set()
                store._cleanup_pool.submit(lambda: None).result(timeout=10)
            self.assertTrue(during)
            self.assertTrue(all("일괄 생성 데이터 삭제" in states for states in during))
            self.assertNotIn("일괄 생성 데이터 삭제", store.storage_busy(None))

    def test_shutdown_drains_cleanup_and_restart_retries_locked_files(self):
        with fixture() as layout:
            store = open_store(layout)
            with patch.object(store, "_purge", return_value=False) as locked, closing(store):
                version = collections.create_collection(store, SPLIT, source_batch_id=BATCH)["id"]
                batch_delete.check_delete(store, BATCH, delete=True)
                self.assertIn("일괄 생성 데이터 삭제", store.storage_busy(None))
            self.assertEqual(locked.call_count, len(RUN_IDS) + 2)
            self.assertTrue(batch_delete.deletion_on_disk(layout))
            with closing(open_store(layout, start=True)) as restarted:
                self.assertRemoved(restarted, version)
                self.assertNotIn("일괄 생성 데이터 삭제", restarted.storage_busy(None))

    def test_registration_and_deletion_races_have_a_deadline(self):
        # Bound even a deadlock during pool shutdown. No generation or training worker starts.
        result = subprocess.run([sys.executable, "-B", "-m", "checks.test_batch_delete", "--race"],
                                cwd=PROJECT, capture_output=True, timeout=75)
        self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", "replace"))


def exercise_races():
    test = unittest.TestCase()
    for method in ("submit", "create_group", "submit", "create_group"):
        with fixture() as layout, closing(open_store(layout)) as store, ThreadPoolExecutor(max_workers=3) as pool:
            validated, release = Event(), Event()
            original = stage9_jobs.training_source

            @contextmanager
            def pause_after_validation(*args, **kwargs):
                with original(*args, **kwargs) as source:
                    yield source
                validated.set()
                test.assertTrue(release.wait(10))

            with patch.object(stage9_jobs, "training_source", pause_after_validation):
                training = pool.submit(getattr(store.training, method), {**TRAIN, "methods": ["c3"]})
                test.assertTrue(validated.wait(8))
                # A second registration can enter while a validated request awaits durable publication.
                def concurrent_registration():
                    with store.registration():
                        return True
                test.assertTrue(pool.submit(concurrent_registration).result(timeout=2))
                deletion = pool.submit(batch_delete.check_delete, store, BATCH, delete=True)
                try:
                    if method == "submit":
                        start = monotonic()
                        with test.assertRaises(batch_delete.BatchDeleteConflict) as exc:
                            deletion.result(timeout=5)
                        test.assertLess(monotonic() - start, 5)
                        test.assertEqual(exc.exception.result["blockers"][0]["kind"], "reading")
                    else:
                        with test.assertRaises(TimeoutError):
                            deletion.result(timeout=0.15)
                finally:
                    release.set()
                training.result(timeout=3)
                if method == "create_group":
                    with test.assertRaises(batch_delete.BatchDeleteConflict) as exc:
                        deletion.result(timeout=3)
                    test.assertEqual(exc.exception.result["blockers"][0]["kind"], "training")
            test.assertIn(BATCH, store.batches.records)

    for kind in ("preview", "save", "experiment"):
        with fixture() as layout, closing(open_store(layout)) as store, serve(store) as api, ThreadPoolExecutor(2) as pool:
            validated, release = Event(), Event()
            if kind == "experiment":
                test_split = dict(SPLIT, ratios=dict(TRAIN=0, VALID=0, TEST=100))
                version = collections.create_collection(store, test_split, source_batch_id=BATCH)["id"]
                owner, method = store.experiments, "_plan"
                route = "/api/experiments"
                config = dict(initial="direct", profile="MTI2_COMMON_SPEC", method="raw_mekf")
                payload = dict(collection_id=version, split="TEST", reference_id="raw", workers=1,
                               raw_noise=dict(gyro=dict(mode="manual", value=1e-5), mag=dict(mode="manual", value=.1)),
                               conditions=[dict(id="raw", label="기준", config=config)])
            else:
                owner, method = collections, "_preview"
                route = "/api/collections" + ("/preview" if kind == "preview" else "")
                payload = SPLIT
            original = getattr(owner, method)

            def held(*args):
                # Before the first collection input lease, or after experiment validation
                # and before the experiment has been inserted in the database.
                spec = original(*args) if kind == "experiment" else None
                validated.set()
                test.assertTrue(release.wait(8))
                return spec if kind == "experiment" else original(*args)

            with patch.object(owner, method, held):
                registered = pool.submit(api.request, "POST", route, payload)
                test.assertTrue(validated.wait(8))
                deletion = pool.submit(batch_delete.check_delete, store, BATCH, delete=True)
                try:
                    with test.assertRaises(TimeoutError):
                        deletion.result(timeout=0.15)
                finally:
                    release.set()
                code, response = registered.result(timeout=4)
                test.assertIn(code, (200, 201, 202), response)
                if kind == "preview":
                    test.assertEqual(deletion.result(timeout=3)["id"], BATCH)
                else:
                    with test.assertRaises(batch_delete.BatchDeleteConflict) as exc:
                        deletion.result(timeout=3)
                    reason = "experiment" if kind == "experiment" else "version"
                    test.assertEqual(exc.exception.result["blockers"][0]["kind"], reason)


if __name__ == "__main__":
    if sys.argv[1:] == ["--race"]:
        exercise_races()
    else:
        unittest.main()
