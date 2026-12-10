"""완료된 모델 평가의 입력 지문, 중단 복구 및 재평가를 확인한다."""

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from checks.compare_options_fixture import PROFILE, make_runtime
from checks.stage0_runtime import safe_state
from checks.test_stage1_cluster_e2e import Node, wait_for
from srcs.datasets.metadata import sha256_file, write_json
from stage2_web import model_evaluation


def saved_evaluation(folder, value):
    from stage2_web.valid_evaluation import selection_digest
    folder.mkdir(parents=True)
    ids, datasets, epochs = [0], ["1" * 32], ["2026-01-01T00:00:00Z"]
    errors = np.array([[value, value * 2]])
    np.savez_compressed(folder / "attitude.npz", split_err_deg=errors, window_ids=ids, dataset_ids=datasets, epochs=epochs)
    request = dict(checkpoint_sha256="1" * 64, fingerprint="2" * 64, manifest_sha256="3" * 64, split_sha256="4" * 64)
    selection = selection_digest(ids, {0: dict(dataset_id=datasets[0], epoch_utc=epochs[0])},
                                 dict(kind="collection", fingerprint=request["fingerprint"]))
    rms = float(np.sqrt(np.square(errors).mean()))
    doc = dict(request, state="complete", window_ids=ids, dataset_ids=datasets, epochs=epochs, windows=1,
               source_kind="collection", selection_sha256=selection, split_rms_deg=rms, evaluated_by=dict(node_id=None),
               rms_deg=rms, output_sha256={"attitude.npz": sha256_file(folder / "attitude.npz")})
    write_json(folder / "result.json", doc)
    return request, doc


def registration_race(remote):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import closing, contextmanager, ExitStack
    from hashlib import sha256
    import sqlite3
    from threading import Event
    from types import SimpleNamespace
    from unittest.mock import patch
    from uuid import uuid4
    from checks.test_batch_delete import BATCH, SPLIT, DeletionTests, fixture, open_store
    from stage2_web import collections
    from stage2_web.cluster import evaluate_model, jobs
    from stage2_web.stage9_sources import training_source

    test = DeletionTests()
    with fixture() as layout, closing(open_store(layout)) as store, ExitStack() as mocks:
        version = collections.create_collection(store, SPLIT, source_batch_id=BATCH)["id"]
        with training_source(store, "collection", version, stage=layout.state) as (source, root, _):
            checkpoint = SimpleNamespace(profile=PROFILE, label="평가 대상", kind="split", training_source=source,
                checkpoint_sha256="f" * 64, manifest_sha256=sha256_file(root / "manifest.json"),
                split_sha256=sha256_file(root / "split_lock.json"))
        lookup = mocks.enter_context(patch.object(model_evaluation, "model", return_value=checkpoint))
        run_id = "web_stage9/" + uuid4().hex
        manager = store.training
        key = uuid4().hex

        def submit():
            return manager.submit_evaluation(run_id, job_id=key, threads=1)

        if remote:
            asset, model = "c" * 64, "d" * 64
            members = collections.get_collection(store, version)["members"]
            deps = {m["id"]: sha256(m["id"].encode()).hexdigest() for m in members}
            by_asset = {value: member for member, value in deps.items()}
            node = str(uuid4())

            @contextmanager
            def lease(digest, kind):
                if kind == "training_result":
                    test.assertEqual(digest, model)
                    yield layout.state, dict(source="cluster_origin", origin=dict(run_id=run_id, web=True)), {}
                elif kind == "collection":
                    test.assertEqual(digest, asset)
                    with collections.collection_lease(store, version):
                        yield layout.collections / version, dict(id=version, source="cluster_origin"), deps
                else:
                    member = by_asset[digest]
                    yield layout.jobs / member / "data/stage3", dict(id=member, source="cluster_origin"), {}

            store.inventory = SimpleNamespace(path=layout.state / "reference.sqlite3")
            with closing(sqlite3.connect(store.inventory.path)) as conn:
                conn.executescript("CREATE TABLE inventory_items(kind,local_id,last_asset_id,item);"
                                   "CREATE TABLE submissions(kind,request_id,job_id,spec,status);")
                conn.execute("INSERT INTO inventory_items VALUES(?,?,?,?)", ("collection", version, asset, "{}"))
                conn.commit()
            store.asset_resolver = SimpleNamespace(lease=lease)
            spec = dict(format=jobs.FORMAT, kind="evaluate_model", target_node_id=node,
                        inputs=dict(model=model, source=asset), params=dict(threads=1, model_sha256=checkpoint.checkpoint_sha256,
                        source=dict(kind="collection", fingerprint=source["fingerprint"],
                                    manifest_sha256=checkpoint.manifest_sha256, split_sha256=checkpoint.split_sha256)))
            attempt = dict(local_id=key, spec=spec, request_sha256=jobs.request_digest(spec),
                           job_id=uuid4().hex, attempt_id=uuid4().hex, issuer_node_id=node)
            mocks.enter_context(patch("stage2_web.stage9_checkpoints.inspect_checkpoint", return_value=checkpoint))
            mocks.enter_context(patch("stage2_web.cluster.training_exec._transfer", return_value=None))

            def submit():
                return evaluate_model.prepare(SimpleNamespace(store=store, training=manager), attempt)

        attempted = Event()
        registration = store.registration

        @contextmanager
        def observe():
            attempted.set()
            with registration():
                yield

        with patch.object(store, "registration", observe), ThreadPoolExecutor(max_workers=1) as pool:
            with store.deletion_check() as ready:
                test.assertTrue(ready)
                future = pool.submit(submit)
                if not attempted.wait(8) and future.done():
                    future.result()
                test.assertTrue(attempted.is_set(), "평가 등록이 삭제 점검 관문을 지나야 합니다.")
                test.assertTrue(manager.lock.acquire(timeout=1), "등록 관문을 기다릴 때 학습 잠금이 비어 있어야 합니다.")
                manager.lock.release()
                test.assertFalse(future.done())
                lookup.assert_not_called()
                test.assertNotIn(key, manager.records)
                test.assertFalse((manager.folder / key / "job.json").exists())
            future.result(timeout=45)
        test.assertEqual(manager.records[key]["source"]["id"], "asset:" + asset if remote else version)
        test.assertEqual(manager.records[key]["status"], "queued")
        for state in ("queued", "running", "done"):
            manager._update(key, status=state)
            manager._release_finished_inputs(key)
            test.refused(store, "training", key=key, link="#filter/collection/" + version)
        if remote:
            with closing(sqlite3.connect(store.inventory.path)) as conn:
                conn.execute("INSERT INTO submissions VALUES(?,?,?,?,?)",
                             ("evaluate_model", "request", attempt["job_id"], json.dumps(spec), "done"))
                conn.commit()
            test.refused(store, "training", key=attempt["job_id"], link="#cluster/jobs/" + attempt["job_id"])


class ModelEvaluation(unittest.TestCase):
    def test_independent_recorded_start_matches_checkpoint_and_remote_result(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from checks.stage5_executor_cases import TrainingExecutorCases
        from checks.test_recorded_start_training import INITIAL
        from srcs.training.options import initial_state_record
        from stage2_web.cluster import training_exec
        from stage2_web.cluster.errors import ClusterError

        fx = TrainingExecutorCases()
        self.addCleanup(fx.doCleanups)
        fx.setUp()
        manager = fx.runtime.training
        key = "d" * 32
        run_id = "web_stage9/" + key
        folder = manager.output / key / "evaluation"
        identity, document = saved_evaluation(folder, 1.0)
        source = dict(kind="dataset", id=key, fingerprint=identity["fingerprint"])
        options = dict(start="reference_first", initial_state=INITIAL, gyro_nn="affine_cnn")
        record = initial_state_record(options["start"], INITIAL, uses_covariance=True)
        selected = SimpleNamespace(profile=PROFILE, training_source=source, kind="sensor", label="시험용 센서",
                                   options=options, **identity)
        document.update(options=options, method="sensor", **record)
        write_json(folder / "result.json", document)
        with patch.object(model_evaluation, "model", return_value=selected):
            job = manager.submit_evaluation(run_id, threads=1)
            self.assertIs(model_evaluation.pinned_model(manager, job), selected)
            with self.assertRaisesRegex(ValueError, "초기 상태"):
                model_evaluation.pinned_model(manager, dict(job, request=dict(job["request"], start="nominal")))
        self.assertEqual(job["status"], "done")
        for name in (*record, "start", "gyro_nn"):
            self.assertEqual(job["request"][name], (record | options)[name])
        self.assertTrue(model_evaluation.matches(folder, job["request"]))
        for edits in ({"options": dict(options, start="nominal")}, {"options": dict(options, initial_state={})},
                      {"initial_state": dict(INITIAL, qb_rad2_s3=0)}, {"attitude_source": "다른 자세"},
                      {"initial_state_usage": "다른 모델"},
                      {"initial_state": dict(INITIAL, bias_rad_s=[.001, False, -.0003])}):
            with self.subTest(edits=edits):
                write_json(folder / "result.json", dict(document, **edits))
                self.assertFalse(model_evaluation.matches(folder, job["request"]))
        write_json(folder / "result.json", document)

        spec = dict(kind="evaluate_model", inputs=dict(source="b"*64, model="c"*64),
                    params=dict(model_sha256=identity["checkpoint_sha256"]))
        attempt = dict(spec=spec, local_id=job["id"], updated_at=0)
        result = training_exec.publish(fx.runtime, attempt)["result"]["run"]
        self.assertEqual({k: result[k] for k in record}, record)
        self.assertEqual(result["start"], options["start"])

        spec.update(kind="train_single", params=dict(training={}))
        failed = dict(job, status="failed", request=dict(job["request"], mode="frozen"))
        expected = initial_state_record(options["start"], INITIAL, uses_covariance=False)
        with patch.object(manager, "find_cluster", return_value=failed):
            result = training_exec.publish(fx.runtime, attempt)["result"]["run"]
            self.assertEqual({k: result[k] for k in expected}, expected)
            failed.update(status="done", result=dict(expected, start="nominal"))
            with self.assertRaises(ClusterError) as mismatch:
                training_exec.publish(fx.runtime, attempt)
            self.assertEqual(mismatch.exception.reason, "training_mismatch")

    def test_evaluation_registration_and_batch_deletion_have_a_deadline(self):
        from checks.stage0_runtime import sanitize_diagnostic
        for route in ("local", "remote"):
            with self.subTest(route=route):
                result = subprocess.run([sys.executable, "-B", "-m", "checks.test_existing_model_evaluation",
                                         "--registration-race", route], cwd=Path(__file__).resolve().parents[1],
                                        capture_output=True, timeout=100, encoding="utf8", errors="replace")
                self.assertEqual(result.returncode, 0, sanitize_diagnostic(result.stderr))

    def test_existing_result_requires_model_input_and_array_hashes(self):
        with TemporaryDirectory(dir=safe_state(os.environ["TEMP"])) as temp:
            root = safe_state(temp)
            folder, snapshot = root / "original", root / "snapshot"
            request, doc = saved_evaluation(folder, 1.0)
            self.assertTrue(model_evaluation.matches(folder, request))
            model_evaluation.copy_result(folder, snapshot, request)
            for key in request:
                with self.subTest(key=key):
                    self.assertFalse(model_evaluation.matches(folder, dict(request, **{key: "9" * 64})))
            for edits in ({"windows": 2}, {"epochs": ["changed"]}, {"split_rms_deg": 9.0}, {"rms_deg": 9.0}):
                write_json(folder / "result.json", dict(doc, **edits))
                self.assertFalse(model_evaluation.matches(folder, request))
            write_json(folder / "result.json", doc)
            with (folder / "attitude.npz").open("ab") as stream:
                stream.write(b"changed")
            self.assertFalse(model_evaluation.matches(folder, request))
            self.assertTrue(model_evaluation.matches(snapshot, request))

    def test_standalone_publication_preserves_previously_advertised_training_bytes(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from stage2_web.stage9_jobs import TrainingJobs

        with TemporaryDirectory(dir=safe_state(os.environ["TEMP"])) as temp:
            root = safe_state(temp)
            scans = []
            store = SimpleNamespace(folder=root / "runtime", inventory_hook=lambda *args: scans.append(args))
            store.folder.mkdir()
            manager = TrainingJobs(store, root / "runs/web_stage9", start=False)
            self.addCleanup(manager.close)
            original = "a" * 32
            run_id = "web_stage9/" + original
            canonical = manager.output / original / "evaluation"
            frozen = manager.folder / original / "evaluation"
            saved_evaluation(canonical, 1.0)
            def files(directory):
                return {p.name: p.read_bytes() for p in directory.iterdir()}
            first = files(canonical)
            manager.records[original] = dict(id=original, run_id=run_id, request=dict(evaluate_valid=True),
                                              status="done", evaluation=manager._summary_at(canonical))
            for i in (2, 3):
                key = str(i) * 32
                source = manager.folder / key / "evaluation"
                request, _ = saved_evaluation(source, float(i))
                manager.records[key] = dict(id=key, kind="evaluate_model", run_id=run_id, request=request, status="running")
                with manager.lock, patch.object(model_evaluation, "pinned_model"):
                    manager._complete_evaluation(key, manager._summary_at(source))
                self.assertEqual(files(frozen), first)
                self.assertNotEqual(files(frozen), files(canonical))
                self.assertEqual(files(canonical), files(source))
            self.assertEqual(scans.count(("training", original)), 1)

    def test_submission_rejects_a_stale_complete_marker(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from stage2_web.stage9_jobs import TrainingJobs

        with TemporaryDirectory(dir=safe_state(os.environ["TEMP"])) as temp:
            root = safe_state(temp)
            store = SimpleNamespace(folder=root / "runtime")
            store.folder.mkdir()
            manager = TrainingJobs(store, root / "runs/web_stage9", start=False)
            self.addCleanup(manager.close)
            key = "a" * 32
            destination = manager.output / key / "evaluation"
            destination.mkdir(parents=True)
            training = dict(id="b" * 32, kind="collection", fingerprint="f" * 64)
            selected = SimpleNamespace(profile=PROFILE, training_source=training, kind="split", label="합성 모델",
                                       checkpoint_sha256="1" * 64, manifest_sha256="2" * 64, split_sha256="3" * 64)
            # A marker copied from another checkpoint must never suppress the work.
            write_json(destination / "result.json", dict(state="complete", checkpoint_sha256="4" * 64))
            with patch.object(model_evaluation, "model", return_value=selected), patch.object(
                    model_evaluation, "_source", return_value=dict(training, label="원본 묶음")):
                job = manager.submit_evaluation("web_stage9/" + key, threads=1)
                self.assertEqual((job["status"], job["evaluation"]["state"]), ("queued", "queued"))
                self.assertEqual(job["request"]["checkpoint_sha256"], selected.checkpoint_sha256)
                self.assertFalse((manager.folder / job["id"] / "evaluation").exists())
                self.assertEqual(manager.submit_evaluation("web_stage9/" + key, threads=1)["id"], job["id"])

    def test_restored_remote_evaluation_holds_model_source_and_training_slot(self):
        from contextlib import contextmanager, ExitStack
        from unittest.mock import patch
        from uuid import uuid4
        from checks.stage5_executor_cases import TrainingExecutorCases
        from srcs.configs.paths import storage_layout
        from stage2_web.cluster import imports
        from stage2_web.cluster.errors import ClusterError
        from stage2_web.cluster.resources import ResourceLedger
        from stage2_web.stage9_jobs import TrainingJobs
        from stage2_web.stage9_sources import training_source

        fx = TrainingExecutorCases()
        self.addCleanup(fx.doCleanups)
        fx.setUp()
        manager, store, cache = fx.runtime.training, fx.fx.store, fx.fx.cache
        store.layout = storage_layout(store.folder, state=fx.fx.base / "receiver")
        key, attempt_id = uuid4().hex, uuid4().hex
        source_id = fx.attempt()["spec"]["inputs"]["source"]
        with training_source(store, "dataset", "asset:" + source_id) as (source, _, _):
            model_id, checkpoint = fx.sensor(source)
        cluster = dict(attempt_id=attempt_id, request_sha256="c" * 64)
        with patch.object(manager.pool, "submit"), ExitStack() as pins:
            pins.enter_context(cache.lease(source_id, "dataset"))
            root, info, _ = pins.enter_context(cache.lease(model_id, "training_result"))
            local = imports._model(model_id, root, info, store)
            manager.submit_evaluation(local, threads=1, model_asset=model_id, source_kind="dataset",
                                      source_id="asset:" + source_id, checkpoint_sha256=checkpoint,
                                      job_id=key, cluster=cluster)
            manager.retain_inputs(key, pins)
            manager._update(key, status="running", evaluation=dict(state="running", done=1, total=2))
        manager.close()
        cache.start()
        recovered = TrainingJobs(store, manager.output, start=False)
        self.addCleanup(recovered.close)
        recovered.reconcile()
        self.assertEqual((recovered.get(key)["status"], recovered.get(key)["evaluation"]["state"]), ("running", "queued"))
        recovered.restore_inputs(cache, [dict(cluster, kind="evaluate_model", local_id=key)])

        def pinned():
            for asset in (model_id, source_id):
                with self.assertRaises(ClusterError) as caught:
                    cache.remove(asset)
                self.assertEqual(caught.exception.reason, "asset_in_use")

        pinned()
        with patch("stage2_web.stage9_jobs.ThreadPoolExecutor.submit") as queue:
            recovered.open_queue(cluster_ids=set())
            queue.assert_not_called()
            self.assertIn(key, recovered.withheld)
            recovered.resume_cluster({key})
            queue.assert_called_once_with(recovered._run, key)
        ledger = ResourceLedger(1, 4096)
        class Interrupted:
            def wait(self):
                return 1

        @contextmanager
        def fail(command, **kwargs):
            self.assertEqual(command[3], "stage2_web.valid_evaluation_worker")
            self.assertTrue(recovered.training_busy())
            self.assertEqual(ledger.status()["holders"], [{"kind": "training", "local_id": key}])
            pinned()
            yield Interrupted(), lambda: None

        with patch.object(store, "resources", ledger), patch("stage2_web.evaluation_process.evaluation_process", fail):
            recovered._run(key)
        self.assertEqual((recovered.get(key)["status"], recovered.get(key)["evaluation"]["state"]), ("failed", "failed"))
        self.assertFalse(recovered.training_busy())
        self.assertNotIn(key, recovered.input_leases)
        self.assertFalse(ledger.status()["holders"])
        self.assertFalse(fx.starts)

    def test_local_completion_reuse_force_and_server_restart(self):
        with TemporaryDirectory(dir=safe_state(os.environ["TEMP"])) as temp:
            node = Node(safe_state(temp), 1, set())
            runtime = node.state / "runtime"
            collection = make_runtime(runtime, duration=80)
            for file in (runtime / "jobs").glob("*/job.json"):
                write_json(file, dict(json.loads(file.read_bytes()), created_at="2026-01-01T00:00:00Z"))
            hold = node.root / "hold-model-evaluation"
            hold.touch()
            with (node.temp / "sitecustomize.py").open("a", encoding="utf8") as stream:
                stream.write("""
if "stage2_web.valid_evaluation_worker" in sys.orig_argv and (root / "hold-model-evaluation").exists():
    (root / "evaluating-model").touch()
    while (root / "hold-model-evaluation").exists():
        time.sleep(.1)
""")

            def complete(key):
                path = "/api/stage9/jobs/" + key
                def check():
                    job = node.ok(path)
                    if job["status"] in ("failed", "cancelled"):
                        self.fail(job.get("error", "평가 작업이 실패했습니다."))
                    return job if job["status"] == "done" else None
                return wait_for("완료 기록", check, 180)

            def submit(body):
                status, job = node.raw("/api/stage9/evaluations", body, timeout=90)
                self.assertIn(status, range(200, 300))
                return job

            try:
                node.start("off")
                train = node.ok("/api/stage9/jobs", dict(name="기존 모델", start="raw60", source_kind="collection", source_id=collection,
                                profile=PROFILE, mode="raw", features=False, batch=1, threads=1, cache_mib=0,
                                passes=1, rounds=1, validate_every=1))
                original = complete(train["id"])
                self.assertNotIn("evaluation", original)
                run = node.state / "runs" / original["run_id"]
                self.assertFalse((run / "evaluation").exists())
                def final_record():
                    state = node.ok("/api/stage9/jobs/" + train["id"]).get("test_evaluation", {})
                    self.assertNotEqual(state.get("state"), "failed", state)
                    return state.get("state") == "complete"
                wait_for("원본 모델의 최종 TEST 기록", final_record, 120)
                inputs = [run / "best.pt", run / "config.json", run / "web_result.json",
                          runtime / "stage9" / train["id"] / "job.json",
                          runtime / "stage9" / train["id"] / "worker.log"]
                before = [(p.stat().st_mtime_ns, sha256_file(p)) for p in inputs]
                body = dict(run_id=original["run_id"], threads=1)
                evaluation = submit(body)
                wait_for("기존 모델 평가 시작", (node.root / "evaluating-model").is_file, 120)
                self.assertEqual(submit(body)["id"], evaluation["id"])
                detail = node.ok("/api/stage9/jobs/" + train["id"])
                self.assertEqual((detail["status"], detail["evaluation"]["state"]), ("done", "running"))
                self.assertEqual(detail["evaluation_job_id"], evaluation["id"])
                node.stop()
                hold.unlink()
                node.start("off")
                first = complete(evaluation["id"])
                self.assertEqual((first["kind"], first["evaluation"]["state"], first["evaluation"]["windows"]),
                                 ("evaluate_model", "complete", 2))
                marker = run / "evaluation/result.json"
                previous = marker.read_bytes()
                self.assertEqual(submit(body)["id"], first["id"])
                self.assertEqual(marker.read_bytes(), previous)
                rerun = submit(dict(body, force=True))
                self.assertNotEqual(rerun["id"], first["id"])
                again = complete(rerun["id"])
                self.assertEqual(again["evaluation"]["split_rms_deg"], first["evaluation"]["split_rms_deg"])
                frozen = runtime / "stage9" / first["id"] / "evaluation"
                self.assertEqual((frozen / "result.json").read_bytes(), previous)
                with np.load(frozen / "attitude.npz") as old, np.load(marker.parent / "attitude.npz") as new:
                    self.assertEqual(set(old.files), set(new.files))
                    for k in old:
                        self.assertEqual((old[k].dtype, old[k].shape, old[k].tobytes()),
                                         (new[k].dtype, new[k].shape, new[k].tobytes()))
                self.assertEqual(before, [(p.stat().st_mtime_ns, sha256_file(p)) for p in inputs])
                self.assertEqual(node.ok("/api/stage9/jobs/" + train["id"])["evaluation_job_id"], again["id"])
            finally:
                hold.unlink(missing_ok=True)
                node.stop()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--registration-race"]:
        registration_race(sys.argv[2] == "remote")
    else:
        unittest.main()
