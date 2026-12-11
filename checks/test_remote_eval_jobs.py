"""학습 요청 호환성, 평가 복원, 취소 및 모델 보존을 확인한다."""

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import psutil

from checks.compare_options_fixture import PROFILE, make_runtime
from checks.stage0_runtime import BASE_COPIES, PROJECT, safe_state
from checks.test_stage1_cluster_e2e import Node, wait_for
from srcs.datasets.metadata import sha256_file, write_json
from stage2_web import stage9_jobs
from stage2_web.cluster import jobs, training_exec, training_spec
from stage2_web.cluster.errors import ClusterError


def request_records(enabled=None, *, replay=False, archived=False):
    """ID와 시각만 고정하고 두 버전의 기록과 원격 스냅샷을 만든다."""
    from datetime import datetime, timezone
    from itertools import count
    from types import SimpleNamespace
    from uuid import UUID

    clock = datetime(2026, 1, 1, tzinfo=timezone.utc)
    counter = count(1)
    rows = []
    fixtures = json.loads((Path.cwd() / "checks/fixtures/stage5_jobs.json").read_bytes())
    with patch.object(stage9_jobs, "datetime") as mock_time, patch.object(
            stage9_jobs, "uuid4", side_effect=lambda: UUID(int=next(counter))):
        mock_time.now.return_value = clock
        for entry in fixtures:
            spec = entry["spec"]
            pinned = spec["params"]
            origin = pinned["source"]
            asset_id = spec["inputs"]["source"]
            source = dict(kind=origin["kind"], id="asset:" + asset_id, label="자료", fingerprint=origin["fingerprint"],
                          profiles=["MTI2_COMMON_SPEC"], window_s=80, train_windows=4, validation_windows=1)
            if not archived:
                source["test_windows"] = 1
            if origin["kind"] == "dataset":
                source.update(manifest_sha256=origin["manifest_sha256"], split_sha256=origin["split_sha256"])
            alias = dict(origin_node_id=origin["origin_node_id"], local_id=origin["origin_local_id"],
                         kind=origin["kind"], usable_for_training=True, summary=source, display_name="자료")
            asset = dict(asset_id=asset_id, kind=origin["kind"], usable_for_training=True, aliases=[alias])
            catalog = [asset, dict(kind="test_windows", asset_id="1"*64, aliases=[dict(
                alias, kind="test_windows", summary={"source_asset_id": asset_id})])]
            rt = SimpleNamespace(agent=SimpleNamespace(relay=lambda _: dict(assets=catalog, next_cursor=None)))
            params = dict(pinned["training"], name=pinned["name"])
            if not replay:
                params["start"] = "raw60"
            if enabled is not None:
                params["evaluate_valid"] = enabled
            if "methods" in pinned:
                params.update(profile=pinned["profile"], methods=pinned["methods"])
                local = stage9_jobs._group_plan(params, source)
            else:
                local = stage9_jobs._job(stage9_jobs._settings(params, source), source)
            params["source"] = {"kind": source["kind"], "asset_id": asset_id}
            if replay:
                frozen = jobs.validate_spec(spec)
                assert jobs.request_digest(frozen) == entry["request_sha256"]
            else:
                frozen = training_spec.snapshot(rt, dict(kind=spec["kind"], target_node_id=spec["target_node_id"],
                                                         params=params))
            if replay and not archived:
                for job in [local, *local.get("jobs", [])]:
                    assert job["source"].pop("test_windows") == 1
            rows.append(dict(record=local, spec=frozen, digest=jobs.request_digest(frozen)))
    return rows


def model_fixtures(folder, rows):
    import torch
    from checks.stage2_artifact_cases import json_file
    for row in rows:
        record = row["record"]
        for job in record.get("jobs", [record]):
            cfg = dict(dataset=dict(profile=job["request"]["profile"], manifest_sha256="b" * 64,
                                    split_sha256="c" * 64), pretrain_updates=1, window_s=80)
            mode = job["request"]["mode"]
            if mode == "sensor":
                cfg.update(selected_step=1)
                name = "pretrain_selected.pt"
                model = dict(kind="stage9_pretrained_sensor", selected_step=1, config=cfg,
                             sensor={"weight": torch.ones(1)})
            else:
                features = job["request"]["features"]
                cfg.update(sensor_nn=mode != "raw", features=features, joint=False, rounds=1)
                gain = ({"split.project_g.weight": torch.ones(1), "split.project_m.weight": torch.ones(1),
                         "split.mod_g.weight": torch.ones(1)} if features else {})
                model = dict(sensor={} if cfg["sensor_nn"] else None, gain=gain, round=1)
                name = "best.pt"
            dest = folder / job["id"]
            json_file(dest / "config.json", cfg)
            torch.save(model, dest / name)


def finished_models(state, fixtures, rows):
    from contextlib import closing
    from shutil import copytree
    from types import SimpleNamespace
    from checks.stage2_artifact_cases import json_file
    from srcs.datasets.metadata import sha256_file
    from stage2_web import stage9_checkpoints
    from stage2_web.cluster import artifacts

    runs = state / "runs"
    store = SimpleNamespace(folder=state / "runtime")
    store.folder.mkdir(parents=True)
    result = []
    with closing(stage9_jobs.TrainingJobs(store, runs / "web_stage9", start=False)) as manager, patch.object(
            stage9_checkpoints, "RUNS", runs):
        ctx = SimpleNamespace(training=manager, store=store, exports=state / "exports",
                              lookup_item=lambda *_: None, hash_file=sha256_file,
                              validate_model=lambda key: stage9_checkpoints.get_stage9_run(key, recover_width=False).public())
        for row in rows:
            record = row["record"]
            if "jobs" in record:
                manager._save_group(record)
            else:
                manager.records[record["id"]] = record
            for job in record.get("jobs", [record]):
                key = job["id"]
                work = manager.folder / key
                output = manager.output / key
                copytree(fixtures / key, output)
                filename = "pretrain_selected.pt" if job["request"]["mode"] == "sensor" else "best.pt"
                digest = sha256_file(fixtures / key / filename)
                marker = dict(name=job["name"], selected_step=1, pretrain_updates=1)
                if filename == "best.pt":
                    marker.update(best_round=1, rounds=1, best_rms_deg=0.25)
                json_file(work / "result.json", marker)
                manager._update(key, status="running")
                manager._finish(key)
                complete = manager.get(key)
                assert complete["status"] == "done" and "evaluation" not in complete
                assert not (output / "evaluation").exists()
                assert sha256_file(output / filename) == digest
                if "jobs" in record:
                    assert complete["result"]["checkpoint_sha256"] == digest
                items = artifacts.scan_item(ctx, "training", key)
                assert [item["kind"] for item in items] == ["training", "training_curve"]
                model = items[0]
                assert model["asset"]["kind"] == "training_result" and model["summary"]["sha256"] == digest
                result.append(dict(id=key, marker=(output / "web_result.json").read_bytes().hex(),
                                   checkpoint_sha256=digest, asset_id=model["asset"]["asset_id"],
                                   history=model["history"]))
    return result


class Requests(unittest.TestCase):
    def test_sparse_fields(self):
        old = request_records()
        self.assertEqual(request_records(False), old)
        new = request_records(True)
        for a, b in zip(old, new, strict=True):
            self.assertNotEqual(a["digest"], b["digest"])
            self.assertIs(b["spec"]["params"]["training"]["evaluate_valid"], True)
            for value in (False, 0, 1, None, "true"):
                with self.subTest(value=value), self.assertRaises(ClusterError) as caught:
                    rejected = deepcopy(b["spec"])
                    rejected["params"]["training"]["evaluate_valid"] = value
                    jobs.validate_spec(rejected)
                self.assertEqual(caught.exception.reason, "invalid_request")
            children = b["record"].get("jobs", [b["record"]])
            self.assertTrue(all(c["request"]["evaluate_valid"] is True for c in children))
            for child in children:
                self.assertNotIn("evaluation", child)
            if "jobs" in b["record"]:
                self.assertNotEqual(a["record"]["request_sha256"], b["record"]["request_sha256"])
        for value in (0, 1, "true", {}, []):
            with self.subTest(value=value), self.assertRaises(ValueError):
                request_records(value)
        with self.assertRaises(ValueError):
            stage9_jobs.expand_group_payload({"evaluate_valid": None})

    def test_base_model_and_completion_bytes(self):
        import inspect
        base = BASE_COPIES / "base-584ecf2"
        if not (base / "stage2_web/stage9_jobs.py").is_file():
            self.skipTest("584ecf2 기준 사본이 필요합니다.")
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        with TemporaryDirectory(dir=safe_state(os.environ["TEMP"])) as temp:
            root = safe_state(temp)
            fixtures = root / "fixture"
            rows = request_records(False, replay=True)
            model_fixtures(fixtures, rows)
            current = finished_models(root / "current", fixtures, rows)
            code = ("import json, sys\nfrom pathlib import Path\nfrom unittest.mock import patch\n"
                    "from stage2_web import stage9_jobs\nfrom stage2_web.cluster import training_spec, jobs\n"
                    "assert Path(stage9_jobs.__file__).resolve().is_relative_to(Path.cwd())\n"
                    + inspect.getsource(request_records) + "\n" + inspect.getsource(finished_models)
                    + "\nprint(json.dumps(finished_models(Path(sys.argv[1]), Path(sys.argv[2]), request_records(replay=True, archived=True))))")
            proc = subprocess.run([sys.executable, "-B", "-c", code, str(root / "old"), str(fixtures)],
                                  cwd=base, env={**os.environ, "PYTHONPATH": ""}, capture_output=True)
            self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf8", errors="replace"))
            previous = json.loads(proc.stdout)
            self.assertEqual(len(current), 4)
            self.assertEqual(current, previous)

    def test_base_records_and_digests(self):
        base = BASE_COPIES / "base-584ecf2"
        if not (base / "stage2_web/stage9_jobs.py").is_file():
            self.skipTest("584ecf2 기준 사본이 필요합니다.")
        import inspect
        # Keep the producer in the base interpreter. Only its stdout reaches this checkout.
        code = ("import json\nfrom pathlib import Path\nfrom unittest.mock import patch\n"
                "from stage2_web import stage9_jobs\nfrom stage2_web.cluster import training_spec, jobs\n"
                "assert Path(stage9_jobs.__file__).resolve().is_relative_to(Path.cwd())\n"
                + inspect.getsource(request_records) + "\nprint(json.dumps(request_records(replay=True, archived=True), ensure_ascii=True))")
        proc = subprocess.run([sys.executable, "-B", "-c", code], cwd=base,
                              env={**os.environ, "PYTHONPATH": ""}, capture_output=True, check=True)
        # Preserve insertion order as well as values in persisted JSON and remote request bodies.
        self.assertEqual(proc.stdout.rstrip(), json.dumps(request_records(replay=True), ensure_ascii=True).encode())


class ServerRecovery(unittest.TestCase):
    def test_restart_without_retraining_and_cancel_worker_tree(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        with TemporaryDirectory(dir=safe_state(os.environ["TEMP"])) as tmp:
            node = Node(Path(tmp), 1, set())
            runtime = node.state / "runtime"
            collection = make_runtime(runtime, duration=80)
            for record in (runtime / "jobs").glob("*/job.json"):
                write_json(record, dict(json.loads(record.read_bytes()), created_at="2026-01-01T00:00:00Z"))
            hold = node.root / "hold-evaluation"
            hold.touch()
            # Pause the actual multiprocessing children before they consume their MEKF windows.
            probe = """
if "stage2_web.valid_evaluation_worker" in sys.orig_argv:
    (root / "evaluator-pid").write_text(str(os.getpid()), encoding="ascii")
if "--multiprocessing-fork" in sys.orig_argv and (root / "hold-evaluation").exists():
    (root / ("pool-watch-" + str(os.getpid()))).touch()
    while (root / "hold-evaluation").exists():
        time.sleep(.1)
"""
            with (node.temp / "sitecustomize.py").open("a", encoding="utf8") as file:
                file.write(probe)
            try:
                node.start("off")
                params = dict(start="raw60", source_kind="collection", source_id=collection, profile=PROFILE, mode="sensor",
                              features=False, batch=1, threads=2, cache_mib=0, pretrain_updates=1,
                              evaluate_valid=True)
                def submit():
                    for marker in node.root.glob("pool-watch-*"):
                        marker.unlink()
                    key = node.ok("/api/stage9/jobs", params)["id"]
                    path = "/api/stage9/jobs/" + key
                    def pool_started():
                        state = node.ok(path)
                        if state["status"] not in ("running", "queued"):
                            raise AssertionError("병렬 평가 전 작업 종료 · " + str(state.get("error") or state.get("evaluation")))
                        return len(list(node.root.glob("pool-watch-*"))) == 2
                    wait_for("병렬 MEKF 작업자 시작", pool_started, 180)
                    evaluator = psutil.Process(int((node.root / "evaluator-pid").read_text()))
                    processes = [evaluator, *evaluator.children(recursive=True)]
                    self.assertTrue({int(p.name.split("-")[-1]) for p in node.root.glob("pool-watch-*")}
                                    .issubset({p.pid for p in processes}))
                    state = node.ok(path)
                    self.assertEqual(state["status"], "running")
                    self.assertEqual(state["evaluation"], dict(state="running", done=0, total=2))
                    self.assertIn("result", state)
                    return key, path, processes

                def stopped(processes):
                    _, alive = psutil.wait_procs(processes, timeout=10)
                    self.assertFalse([p.pid for p in alive if p.status() != psutil.STATUS_ZOMBIE])

                key, path, processes = submit()
                output = node.state / "runs/web_stage9" / key
                log = runtime / "stage9" / key / "worker.log"
                snapshot = [(p.stat().st_mtime_ns, sha256_file(p)) for p in (log, output / "pretrain_selected.pt")]
                node.stop()
                stopped(processes)
                hold.unlink()
                node.start("off")
                state = wait_for("서버 재시작 뒤 평가 완료",
                                 lambda: (s if (s := node.ok(path))["status"] == "done" else None), 120)
                self.assertEqual(snapshot, [(p.stat().st_mtime_ns, sha256_file(p)) for p in (log, output / "pretrain_selected.pt")])
                evaluation = state["evaluation"]
                self.assertEqual((evaluation["state"], evaluation["windows"], evaluation["node_id"]), ("complete", 2, None))
                marker = json.loads((output / "evaluation/result.json").read_bytes())
                self.assertEqual(evaluation["mekf_rms_deg"], marker["mekf_rms_deg"])
                self.assertEqual(set(marker["output_sha256"]), {"attitude.npz", "sensor.npz"})
                hold.touch()
                key, path, processes = submit()
                state = node.ok(path + "/cancel", {})
                self.assertEqual((state["status"], state["evaluation"]["state"]), ("done", "skipped"))
                self.assertTrue((node.state / "runs/web_stage9" / key / "pretrain_selected.pt").is_file())
                stopped(processes)
            finally:
                hold.unlink(missing_ok=True)
                node.stop()


class RemoteRecovery(unittest.TestCase):
    def setUp(self):
        from checks.stage5_executor_cases import TrainingExecutorCases
        self.fx = TrainingExecutorCases()
        self.addCleanup(self.fx.doCleanups)
        self.fx.setUp()

    def test_remote_failed_evaluation_releases_pins_and_publishes_model(self):
        from contextlib import contextmanager
        from threading import Event

        attempt = self.fx.attempt()
        spec = attempt["spec"]
        spec["params"]["training"]["evaluate_valid"] = True
        attempt["request_sha256"] = jobs.request_digest(spec)
        owner = attempt["local_id"]
        asset = spec["inputs"]["source"]
        start, release = Event(), Event()
        manager = self.fx.runtime.training

        class Failed:
            def wait(self):
                start.set()
                if not release.wait(30):
                    raise AssertionError("평가 해제 대기 시간 초과")
                return 1

            def poll(self):
                return 1 if release.is_set() else None

        @contextmanager
        def failed(command, **kwargs):
            self.assertEqual(command[3], "stage2_web.valid_evaluation_worker")
            # An output file in place of the evaluation directory also blocks the failure marker.
            (manager.output / owner / "evaluation").write_bytes(b"blocked")
            yield Failed(), release.set

        with patch("stage2_web.evaluation_process.evaluation_process", failed):
            training_exec.prepare(self.fx.runtime, attempt)
            try:
                self.assertTrue(start.wait(60))
                self.assertTrue(manager.training_busy())
                self.assertIn(owner, manager.input_leases)
                self.assertEqual(manager.get(owner)["evaluation"]["state"], "running")
                with self.assertRaises(ClusterError) as caught:
                    self.fx.fx.cache.remove(asset)
                self.assertEqual(caught.exception.reason, "asset_in_use")
            finally:
                release.set()
            self.assertEqual(self.fx.wait(attempt)["status"], "done")
        outcome = self.fx.published(attempt)["run"]
        self.assertRegex(outcome["result_asset_id"], r"^[0-9a-f]{64}$")
        self.assertEqual(outcome["status"], "done")
        self.assertEqual(outcome["evaluation"]["state"], "failed")
        self.assertTrue(outcome["evaluation"]["error"])
        self.assertIsNone(outcome["evaluation"]["asset_id"])
        self.assertNotIn(owner, manager.input_leases)

    def test_remote_cancel_during_evaluation_publishes_success(self):
        from contextlib import contextmanager
        from threading import Event
        from uuid import uuid4
        from stage2_web.cluster import db
        from stage2_web.cluster.execution import Execution

        runtime = self.fx.runtime
        runtime.agent.session_id = uuid4().hex
        execution = Execution(runtime)
        for methods in (None, ["c3"]):
            with self.subTest(group=bool(methods)):
                attempt = self.fx.attempt(group=methods)
                spec = attempt["spec"]
                spec["params"]["training"]["evaluate_valid"] = True
                delivery = dict(attempt, kind=spec["kind"], number=1, fence=1, cancel_requested=False,
                                request_sha256=jobs.request_digest(spec))
                execution.reserve(dict(attempts=[delivery], cursor=1, cancels=[], stale=[]))

                def row():
                    return next(r for r in execution.rows() if r["attempt_id"] == attempt["attempt_id"])

                owner = row()["local_id"]
                ready, release = Event(), Event()
                class Held:
                    def wait(self):
                        ready.set()
                        if not release.wait(60):
                            raise AssertionError("평가 취소 대기 시간 초과")
                        return 1

                    def poll(self):
                        return 1 if release.is_set() else None

                @contextmanager
                def held(command, **kwargs):
                    yield Held(), release.set

                with patch("stage2_web.evaluation_process.evaluation_process", held):
                    try:
                        training_exec.prepare(runtime, row())
                        self.assertTrue(ready.wait(60))
                        execution.advance(row())
                        self.assertEqual(row()["state"], "running")
                        execution.reserve(dict(attempts=[], cursor=1, cancels=[attempt["attempt_id"]], stale=[]))
                        execution.advance(row())
                        self.assertTrue(release.is_set())
                        wait_for("취소된 평가 자원 반환", lambda: runtime.training.settled(owner), 20)
                    finally:
                        release.set()
                execution.advance(row())
                self.assertEqual(row()["state"], "publishing")
                self.fx.published(row())
                execution.advance(row())
                self.assertEqual(row()["state"], "succeeded")
                with db.transaction(execution.path, write=False) as conn:
                    events = [json.loads(r[0]) for r in conn.execute(
                        "SELECT payload FROM execution_outbox WHERE attempt_id=? ORDER BY event_seq",
                        (attempt["attempt_id"],))]
                self.assertEqual([e["state"] for e in events][-3:], ["running", "publishing", "succeeded"])
                jobs._event_payload(events[-1], spec["kind"], evaluate_valid=True)
                result = events[-1]["result"]
                run = result["children"][0] if methods else result["run"]
                self.assertEqual((run["status"], run["evaluation"]["state"]), ("done", "skipped"))
                self.assertRegex(run["result_asset_id"], r"^[a-f0-9]{64}$")

    def test_mixed_group_cancel_preserves_finished_models_and_distinguishes_phase(self):
        from uuid import uuid4
        from stage2_web.cluster import db
        from stage2_web.cluster.execution import Execution

        runtime = self.fx.runtime
        manager = runtime.training
        runtime.agent.session_id = uuid4().hex
        execution = Execution(runtime)
        for during_evaluation in (True, False):
            with self.subTest(during_evaluation=during_evaluation):
                attempt = self.fx.attempt(group=["c2", "c3", "c4"])
                spec = attempt["spec"]
                spec["params"]["training"]["evaluate_valid"] = True
                delivery = dict(attempt, kind=spec["kind"], number=1, fence=1, cancel_requested=False,
                                request_sha256=jobs.request_digest(spec))
                execution.reserve(dict(attempts=[delivery], cursor=1, cancels=[], stale=[]))

                def row():
                    return next(r for r in execution.rows() if r["attempt_id"] == attempt["attempt_id"])

                owner = row()["local_id"]
                with patch.object(manager.pool, "submit"):
                    training_exec.prepare(runtime, row())
                children = manager.get_group(owner)["jobs"]
                prior, current, later = children
                trained = [prior, current] if during_evaluation else [prior]
                model_fixtures(manager.output, [dict(record=dict(jobs=trained))])
                for job in trained:
                    work = manager.folder / job["id"]
                    work.mkdir(exist_ok=True)
                    write_json(work / "result.json", dict(name=job["name"], selected_step=1))
                    manager._update(job["id"], status="running")
                    manager._finish(job["id"], total=1)
                # An earlier individual cancellation cannot decide how this group cancellation is classified.
                self.assertEqual(manager.cancel(prior["id"])["evaluation"]["state"], "skipped")
                if not during_evaluation:
                    manager._update(current["id"], status="running")
                execution.advance(row())
                self.assertEqual(row()["state"], "running")
                execution.reserve(dict(attempts=[], cursor=1, cancels=[attempt["attempt_id"]], stale=[]))
                execution.advance(row())
                self.assertEqual(row()["state"], "publishing")
                local_status = "done" if during_evaluation else "cancelled"
                group = manager.get_group(owner)
                self.assertEqual(group["status"], local_status)
                saved = json.loads((manager.group_folder / (owner + ".json")).read_bytes())
                self.assertEqual(stage9_jobs._group_summary(saved)["status"], local_status)
                self.assertEqual(group["completed"], len(trained))
                self.assertEqual(group["cancelled"], len(children) - len(trained))
                self.assertNotIn(owner, manager.input_leases)
                self.assertFalse((manager.output / later["id"]).exists())
                # The detail page can already show a later evaluation of the same trained model.
                followup = dict(prior, id=uuid4().hex, kind="evaluate_model", status="queued",
                                evaluation=dict(state="queued", done=0, total=0))
                with patch.dict(manager.records, {followup["id"]: followup}), patch.dict(
                        manager.model_evaluations, {prior["run_id"]: followup["id"]}):
                    self.assertEqual(manager.get_group(owner)["jobs"][0]["evaluation"]["state"], "queued")
                    self.fx.published(row())
                    execution.advance(row())
                terminal = "succeeded" if during_evaluation else "cancelled"
                with db.transaction(execution.path, write=False) as conn:
                    events = [json.loads(r[0]) for r in conn.execute(
                        "SELECT payload FROM execution_outbox WHERE attempt_id=? ORDER BY event_seq",
                        (attempt["attempt_id"],))]
                self.assertEqual([e["state"] for e in events][-3:], ["running", "publishing", terminal])
                jobs._event_payload(events[-1], spec["kind"], evaluate_valid=True)
                result = events[-1]["result"]
                self.assertEqual(result.get("cancelled_during_evaluation", False), during_evaluation)
                for index, outcome in enumerate(result["children"]):
                    if index < len(trained):
                        self.assertEqual(outcome["status"], "done")
                        self.assertRegex(outcome["result_asset_id"], r"^[0-9a-f]{64}$")
                        self.assertRegex(outcome["checkpoint_sha256"], r"^[0-9a-f]{64}$")
                    else:
                        self.assertEqual(outcome["status"], "cancelled")
                        self.assertIsNone(outcome["result_asset_id"])
                    self.assertEqual(outcome["evaluation"]["state"], "skipped")
                if during_evaluation:
                    with self.assertRaises(ClusterError):
                        training_spec.validate_result(spec["kind"], {k: v for k, v in result.items()
                                                      if k != "cancelled_during_evaluation"}, terminal, evaluate_valid=True)

    def test_restart_withholds_and_repins_before_dispatch(self):
        from stage2_web.runs import write_json

        attempt = self.fx.attempt()
        spec = attempt["spec"]
        spec["params"]["training"]["evaluate_valid"] = True
        attempt["request_sha256"] = jobs.request_digest(spec)
        manager = self.fx.runtime.training
        key = attempt["local_id"]
        with patch.object(manager.pool, "submit"):
            training_exec.prepare(self.fx.runtime, attempt)
        output = manager.output / key
        output.mkdir(parents=True)
        (output / "best.pt").write_bytes(b"model")
        write_json(output / "config.json", {})
        write_json(output / "web_result.json", dict(checkpoint_sha256=sha256_file(output / "best.pt")))
        manager._update(key, status="running", evaluation=dict(state="running", done=1, total=3))
        manager.close()
        cache = self.fx.fx.cache
        cache.start()
        recovered = stage9_jobs.TrainingJobs(self.fx.fx.store, manager.output, start=False)
        self.addCleanup(recovered.close)
        recovered.reconcile()
        state = recovered.get(key)
        self.assertEqual((state["status"], state["evaluation"]), ("running", dict(state="queued", done=0, total=3)))
        recovered.restore_inputs(cache, [dict(attempt, kind=spec["kind"])])
        with self.assertRaises(ClusterError) as caught:
            cache.remove(spec["inputs"]["source"])
        self.assertEqual(caught.exception.reason, "asset_in_use")
        with patch("stage2_web.stage9_jobs.ThreadPoolExecutor.submit") as dispatch:
            recovered.open_queue(cluster_ids=set())
            dispatch.assert_not_called()
            self.assertIn(key, recovered.withheld)
            recovered.resume_cluster({key})
            dispatch.assert_called_once_with(recovered._run, key)
            self.assertNotIn(key, recovered.withheld)
            from stage2_web.cluster.resources import ResourceLedger
            ledger = ResourceLedger(1, 4096)
            ledger.close()
            with patch.object(self.fx.fx.store, "resources", ledger):
                recovered._run(key)
            self.assertEqual(recovered.get(key)["evaluation"]["state"], "queued")
            self.assertTrue(recovered.cancel_cluster(key))
        self.assertNotIn(key, recovered.input_leases)
        self.assertEqual(recovered.get(key)["evaluation"]["state"], "skipped")
        self.assertEqual(json.loads((output / "evaluation/result.json").read_bytes())["state"], "skipped")


if __name__ == "__main__":
    unittest.main()
