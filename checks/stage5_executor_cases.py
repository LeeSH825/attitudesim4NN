"""Training executor contracts using a real verified cache, local records and subprocesses."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

from checks import stage3_cache_cases
from checks.stage0_runtime import safe_state
from stage2_web.cluster import db, jobs, training_exec
from stage2_web.cluster.errors import ClusterError
from stage2_web.cluster.inventory import Inventory
from stage2_web.stage9_jobs import TrainingJobs
from stage2_web.stage9_sources import training_source


class QueueDetailCases(unittest.TestCase):
    def test_training_queue_identifies_only_a_concrete_predecessor(self):
        from threading import RLock
        from unittest.mock import Mock
        from checks.test_stage3_transfer_logic import check_test_paths
        from stage2_web.cluster.execution import Execution

        check_test_paths()
        manager = TrainingJobs.__new__(TrainingJobs)
        manager.lock = RLock()
        local, group, child = ("1"*32, "2"*32, "3"*32)
        manager.records = {local: {"id": local, "status": "running"},
                           child: {"id": child, "group_id": group, "status": "queued"}}
        record = {"id": group, "status": "queued", "jobs": [manager.records[child]]}
        manager.groups = {group: record}
        manager.dispatching = {local}
        ledger = SimpleNamespace(waiting_for=lambda _: None)
        observer = SimpleNamespace(runtime=SimpleNamespace(training=manager, store=SimpleNamespace(resources=ledger)),
                                   event=Mock())
        def event():
            Execution._advance_training(observer, {}, record, None)
            return observer.event.call_args.kwargs

        reported = event()
        self.assertEqual((reported["reason"], reported["summary"]),
                         ("training_queue", {"preceding_local_id": local}))
        manager.dispatching = {child}
        self.assertIsNone(event()["summary"])
        self.assertIsNone(event()["reason"])
        manager.dispatching.clear()
        self.assertIsNone(event()["summary"])
        ledger.waiting_for = lambda _: {"cpu_free": 0}
        reported = event()
        self.assertEqual((reported["reason"], reported["summary"]), ("resource_wait", {"cpu_free": 0}))


class TrainingExecutorCases(unittest.TestCase):
    def setUp(self):
        fx = stage3_cache_cases.CacheCases("test_partial_is_hidden_and_verified_input_matches_real_training_data")
        self.addCleanup(fx.doCleanups)
        fx.setUp()
        self.fx = fx
        self.node = str(uuid4())
        state = safe_state(fx.base / "receiver")
        self.enterContext(patch.dict(os.environ, ORBIT_STUDIO_STATE_DIR=str(state)))
        manager = fx.store.training
        self.enterContext(patch("stage2_web.training_readiness.TrainingReadiness.ensure", return_value={"state": "ready"}))
        manager.output = state / "runs" / "web_stage9"
        self.enterContext(patch("stage2_web.stage9_checkpoints.RUNS", state / "runs"))
        self.inventory = Inventory(fx.agent, fx.store, manager, state_root=state)
        self.transfer_state = "local"
        self.runtime = SimpleNamespace(store=fx.store, training=manager, agent=fx.agent, inventory=self.inventory,
            transfers=SimpleNamespace(request=lambda _: uuid4().hex,
                get_request=lambda _: {"state": self.transfer_state, "reason": None}))
        self.enterContext(patch.object(fx.agent.store, "read", return_value={"node_id": self.node}))
        self.starts = []
        popen = subprocess.Popen
        def worker(args, **kwargs):
            self.assertEqual(args[3], "stage2_web.stage9_worker")
            self.starts.append(Path(args[-1]).name)
            return popen([*args[:3], "checks.stage5_worker_stub", args[-1]], **kwargs)
        self.enterContext(patch("stage2_web.stage9_jobs.subprocess.Popen", side_effect=worker))
        self.addCleanup(manager.close)

    def attempt(self, *, group=None, files=None, model=None):
        key, manifest, origin = self.fx.stage(self.fx.files if files is None else files)
        if not self.fx.cache.is_local(key):
            self.fx.cache.publish(key, manifest, origin)
        doc = json.loads((self.fx.cache.root / "objects" / key / "manifest.json").read_bytes())
        from srcs.datasets.collection_split import fingerprint
        dataset_sha = sha256((self.fx.cache.root / "objects" / key / "manifest.json").read_bytes()).hexdigest()
        source = dict(kind="dataset", fingerprint=fingerprint([dataset_sha, doc["split_sha256"]]),
                      manifest_sha256=dataset_sha, split_sha256=doc["split_sha256"],
                      origin_node_id=self.node, origin_local_id=self.fx.local_id)
        budget = dict(batch=1, threads=1, cache_mib=0, pretrain_updates=1, passes=1, rounds=1, validate_every=1)
        params = dict(name="학습", source=source, training=budget)
        spec = dict(format=jobs.FORMAT, target_node_id=self.node, inputs={"source":key},
                    kind="train_group" if group else "train_single", params=params)
        if group:
            params.update(methods=group, profile="common")
        else:
            budget.update(pretrain_updates=None, warmup=0, profile="common", mode="frozen" if model else "raw", features=False)
        if model:
            spec["inputs"]["pretrained"], digest = model
            params.update(pretrained={"sha256": digest})
        return dict(spec=spec, local_id=uuid4().hex, job_id=uuid4().hex, attempt_id=uuid4().hex,
                    issuer_node_id=self.node, request_sha256=jobs.request_digest(spec), updated_at=time.time())

    def wait(self, attempt):
        deadline = time.monotonic() + 120
        finished = 0
        while time.monotonic() < deadline:
            record = self.runtime.training.find_cluster(attempt["local_id"])
            if record and record["status"] in ("done", "failed", "cancelled"):
                return record
            if record and "jobs" in record:
                completed = sum(job["status"] in ("done", "failed", "cancelled") for job in record["jobs"])
                if completed > finished:
                    finished = completed
                    deadline = time.monotonic() + 120
            time.sleep(.05)
        self.fail("학습 프로세스 종료 대기 시간 초과")

    def published(self, attempt):
        training_exec.publish(self.runtime, attempt)
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            # 실제 워커처럼 스캔 도중 바뀌어 다시 등록된 파일을 다음 검사에서 읽는다.
            with self.inventory.cond:
                changes = self.inventory.dirty
                self.inventory.dirty = set()
            self.assertTrue(changes, "미게시 결과를 검사할 인벤토리 변경 항목이 없습니다.")
            self.inventory.scan(changes)
            self.assertIsNone(training_exec.publish(self.runtime, attempt))
            state, _, _ = self.inventory.snapshot()
            self.inventory._ack({"seq": state["seq"], "epoch": state["epoch"]}, state["epoch"])
            result = training_exec.publish(self.runtime, attempt)
            if result is not None:
                return result["result"]
        self.fail("학습 결과의 인벤토리 게시 대기 시간 초과")

    def test_preparation_failure_registers_nothing(self):
        a = self.attempt()
        a["transfer_request_id"] = json.dumps({"source": uuid4().hex})
        self.transfer_state = "downloading"
        self.assertEqual(training_exec.prepare(self.runtime, a)["phase"], "input_transfer")
        self.transfer_state = "verified"
        a["spec"]["params"]["source"]["fingerprint"] = "c"*64
        a["request_sha256"] = jobs.request_digest(a["spec"])
        with self.assertRaises(ClusterError) as err:
            training_exec.prepare(self.runtime, a)
        self.assertEqual(err.exception.reason, "source_mismatch")
        a = self.attempt()
        from stage2_web import stage9_jobs
        settings = stage9_jobs._settings
        with patch.object(stage9_jobs, "_settings", side_effect=lambda *v, **kw: dict(settings(*v, **kw), rounds=2)):
            with self.assertRaises(ClusterError) as err:
                training_exec.prepare(self.runtime, a)
        self.assertEqual((err.exception.reason, err.exception.details), ("training_mismatch", {"changed_keys":["rounds"]}))
        with patch.object(training_exec, "_validate_data", side_effect=FileNotFoundError("C:/private/input")):
            with self.assertRaises(ClusterError) as err:
                training_exec.prepare(self.runtime, a)
            self.assertEqual((err.exception.reason, err.exception.details),
                             ("invalid_training", {"error": "FileNotFoundError"}))
        for case in ("width", "grid", "noise"):
            with self.subTest(case=case):
                files = dict(self.fx.files)
                manifest = json.loads(files["manifest.json"])
                if case == "width":
                    manifest["window_s"] = 69
                elif case == "grid":
                    files["protocol.json"] = b'{"gyro_rate_hz": 9, "mag_rate_hz": 1}'
                    manifest["protocol_sha256"] = sha256(files["protocol.json"]).hexdigest()
                else:
                    manifest["profile_sigmas"]["common"]["mag_uT"] = -1
                files["manifest.json"] = json.dumps(manifest).encode()
                a = self.attempt(files=files)
                with self.assertRaises(ClusterError) as err:
                    training_exec.prepare(self.runtime, a)
                self.assertEqual(err.exception.reason, "invalid_training")
                self.assertTrue(err.exception.details["error"])
        self.assertFalse(self.starts)
        self.assertFalse(self.runtime.training.list())
        self.assertFalse(self.runtime.training.list_groups())
        a = self.attempt()
        training_exec.prepare(self.runtime, a)
        self.assertEqual(self.wait(a)["status"], "done")

    def test_training_keeps_budget_until_own_child_exits(self):
        from checks.test_stage1_cluster_e2e import wait_for
        from stage2_web.cluster.resources import ResourceLedger

        manager = self.runtime.training
        ledger = self.fx.store.resources = ResourceLedger(2, 1040)
        reserve = ledger.reserve
        (self.fx.base / "hold-c3").touch()
        for cancel in (False, True):
            with self.subTest(cancel=cancel):
                attempt = self.attempt()
                key = attempt["local_id"]
                attempt["spec"]["params"]["training"].update(threads=2, cache_mib=16)
                attempt["request_sha256"] = jobs.request_digest(attempt["spec"])
                owner = {"kind": "training", "local_id": key}
                directory = manager.folder / key
                release = directory / "release-worker"
                returncodes = []

                @contextmanager
                def observe_release(*args, **kwargs):
                    with reserve(*args, **kwargs):
                        try:
                            yield
                        finally:
                            # Sample the real process immediately before the ledger releases it.
                            active = manager.active
                            returncodes.append(active[1].poll() if active else None)

                def assert_held():
                    status = ledger.status()
                    self.assertEqual(status["holders"], [owner])
                    self.assertEqual((status["cpu_reserved"], status["memory_reserved_mib"]), (2, 1040))

                with patch.object(ledger, "reserve", observe_release), ThreadPoolExecutor(1) as pool:
                    self.assertIsNone(training_exec.prepare(self.runtime, attempt))
                    try:
                        wait_for("학습 워커의 해제 대기", (directory / "stub-start.json").is_file, 45)
                        active_key, process = manager.active
                        self.assertEqual(active_key, key)
                        self.assertIsNone(process.poll())
                        assert_held()

                        def contender():
                            with reserve("evaluation", "next", 1, 512, timeout=45):
                                return process.poll()

                        next_worker = pool.submit(contender)
                        waiting = wait_for("학습 예약 뒤의 평가", lambda: ledger.waiting_for("next"), 10)
                        self.assertEqual(waiting["holders"], [owner])
                        self.assertFalse(next_worker.done())
                        if cancel:
                            terminate = process.terminate

                            def terminate_after_check():
                                self.assertEqual(manager.get(key)["status"], "cancelled")
                                self.assertIsNone(process.poll())
                                assert_held()
                                terminate()

                            with patch.object(process, "terminate", terminate_after_check):
                                manager.cancel(key)
                        else:
                            release.touch()
                        code = next_worker.result(45)
                        self.assertIsNotNone(code)
                        self.assertEqual(returncodes, [code])
                        self.assertEqual(process.poll(), code)
                        if not cancel:
                            self.assertEqual(code, 0)
                        self.assertEqual(self.wait(attempt)["status"], "cancelled" if cancel else "done")
                        self.assertEqual(ledger.status()["holders"], [])
                    finally:
                        release.touch(exist_ok=True)

    def test_input_stays_pinned_in_local_queue_and_through_cancel(self):
        manager = self.runtime.training
        a = self.attempt()
        with patch.object(manager.pool, "submit") as queued:
            training_exec.prepare(self.runtime, a)
            self.assertEqual(queued.call_count, 1)
            self.assertEqual(manager.find_cluster(a["local_id"])["status"], "queued")
            with self.assertRaises(ClusterError) as err:
                self.fx.cache.remove(a["spec"]["inputs"]["source"])
            self.assertEqual(err.exception.reason, "asset_in_use")
            self.assertTrue(manager.cancel_cluster(a["local_id"]))
        self.fx.cache.remove(a["spec"]["inputs"]["source"])
        self.assertFalse(self.starts)

    def test_registration_replay_and_conflict(self):
        manager = self.runtime.training
        a = self.attempt()
        training_exec.prepare(self.runtime, a)
        training_exec.prepare(self.runtime, a)
        record = self.wait(a)
        self.assertEqual(record["status"], "done", record.get("error"))
        self.assertEqual(self.starts, [a["local_id"]])
        self.assertEqual(record["source"]["id"], "asset:"+a["spec"]["inputs"]["source"])
        self.assertEqual(record["cluster"]["origin"], dict(node_id=self.node, local_id=self.fx.local_id))
        conflict = dict(a, attempt_id=uuid4().hex)
        with self.assertRaises(ClusterError) as err:
            training_exec.prepare(self.runtime, conflict)
        self.assertEqual(err.exception.reason, "local_id_mismatch")
        self.assertEqual(len(manager.list()), 1)
        self.assertTrue(self.published(a)["run"]["result_asset_id"])

    def test_group_recovery_reuses_request_and_children(self):
        a = self.attempt(group=["c4","c5"])
        first = self.runtime.training
        # Simulate a stop between the C2 completion and its queued dependents.
        dispatch = first.pool.submit
        def first_child_only(fn, key):
            if first.records[key]["method"] == "c2":
                return dispatch(fn, key)
            return None
        with patch.object(first.pool, "submit", side_effect=first_child_only):
            training_exec.prepare(self.runtime, a)
        children = [j["id"] for j in first.get_group(a["local_id"])["jobs"]]
        deadline = time.monotonic() + 90
        while first.get(children[0])["status"] != "done" and time.monotonic() < deadline:
            time.sleep(.05)
        self.assertEqual([first.get(k)["status"] for k in children], ["done","queued","queued"])
        self.assertEqual(self.starts, children[:1])
        first.close()
        manager = TrainingJobs(self.fx.store, first.output)
        self.addCleanup(manager.close)
        self.runtime.training = manager
        training_exec.prepare(self.runtime, a)
        record = self.wait(a)
        self.assertEqual(record["status"], "done", [c.get("error") for c in record["jobs"]])
        self.assertEqual(len(manager.list_groups()), 1)
        self.assertEqual([c["id"] for c in manager.get_group(a["local_id"])["jobs"]], children)
        self.assertEqual(self.starts, children)

    def test_recovery_withholds_single_and_group_until_original_identity_is_confirmed(self):
        first = self.runtime.training
        group, single = self.attempt(group=["c4","c5"]), self.attempt()
        with patch.object(first.pool, "submit"):
            training_exec.prepare(self.runtime, group)
            training_exec.prepare(self.runtime, single)
        children = [j["id"] for j in first.get_group(group["local_id"])["jobs"]]
        first.close()
        recovered = TrainingJobs(self.fx.store, first.output, start=False)
        self.addCleanup(recovered.close)
        with patch("stage2_web.stage9_jobs.ThreadPoolExecutor.submit") as queued:
            recovered.open_queue(cluster_ids=set())
            recovered.resume_cluster({"0"*32})
            self.assertEqual(queued.call_count, 0)
            self.assertFalse(recovered.training_busy())
            recovered.resume_cluster({group["local_id"]})
            self.assertEqual([args.args[-1] for args in queued.call_args_list], children)
            recovered.resume_cluster({group["local_id"]})
            self.assertEqual(queued.call_count, len(children))
            recovered.resume_cluster({single["local_id"]})
            self.assertEqual(queued.call_args.args[-1], single["local_id"])
        self.assertFalse(self.starts)

    def test_restart_repins_source_and_model_before_dispatch_and_releases_on_rejection(self):
        from stage2_web.cluster.artifacts import asset_manifest

        cache, first = self.fx.cache, self.runtime.training
        single, group = self.attempt(), self.attempt(group=["c4","c5"])
        source = single["spec"]["inputs"]["source"]
        model_bytes = b"leased checkpoint"
        files = {"config.json": b"{}", "pretrain_selected.pt": model_bytes}
        wire = asset_manifest("training_result", "stage9-sensor/1",
                              [dict(path=k, bytes=len(v), sha256=sha256(v).hexdigest()) for k,v in files.items()], {})
        model = sha256(wire).hexdigest()
        for index, entry in enumerate(json.loads(wire)["files"]):
            cache.file_path(model, index).write_bytes(files[entry["path"]])
        cache.publish(model, wire, dict(node_id=self.node, local_id="sensor", run_id="sensor", display_name="sensor"))
        missing = self.attempt()
        def register(attempt, asset):
            spec = attempt["spec"]
            spec["inputs"]["pretrained"] = asset
            spec["params"]["pretrained"] = {"sha256": sha256(model_bytes).hexdigest()}
            spec["params"]["training"]["mode"] = "frozen"
            attempt["request_sha256"] = jobs.request_digest(spec)
            params = dict(spec["params"]["training"], name="센서", source_id="asset:"+source, source_kind="dataset",
                          pretrained="asset:"+asset, pretrained_sha256=spec["params"]["pretrained"]["sha256"])
            cluster = {k: attempt[k] for k in ("attempt_id","job_id","issuer_node_id","request_sha256")}
            first.submit(params, job_id=attempt["local_id"], cluster=cluster, pretrained_asset=asset)
        with patch.object(first.pool, "submit"):
            training_exec.prepare(self.runtime, group)
            register(single, model)
            register(missing, "f"*64)
        first.close()
        cache.start()
        recovered = TrainingJobs(self.fx.store, first.output, start=False)
        self.addCleanup(recovered.close)
        attempts = [dict(a, kind=a["spec"]["kind"]) for a in (single,group,missing)]
        recovered.restore_inputs(cache, attempts)
        def pinned(asset):
            with self.assertRaises(ClusterError) as err:
                cache.remove(asset)
            self.assertEqual((err.exception.reason, err.exception.status), ("asset_in_use", 409))
        with patch("stage2_web.stage9_jobs.ThreadPoolExecutor.submit") as queued:
            recovered.open_queue(cluster_ids=set())
            pinned(source)
            pinned(model)
            recovered.resume_cluster({missing["local_id"]})
            self.assertEqual(recovered.get(missing["local_id"])["status"], "failed")
            self.assertEqual(queued.call_count, 0)
            recovered.resume_cluster({group["local_id"]})
            self.assertEqual(queued.call_count, 3)
            recovered.cancel_cluster(single["local_id"])
            cache.remove(model)
            pinned(source)
            recovered.cancel_cluster(group["local_id"])
            cache.remove(source)
        self.assertFalse(self.starts)

    def test_failure_preserves_independent_result(self):
        (self.fx.base / "fail-c2").touch()
        a = self.attempt(group=["c3","c4","c5"])
        hold = self.fx.base / "hold-c3"
        hold.touch()
        try:
            training_exec.prepare(self.runtime, a)
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                observed = {j["method"]: j for j in self.runtime.training.get_group(a["local_id"])["jobs"]}
                if observed["c3"]["status"] == "running":
                    break
                time.sleep(.05)
            else:
                self.fail("독립 C3 학습 시작 대기 시간 초과")
            self.assertEqual([observed[m]["status"] for m in ("c4", "c5")], ["failed", "failed"])
        finally:
            hold.unlink(missing_ok=True)
        self.assertEqual(self.wait(a)["status"], "failed")
        results = {c["method"]: c for c in self.published(a)["children"]}
        self.assertEqual(set(results), {"c2","c3","c4","c5"})
        self.assertTrue(results["c3"]["result_asset_id"])
        self.assertEqual(results["c3"]["status"], "done")
        for method in ("c4","c5"):
            self.assertEqual(results[method]["error"], "공통 센서 사전학습이 완료되지 않았습니다.")
            self.assertEqual(results[method]["status"], "failed")
            self.assertNotIn(results[method]["local_id"], self.starts)
        self.assertEqual(len(self.starts), 2)

    def sensor(self, source, *, same_run="d"*32, profile="common"):
        """Publish a remote sensor and also leave its original local bytes for the collision control."""
        import torch
        from stage2_web.cluster.artifacts import asset_manifest
        root = self.fx.base / "receiver" / "runs" / "web_stage9" / same_run
        root.mkdir(parents=True, exist_ok=True)
        cfg = dict(dataset=dict(profile=profile, manifest_sha256=source["manifest_sha256"],
                                split_sha256=source["split_sha256"]), training_source=source,
                   pretrain_updates=1, selected_step=1, window_s=80, selected_validation_windows=1)
        model = dict(kind="stage9_pretrained_sensor", config=cfg, selected_step=1, sensor={"w": torch.ones(2)})
        name = "pretrain_selected.pt"
        torch.save(model, root / name)
        (root / "config.json").write_text(json.dumps(cfg), encoding="utf8")
        (root / "web_result.json").write_text('{"name":"sensor"}', encoding="utf8")
        files = {p.name:p.read_bytes() for p in root.iterdir()}
        manifest = asset_manifest("training_result", "stage9-sensor/1",
            [dict(path=k, bytes=len(v), sha256=sha256(v).hexdigest()) for k,v in files.items()], {})
        key = sha256(manifest).hexdigest()
        for idx, entry in enumerate(json.loads(manifest)["files"]):
            self.fx.cache.file_path(key, idx).write_bytes(files[entry["path"]])
        origin = dict(node_id=self.node, local_id=same_run, run_id="web_stage9/"+same_run, display_name="sensor")
        self.fx.cache.publish(key, manifest, origin)
        return key, sha256(files[name]).hexdigest()

    def test_same_run_id_uses_leased_model_bytes_and_origin(self):
        import torch
        from stage2_web.stage9_checkpoints import get_stage9_run, stage9_asset, stage9_catalog
        source_job = self.attempt()
        key = source_job["spec"]["inputs"]["source"]
        with training_source(self.fx.store,"dataset","asset:"+key) as (summary, _, _):
            model = self.sensor(summary)
        rid = "web_stage9/"+"d"*32
        local = get_stage9_run(rid, model[1])
        self.assertEqual(stage9_catalog(), ([local.public()], []))
        with stage9_asset(self.fx.store, *model) as remote:
            self.assertEqual(remote.run.public(), local.public())
            self.assertEqual(remote.run.path, remote.path)
            self.assertEqual(remote.origin, dict(node_id=self.node, run_id=rid, web=True, marker=True, sha256=model[1]))
            self.assertTrue(remote.path.is_relative_to(self.fx.cache.root))
            with self.assertRaises(ClusterError) as err:
                self.fx.cache.remove(model[0])
            self.assertEqual(err.exception.reason,"asset_in_use")
        changed = torch.load(local.path, weights_only=True)
        changed["sensor"] = {"w": torch.zeros(2)}
        torch.save(changed, local.path)
        with self.assertRaises(ValueError):
            get_stage9_run(rid, model[1])
        a = self.attempt(model=model)
        training_exec.prepare(self.runtime, a)
        rec = self.wait(a)
        self.assertEqual(rec["status"], "done", rec.get("error"))
        worker = json.loads((self.runtime.training.folder / a["local_id"] / "worker.json").read_bytes())
        self.assertTrue(Path(worker["pretrained_path"]).is_relative_to(self.fx.cache.root / "objects" / model[0]))
        cfg = json.loads((self.runtime.training.output / a["local_id"] / "config.json").read_bytes())
        self.assertEqual(cfg["pretrained_sha256"], model[1])

    def test_pretrained_identity_and_legacy_proof(self):
        key = self.attempt()["spec"]["inputs"]["source"]
        with training_source(self.fx.store,"dataset","asset:"+key) as (source, _, _):
            original = dict(source)
        legacy = {k:v for k,v in original.items() if k != "asset_id"}
        for source, profile in ((dict(original, asset_id="f"*64), "common"), (dict(legacy, split_sha256="e"*64), "common"),
                                (original, "other")):
            with self.subTest(source=source.get("asset_id"), profile=profile):
                a = self.attempt(model=self.sensor(source, profile=profile))
                with self.assertRaises(ClusterError) as err:
                    training_exec.prepare(self.runtime, a)
                self.assertEqual(err.exception.reason, "pretrained_mismatch")
                self.assertFalse(self.runtime.training.list())
                self.assertFalse(self.starts)
        a = self.attempt(model=self.sensor(legacy))
        training_exec.prepare(self.runtime, a)
        self.assertEqual(self.wait(a)["status"], "done")

    def test_legacy_collection_requires_projected_hashes_and_scientific_fingerprint(self):
        from tempfile import TemporaryDirectory
        from srcs.datasets.metadata import sha256_file
        from checks.stage3_cache_cases import scientific_files
        deps, members = {}, []
        for i, split in enumerate(("TRAIN", "VALID", "TEST"), 1):
            local = f"{i:032x}"
            _, files = scientific_files(self.fx.sender, local, str(i), 10+i)
            if split != "TEST":
                key, manifest, origin = self.fx.stage(files, local_id=local)
                self.fx.cache.publish(key, manifest, origin)
                deps[local] = key
            members.append(dict(id=local, split=split, window_s=80, windows=[dict(id=0,start_s=0,end_s=80)],
                                manifest_sha256=sha256(files["manifest.json"]).hexdigest(),
                                protocol_sha256=sha256(files["protocol.json"]).hexdigest(),
                                split_sha256=sha256(files["split_lock.json"]).hexdigest()))
        cid = uuid4().hex
        doc = dict(schema="scenario-collection-v1", id=cid, preview_token="v1", version=1, name="A", members=members)
        key, manifest, origin = self.fx.stage({"manifest.json":json.dumps(doc).encode()}, deps=deps, local_id=cid)
        self.fx.cache.publish(key, manifest, origin)
        with TemporaryDirectory(dir=self.fx.base) as tmp, training_source(
                self.fx.store,"collection","asset:"+key,stage=Path(tmp)) as (summary, root, _):
            source = dict(summary, manifest_sha256=sha256_file(root/"manifest.json"),
                          split_sha256=sha256_file(root/"split_lock.json"))
        source.pop("asset_id")
        for change in ({"fingerprint":"1"*64}, {"manifest_sha256":"2"*64}, {"split_sha256":"3"*64}, {}):
            a = self.attempt(model=self.sensor(dict(source, **change)))
            spec = a["spec"]
            spec["inputs"]["source"] = key
            spec["params"]["source"].update(kind="collection", origin_local_id=cid, fingerprint=source["fingerprint"],
                                             manifest_sha256=None, split_sha256=None)
            a["request_sha256"] = jobs.request_digest(spec)
            if change:
                with self.assertRaises(ClusterError) as err:
                    training_exec.prepare(self.runtime, a)
                self.assertEqual(err.exception.reason,"pretrained_mismatch")
                self.assertFalse(self.runtime.training.list())
                self.assertFalse(self.starts)
            else:
                training_exec.prepare(self.runtime, a)
                rec = self.wait(a)
                self.assertEqual(rec["status"], "done", rec.get("error"))
