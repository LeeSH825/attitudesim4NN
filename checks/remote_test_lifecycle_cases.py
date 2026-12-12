"""선정된 원격 모델의 TEST 취소, 실패, 재시작을 확인한다."""

from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from checks.compare_options_fixture import PROFILE, _dataset
from checks.stage5_executor_cases import TrainingExecutorCases
from checks.test_stage1_cluster_e2e import wait_for
from srcs.datasets.metadata import sha256_file, write_json
from stage2_web.cluster import artifacts, jobs, training_exec
from stage2_web.cluster.errors import ClusterError
from stage2_web.stage9_jobs import TrainingJobs


class RemoteTestLifecycle(unittest.TestCase):
    def setUp(self):
        self.real_popen = subprocess.Popen
        self.fx = TrainingExecutorCases()
        self.addCleanup(self.fx.doCleanups)
        self.fx.setUp()
        self.runtime = self.fx.runtime
        self.manager = self.runtime.training
        self.cache = self.fx.fx.cache
        self.root = self.fx.fx.base / "partition"
        _dataset(self.root, 70, ["TRAIN", "VAL", "TEST"], rotating=True)
        manifest = json.loads((self.root / "manifest.json").read_bytes())
        manifest["sensor_profiles"] = dict(gyro=[PROFILE], mag=[PROFILE])
        write_json(self.root / "manifest.json", manifest)
        files = {p.relative_to(self.root).as_posix(): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        self.train_files = {p: data for p, data in files.items() if not p.startswith("windows/0002/")}
        self.train_files["orbit_export/provenance.json"] = artifacts.provenance_bytes(
            self.root, manifest, json.loads(files["split_lock.json"]), "workbench")
        test_files = {p: data for p, data in files.items() if "/" not in p or p.startswith("windows/0002/")}
        descriptor = artifacts.asset_manifest("test_windows", "orbit-studio-test-windows-dataset/1", [
            dict(path=p, bytes=len(data), sha256=sha256(data).hexdigest()) for p, data in test_files.items()])
        self.test_id = sha256(descriptor).hexdigest()
        for n, row in enumerate(json.loads(descriptor)["files"]):
            self.cache.file_path(self.test_id, n, "test_windows").write_bytes(test_files[row["path"]])
        self.cache.publish(self.test_id, descriptor, dict(node_id=self.fx.node, local_id=self.fx.fx.local_id))

    def attempt(self, group=None):
        attempt = self.fx.attempt(group=group, files=self.train_files)
        spec = attempt["spec"]
        if group:
            spec["params"]["profile"] = PROFILE
        else:
            spec["params"]["training"]["profile"] = PROFILE
        spec["inputs"]["test_windows"] = self.test_id
        attempt["request_sha256"] = jobs.request_digest(spec)
        return attempt

    def assert_pinned(self, attempt):
        for asset in attempt["spec"]["inputs"].values():
            with self.assertRaises(ClusterError) as caught:
                self.cache.remove(asset)
            self.assertEqual(caught.exception.reason, "asset_in_use")

    def test_maximum_group_publishes_both_evaluations(self):
        from srcs.training.options import initial_state_record

        attempt = self.attempt(["c2", "c5"])
        attempt["spec"]["params"]["training"]["evaluate_valid"] = True
        x = 1.2345678901234567e-12
        initial = dict(attitude_std_deg=[x]*3, bias_rad_s=[-x]*3, bias_std_rad_s=x, qb_rad2_s3=x)
        children = []
        for index, method in enumerate(["c2", *(["c5"] * 32)]):
            sensor = method == "c2"
            request = dict(mode="sensor" if sensor else "frozen", start="reference_first", initial_state=initial,
                           gyro_nn="legacy_uncapped")
            outcome = dict(checkpoint_sha256="e"*64, best_rms_deg=x, best_round=9999, selected_step=9999, rounds=10000,
                           gyro_dt_input="normalized", gyro_nominal_hz=10, mag_rate_hz=1, gyro_cnn_scale_deg_s=[x]*3,
                           attitude_scale_deg=x, scale_usage=dict(gyro_cnn_scale_deg_s="사용",
                           attitude_scale_deg="이 모델에는 쓰이지 않음" if sensor else "사용"),
                           start="reference_first", **initial_state_record("reference_first", initial, uses_covariance=sensor))
            diagnostic = "센서 자료 대조 실패 " * 14
            children.append(dict(id=f"{index:032x}", status="done", depends_on=None if sensor else "0"*32,
                            dependency_only=sensor, method=method, cluster={"test_windows": self.test_id}, request=request,
                            result=outcome, evaluation=dict(state="failed", error=diagnostic),
                            test_evaluation=dict(state="failed", split="TEST", error=diagnostic)))
        group = dict(id=attempt["local_id"], status="done", jobs=children)
        asset = dict(availability="confirmed", status="done", asset={"asset_id": "a"*64})
        with patch.object(self.manager, "find_cluster", return_value=group), patch.object(
                self.runtime.inventory, "lookup_item", return_value=asset):
            result = training_exec.publish(self.runtime, attempt)["result"]
        packet = dict(seq=3, state="succeeded", result=result)
        jobs._event_payload(packet, "train_group", evaluate_valid=True, evaluate_test=True)
        fields = [row[k]["error"] for row in result["children"] for k in ("evaluation", "test")]
        self.assertTrue(all(fields))
        self.assertEqual(len(fields), 66)
        self.assertLessEqual(len(jobs.canonical_bytes(result)), jobs.MAX_TRAINING_RESULT_BYTES)

    def test_failed_worker_and_group_cancel_keep_the_model(self):
        for cancel in (False, True):
            with self.subTest(cancel=cancel):
                attempt = self.attempt(["c2", "c3"] if cancel else None)
                owner = attempt["local_id"]
                started, release = Event(), Event()

                class Held:
                    def wait(self):
                        started.set()
                        if not release.wait(60):
                            raise TimeoutError
                        return 1

                    def poll(self):
                        return 1 if release.is_set() else None

                @contextmanager
                def hold(command, **kwargs):
                    self.assertEqual(command[3], "stage2_web.test_evaluation_worker")
                    self.assertEqual(kwargs["env"].get("OMP_NUM_THREADS"), os.environ.get("OMP_NUM_THREADS"))
                    write_json(Path(command[-1]) / "test_evaluation_progress.json", dict(done=1, total=1))
                    yield Held(), release.set

                with patch("stage2_web.evaluation_process.evaluation_process", hold):
                    training_exec.prepare(self.runtime, attempt)
                    try:
                        self.assertTrue(started.wait(90))
                        state = self.manager.find_cluster(owner)
                        active = state["jobs"][0] if cancel else state
                        key = active["id"]
                        self.assertEqual((active["status"], active["test_evaluation"]["state"]), ("running", "running"))
                        self.assertEqual(training_exec._numbers(active)["test_done"], 1)
                        self.assertIn(key, self.manager.dispatching)
                        self.assert_pinned(attempt)
                        if cancel:
                            self.manager.cancel_group(owner)
                    finally:
                        release.set()
                    wait_for("평가 프로세스 정리", lambda: self.manager.settled(owner), 30)
                result = self.fx.published(attempt)
                run = result["children"][0] if cancel else result["run"]
                self.assertEqual((run["status"], run["test"]["state"]), ("done", "skipped" if cancel else "failed"))
                self.assertRegex(run["result_asset_id"], r"^[a-f0-9]{64}$")
                self.assertIsNone(run["test"]["asset_id"])
                self.assertEqual(run["test"]["node_id"], result["node_id"])
                if cancel:
                    self.assertTrue(result["cancelled_during_test_evaluation"])
                    self.assertEqual(result["children"][1]["status"], "cancelled")
                self.assertNotIn(owner, self.manager.input_leases)

    def test_restart_opens_again_and_releases_leases_after_completion(self):
        attempt = self.attempt()
        key = attempt["local_id"]
        directory = self.manager.folder / key
        output = self.manager.output / key
        journal = self.runtime.store.folder / "test-evaluations/openings.jsonl"
        starts = []

        def first(command, **kwargs):
            if command[3] == "stage2_web.test_evaluation_worker":
                command = [*command[:3], "checks.remote_test_lifecycle_cases", command[-1]]
            else:
                starts.append(command[3])
            return self.real_popen(command, **kwargs)

        with patch("subprocess.Popen", first):
            training_exec.prepare(self.runtime, attempt)
            wait_for("첫 TEST 개봉", lambda: (directory / "after-opening").is_file() or
                     self.manager.get(key)["status"] in ("done", "failed"), 120)
            self.assertTrue((directory / "after-opening").is_file(), self.manager.get(key))
            first_open = journal.read_bytes()
            self.assertEqual(len(first_open.splitlines()), 1)
            first_result = journal.parent / json.loads(first_open)["id"] / "result.json"
            first_state = first_result.read_bytes()
            self.assert_pinned(attempt)
            self.manager.close()
        self.assertEqual(starts, ["stage2_web.stage9_worker"])
        self.assertEqual(self.manager.get(key)["status"], "running")
        self.cache.start()
        recovered = TrainingJobs(self.runtime.store, self.manager.output, start=False)
        self.addCleanup(recovered.close)
        recovered.reconcile()
        recovered.restore_inputs(self.cache, [dict(attempt, kind="train_single")])
        self.assert_pinned(attempt)
        self.assertEqual(recovered.get(key)["test_evaluation"], dict(state="queued", split="TEST", done=0, total=1))
        with patch("subprocess.Popen", self.real_popen), patch.object(recovered, "_train") as retrain:
            recovered.open_queue(cluster_ids=set())
            self.assertIn(key, recovered.withheld)
            recovered.resume_cluster({key})
            wait_for("복구한 TEST 완료", lambda: recovered.settled(key) and recovered.get(key)["status"] == "done", 120)
            retrain.assert_not_called()
        summary = recovered.get(key)["test_evaluation"]
        self.assertEqual(summary["state"], "complete", summary)
        self.assertEqual(summary["checkpoint_sha256"], sha256_file(output / "best.pt"))
        identity = journal.parent / summary["id"] / "identity" / artifacts.TEST_WINDOWS_MANIFEST
        self.assertEqual(sha256_file(identity), attempt["spec"]["inputs"]["test_windows"])
        self.assertNotIn(key, recovered.input_leases)
        self.assertEqual(first_result.read_bytes(), first_state)
        full = journal.read_bytes()
        self.assertTrue(full.startswith(first_open))
        self.assertEqual([json.loads(line)["id"] for line in full.splitlines()], [json.loads(first_open)["id"], summary["id"]])

    def test_unselected_model_never_opens_test(self):
        from stage2_web.test_evaluation_worker import evaluate_job, main
        attempt = self.attempt()
        key = attempt["local_id"]
        with patch.object(self.manager.pool, "submit"):
            training_exec.prepare(self.runtime, attempt)
        directory = self.manager.folder / key
        out = self.manager.output / key
        out.mkdir(parents=True)
        write_json(out / "config.json", dict(rounds=2))
        (out / "validation.jsonl").write_text('{"round":1,"eligible":true,"mean_rms_deg":1}\n', encoding="utf8")
        (out / "best.pt").write_bytes(b"incomplete")
        journal = self.runtime.store.folder / "test-evaluations"
        write_json(directory / "test_evaluation.json", dict(run=str(out), key=key,
                   checkpoint_sha256=sha256_file(out / "best.pt"), source=attempt["spec"]["params"]["source"],
                   source_root=None, output=str(journal), node_id=self.fx.node, dataset=str(self.root)))
        self.assertEqual(main(directory), 1)
        readable = SimpleNamespace(path=out / "best.pt", best_round=1)
        with patch("stage2_web.stage9_checkpoints.inspect_checkpoint", return_value=readable) as inspect, patch(
                "stage2_web.heldout_evaluation.cached_source") as windows:
            with self.assertRaisesRegex(ValueError, "마지막 VALID"):
                evaluate_job(directory)
            inspect.assert_called_once_with(out, identifier="web_stage9/" + key, web=True,
                                            expected_sha256=sha256_file(out / "best.pt"))
            windows.assert_not_called()
        self.assertFalse((journal / "openings.jsonl").exists())
        self.assertFalse((out / "test-evaluation.json").exists())


if __name__ == "__main__":
    from time import sleep
    from stage2_web import heldout_evaluation, test_evaluation_worker
    from stage2_web.evaluation_process import watch_owner

    watch_owner()
    job = Path(sys.argv[1])

    def after_open(*args):
        (job / "after-opening").touch()
        sleep(180)
        raise TimeoutError

    heldout_evaluation._test_data = after_open
    raise SystemExit(test_evaluation_worker.main(job))
