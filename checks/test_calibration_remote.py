"""학습 옵션의 사양 정규형, 구형 노드 호환성과 워커 전달을 확인한다."""

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from srcs.training.options import option_fields
from stage2_web.cluster import jobs, training_exec, training_spec
from stage2_web.cluster.errors import ClusterError


PROJECT = Path(__file__).resolve().parents[1]
FIXTURES = PROJECT / "checks/fixtures/stage5_jobs.json"
OPTS = dict(seed=12, gyro_nn="affine_cnn", mag_nn="direction")
DEFAULTS = dict(seed=11, gyro_nn="legacy", mag_nn="legacy")


class RemoteOptions(unittest.TestCase):
    def test_wire_and_digest(self):
        for row in json.loads(FIXTURES.read_bytes()):
            spec = row["spec"]
            self.assertEqual(jobs.request_digest(jobs.validate_spec(spec)), row["request_sha256"])
            options = deepcopy(spec)
            cfg = options["params"]["training"]
            if options["kind"] == "train_single":
                cfg.update(mode="joint", pretrain_updates=1)
            cfg.update(OPTS)
            self.assertEqual(jobs.validate_spec(options), options)
            for edits in (DEFAULTS, {"seed": True}, {"seed": -1}, {"seed": 2**31}, {"gyro_nn": ["affine"]},
                          {"mag_nn": "unknown"}, {"seed": [12]}):
                invalid = deepcopy(options)
                invalid["params"]["training"].update(edits)
                with self.subTest(kind=options["kind"], edits=edits), self.assertRaises(ClusterError):
                    jobs.validate_spec(invalid)
            cfg.update(gyro_nn="affine")
            if options["kind"] == "train_single":
                cfg.update(features=True)
            with self.assertRaises(ClusterError):
                jobs.validate_spec(options)
            if spec["kind"] == "train_single":
                spec["params"]["training"].update(gyro_nn="affine")
                with self.assertRaises(ClusterError):
                    jobs.validate_spec(spec)

    def test_snapshot(self):
        for row in json.loads(FIXTURES.read_bytes()):
            spec = row["spec"]
            pinned = spec["params"]
            source = pinned["source"]
            info = dict(fingerprint=source["fingerprint"], profiles=["MTI2_COMMON_SPEC"], window_s=80,
                        train_windows=1, validation_windows=1)
            if source["kind"] == "dataset":
                info.update(manifest_sha256=source["manifest_sha256"], split_sha256=source["split_sha256"])
            alias = dict(origin_node_id=source["origin_node_id"], local_id=source["origin_local_id"],
                         kind=source["kind"], usable_for_training=True, summary=info, display_name="학습 자료")
            asset = dict(asset_id=spec["inputs"]["source"], kind=source["kind"], usable_for_training=True,
                         aliases=[alias])
            runtime = SimpleNamespace(agent=SimpleNamespace(relay=lambda _: dict(assets=[asset], next_cursor=None)))
            params = {**pinned["training"], "source": dict(kind=source["kind"], asset_id=asset["asset_id"]),
                      "name": pinned["name"]}
            if "methods" in pinned:
                params.update(methods=pinned["methods"], profile=pinned["profile"])
            body = dict(kind=spec["kind"], target_node_id=spec["target_node_id"], params=params)
            self.assertEqual(training_spec.snapshot(runtime, body), spec)
            params.update(DEFAULTS)
            self.assertEqual(training_spec.snapshot(runtime, body), spec)
            if spec["kind"] == "train_single":
                params.update(mode="joint", pretrain_updates=1)
            params.update(OPTS)
            frozen = training_spec.snapshot(runtime, body)
            self.assertEqual(option_fields(frozen["params"]["training"]), OPTS)
            params["seed"] = [12, 13]
            with self.assertRaises((ValueError, ClusterError)):
                training_spec.snapshot(runtime, body)

    def test_older_target(self):
        base = PROJECT / ".tmp/base-6f1b968"
        if not (base / "stage2_web/cluster/training_spec.py").is_file():
            self.skipTest("기준 커밋의 사본이 필요합니다.")
        script = """
import json, sys
from pathlib import Path
from stage2_web.cluster import jobs, training_exec
from stage2_web.cluster.errors import ClusterError
assert Path(jobs.__file__).resolve().is_relative_to(Path.cwd())
for row in json.load(sys.stdin):
    spec = row["spec"]
    assert jobs.request_digest(jobs.validate_spec(spec)) == row["request_sha256"]
    spec["params"]["training"]["seed"] = 12
    try:
        jobs.validate_spec(spec)
    except ClusterError as exc:
        assert exc.reason == "invalid_request"
    else:
        raise AssertionError("old relay accepted an unknown option")
    try:
        training_exec.prepare(None, {"spec": spec, "request_sha256": jobs.request_digest(spec)})
    except ClusterError as exc:
        assert exc.reason == "unsupported_spec"
    else:
        raise AssertionError("old executor accepted an unknown option")
"""
        proc = subprocess.run([sys.executable, "-B", "-c", script], cwd=base,
                              env={**os.environ, "PYTHONPATH": "", "PYTHONUTF8": "1"},
                              input=FIXTURES.read_bytes(), capture_output=True)
        self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", errors="replace"))


class RemoteWorkers(unittest.TestCase):
    def setUp(self):
        from checks.stage5_executor_cases import TrainingExecutorCases
        self.real_popen = subprocess.Popen
        self.harness = TrainingExecutorCases()
        self.addCleanup(self.harness.doCleanups)
        self.harness.setUp()

    def run_attempt(self, attempt):
        attempt["request_sha256"] = jobs.request_digest(attempt["spec"])
        self.assertIsNone(training_exec.prepare(self.harness.runtime, attempt))
        record = self.harness.wait(attempt)
        self.assertEqual(record["status"], "done", record.get("error") or record.get("jobs"))
        return record

    def worker_options(self, key):
        path = self.harness.runtime.training.folder / key / "worker.json"
        return option_fields(json.loads(path.read_bytes())["request"])

    def test_real_sensor_worker(self):
        attempt = self.harness.attempt()
        cfg = attempt["spec"]["params"]["training"]
        for key in training_spec.SCHEDULE:
            del cfg[key]
        cfg.update(mode="sensor", pretrain_updates=1, **OPTS)
        with patch("stage2_web.stage9_jobs.subprocess.Popen", self.real_popen):
            record = self.run_attempt(attempt)
        key = record["id"]
        self.assertEqual(self.worker_options(key), OPTS)
        path = self.harness.runtime.training.output / key / "config.json"
        self.assertEqual(option_fields(json.loads(path.read_bytes())), OPTS)

    def test_group_worker_requests(self):
        attempt = self.harness.attempt(group=["c3", "c4"])
        attempt["spec"]["params"]["training"].update(OPTS)
        record = self.run_attempt(attempt)
        self.assertEqual([child["method"] for child in record["jobs"]], ["c2", "c3", "c4"])
        for child in record["jobs"]:
            expected = {"seed": OPTS["seed"]} if child["method"] == "c3" else OPTS
            self.assertEqual(self.worker_options(child["id"]), expected)

    def test_leased_pretrained_options_mismatch(self):
        from stage2_web.stage9_sources import training_source
        source = self.harness.attempt()["spec"]["inputs"]["source"]
        with training_source(self.harness.fx.store, "dataset", "asset:" + source) as (summary, _, _):
            model = self.harness.sensor(summary)
        alias = dict(kind="dataset", usable_for_training=True, display_name="학습 자료", summary=summary,
                     origin_node_id=self.harness.node, local_id=self.harness.fx.local_id)
        assets = [dict(kind="dataset", asset_id=source, usable_for_training=True, aliases=[alias]),
                  dict(kind="training_result", schema="stage9-sensor/1", asset_id=model[0],
                       aliases=[dict(usable_for_training=True, summary=dict(profile="common", sha256=model[1],
                                                                            input_asset_id=source))])]
        issuer = SimpleNamespace(agent=SimpleNamespace(relay=lambda _: dict(assets=assets, next_cursor=None)))
        for options in ({"gyro_nn": "affine"}, {"mag_nn": "direction"}):
            attempt = self.harness.attempt(model=model)
            cfg = attempt["spec"]["params"]["training"]
            params = dict(cfg, **options, name="센서 재사용", source=dict(kind="dataset", asset_id=source),
                          pretrained=dict(asset_id=model[0], sha256=model[1]))
            attempt["spec"] = training_spec.snapshot(issuer, dict(kind="train_single",
                                                       target_node_id=self.harness.node, params=params))
            self.assertEqual(option_fields(attempt["spec"]["params"]["training"]), options)
            attempt["request_sha256"] = jobs.request_digest(attempt["spec"])
            with self.assertRaises(ClusterError) as caught:
                training_exec.prepare(self.harness.runtime, attempt)
            self.assertEqual(caught.exception.reason, "pretrained_mismatch")
        self.assertFalse(self.harness.starts)
        attempt = self.harness.attempt(model=model)
        attempt["spec"]["params"]["training"].update(seed=12)
        self.run_attempt(attempt)


if __name__ == "__main__":
    unittest.main()
