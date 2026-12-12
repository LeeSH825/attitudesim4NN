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

from checks.stage0_runtime import BASE_COPIES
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
            self.assertEqual(jobs.validate_spec(options), options)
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
                        train_windows=1, validation_windows=1, test_windows=1)
            if source["kind"] == "dataset":
                info.update(manifest_sha256=source["manifest_sha256"], split_sha256=source["split_sha256"])
            alias = dict(origin_node_id=source["origin_node_id"], local_id=source["origin_local_id"],
                         kind=source["kind"], usable_for_training=True, summary=info, display_name="학습 자료")
            asset = dict(asset_id=spec["inputs"]["source"], kind=source["kind"], usable_for_training=True,
                         aliases=[alias])
            windows = dict(kind="test_windows", asset_id="1"*64, aliases=[dict(
                alias, kind="test_windows", summary={"source_asset_id": asset["asset_id"]})])
            runtime = SimpleNamespace(agent=SimpleNamespace(relay=lambda _: dict(assets=[asset, windows], next_cursor=None)))
            params = {**pinned["training"], "source": dict(kind=source["kind"], asset_id=asset["asset_id"]),
                      "name": pinned["name"]}
            if "methods" in pinned:
                params.update(methods=pinned["methods"], profile=pinned["profile"])
            body = dict(kind=spec["kind"], target_node_id=spec["target_node_id"], params=params)
            with self.assertRaisesRegex(ValueError, "초기화 방식"):
                training_spec.snapshot(runtime, body)
            params["start"] = "raw60"
            spec = deepcopy(spec)
            spec["inputs"]["test_windows"] = windows["asset_id"]
            # 자이로 방식을 적지 않은 새 요청: 보정 NN을 쓰면 brossard, 원시 센서 학습은 기존 legacy로 기록된다.
            omitted = "legacy" if pinned["training"].get("mode") == "raw" else "brossard"
            spec["params"]["training"].update(start="raw60", gyro_nn=omitted)
            spec["params"]["source"].update(gyro_nominal_hz=10, mag_rate_hz=1)
            self.assertEqual(training_spec.snapshot(runtime, body), spec)
            defaults = {"injection": "film"} if spec["kind"] == "train_single" else {
                "filter_variants": [{"injection": "film"}]}
            self.assertEqual(training_spec.snapshot(runtime, dict(body, params=dict(params, **defaults))), spec)
            params.update(DEFAULTS)
            spec["params"]["training"]["gyro_nn"] = DEFAULTS["gyro_nn"]
            self.assertEqual(training_spec.snapshot(runtime, body), spec)
            if spec["kind"] == "train_single":
                params.update(mode="joint", pretrain_updates=1)
            params.update(OPTS)
            frozen = training_spec.snapshot(runtime, body)
            self.assertEqual(option_fields(frozen["params"]["training"]), OPTS)
            params["seed"] = [12, 13]
            with self.assertRaises((ValueError, ClusterError)):
                training_spec.snapshot(runtime, body)
            params.pop("seed")
            if spec["kind"] == "train_single":
                params.update(features=True, feature_sources=["physical", "hidden"], feature_norm="legacy")
                cfg = training_spec.snapshot(runtime, body)["params"]["training"]
                self.assertEqual(cfg["feature_sources"], ["hidden", "physical"])
                self.assertNotIn("feature_norm", cfg)
                params["injection"] = "film"
                self.assertEqual(training_spec.snapshot(runtime, body)["params"]["training"], cfg)
                for injection in ("shift", "gain_scale", "attention"):
                    params["injection"] = injection
                    frozen = training_spec.snapshot(runtime, body)
                    self.assertEqual(frozen["params"]["training"], dict(cfg, injection=injection))
                params.pop("injection")
            else:
                params["filter_variants"] = [{"feature_sources": ["hidden"]}, {"feature_sources": ["physical", "hidden"]}]
                cfg = training_spec.snapshot(runtime, body)["params"]["training"]
                self.assertEqual(cfg["filter_variants"], [{}, {"feature_sources": ["hidden", "physical"]}])
                params["filter_variants"] = [{"injection": "film"},
                                             {"feature_sources": ["physical", "hidden"], "injection": "gain_scale"}]
                cfg = training_spec.snapshot(runtime, body)["params"]["training"]
                self.assertEqual(cfg["filter_variants"], [{}, {"feature_sources": ["hidden", "physical"],
                                                               "injection": "gain_scale"}])
                params["filter_variants"] = [{"feature_sources": ["hidden"], "feature_norm": "legacy"}]
                self.assertNotIn("filter_variants", training_spec.snapshot(runtime, body)["params"]["training"])
            roll = {"feature_control": "batch_roll"}
            if spec["kind"] == "train_single":
                params.update(roll)
            else:
                params.update(filter_variants=[{}, roll])
            params.update(batch=4)
            for train_count, valid_count in ((5, 4), (4, 1), (4, 5)):
                info.update(train_windows=train_count, validation_windows=valid_count)
                with self.subTest(kind=spec["kind"], train=train_count, valid=valid_count), self.assertRaisesRegex(
                        ValueError, "batch_roll"):
                    training_spec.snapshot(runtime, body)
            info.update(train_windows=4, validation_windows=4)
            accepted = training_spec.snapshot(runtime, body)["params"]["training"]
            if spec["kind"] == "train_single":
                self.assertEqual(accepted["feature_control"], "batch_roll")
            else:
                self.assertEqual(accepted["filter_variants"], [{}, roll])

    def test_filter_options_wire(self):
        single, group = [row["spec"] for row in json.loads(FIXTURES.read_bytes())]
        single["params"]["training"].update(features=True, mode="joint", pretrain_updates=1, batch=2)
        group["params"]["training"]["batch"] = 2
        variants = [{}, {"feature_sources": ["hidden", "physical"], "feature_control": "batch_roll"},
                    {"feature_sources": ["oracle_vector"], "feature_norm": "spread"}]
        for injection in ("shift", "gain_scale", "attention"):
            variant = {"injection": injection}
            for spec, edits in ((single, variant), (group, {"filter_variants": [{}, variant]})):
                valid = deepcopy(spec)
                valid["params"]["training"].update(edits)
                with self.subTest(injection=injection, kind=spec["kind"]):
                    self.assertEqual(jobs.validate_spec(valid), valid)
        for spec, edits in ((single, variants[1]), (group, {"filter_variants": variants})):
            valid = deepcopy(spec)
            valid["params"]["training"].update(edits)
            self.assertEqual(jobs.validate_spec(valid), valid)
        malformed = [{"feature_sources": ["hidden"]}, {"feature_control": "none"}, {"feature_norm": "legacy"},
                     {"feature_sources": []}, {"feature_sources": ["physical", "hidden"]},
                     {"feature_sources": ["window", "window"]}, {"feature_sources": [["window"]]},
                     {"feature_control": ["batch_roll"]}, {"feature_norm": "other"},
                     {"injection": "film"}, {"injection": "unknown"}, {"injection": ["shift"]}]
        bad_single = [*malformed, {"filter_variants": variants}, {"features": False, **variants[1]},
                      {"batch": 1, "feature_control": "batch_roll"}]
        bad_group = [{"filter_variants": [v]} for v in malformed]
        bad_group += [{"filter_variants": v} for v in ([{}], [], [variants[1], variants[1]], [{"seed": 12}])]
        bad_single.append({"features": False, "injection": "attention"})
        bad_group += [variants[1], {"batch": 1, "filter_variants": variants}, {"injection": "shift"},
                      {"filter_variants": [{}, {"injection": "film"}]}]
        for spec, bad_edits in ((single, bad_single), (group, bad_group)):
            for edits in bad_edits:
                bad = deepcopy(spec)
                bad["params"]["training"].update(edits)
                with self.subTest(kind=spec["kind"], edits=edits), self.assertRaises(ClusterError):
                    jobs.validate_spec(bad)
        group["params"].update(methods=["c4"])
        for options in (variants, [{"injection": "attention"}]):
            group["params"]["training"]["filter_variants"] = options
            with self.subTest(variants=options), self.assertRaises(ClusterError):
                jobs.validate_spec(group)

    def test_older_target(self):
        script = """
import json, sys
from pathlib import Path
from stage2_web.cluster import jobs, training_exec
from stage2_web.cluster.errors import ClusterError
assert Path(jobs.__file__).resolve().is_relative_to(Path.cwd())
for probe in json.load(sys.stdin):
    spec = probe["spec"]
    if probe["accepted"]:
        assert jobs.request_digest(jobs.validate_spec(spec)) == probe["digest"]
        continue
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
        for commit in ("6f1b968", "0373150", "ee8906c"):
            base = BASE_COPIES / f"base-{commit}"
            if not (base / "stage2_web/cluster/training_spec.py").is_file():
                self.skipTest(f"{commit} 기준 커밋의 사본이 필요합니다.")
            probes = []
            for row in json.loads(FIXTURES.read_bytes()):
                spec = row["spec"]
                probes.append(dict(spec=spec, accepted=True, digest=row["request_sha256"]))
                sensor = deepcopy(spec)
                sensor["params"]["training"]["seed"] = 12
                probes.append(dict(spec=sensor, accepted=commit != "6f1b968", digest=jobs.request_digest(sensor)))
                filters = deepcopy(spec)
                cfg = filters["params"]["training"]
                if spec["kind"] == "train_single":
                    cfg.update(features=True, mode="joint", pretrain_updates=1, feature_sources=["physical"])
                else:
                    cfg.update(filter_variants=[{}, {"feature_sources": ["physical"]}])
                jobs.validate_spec(filters)
                probes.append(dict(spec=filters, accepted=commit == "ee8906c", digest=jobs.request_digest(filters)))
                if commit == "ee8906c":
                    for injection in ("shift", "gain_scale", "attention"):
                        injected = deepcopy(filters)
                        cfg = injected["params"]["training"]
                        if spec["kind"] == "train_single":
                            cfg["injection"] = injection
                        else:
                            cfg["filter_variants"] = [{}, {"injection": injection}]
                        jobs.validate_spec(injected)
                        probes.append(dict(spec=injected, accepted=False))
                affine = deepcopy(filters)
                cfg = affine["params"]["training"]
                cfg.pop("feature_sources" if spec["kind"] == "train_single" else "filter_variants")
                cfg["gyro_nn"] = "affine"
                jobs.validate_spec(affine)
                probes.append(dict(spec=affine, accepted=commit == "ee8906c", digest=jobs.request_digest(affine)))
            proc = subprocess.run([sys.executable, "-B", "-c", script], cwd=base,
                                  env={**os.environ, "PYTHONPATH": "", "PYTHONUTF8": "1"},
                                  input=json.dumps(probes).encode(), capture_output=True)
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
        return option_fields(json.loads(path.read_bytes())["request"], keep_start=True)

    def test_real_sensor_worker(self):
        attempt = self.harness.attempt()
        cfg = attempt["spec"]["params"]["training"]
        for key in training_spec.SCHEDULE:
            del cfg[key]
        options = dict(OPTS, gyro_nn="legacy_uncapped")
        cfg.update(mode="sensor", pretrain_updates=1, start="raw60", **options)
        with patch("stage2_web.stage9_jobs.subprocess.Popen", self.real_popen):
            record = self.run_attempt(attempt)
        key = record["id"]
        expected = dict(options, start="raw60")
        self.assertEqual(self.worker_options(key), expected)
        path = self.harness.runtime.training.output / key / "config.json"
        self.assertEqual(option_fields(json.loads(path.read_bytes()), keep_start=True), expected)
        self.assertEqual(record["result"]["start"], "raw60")

    def test_group_worker_requests(self):
        attempt = self.harness.attempt(group=["c3", "c4", "c5", "c7"])
        variants = [{}, {"injection": "shift"}, {"injection": "gain_scale"},
                    {"feature_sources": ["oracle_vector"], "feature_norm": "spread", "injection": "attention"}]
        options = dict(OPTS, gyro_nn="legacy_uncapped", start="calibrated60")
        attempt["spec"]["params"]["training"].update(filter_variants=variants, **options)
        record = self.run_attempt(attempt)
        children = record["jobs"]
        expected_methods = ["c2", "c3", "c4"] + ["c5"] * len(variants) + ["c7"] * len(variants)
        self.assertEqual([child["method"] for child in children], expected_methods)
        self.assertEqual(record["filter_variants"], variants)
        parent = children[0]
        checkpoint = self.harness.runtime.training.output / parent["id"] / "pretrain_selected.pt"
        for child, variant in zip(children, [{}, {}, {}, *variants, *variants], strict=True):
            worker = json.loads((self.harness.runtime.training.folder / child["id"] / "worker.json").read_bytes())
            request = worker["request"]
            expected = dict(options, **variant)
            if child["method"] not in ("c2", "c4", "c5"):
                expected["start"] = "raw60"
            if child["method"] == "c3":
                expected = dict(seed=options["seed"], gyro_nn="legacy", start="raw60")
            self.assertEqual(option_fields(request, keep_start=True), expected)
            self.assertEqual("injection" in request, "injection" in variant)
            if child["method"] in ("c4", "c5", "c7"):
                self.assertEqual(child["depends_on"], parent["id"])
                self.assertEqual(Path(worker["pretrained_path"]), checkpoint)
                self.assertEqual(request["pretrained_sha256"], parent["result"]["checkpoint_sha256"])
        progress = training_exec.progress(record)
        training_spec.validate_progress("train_group", progress)
        result = self.harness.published(attempt)
        self.assertEqual([row["method"] for row in result["children"]], expected_methods)
        self.assertEqual([row["local_id"] for row in result["children"]], [child["id"] for child in children])
        self.assertEqual([row["local_id"] for row in progress["children"]], [child["id"] for child in children])
        self.assertTrue(all(row["result_asset_id"] for row in result["children"]))
        from stage2_web.cluster import catalog
        for row, child in zip(result["children"], children, strict=True):
            history = self.harness.inventory.lookup_item("training", child["id"])["history"]
            catalog._history(history, "training", child["id"])
            for field in ("start", "gyro_nn"):
                self.assertEqual(row[field], child["request"][field])
                self.assertEqual(history[field], child["request"][field])
        training_spec.validate_result("train_group", result, "succeeded")
        for data, validate in ((progress, lambda value: training_spec.validate_progress("train_group", value)),
                               (result, lambda value: training_spec.validate_result("train_group", value, "succeeded"))):
            reordered = deepcopy(data)
            reordered["children"].reverse()
            with self.assertRaises(ClusterError):
                validate(reordered)
            duplicate = deepcopy(data)
            duplicate["children"][-1]["local_id"] = duplicate["children"][-2]["local_id"]
            with self.assertRaises(ClusterError):
                validate(duplicate)
            oversized = deepcopy(data)
            for i in range(27):
                oversized["children"].append(dict(data["children"][-1], local_id=f"{i:032x}"))
            with self.assertRaises(ClusterError):
                validate(oversized)

    def test_single_filter_worker_request(self):
        attempt = self.harness.attempt()
        options = dict(start="direct", gyro_nn="legacy_uncapped", feature_sources=["window", "physical"], injection="attention")
        attempt["spec"]["params"]["training"].update(mode="frozen", features=True, pretrain_updates=1, **options)
        record = self.run_attempt(attempt)
        self.assertEqual(self.worker_options(record["id"]), options)

    def test_batch_roll_checks_leased_source_before_launch(self):
        for group in (None, ["c5"]):
            attempt = self.harness.attempt(group=group)
            cfg = attempt["spec"]["params"]["training"]
            cfg.update(batch=2)
            if group:
                cfg.update(filter_variants=[{}, {"feature_control": "batch_roll"}])
            else:
                cfg.update(mode="joint", features=True, pretrain_updates=1, feature_control="batch_roll")
            attempt["request_sha256"] = jobs.request_digest(jobs.validate_spec(attempt["spec"]))
            with self.assertRaises(ClusterError) as caught:
                training_exec.prepare(self.harness.runtime, attempt)
            self.assertEqual(caught.exception.reason, "invalid_training")
            self.assertIn("batch_roll", caught.exception.details["error"])
            self.assertFalse(self.harness.starts)
            self.assertFalse(self.harness.runtime.training.list())

    def test_leased_pretrained_options_mismatch(self):
        from stage2_web.cluster.artifact_scanners import _test_windows
        from stage2_web.stage9_sources import training_source
        source = self.harness.attempt()["spec"]["inputs"]["source"]
        with training_source(self.harness.fx.store, "dataset", "asset:" + source) as (summary, _, _):
            model = self.harness.sensor(summary)
        alias = dict(kind="dataset", usable_for_training=True, display_name="학습 자료", summary=summary,
                     origin_node_id=self.harness.node, local_id=self.harness.fx.local_id)
        fx = self.harness.fx
        windows, = _test_windows(fx.sender, dict(alias, asset={"asset_id": source}))
        test_id = windows["asset"]["asset_id"]
        wire = (fx.sender.exports / "manifests" / (test_id + ".json")).read_bytes()
        for index, entry in enumerate(json.loads(wire)["files"]):
            fx.cache.file_path(test_id, index, "test_windows").write_bytes((fx.root / entry["path"]).read_bytes())
        fx.cache.publish(test_id, wire, dict(node_id=self.harness.node, local_id=fx.local_id))
        assets = [dict(kind="dataset", asset_id=source, usable_for_training=True, aliases=[alias]),
                  dict(kind="test_windows", asset_id=test_id, aliases=[dict(windows, origin_node_id=self.harness.node)]),
                  dict(kind="training_result", schema="stage9-sensor/1", asset_id=model[0],
                       aliases=[dict(usable_for_training=True, summary=dict(profile="common", sha256=model[1],
                                                                            input_asset_id=source))])]
        issuer = SimpleNamespace(agent=SimpleNamespace(relay=lambda _: dict(assets=assets, next_cursor=None)))
        for options in ({"gyro_nn": "affine"}, {"gyro_nn": "legacy", "mag_nn": "direction"}):
            attempt = self.harness.attempt(model=model)
            cfg = attempt["spec"]["params"]["training"]
            params = dict(cfg, **options, start="raw60", name="센서 재사용", source=dict(kind="dataset", asset_id=source),
                          pretrained=dict(asset_id=model[0], sha256=model[1]))
            attempt["spec"] = training_spec.snapshot(issuer, dict(kind="train_single",
                                                       target_node_id=self.harness.node, params=params))
            self.assertEqual(option_fields(attempt["spec"]["params"]["training"]), dict({"gyro_nn": "legacy"}, **options))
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
