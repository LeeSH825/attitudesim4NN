"""합성 창으로 자력계 검사값 모델의 학습·평가·실험 웹 경로를 확인한다."""

import csv
from contextlib import closing, nullcontext
from functools import partial
from http.server import HTTPServer
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

import numpy as np
import torch

from checks.compare_options_fixture import PROFILE, make_runtime
from checks.test_experiment_routes import QuietHandler
from checks.test_stage1_cluster_e2e import wait_for
from srcs.configs import paths
from srcs.datasets.collection_store import publish_version, read_version
from srcs.filters import run_split_window
from srcs.training.options import checkpoint_features, option_fields, validate_feature_options
from stage2_web import stage9_checkpoints
from stage2_web.cluster import evaluate_model, jobs, training_spec
from stage2_web.runs import RunStore


OPTIONS = {"feature_sources": ["mag_check"], "injection": "gain_sigmoid"}
RECORDED = dict(start="calibrated60", gyro_nn="legacy", **OPTIONS)
BUDGET = dict(start="raw60", batch=2, threads=1, cache_mib=0, pretrain_updates=1, passes=1, rounds=1, validate_every=1)


class MagGateWeb(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        temp = cls.enterClassContext(TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / ".tmp"))
        layout = paths.storage_layout(Path(temp) / "runtime", state=Path(temp))
        cls.enterClassContext(patch.object(paths, "_layout", layout))
        initial = make_runtime(layout.runtime, duration=80)
        collection = read_version(layout, initial)
        for member in collection["members"]:
            member.update(label=member["id"], scenario_id=member["id"])
        cls.collection = publish_version(layout, collection)
        cls.store = cls.enterClassContext(closing(RunStore(layout.runtime, layout=layout, start=False)))
        server = cls.enterClassContext(HTTPServer(("127.0.0.1", 0), partial(QuietHandler, store=cls.store)))
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        cls.addClassCleanup(thread.join)
        cls.addClassCleanup(server.shutdown)
        cls.base = f"http://127.0.0.1:{server.server_port}/api/"
        cls.params = dict(BUDGET, source_kind="collection", source_id=cls.collection["id"], profile=PROFILE,
                          evaluate_valid=True)
        cls.job = cls.request("stage9/jobs", dict(cls.params, name="검사값 학습", mode="frozen", features=True, **RECORDED))
        cls.store.training._run(cls.job["id"])
        cls.job = cls.request("stage9/jobs/" + cls.job["id"])
        evaluation = cls.job.get("evaluation", {})
        if cls.job["status"] != "done" or evaluation.get("state") != "complete":
            reason = cls.job.get("error") or evaluation.get("error") or cls.job["status"]
            raise AssertionError(f"합성 모델 학습·VALID 평가 실패 · {reason}")
        cls.run_dir = layout.runs / cls.job["run_id"]

    @classmethod
    def request(cls, path, body=None):
        packet = None if body is None else json.dumps(body).encode()
        query = Request(cls.base + path, data=packet, headers={"Content-Type": "application/json"})
        with urlopen(query, timeout=30) as response:
            if response.headers.get_content_type() == "text/csv":
                return list(csv.DictReader(StringIO(response.read().decode("utf-8-sig"))))
            return json.load(response)

    def test_single_training_and_validation(self):
        job = self.request("stage9/jobs/" + self.job["id"])
        self.assertEqual(job["status"], "done", job.get("error"))
        self.assertEqual(job["evaluation"]["state"], "complete", job["evaluation"])
        self.assertEqual(option_fields(job["request"], keep_start=True), RECORDED)
        config = json.loads((self.run_dir / "config.json").read_bytes())
        saved = torch.load(self.run_dir / "best.pt", map_location="cpu", weights_only=True)
        self.assertEqual({k: config[k] for k in RECORDED}, RECORDED)
        self.assertEqual(saved["options"], RECORDED)
        self.assertIn("split.project_m.weight", saved["gain"])
        self.assertNotIn("split.project_g.weight", saved["gain"])
        self.assertNotIn("split.mod_g.weight", saved["gain"])
        self.assertTrue(checkpoint_features(saved, config=config))
        marker = json.loads((self.run_dir / "evaluation/result.json").read_bytes())
        self.assertEqual((marker["state"], marker["windows"]), ("complete", 2))
        self.assertEqual(marker["method"], "frozen+gain_sigmoid")
        self.assertEqual({k: marker["options"][k] for k in RECORDED}, RECORDED)
        self.assertTrue(np.isfinite(marker["split_rms_deg"]))

    def test_group_variants_and_labels(self):
        body = dict(self.params, methods=["c4", "c5", "c7"], filter_variants=[{}, OPTIONS], request_id=uuid4().hex)
        preview = self.request("stage9/groups/expand", body)["groups"][0]
        self.assertEqual(preview["method_counts"], {"c4": 1, "c5": 2, "c7": 2})
        group = self.request("stage9/groups", body)
        self.assertEqual(group["filter_variants"], [{}, OPTIONS])
        children = group["jobs"]
        self.assertEqual([row["method"] for row in children], ["c2", "c4", "c5", "c5", "c7", "c7"])
        self.assertEqual([option_fields(row["request"], keep_start=True) for row in children],
                         [dict(start="raw60", gyro_nn="legacy", **v) for v in ({}, {}, {}, OPTIONS, {}, OPTIONS)])
        for child in (children[3], children[5]):
            self.assertIn("특징 자력계 검사", child["name"])
            self.assertIn("전달 이득", child["name"])
            self.assertIn("0–1", child["name"])

    def test_existing_model_evaluation(self):
        marker = json.loads((self.run_dir / "evaluation/result.json").read_bytes())
        job = self.request("stage9/evaluations", dict(run_id=self.job["run_id"], threads=1, force=True))
        self.store.training._run(job["id"])
        done = self.request("stage9/jobs/" + job["id"])
        self.assertEqual((done["kind"], done["status"], done["evaluation"]["state"]),
                         ("evaluate_model", "done", "complete"), done)
        result = json.loads((self.store.training.folder / job["id"] / "evaluation/result.json").read_bytes())
        self.assertEqual({k: result["options"][k] for k in RECORDED}, RECORDED)
        for key in ("checkpoint_sha256", "method", "split_rms_deg", "output_sha256"):
            self.assertEqual(result[key], marker[key], key)

    def test_experiment_and_single_window(self):
        matrix = self.request(f"experiments/matrix?gyro_profile={PROFILE}&mag_profile={PROFILE}&include_stage9=true")
        self.assertEqual(matrix["stage9_warnings"], [])
        condition = next(row for row in matrix["conditions"] if row["config"].get("stage9_run") == self.job["run_id"]
                         and row["config"]["initial"] == "raw60")
        self.assertEqual(condition["stage9"]["options"], RECORDED)
        cfg = condition["config"]
        spec = self.request("experiments", dict(collection_id=self.collection["id"], split="VALID", workers=1,
                                               conditions=[condition], reference_id=condition["id"]))
        rid = spec["id"]
        self.store.experiments.start(only=rid)

        def ended():
            row = self.store.experiments.get(rid)
            return row if row["status"] in ("done", "failed") else None

        result = wait_for("실험 창 평가", ended, 90)
        self.assertEqual((result["status"], result["completed"], result["failed"]), ("done", 2, 0),
                         self.store.experiments.rows(rid) or result)
        rows = self.request(f"experiments/{rid}/windows.csv")
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["status"] == "done" for row in rows))
        scenarios = self.request(f"experiments/{rid}/scenarios.csv")
        self.assertTrue(scenarios)
        for row in rows + scenarios:
            self.assertEqual((row["stage9_feature_sources"], row["stage9_injection"]), ("mag_check", "gain_sigmoid"))

        traces = []

        def track(*args, **kwargs):
            result = run_split_window(*args, **kwargs)
            traces.append(result["trace"])
            return result

        query = dict(cfg, dataset=rows[0]["dataset_id"], window=int(rows[0]["window_id"]))
        with patch("srcs.filters.run_split_window", track):
            window = self.request("filter/run", query)
        self.assertEqual(traces[0]["gain_factor"].shape, (20, 1))
        self.assertEqual(window["metrics"]["tracking_samples"], 20)
        self.assertEqual(len(window["series"]["innovation_norm_uT"]), 20)
        self.assertEqual(len(window["series"]["q_est_wxyz"]), 80)

    def test_remote_snapshots_and_model_input(self):
        original = json.loads((self.run_dir / "evaluation/result.json").read_bytes())
        node, source_id, model_id = str(uuid4()), "a" * 64, "b" * 64
        source = self.job["source"]
        alias = dict(origin_node_id=node, kind="collection", local_id=source["id"], display_name=source["label"],
                     usable_for_training=True, summary=source)
        model = stage9_checkpoints.get_stage9_run(self.job["run_id"])
        assets = [dict(asset_id=source_id, kind="collection", usable_for_training=True, aliases=[alias]),
                  dict(asset_id=model_id, kind="training_result", schema="stage9-split/1")]
        history = dict(result_asset_id=model_id, summary=dict(sha256=model.checkpoint_sha256),
                       input=dict(source, asset_id=source_id))
        runtime = SimpleNamespace(store=self.store, training=self.store.training,
                                  agent=SimpleNamespace(relay=lambda _: dict(assets=assets, histories=[history],
                                                                             next_cursor=None)))
        common = dict(BUDGET, profile=PROFILE, source=dict(kind="collection", asset_id=source_id), evaluate_valid=True)
        for kind, options in (("train_single", dict(mode="frozen", features=True, **RECORDED)),
                              ("train_group", dict(methods=["c5"], filter_variants=[OPTIONS]))):
            spec = training_spec.snapshot(runtime, dict(kind=kind, target_node_id=node, params=dict(common, **options)))
            pinned = spec["params"]["training"]
            self.assertTrue(pinned["evaluate_valid"])
            if kind == "train_single":
                self.assertEqual(option_fields(pinned, keep_start=True), RECORDED)
            else:
                self.assertEqual(pinned["filter_variants"][0], OPTIONS)
        spec = evaluate_model.snapshot(runtime, dict(target_node_id=node, params=dict(model_asset_id=model_id, threads=1,
                                                                                      force=True)))
        self.assertEqual(spec["inputs"], dict(source=source_id, model=model_id))
        self.assertEqual(spec["params"]["model_sha256"], model.checkpoint_sha256)
        member_ids = {m["id"]: m["id"].zfill(64) for m in self.collection["members"]}
        def lease(aid, kind):
            if kind == "training_result":
                return nullcontext((self.run_dir, dict(source="cluster_origin", origin=dict(web=True, run_id=model.id)), {}))
            if kind == "collection":
                return nullcontext((self.store.layout.collections / source["id"],
                                    dict(source="cluster_origin", id=source["id"]), member_ids))
            member = next(key for key, value in member_ids.items() if value == aid)
            return nullcontext((self.store.jobs / member / "data/stage3", dict(source="cluster_origin", id=member), {}))
        attempt = dict(spec=spec, job_id=uuid4().hex, local_id=uuid4().hex, attempt_id=uuid4().hex,
                       issuer_node_id=node, request_sha256=jobs.request_digest(spec))
        with (patch.object(self.store, "asset_resolver", SimpleNamespace(lease=lease)),
              patch("stage2_web.cluster.training_exec._transfer", return_value=None)):
            self.assertIsNone(evaluate_model.prepare(runtime, attempt))
            self.store.training._run(attempt["local_id"])
        result = self.store.training.get(attempt["local_id"])
        self.assertEqual((result["run_id"], result["evaluation"]["state"]), (model.id, "complete"), result)
        remote = json.loads((self.store.training.folder / attempt["local_id"] / "evaluation/result.json").read_bytes())
        self.assertEqual({k: remote["options"][k] for k in RECORDED}, RECORDED)
        self.assertEqual(remote["output_sha256"], original["output_sha256"])

    def test_reject_options_without_features(self):
        for option, value in OPTIONS.items():
            extra = {option: value}
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, "특징을 끈 기법"):
                validate_feature_options(extra, features=False)
            for mode in ("raw", "sensor", "frozen", "joint"):
                with self.subTest(option=option, mode=mode), self.assertRaises(HTTPError) as caught:
                    self.request("stage9/jobs", dict(self.params, mode=mode, features=False, **extra))
                with caught.exception as response:
                    self.assertEqual(response.status, 400)
                    self.assertIn("특징을 끈 기법", json.load(response)["error"])
            for method in ("c2", "c3", "c4", "c6"):
                with self.subTest(option=option, method=method), self.assertRaises(HTTPError) as caught:
                    self.request("stage9/groups/expand", dict(self.params, methods=[method], filter_variants=[extra]))
                with caught.exception as response:
                    self.assertEqual(response.status, 400)
                    self.assertIn("FiLM 기법", json.load(response)["error"])


if __name__ == "__main__":
    unittest.main()
