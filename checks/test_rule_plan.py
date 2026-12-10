"""실제 학습 원본과 체크포인트로 규칙 조건을 만들고 등록할 때까지 확인한다."""

from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from checks.compare_options_fixture import PROFILE, _dataset
from srcs.configs import paths
from srcs.datasets.metadata import sha256_file, write_json
from srcs.filters.split_gain import build_gain
from srcs.sensors.calibration import build_sensor
from stage2_web import experiment_rule
from stage2_web.collections import create_collection
from stage2_web.experiment_comparison import seed_families
from stage2_web.experiment_metrics import matrix_response
from stage2_web.experiments import ExperimentManager
from stage2_web.filter_data import local_datasets
from stage2_web.stage9_checkpoints import get_stage9_run
from stage2_web.stage9_sources import training_source


class RulePlan(unittest.TestCase):
    def test_supported_models(self):
        frozen = dict(kind="split", sensor_nn=True, features=False, joint=False)
        self.assertTrue(experiment_rule.rule_eligible(frozen))
        for injection in ("film", "shift", "attention", "gain_scale"):
            self.assertTrue(experiment_rule.rule_eligible(dict(frozen, features=True, options={"injection": injection})))
        for changes in (dict(kind="sensor"), dict(sensor_nn=False), dict(joint=True),
                        dict(options={"injection": "gain_sigmoid"}), dict(options={"mag_gate": "mlp"})):
            self.assertFalse(experiment_rule.rule_eligible({**frozen, **changes}))

    def test_rules_share_seed_selector_and_keep_their_own_graph(self):
        conditions = []
        for seed in (11, 13):
            run = dict(id=str(seed), kind="split", features=False, profile=PROFILE,
                       checkpoint_sha256=str(seed) * 32, options={"seed": seed})
            config = dict(stage9_run=run["id"], stage9_sha256=run["checkpoint_sha256"], initial="raw60")
            conditions.append(dict(id=f"plain-{seed}", stage9=run, config=config))
            rule = dict(d1_uT=seed / 4, d3_uT=seed / 5, HOLD=10, training_fingerprint="a" * 64)
            conditions.append(dict(id=f"rule-{seed}", stage9=run, config=dict(config, rule_gate=rule)))
        with patch("stage2_web.experiment_comparison._training_config", side_effect=lambda run: run["options"]):
            families = seed_families(conditions)["families"]
        cohorts = [[(m["seed"], m.get("rule_gate", False)) for m in f["members"]] for f in families]
        self.assertCountEqual(cohorts, [[(11, False), (13, False)], [(11, True), (13, True)]])

    def test_fit_and_register_against_pinned_training_source(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        layout = paths.storage_layout(root / "runtime", state=root)
        layout.runtime.mkdir()
        self.enterContext(patch.object(paths, "_layout", layout))
        store = SimpleNamespace(folder=layout.runtime, layout=layout, list=lambda: [])
        manager = self.enterContext(closing(ExperimentManager(store)))
        dataset_id = "sample-600s"
        dataset = local_datasets(store)[dataset_id]
        _dataset(dataset, 70, ["TRAIN"] * 30 + ["VAL", "TEST"], rotating=False)
        with training_source(store, "dataset", dataset_id) as (source, _, _):
            identity = dict(source)
        model = layout.runs / "rule_test"
        model.mkdir(parents=True)
        norm = dict(gyro_nn="affine", gyro_S_inv=np.eye(3).tolist(), gyro_b=[0.] * 3,
                    mmean=[0.] * 3, mstd=[1.] * 3, affine_C=np.eye(3).tolist(), affine_d=[0.] * 3,
                    fieldscale=32., alpha=0.4)
        options = dict(start="direct", gyro_nn="affine")
        training = dict(profile=PROFILE, manifest_sha256=identity["manifest_sha256"], split_sha256=identity["split_sha256"])
        config = dict(options, sensor_nn=True, features=False, joint=False, rounds=1, pretrain_updates=1,
                      window_s=70, training_source=identity, dataset=training)
        write_json(model / "config.json", config)
        (model / "validation.jsonl").write_bytes(b'{"round":1,"eligible":true,"mean_rms_deg":1.0}\n')
        with torch.random.fork_rng(devices=[]):
            sensor = build_sensor(norm)
            gain = build_gain(norm, context=False, options=options)
            torch.save(dict(round=1, norm=norm, options=options, gain=gain.state_dict(), sensor=sensor.state_dict()),
                       model / "best.pt")
        eval_id = "sample-3600s"
        evaluation = local_datasets(store)[eval_id]
        _dataset(evaluation, 70, ["TEST"], rotating=True, first=9)
        evaluation_manifest = evaluation / "manifest.json"
        write_json(evaluation_manifest, dict(json.loads(evaluation_manifest.read_bytes()), source_parent_id="rule-test"))
        collection = create_collection(store, dict(name="평가", dataset_ids=[eval_id],
                                                    ratios={"TRAIN": 0, "VALID": 0, "TEST": 100}))
        query = dict(gyro_profile=PROFILE, mag_profile=PROFILE, include_stage9="true")

        def matrix(**kw):
            return matrix_response(dict(query, **kw), rule_plans=manager.rule_plans)

        with patch.object(experiment_rule, "_fit_in_process", wraps=experiment_rule._fit_in_process) as fit:
            initial = matrix(include_rule_gate="false")
            self.assertTrue(initial["rule_gate_pending"])
            fit.assert_not_called()
            rows = matrix()["conditions"]
            rule, = [c for c in rows if "rule_gate" in c["config"]]
            self.assertEqual([c for c in rows if c is not rule], initial["conditions"])
            self.assertEqual(rule["config"]["initial"], "direct")
            self.assertIn("규칙 배율 (크기·변화 검사) · 평가 0초 직접 시작", rule["label"])
            settings = rule["config"]["rule_gate"]
            self.assertEqual((settings["training_fingerprint"], settings["FIRST"], settings["window_ids"]),
                             (identity["fingerprint"], 60, list(range(30))))
            body = dict(collection_id=collection["id"], split="TEST", conditions=[rule], reference_id=rule["id"])
            self.assertEqual(manager.preview(body)["conditions"], [rule])
            self.assertNotIn("window_common_start", manager.preview(body))
            self.assertNotIn("start_gate_sha256", manager.preview(body)["conditions"][0]["config"])
            # 시작용 배율이 있는 실행도 원시 시작만 고르면 기존 계획 형식을 쓴다.
            actual_run = get_stage9_run(rule["stage9"]["id"])
            pinned = replace(actual_run, start_gate_sha256="a" * 64)
            plain = dict(id="raw", label="원시 시작", config=dict(stage9_run=pinned.id, initial="raw60"))
            with patch("stage2_web.experiments.get_stage9_run", return_value=pinned):
                old_plan = manager.preview(dict(body, conditions=[plain], reference_id=plain["id"]))
            self.assertNotIn("window_common_start", old_plan)
            self.assertNotIn("start_gate_sha256", json.dumps(old_plan))
            first = manager.create(body)
            self.assertEqual(first["conditions"], [rule])
            self.assertEqual(fit.call_count, 1)
            for changes in ({"initial": "raw60"}, {"rule_gate": dict(settings, HOLD=0)}):
                altered = dict(rule, config={**rule["config"], **changes})
                with self.assertRaisesRegex(ValueError, "규칙 배율"):
                    manager.preview(dict(body, conditions=[altered]))
            restarted = experiment_rule.RuleGatePlans(store)
            repeat = matrix_response(query, rule_plans=restarted)
            self.assertEqual(repeat["conditions"], rows)
            self.assertEqual(fit.call_count, 2)
        plain, = [c for c in rows if c.get("stage9") and "rule_gate" not in c["config"] and c["config"]["initial"] == "direct"]
        second = manager.create(dict(body, conditions=[plain, rule]))
        manager.start()
        for record in (first, second):
            deadline = monotonic() + 60
            while monotonic() < deadline:
                saved = manager.get(record["id"])
                if saved["status"] in ("done", "failed"):
                    break
                sleep(.1)
            self.assertEqual((saved["status"], saved["failed"]), ("done", 0), manager.rows(record["id"]))
        reused = {r["condition_id"]: r["cached"] for r in manager.rows(second["id"])}
        self.assertEqual(reused, {plain["id"]: False, rule["id"]: True})
        manifest_path = dataset / "manifest.json"
        manifest = json.loads(manifest_path.read_bytes())
        delta = np.zeros((70, 3))
        delta[0, 0] = 1.
        disturbance = dataset / "offset.npz"
        np.savez(disturbance, mag_disturbance_uT=delta)
        manifest["records"][0]["disturbance"] = {"files": {
            PROFILE: {"path": disturbance.name, "sha256": sha256_file(disturbance)}}}
        write_json(manifest_path, manifest)
        with training_source(store, "dataset", dataset_id) as (source, _, _):
            config.update(training_source=source, dataset=dict(training, manifest_sha256=source["manifest_sha256"]))
        write_json(model / "config.json", config)
        fewer = matrix()
        self.assertFalse(any("rule_gate" in c["config"] for c in fewer["conditions"]))
        self.assertIn("교란 없는 TRAIN 창이 29개로 30개보다 적습니다", fewer["rule_gate_reasons"]["rule_test"])
        # 이미 구한 임계값도 원본이 사라진 뒤에는 새 계획에 제시하지 않는다.
        dataset.rename(dataset.with_name("unavailable"))
        missing = matrix()
        self.assertEqual(missing["conditions"], fewer["conditions"])
        self.assertIn("이 PC에 학습 데이터", missing["rule_gate_reasons"]["rule_test"])


if __name__ == "__main__":
    unittest.main()
