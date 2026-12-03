"""원격 묶음의 입력 전송부터 평가 자산 가져오기와 보고서까지 검증한다."""
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import unittest

from checks.cluster_harness import BUDGET, PROFILE
from checks.compare_options_report import make_report
from checks.remote_eval_equivalence import compare
from checks.stage0_runtime import PROJECT, generation_payload, safe_state
from checks.stage8_preview import LOOPBACK, preview
from checks.test_stage1_cluster_e2e import wait_for
from srcs.datasets.metadata import sha256_file
from stage2_web.cluster.artifacts import asset_manifest


class RemoteEvaluation(unittest.TestCase):
    def legacy_models(self, root, runs, children, source):
        base = PROJECT / ".tmp" / "base-ca685e6"
        if not (base / "stage2_web/cluster/artifact_scanners.py").is_file():
            self.skipTest("v1.1.2 학습 결과 스캐너 사본이 없습니다.")
        script = """
import json, sys
from pathlib import Path
from types import SimpleNamespace
from srcs.datasets.metadata import sha256_file
from stage2_web import stage9_checkpoints
from stage2_web.cluster import artifact_scanners
assert Path(artifact_scanners.__file__).resolve().is_relative_to(Path.cwd())
args = json.load(sys.stdin)
for path, local, model in args["models"]:
    run = Path(path)
    def validate(identifier):
        return stage9_checkpoints.inspect_checkpoint(run, identifier=identifier, web=True).public()
    ctx = SimpleNamespace(exports=Path(args["exports"]), validate_model=validate, hash_file=sha256_file)
    item = dict(kind="training", local_id=local,
                history=dict(input={"asset_id":args["source"]}, split=None, metrics=None, profile=None))
    artifact_scanners._model(ctx, "web_stage9/" + local, run, item)
    assert item.get("asset", {}).get("asset_id") == model, item.get("reason")
"""
        payload = dict(exports=str(root / "legacy-exports"), source=source, models=[
            [str(run), child["local_id"], child["result_asset_id"]] for run, child in zip(runs, children, strict=True)])
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONSAFEPATH")}
        env.update(ORBIT_STUDIO_STATE_DIR=str(root / "legacy-state"),
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        subprocess.run([sys.executable, "-B", "-c", script], input=json.dumps(payload), text=True, cwd=base,
                       check=True, env=env)

    def existing_models(self, origin, target, node, source, children, runs, root):
        with self.subTest(version="v1.1.2"):
            self.legacy_models(root, runs, children, source)

        def cached():
            return {r["asset_id"]: r for r in target.ok("cache")["items"] if r["state"] == "verified"}

        before = cached()
        self.assertIn(source, before)
        removed = [source, *set(before[source]["dependencies"].values())]
        self.assertGreater(len(removed), 1)
        for asset_id in removed:
            target.ok("cache/remove", dict(asset_id=asset_id))
        self.assertTrue(set(removed).isdisjoint(cached()))
        for path, child in zip(runs, children, strict=True):
            run = Path(path)
            previous = root / "original-evaluation" / run.name
            shutil.copytree(run / "evaluation", previous)
            model = child["result_asset_id"]
            params = dict(model_asset_id=model, threads=1)
            def submit(options):
                return origin.ok("jobs", dict(kind="evaluate_model", request_id=secrets.token_hex(16),
                                 target_node_id=node, params=options))

            existing = submit(params)
            self.assertNotIn("job_id", existing)
            self.assertEqual(existing["state"], "complete")
            self.assertEqual(existing["evaluation_asset_id"], child["evaluation"]["asset_id"])
            self.assertEqual(existing["model_asset_id"], model)
            requested = submit(dict(params, force=True))
            self.assertTrue(requested["created"])
            def finished():
                record = origin.ok("jobs/" + requested["job_id"])
                if record["status"] in ("failed", "cancelled", "unknown"):
                    self.fail("기존 모델 평가 종료 상태 " + record["status"] + " · " + str(record.get("reason")))
                return record["result"] if record["status"] == "succeeded" else None
            result = wait_for("기존 모델 평가", finished, 600)
            self.assertEqual(result["node_id"], node)
            self.assertEqual(result["assets"], {"model": model, "source": source})
            outcome = result["run"]
            self.assertEqual(outcome["checkpoint_sha256"], child["checkpoint_sha256"])
            self.assertEqual(outcome["result_asset_id"], model)
            evaluation = outcome["evaluation"]
            self.assertEqual(evaluation["state"], "complete", evaluation["error"])
            self.assertNotEqual(evaluation["asset_id"], existing["evaluation_asset_id"])
            self.assertTrue(set(removed).issubset(cached()))
            def brought():
                status, doc = origin.raw("import", dict(kind="evaluation_result", asset_id=evaluation["asset_id"]),
                                         timeout=90)
                self.assertTrue(200 <= status < 300, doc.get("reason"))
                self.assertNotEqual(doc.get("state"), "failed", doc.get("reason"))
                return doc if doc.get("state") == "imported" else None
            wait_for("새 평가 결과 받기", brought, 180)
            pair = compare(run / "evaluation", previous)
            self.assertTrue(pair["bit_identical"], pair)
            self.assertTrue(pair["window_identifiers_identical"])
            marker = json.loads((run / "evaluation" / "result.json").read_bytes())
            self.assertEqual(marker["evaluated_by"]["node_id"], node)
            files = [dict(path=p.name, bytes=p.stat().st_size, sha256=sha256_file(p))
                     for p in (run / "evaluation").iterdir()]
            manifest = asset_manifest("evaluation_result", "orbit-studio-evaluation/1", files,
                                      {"training_result": model})
            self.assertEqual(sha256(manifest).hexdigest(), evaluation["asset_id"])

    def test_two_servers(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        with preview(empty=True) as pair, ExitStack() as stack:
            origin = pair.nodes[1]
            target = pair.add(stack, 2)
            network = origin.ok("network", dict(LOOPBACK, name="평가 시험", label="원본"))
            entry = target.ok("join", dict(label="학습", endpoint=network["endpoint"],
                                           invite_code=origin.invite()["invite_code"],
                                           ca_fingerprint=network["ca_fingerprint"]))
            origin.ok("approve", dict(enrollment_id=entry["enrollment_id"], permissions=["read", "execute", "serve"]))
            node = wait_for("등록", lambda: target.ok("status").get("node_id"), 45)
            for pc in (origin, target):
                pc.ok("provider", LOOPBACK)
            wait_for("학습 노드", lambda: any(n["node_id"] == node and "evaluate_valid" in
                     (n.get("capabilities") or {}).get("job_kinds", []) for n in origin.ok("nodes")["nodes"]), 60)
            body = dict(name="평가 자료", base_config=generation_payload(), duration_s=80, window_s=80,
                        count=2, replicas=2, spacing_s=86400, ratios={"TRAIN":50, "VALID":50, "TEST":0})
            created = origin.ok("/api/batches", body)
            def batch_ready():
                doc = origin.ok("/api/batches/" + created["id"])
                if doc["status"] in ("failed", "cancelled"):
                    self.fail("원본 묶음 생성 " + doc["status"])
                return doc.get("collection_id") if doc["status"] == "done" else None
            collection = wait_for("원본 묶음 생성", batch_ready, 600)
            origin.ok("shares", {"selected":[dict(scope="collection", local_id=collection)]})
            origin.ok("rescan", {})
            source = wait_for("원본 묶음", lambda: next((a["asset_id"] for a in origin.ok("catalog?kind=collection")["assets"]
                              if any(alias["local_id"] == collection for alias in a["aliases"])), None), 120)
            job = origin.ok("jobs", dict(kind="train_group", target_node_id=node, request_id=secrets.token_hex(16),
                            params=dict(BUDGET, source=dict(kind="collection", asset_id=source), profile=PROFILE,
                                        methods=["c2", "c3"], evaluate_valid=True)))
            def finished():
                doc = origin.ok("jobs/" + job["job_id"])
                if doc["status"] in ("failed", "cancelled", "unknown"):
                    self.fail("원격 학습 종료 상태 " + doc["status"])
                return doc.get("result") if doc["status"] == "succeeded" else None
            result = wait_for("원격 학습 및 평가", finished, 900)
            self.assertEqual([c["method"] for c in result["children"]], ["c2", "c3"])
            runs = []
            for child in result["children"]:
                evaluation = child["evaluation"]
                self.assertEqual(evaluation["state"], "complete", evaluation["error"])
                self.assertEqual(evaluation["windows"], 2)
                catalog = origin.ok("catalog?kind=evaluation_result")["assets"]
                asset = next(a for a in catalog if a["asset_id"] == evaluation["asset_id"])
                model = child["result_asset_id"]
                self.assertEqual(asset["dependencies"], {"training_result":model})
                def imported():
                    # The first import also loads and verifies the checkpoint in the coordinator process.
                    status, doc = origin.raw("import", dict(kind="training_result", asset_id=model), timeout=90)
                    self.assertTrue(200 <= status < 300, doc.get("reason"))
                    if doc["state"] == "failed":
                        self.fail(doc["reason"])
                    return doc if doc["state"] == "imported" else None
                record = wait_for("모델과 평가 받기", imported, 180)
                run = origin.state / "runs" / record["local_id"]
                marker = json.loads((run / "evaluation/result.json").read_bytes())
                self.assertEqual(marker["evaluated_by"]["node_id"], node)
                runs.append(str(run))
            out = pair.root / "report"
            subprocess.run([sys.executable, "-B", "-m", "checks.compare_options_eval", "assemble", "--runtime",
                           str(origin.state / "runtime"), "--out", str(out), *runs], cwd=PROJECT, check=True)
            report = make_report(out, "")
            self.assertEqual(report["omitted"], [])
            self.assertEqual(len(report["groups"]), 2)
            self.existing_models(origin, target, node, source, result["children"], runs, pair.root)
