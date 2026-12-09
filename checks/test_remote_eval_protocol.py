"""평가를 요청한 원격 학습의 배정 및 결과 이벤트를 검증한다."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

from checks import test_stage4_ledger as ledger
from checks.stage0_runtime import BASE_COPIES
from checks.test_calibration_remote import FIXTURES
from stage2_web.cluster import jobs, training_spec
from stage2_web.cluster.errors import ClusterError


class EvaluationProtocol(unittest.TestCase):
    def test_evaluation_preparation_rejects_wrong_pinned_model_or_projection(self):
        from checks.stage5_executor_cases import TrainingExecutorCases
        from stage2_web.cluster import evaluate_model
        from stage2_web.stage9_sources import training_source

        case = TrainingExecutorCases()
        self.addCleanup(case.doCleanups)
        case.setUp()
        case.runtime.cache = case.fx.cache
        attempt = case.attempt()
        source_id = attempt["spec"]["inputs"]["source"]
        with training_source(case.fx.store, "dataset", "asset:" + source_id) as (source, _, _):
            pinned = {k: source[k] for k in ("kind", "fingerprint", "manifest_sha256", "split_sha256")}
        for index, changed in enumerate(("model_sha256", "manifest_sha256", "split_sha256", "fingerprint")):
            with self.subTest(changed=changed):
                recorded = dict(source)
                if changed != "model_sha256":
                    recorded[changed] = "f" * 64
                model, digest = case.sensor(recorded, same_run=f"{index + 20:032x}")
                spec = dict(format=jobs.FORMAT, target_node_id=case.node, kind="evaluate_model",
                            inputs=dict(model=model, source=source_id),
                            params=dict(model_sha256="e"*64 if changed == "model_sha256" else digest,
                                        source=pinned, threads=1))
                event = dict(attempt, spec=spec, request_sha256=jobs.request_digest(spec))
                with self.assertRaises(ClusterError) as caught:
                    evaluate_model.prepare(case.runtime, event)
                expected = "pretrained_mismatch" if changed == "model_sha256" else "source_mismatch"
                self.assertEqual(caught.exception.reason, expected)
                self.assertFalse(case.runtime.training.list())
                self.assertFalse(case.starts)

    def test_evaluation_only_target_and_claim(self):
        case = ledger.JobLedgerCases()
        self.addCleanup(case.doCleanups)
        case.setUp()
        kinds = ["train_single", "train_group", "evaluate_valid"]
        params = dict(model_sha256="3"*64, threads=1, source=dict(kind="collection", fingerprint="4"*64,
                      manifest_sha256=None, split_sha256=None))
        body = dict(case.body, kind="evaluate_model", params=params, inputs={"model":"1"*64, "source":"2"*64})
        case.beat(kinds=kinds)
        case.reject("target_no_evaluation", 409, case.post, "jobs", body)
        self.assertEqual(case.get("jobs")["jobs"], [])
        case.beat(kinds=[*kinds, "evaluate_model"])
        jid = case.post("jobs", body)["job_id"]
        case.beat(kinds=kinds)
        self.assertEqual(case.get("jobs/" + jid)["wait_reason"], "target_no_evaluation")
        claim = dict(session_id=case.session, protocol_version=1, active=[], cursor=0, free=dict(generate=0, train=1))
        self.assertEqual(case.post("claims", claim, case.target)["attempts"], [])
        case.beat(kinds=[*kinds, "evaluate_model"])
        self.assertEqual(case.post("claims", claim, case.target)["attempts"][0]["job_id"], jid)

    def test_target_and_queue_after_downgrade(self):
        case = ledger.JobLedgerCases()
        self.addCleanup(case.doCleanups)
        case.setUp()
        spec = json.loads(FIXTURES.read_bytes())[0]["spec"]
        spec["params"]["training"]["evaluate_valid"] = True
        body = dict(case.body, kind=spec["kind"], inputs=spec["inputs"], params=spec["params"])
        kinds = ["train_single", "train_group"]
        case.beat(kinds=kinds)
        case.reject("target_no_evaluation", 409, case.post, "jobs", body)
        case.beat(kinds=[*kinds, "evaluate_valid"])
        jid = case.post("jobs", body)["job_id"]
        case.beat(kinds=kinds)
        self.assertEqual(case.get("jobs/" + jid)["wait_reason"], "target_no_evaluation")
        claim = dict(session_id=case.session, protocol_version=1, active=[], cursor=0, free=dict(generate=0, train=1))
        self.assertEqual(case.post("claims", claim, case.target)["attempts"], [])
        case.beat(kinds=[*kinds, "evaluate_valid"])
        self.assertEqual(case.post("claims", claim, case.target)["attempts"][0]["job_id"], jid)

    def test_old_relay(self):
        base = BASE_COPIES / "base-ca685e6"
        if not (base / "stage2_web/cluster/jobs.py").is_file():
            self.skipTest("ca685e6 기준 사본이 필요합니다.")
        script = """
import json,sys
from pathlib import Path
from stage2_web.cluster import jobs
from stage2_web.cluster.errors import ClusterError
assert Path(jobs.__file__).is_relative_to(Path.cwd())
for row in json.load(sys.stdin):
    spec = row["spec"]
    assert jobs.request_digest(jobs.validate_spec(spec)) == row["request_sha256"]
    spec["params"]["training"]["evaluate_valid"] = True
    try:
        jobs.submit(None, None, dict(protocol_version=1, request_id="0"*32,
                    **{k:v for k,v in spec.items() if k != "format"}), 0, 1)
    except ClusterError as exc:
        assert exc.reason == "invalid_request"
    else:
        raise AssertionError("이전 조정자가 평가 요청을 접수했습니다.")
"""
        subprocess.run([sys.executable, "-B", "-c", script], input=FIXTURES.read_bytes(), cwd=base,
                       env={k:v for k,v in os.environ.items() if k != "PYTHONPATH"}, check=True)

    def test_enabled_only_events_and_maximum_group(self):
        from stage2_web.cluster.training_exec import _result_error, progress

        row = dict(status="done", selected_step=None, selected_round=None, best_rms_deg=None, rounds=None,
                   checkpoint_sha256="a"*64, result_asset_id="b"*64, error=None,
                   evaluation=dict(state="complete", asset_id="c"*64, error=None, windows=300,
                                   split_rms_deg=0.125, mekf_rms_deg=0.5))
        group = [dict(row, method=method, depends_on=None if index == 0 else "0"*32,
                      local_id=f"{index:032x}", dependency_only=index == 0)
                 for index,method in enumerate(["c2", *(["c5"]*32)])]
        result = dict(node_id="00000000-0000-4000-8000-000000000003", local_id="f"*32, assets=dict(source="1"*64), children=group)
        packet = dict(seq=4, state="succeeded", result=result)
        self.assertLess(len(jobs._event_payload(packet, "train_group", evaluate_valid=True).encode()), 65536)
        with self.assertRaises(ClusterError):
            jobs._event_payload(packet, "train_group")
        failed = deepcopy(packet)
        failed["state"] = "failed"
        reason = "오류" * 320
        for child in failed["result"]["children"]:
            child.update(status="failed", error=_result_error(reason, True))
            child["evaluation"].update(state="failed", error=_result_error(reason, True), asset_id=None)
        self.assertLess(len(jobs._event_payload(failed, "train_group", evaluate_valid=True).encode()), 65536)
        failed["result"]["children"][0]["error"] = "가" * 23000
        with self.assertRaises(ClusterError):
            jobs._event_payload(failed, "train_group", evaluate_valid=True)
        summary = progress(dict(request={"evaluate_valid":True}, evaluation=dict(state="running", done=2, total=7)))
        self.assertEqual(summary["training"], {"evaluation_done":2, "evaluation_total":7})
        training_spec.validate_progress("train_single", summary, evaluate_valid=True)
        with self.assertRaises(ClusterError):
            training_spec.validate_progress("train_single", summary)
        for change in ({"state":"queued"}, {"asset_id":"bad"}, {"split_rms_deg":False}, {"windows":-1}):
            bad = deepcopy(result)
            bad["children"][-1]["evaluation"].update(change)
            with self.assertRaises(ClusterError):
                training_spec.validate_result("train_group", bad, "succeeded", evaluate_valid=True)
