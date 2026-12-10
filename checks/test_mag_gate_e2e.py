r"""두 로컬 서버로 자력계 검사 필터의 학습, 평가, 실험 CSV를 확인한다.

worktree에서 PowerShell로 실행한다. .tmp/bsk-support에는 기존 시험용 Basilisk 지원 자료가 필요하다.

    $tmp = New-Item -ItemType Directory (Join-Path .tmp ([guid]::NewGuid().ToString("N")))
    $env:TEMP = $env:TMP = $env:TMPDIR = $tmp.FullName
    $env:ORBIT_STUDIO_STATE_DIR = Join-Path $tmp.FullName 'state'
    $env:BSK_SUPPORT_DATA_CACHE = Join-Path $PWD '.tmp/bsk-support'
    $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = '1'
    & 'C:\Users\Xynus_Main\Downloads\Thesis\my_filter\.venv\Scripts\python.exe' -B -m unittest checks.test_mag_gate_e2e
"""

from contextlib import contextmanager, ExitStack
import csv
from hashlib import sha256
from io import StringIO
import json
import os
import secrets
import shutil
from time import monotonic
import unittest
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

from checks.cluster_harness import BUDGET, PROFILE
from checks.remote_eval_equivalence import compare
from checks.stage0_runtime import generation_payload, safe_state
from checks.stage8_preview import LOOPBACK, RESERVED_PORTS, preview
from checks.test_stage1_cluster_e2e import LOCAL, wait_for
from srcs.datasets.metadata import sha256_file
from stage2_web.cluster.artifacts import asset_manifest


VARIANT = {"feature_sources": ["mag_check"], "injection": "gain_sigmoid"}


@contextmanager
def timed(name):
    start = monotonic()
    print(f"{name} 시작", flush=True)
    try:
        yield
    except Exception as exc:
        raise AssertionError(f"{name} 실패 ({monotonic() - start:.1f}초) · {exc}") from exc
    print(f"{name} 완료 ({monotonic() - start:.1f}초)", flush=True)


def finished(pc, path, success, timeout):
    def check():
        record = pc.ok(path)
        if record["status"] in ("failed", "cancelled", "unknown"):
            detail = record.get("error") or record.get("reason") or record.get("result") or record.get("events", [])[-1:]
            raise AssertionError(f"{path} · {record['status']} · {detail}")
        return record if record["status"] == success else None
    return wait_for(path, check, timeout)


def bring(pc, kind, asset):
    def check():
        status, doc = pc.raw("import", {"kind": kind, "asset_id": asset}, timeout=90)
        if not 200 <= status < 300 or doc.get("state") == "failed":
            raise AssertionError(f"{kind} 가져오기 HTTP {status} · {doc.get('reason')}")
        return doc if doc.get("state") == "imported" else None
    return wait_for(kind + " 가져오기", check, 180)


class MagGateWebE2E(unittest.TestCase):
    def assert_evaluation_asset(self, folder, model, expected):
        files = [dict(path=p.name, bytes=p.stat().st_size, sha256=sha256_file(p)) for p in folder.iterdir()]
        manifest = asset_manifest("evaluation_result", "orbit-studio-evaluation/1", files, {"training_result": model})
        self.assertEqual(sha256(manifest).hexdigest(), expected)

    def test_two_servers(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        with ExitStack() as stack:
            with timed("루프백 서버 연결"):
                pair = stack.enter_context(preview(empty=True))
                origin = pair.nodes[1]
                target = pair.add(stack, 2)
                network = origin.ok("network", dict(LOOPBACK, name="자력계 검사", label="원본"))
                self.assertNotIn(urlsplit("//" + network["endpoint"]).port, RESERVED_PORTS)
                entry = target.ok("join", dict(label="학습", endpoint=network["endpoint"],
                                  invite_code=origin.invite()["invite_code"], ca_fingerprint=network["ca_fingerprint"]))
                origin.ok("approve", dict(enrollment_id=entry["enrollment_id"], permissions=["read", "execute", "serve"]))
                node = wait_for("노드 등록", lambda: target.ok("status").get("node_id"), 45)
                for pc in (origin, target):
                    self.assertNotIn(pc.port, RESERVED_PORTS)
                    provider = pc.ok("provider", LOOPBACK)
                    self.assertTrue(provider["listening"])
                    self.assertNotIn(provider["port"], RESERVED_PORTS)
                wait_for("평가 노드 연결", lambda: any(
                    n["node_id"] == node and "evaluate_valid" in (n.get("capabilities") or {}).get("job_kinds", [])
                    for n in origin.ok("nodes")["nodes"]), 60)

            with timed("80초 합성 묶음 생성 및 공유"):
                batch = origin.ok("/api/batches", dict(name="자력계 검사 자료", base_config=generation_payload(),
                                  duration_s=80, window_s=80, count=3, replicas=2, spacing_s=86400,
                                  ratios={"TRAIN": 34, "VALID": 33, "TEST": 33}))
                collection = finished(origin, "/api/batches/" + batch["id"], "done", 600)["collection_id"]
                origin.ok("shares", {"selected": [dict(scope="collection", local_id=collection)]})
                origin.ok("rescan", {})
                source = wait_for("공유한 묶음", lambda: next((
                    a["asset_id"] for a in origin.ok("catalog?kind=collection")["assets"]
                    if any(alias["local_id"] == collection for alias in a["aliases"])), None), 120)

            with timed("원격 C5 학습 및 VALID 평가"):
                params = dict(BUDGET, source=dict(kind="collection", asset_id=source), profile=PROFILE,
                              methods=["c5"], start="direct", gyro_nn="legacy_uncapped", filter_variants=[VARIANT], evaluate_valid=True)
                job = origin.ok("jobs", dict(kind="train_group", request_id=secrets.token_hex(16),
                                             target_node_id=node, params=params))
                result = finished(origin, "jobs/" + job["job_id"], "succeeded", 900)["result"]
                self.assertEqual(result["node_id"], node)
                selected = [c for c in result["children"] if not c["dependency_only"]]
                self.assertEqual([c["method"] for c in selected], ["c5"])
                child = selected[0]
                self.assertEqual(child["status"], "done", child.get("error"))
                request = target.ok("/api/stage9/jobs/" + child["local_id"])["request"]
                recorded = dict(start="direct", gyro_nn="legacy_uncapped", **VARIANT)
                self.assertEqual({k: request[k] for k in recorded}, recorded)
                model, evaluation = child["result_asset_id"], child["evaluation"]
                self.assertEqual(evaluation["state"], "complete", evaluation.get("error"))
                self.assertEqual(evaluation["windows"], 2)

            with timed("원본에서 모델과 VALID 결과 가져오기"):
                run_id = bring(origin, "training_result", model)["local_id"]
                run = origin.state / "runs" / run_id
                config = json.loads((run / "config.json").read_bytes())
                self.assertEqual({k: config[k] for k in recorded}, recorded)
                saved = run / "evaluation"
                self.assert_evaluation_asset(saved, model, evaluation["asset_id"])
                marker = json.loads((saved / "result.json").read_bytes())
                self.assertEqual({k: marker["options"][k] for k in recorded}, recorded)
                self.assertEqual(marker["evaluated_by"]["node_id"], node)
                self.assertEqual(marker["checkpoint_sha256"], child["checkpoint_sha256"])
                original = shutil.copytree(saved, pair.root / "first-evaluation")

            with timed("원격 재평가 및 VALID 배열 비트 비교"):
                job = origin.ok("jobs", dict(kind="evaluate_model", request_id=secrets.token_hex(16),
                                target_node_id=node, params=dict(model_asset_id=model, threads=1, force=True)))
                result = finished(origin, "jobs/" + job["job_id"], "succeeded", 600)["result"]
                self.assertEqual(result["node_id"], node)
                self.assertEqual(result["assets"], {"model": model, "source": source})
                outcome = result["run"]
                self.assertEqual(outcome["checkpoint_sha256"], child["checkpoint_sha256"])
                again = outcome["evaluation"]
                self.assertEqual(again["state"], "complete", again.get("error"))
                self.assertNotEqual(again["asset_id"], evaluation["asset_id"])
                self.assertEqual(bring(origin, "evaluation_result", again["asset_id"])["local_id"], run_id)
                self.assert_evaluation_asset(saved, model, again["asset_id"])
                comparison = compare(saved, original)
                self.assertTrue(comparison["bit_identical"], comparison)

            with timed("원본에서 실험 비교 및 CSV 내보내기"):
                query = urlencode(dict(gyro_profile=PROFILE, mag_profile=PROFILE, include_stage9="true"))
                matrix = origin.ok("/api/experiments/matrix?" + query)
                matches = [c for c in matrix["conditions"] if c["config"].get("stage9_run") == run_id
                           and c["config"]["initial"] == "direct"]
                self.assertEqual(len(matches), 1, matrix["stage9_warnings"])
                condition = matches[0]
                self.assertEqual(condition["config"]["stage9_sha256"], child["checkpoint_sha256"])
                experiment = origin.ok("/api/experiments", dict(name="가져온 모델 비교", collection_id=collection,
                                       split="TEST", conditions=matches, reference_id=condition["id"], workers=1))
                path = "/api/experiments/" + experiment["id"]
                record = finished(origin, path, "done", 180)
                self.assertEqual(record["failed"], 0)
                results = origin.ok(path + "/results")
                self.assertEqual(results["common_windows"], 2)
                export = Request(f"http://{LOCAL}:{origin.port}{path}/windows.csv", headers={"Cookie": origin.cookie})
                with urlopen(export, timeout=30) as reply:
                    rows = list(csv.DictReader(StringIO(reply.read().decode("utf-8-sig"))))
                self.assertEqual(len(rows), 2)
                for row in rows:
                    self.assertEqual(row["condition_id"], condition["id"])
                    self.assertEqual(row["stage9_feature_sources"], "mag_check")
                    self.assertEqual(row["stage9_injection"], "gain_sigmoid")
                    self.assertEqual((row["stage9_start"], row["stage9_gyro_nn"]), ("direct", "legacy_uncapped"))
