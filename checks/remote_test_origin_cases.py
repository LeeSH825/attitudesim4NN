"""원본 PC와 노드 평가의 배열, 등록, 대체 계산을 실제 작은 체크포인트로 대조한다."""

from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from checks.batch_fixtures import isolated_layout
from checks.remote_test_equivalence import NODE, REPO
from checks.test_gracefo_test_evaluation import MODEL, fixture, trained
from srcs.datasets.metadata import sha256_file
from stage2_web import heldout_evaluation as heldout
from stage2_web.cluster import artifacts, imports
from stage2_web.runs import RunStore, read_json, write_json


class RemoteTestOriginCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layout = cls.enterClassContext(isolated_layout())
        cls.dataset = fixture(cls.layout)
        cls.selected = trained(cls.layout, cls.dataset)
        cls.model = cls.layout.runs / "web_stage9" / MODEL
        dataset = cls.layout.jobs / cls.dataset / "data/stage3"
        output = cls.layout.state / "comparison"
        command = [sys.executable, "-B", "-m", "checks.remote_test_equivalence",
                   str(dataset), str(cls.model), str(output)]
        report = subprocess.check_output(command, cwd=REPO)
        cls.report = json.loads(report)
        cls.remote = Path(cls.report["node_result"]).parent
        cls.store = RunStore(cls.layout.runtime, start=False, layout=cls.layout)
        cls.addClassCleanup(cls.store.close)

    def test_bitwise_arrays_and_report(self):
        report = self.report
        self.assertGreater(report["arrays"], 0)
        self.assertEqual(report["windows"], 1)
        self.assertIn("attitude.npz", report["files"])
        self.assertEqual(report["max_difference"], 0)
        result = read_json(self.remote / "result.json")
        author = result["evaluated_by"]
        self.assertEqual(set(author), {"node_id", "app_version", "numpy", "torch", "threads", "seconds"})
        self.assertEqual(author["node_id"], NODE)
        self.assertEqual(author["threads"], read_json(Path(report["local_result"]))["threads"])
        self.assertGreater(author["seconds"], 0)
        print(f"TEST 결과 자산 {report['result_bytes']} bytes, 배열 {report['arrays']}개, 최대 차이 0")

    def _runtime(self, case, state=None):
        model = sha256(case.encode()).hexdigest()
        local = imports.local_run_id(model)
        folder = self.layout.runs / local
        shutil.copytree(self.model, folder)
        self.assertFalse((folder / "test-evaluation.json").exists())
        cfg = read_json(folder / "config.json")
        write_json(folder / "config.json", dict(cfg, run_settings={}))
        info = dict(source="cluster_cache", origin=dict(node_id=NODE, run_id="web_stage9/" + MODEL))
        alias = dict(kind="training", origin_node_id=NODE, local_id=MODEL, scope="training",
                     summary={"test_evaluation": state} if state else {})
        def action(name, body):
            return {"jobs": []} if name == "list_jobs" else {"assets": [{"aliases": [alias]}]}

        rt = SimpleNamespace(training=self.store.training, action=action,
                             cache=SimpleNamespace(lease=lambda *_: nullcontext((folder, info, {}))))
        return rt, model, local, folder

    def test_failure_cancel_and_absent_asset_fall_back(self):
        for state, reason in (("failed", "node_failed"), ("skipped", "node_cancelled"), (None, "no_result")):
            with self.subTest(state=state):
                rt, model, local, folder = self._runtime(reason, state)
                with patch.object(imports, "_latest_evaluation", return_value=None):
                    imports._receive_test(rt, dict(asset_id=model, kind="training_result"), dict(local_id=local))
                marker = read_json(folder / "test-evaluation.json")
                self.assertEqual((marker["state"], marker["fallback"]["reason"]), ("complete", reason))
                self.assertEqual(read_json(Path(marker["result_path"]))["fallback"], marker["fallback"])

    def test_confirmed_original_job_without_test_is_evaluated_normally(self):
        from urllib.parse import parse_qs

        for case in ("single", "group", "requested", "unknown"):
            with self.subTest(case=case):
                rt, model, local, folder = self._runtime("original-job-" + case)
                inputs = dict(source="a" * 64)
                if case == "requested":
                    inputs["test_windows"] = "b" * 64
                run = dict(result_asset_id=model if case != "unknown" else "c" * 64)
                if case == "group":
                    job = dict(kind="train_group", result=dict(node_id=NODE, local_id="d" * 32,
                               children=[dict(run, local_id=MODEL)], assets=inputs))
                else:
                    job = dict(kind="train_single", result=dict(node_id=NODE, local_id=MODEL, run=run, assets=inputs))
                other = dict(kind="train_single", result=dict(node_id=NODE, local_id="e" * 32,
                             run=dict(result_asset_id=model), assets=dict(source="a" * 64)))
                catalog = rt.action

                def action(name, body):
                    if name == "catalog":
                        return catalog(name, body)
                    self.assertEqual(name, "list_jobs")
                    query = parse_qs(body["query"])
                    self.assertEqual(query["target"], [NODE])
                    return (dict(jobs=[job], next_cursor=None) if "cursor" in query
                            else dict(jobs=[other], next_cursor="8"))

                rt.action = action
                other_result = "f" * 64 if case in ("single", "group") else None
                with patch.object(imports, "_latest_evaluation", return_value=other_result) as lookup, patch.object(
                        heldout, "returned_model", wraps=heldout.returned_model) as returned:
                    imports._receive_test(rt, dict(asset_id=model, kind="training_result"), dict(local_id=local))
                marker = read_json(folder / "test-evaluation.json")
                result = read_json(Path(marker["result_path"]))
                self.assertEqual(marker["state"], "complete")
                if case in ("single", "group"):
                    lookup.assert_not_called()
                    returned.assert_called_once_with(rt, local, fallback=None)
                    self.assertNotIn("fallback", marker)
                    self.assertNotIn("fallback", result)
                else:
                    lookup.assert_called_once_with(rt, model, "test_evaluation_result")
                    self.assertEqual(marker["fallback"]["reason"], "no_result")
                    self.assertEqual(result["fallback"], marker["fallback"])

    def test_cached_model_without_catalog_read_permission(self):
        from stage2_web.cluster.errors import ClusterError

        rt, model, local, folder = self._runtime("catalog-denied")
        rt.agent = SimpleNamespace(store=SimpleNamespace(read=lambda: dict(permissions=[])))
        imported = dict(state="imported", local_id=local, kind="training_result")
        with patch.object(rt, "action", side_effect=ClusterError("permission_denied", 403)), patch.object(
                imports, "_bring", return_value=imported) as bring:
            self.assertEqual(imports.bring(rt, dict(asset_id=model, kind="training_result")), imported)
        bring.assert_called_once()
        marker = read_json(folder / "test-evaluation.json")
        self.assertEqual((marker["state"], marker["fallback"]["reason"]), ("complete", "no_result"))

    def _asset(self, root, model):
        files = [dict(path=p.name, bytes=p.stat().st_size, sha256=sha256_file(p)) for p in root.iterdir()]
        return artifacts.asset_manifest("test_evaluation_result", "orbit-studio-test-evaluation/1",
                                        files, {"training_result": model})

    def _result_cache(self, rt, model, root, wire):
        model_lease = rt.cache.lease
        aid = sha256(wire).hexdigest()

        def lease(key, kind):
            if key == aid and kind == "test_evaluation_result":
                return nullcontext((root, {"source": "cluster_cache"}, {"training_result": model}))
            self.assertEqual((key, kind), (model, "training_result"))
            return model_lease(key, kind)

        rt.cache = SimpleNamespace(lease=lease, root_for=lambda _: root, _read_manifest=lambda *_: wire)
        return aid

    def test_rejected_result_triggers_origin_calculation(self):
        for case in ("array", "window_ids", "checkpoint_sha256", "noise_by_dataset", "member_windows"):
            with self.subTest(case=case):
                rt, model, local, folder = self._runtime(case)
                root = self.layout.state / ("returned-" + case)
                shutil.copytree(self.remote, root)
                doc = read_json(root / "result.json")
                if case == "window_ids":
                    doc["window_ids"].pop()
                elif case == "checkpoint_sha256":
                    doc["checkpoint_sha256"] = "f" * 64
                elif case == "noise_by_dataset":
                    doc["noise_by_dataset"][doc["dataset_id"]]["mag_uT"] += 1
                elif case == "member_windows":
                    doc["members"][0]["window_ids"].pop()
                write_json(root / "result.json", doc)
                wire = self._asset(root, model)
                if case == "array":
                    with (root / "attitude.npz").open("ab") as stream:
                        stream.write(b"!")
                aid = self._result_cache(rt, model, root, wire)
                with patch.object(imports, "_latest_evaluation", return_value=aid), patch.object(
                        imports, "_bring", return_value={"state": "imported"}), patch.object(
                        heldout, "_calculate", wraps=heldout._calculate) as calculate:
                    imports._receive_test(rt, dict(asset_id=model, kind="training_result"), dict(local_id=local))
                calculate.assert_called_once()
                marker = read_json(folder / "test-evaluation.json")
                self.assertEqual((marker["state"], marker["fallback"]["reason"]), ("complete", "rejected"))
                self.assertNotEqual(marker["id"], doc["id"])
                self.assertEqual(read_json(Path(marker["result_path"]))["fallback"], marker["fallback"])

    def test_receive_once_with_different_origin_local_id(self):
        from stage2_web.cluster.errors import ClusterError

        rt, model, local, folder = self._runtime("accepted")
        doc = read_json(self.remote / "result.json")
        self.assertNotEqual(doc["dataset_id"], self.dataset)
        wire = self._asset(self.remote, model)
        manifest = artifacts.read_asset_manifest(wire)
        aid = self._result_cache(rt, model, self.remote, wire)
        journal = self.layout.runtime / "test-evaluations/openings.jsonl"
        with patch.object(heldout, "_calculate", side_effect=AssertionError("원본에서 다시 계산함")):
            with (patch.object(rt, "action", side_effect=ClusterError("coordinator_reconnecting", 503)),
                  patch.object(imports, "_latest_evaluation", return_value=aid),
                  patch.object(imports, "_bring", return_value={"state": "imported"})):
                imports._receive_test(rt, dict(asset_id=model, kind="training_result"), dict(local_id=local))
            summary = read_json(folder / "test-evaluation.json")
            before = journal.read_bytes()
            stamp = (folder / "test-evaluation.json").stat().st_mtime_ns
            self.assertEqual(heldout.accept_node_result(rt.training, local, self.remote, manifest), summary)
        self.assertEqual(before, journal.read_bytes())
        self.assertEqual(stamp, (folder / "test-evaluation.json").stat().st_mtime_ns)
        self.assertEqual(read_json(folder / "test-evaluation.json"), summary)
        received = read_json(Path(summary["result_path"]))
        self.assertEqual(received, dict(doc, result_path=summary["result_path"], received_at=received["received_at"]))
        history = heldout.opened_history(self.store, None, doc["manifest_sha256"])
        entry, = (r for r in history if r["id"] == doc["id"])
        self.assertEqual(entry["evaluated_by"], doc["evaluated_by"])
        self.assertEqual(entry["opened_at"], doc["opened_at"])
        self.assertEqual(entry["received_at"], received["received_at"])
        changed = self.layout.state / "damaged-second-receipt"
        shutil.copytree(self.remote, changed)
        with (changed / "attitude.npz").open("ab") as stream:
            stream.write(b"!")
        with self.assertRaises(heldout.NodeResultMismatch):
            heldout.accept_node_result(rt.training, local, changed, manifest)
        self.assertEqual(before, journal.read_bytes())
