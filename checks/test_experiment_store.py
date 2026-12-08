"""영속 평가 큐의 원자적 창 저장, 재개, 검증 후 캐시 재사용을 확인한다."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from stage2_web.collections import CollectionConflictError, create_collection
from stage2_web.experiments import ExperimentManager


def evaluated(folder, manifest, config, start, *, needs_torch):
    n = manifest["window_s"]
    q = np.tile([1., 0., 0., 0.], (n, 1))
    trace = BytesIO()
    np.savez_compressed(trace, q_est_wxyz=q, q_true_wxyz=q, time_s=np.arange(1, n + 1),
                        attitude_error_deg=np.zeros(n))
    return {"common_samples": n - start, "common_rmse_deg": 0.}, trace.getvalue()


class ExperimentStoreTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = SimpleNamespace(folder=Path(temp.name))
        collection = create_collection(self.store, {"name": "검사", "dataset_ids": ["sample-600s"],
                                                    "ratios": {"TRAIN": 0, "VALID": 100, "TEST": 0}})
        self.payload = {"collection_id": collection["id"], "split": "VALID", "reference_id": "a", "workers": 1,
                        "conditions": [{"id": "a", "label": "MEKF", "config": {
                            "initial": "direct", "gyro_profile": "MTI2_COMMON_SPEC", "mag_profile": "MTI2_COMMON_SPEC"}}]}
        self.manager = ExperimentManager(self.store)
        self.addCleanup(lambda: self.manager.close())

    def wait(self, identifier, state):
        deadline = monotonic() + 15
        while monotonic() < deadline:
            record = self.manager.get(identifier)
            if record["status"] == state:
                return record
            self.assertNotEqual(record["status"], "failed", record["error"])
            sleep(0.02)
        self.fail("평가 worker가 종료되지 않았습니다.")

    def test_pause_during_window_restart_and_cross_experiment_cache(self):
        entered, release = Event(), Event()

        def delayed(*args, **kwargs):
            entered.set()
            self.assertTrue(release.wait(10))
            return evaluated(*args, **kwargs)

        with patch("stage2_web.experiments.EvaluationProcess.evaluate", side_effect=delayed):
            identifier = self.manager.create(self.payload)["id"]
            self.manager.start()
            try:
                self.assertTrue(entered.wait(10))
                self.manager.transition(identifier, "pause")
            finally:
                release.set()
            self.manager.close()
        self.manager = ExperimentManager(self.store)
        first = self.manager.rows(identifier)
        self.assertEqual(len(first), 1)
        self.assertEqual(self.manager.get(identifier)["status"], "paused")
        self.manager.start()
        with patch("stage2_web.experiments.EvaluationProcess.evaluate", side_effect=evaluated) as run:
            self.manager.transition(identifier, "resume")
            record = self.wait(identifier, "done")
            self.assertEqual(run.call_count, record["total"] - 1)
            row = first[0]
            time = self.manager.trace(identifier, row["dataset_id"], row["window_id"], row["condition_id"])["time_s"]
            np.testing.assert_array_equal(time, np.arange(1, 601))
            second = self.manager.create(self.payload)["id"]
            self.wait(second, "done")
            self.assertEqual(run.call_count, record["total"] - 1)
            self.assertTrue(all(r["cached"] for r in self.manager.rows(second)))

        with patch("stage2_web.experiments.verify_window_inputs", side_effect=CollectionConflictError("변경된 파일")):
            third = self.manager.create(self.payload)["id"]
            rejected = self.wait(third, "done")
        self.assertEqual(rejected["failed"], rejected["total"])
        self.assertTrue(all(row["error"] == "변경된 파일" for row in self.manager.rows(third)))
        self.manager.transition(third, "retry")
        self.assertEqual(self.wait(third, "done")["failed"], 0)

    def test_same_profile_pair_required_and_idempotent_request(self):
        gyro = self.payload["conditions"][0]
        different = {**gyro, "id": "b", "config": {**gyro["config"], "gyro_profile": "BNO086_RAW_REFERENCE"}}
        with self.assertRaisesRegex(ValueError, "동일한"):
            self.manager.preview({**self.payload, "conditions": [gyro, different]})
        request = {**self.payload, "request_id": "a" * 32}
        self.assertEqual(self.manager.create(request)["id"], self.manager.create(request)["id"])
        self.assertEqual(len(self.manager.list()), 1)
        with self.assertRaises(CollectionConflictError):
            self.manager.create({**request, "name": "새 이름"})

    def test_rejects_raw_condition_with_calibrated_start(self):
        allowed = self.payload["conditions"][0]
        invalid = dict(allowed, id="b", config=dict(allowed["config"], initial="calibrated60"))
        with self.assertRaisesRegex(ValueError, "보정"):
            self.manager.create(dict(self.payload, conditions=[allowed, invalid]))
        self.assertEqual(self.manager.list(), [])

    def test_window_common_start_includes_all_selected_conditions_on_retry(self):
        from unittest.mock import Mock

        plain = self.payload["conditions"][0]
        dynamic = [dict(id=k, label=k, config={"initial": "trusted60", "stage9_run": k})
                   for k in ("first-model", "second-model")]
        spec = dict(self.payload, id="example", window_common_start=True, conditions=[plain, *dynamic],
                    gyro_profile="MTI2_COMMON_SPEC", mag_profile="MTI2_COMMON_SPEC")
        records = {i: dict(profiles={}) for i in range(3)}
        source = self.store.folder, {}, records
        starts = [(60, 60), (90, 70), (80, 300)]
        evaluator = Mock()
        with (patch("stage2_web.experiments.verify_window_inputs"),
              patch("stage2_web.experiments.prepare_window", return_value=(self.store.folder, {})),
              patch.object(self.manager, "_running", return_value=True),
              patch.object(self.manager, "_evaluate") as evaluate):
            for i, pair in enumerate(starts):
                evaluator.evaluate.side_effect = [({"tracking_start_s": t}, b"") for t in pair]
                # 한 조건만 재시도해도 이미 끝난 두 조건의 시작 시각을 반영한다.
                self.manager._run_window(spec, dict(window_id=i, common_start_s=60), [plain],
                                         source, None, evaluator, Event())
                self.assertEqual(evaluate.call_args.args[1]["common_start_s"], max(pair))

    def test_offline_worker_only_runs_selected_experiment(self):
        first = self.manager.create(self.payload)["id"]
        second = self.manager.create(self.payload)["id"]
        with patch("stage2_web.experiments.EvaluationProcess.evaluate", side_effect=evaluated):
            self.manager.start(only=second)
            self.wait(second, "done")
        self.assertEqual(self.manager.get(first)["status"], "queued")
        self.assertEqual(self.manager.rows(first), [])
        self.assertNotIn("conditions", self.manager.list()[0])


if __name__ == "__main__":
    unittest.main()
