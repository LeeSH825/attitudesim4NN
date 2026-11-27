"""Filter process lifecycle, per-window state and concurrency across collection members."""

from contextlib import closing
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from checks.test_web_filters import rotating_window
from stage2_web.collections import create_collection
from stage2_web.experiment_limits import worker_limits
from stage2_web.experiment_metrics import evaluate_window
from stage2_web.experiments import ExperimentManager, _implementation_hash
from stage2_web.experiment_worker import EvaluationProcess, WorkerExited


class ParallelExperimentTest(unittest.TestCase):
    @unittest.skipIf(worker_limits()["max_workers"] < 2, "requires two available CPUs")
    def test_two_dataset_windows_in_flight_at_pause(self):
        with TemporaryDirectory() as directory:
            store = SimpleNamespace(folder=Path(directory))
            collection = create_collection(store, {"name": "창 병렬 평가",
                "dataset_ids": ["sample-3600s", "sample-600s"], "ratios": {"TRAIN": 0, "VALID": 100, "TEST": 0}})
            config = {"initial": "direct", "gyro_profile": "MTI2_COMMON_SPEC", "mag_profile": "MTI2_COMMON_SPEC"}
            pending, release, lock = Event(), Event(), Lock()
            widths = []

            def evaluate(folder, inputs, config, common_start, *, needs_torch):
                with lock:
                    widths.append(inputs["window_s"])
                    if len(widths) == 2:
                        pending.set()
                self.assertTrue(release.wait(15))
                return {"common_samples": inputs["window_s"]}, b"trace"

            with closing(ExperimentManager(store)) as manager:
                with patch.object(EvaluationProcess, "evaluate", side_effect=evaluate):
                    spec = manager.create({"collection_id": collection["id"], "split": "VALID", "workers": 2,
                        "reference_id": "a", "conditions": [{"id": "a", "label": "Raw", "config": config}]})
                    manager.start()
                    try:
                        self.assertTrue(pending.wait(15))
                        self.assertCountEqual(widths, [600, 3600])
                        manager.transition(spec["id"], "pause")
                    finally:
                        release.set()
            with closing(ExperimentManager(store)) as manager:
                self.assertEqual(manager.get(spec["id"])["completed"], 2)
                self.assertEqual(manager.get(spec["id"])["status"], "paused")
                self.assertEqual({r["dataset_id"] for r in manager.rows(spec["id"])},
                                 {"sample-600s", "sample-3600s"})

    def test_child_reuses_process_and_resets_prepared_window(self):
        cfg = {"initial": "direct", "gyro_profile": "test", "mag_profile": "test"}
        with TemporaryDirectory() as directory, closing(EvaluationProcess(_implementation_hash())) as worker:
            pid = None
            for seconds in (64, 70):
                folder = Path(directory) / str(seconds)
                folder.mkdir()
                inputs = rotating_window(folder, seconds)
                for initial in ("direct", "raw60"):
                    config = {**cfg, "initial": initial}
                    metrics, packed = worker.evaluate(folder, inputs, config, 60, needs_torch=False)
                    expected_metrics, expected = evaluate_window(folder, inputs, config, 60)
                    self.assertEqual(metrics["common_samples"], expected_metrics["common_samples"])
                    with np.load(BytesIO(packed)) as trace:
                        np.testing.assert_allclose(trace["q_est_wxyz"], expected["q_est_wxyz"], atol=1e-12)
                if pid is not None:
                    self.assertEqual(worker.process.pid, pid)
                pid = worker.process.pid

    def test_child_rejects_changed_implementation_before_evaluation(self):
        with closing(EvaluationProcess("older implementation")) as worker:
            with self.assertRaisesRegex(WorkerExited, "구현이 변경"):
                worker.evaluate(Path("."), {}, {}, 0, needs_torch=False)


if __name__ == "__main__":
    unittest.main()
