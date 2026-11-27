"""저장된 평가를 삭제할 때 캐시 공유와 진행 중 작업의 경합을 확인한다."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from stage2_web.collections import CollectionConflictError, create_collection
from stage2_web.experiments import ExperimentManager


class ExperimentDeleteTest(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.store = SimpleNamespace(folder=Path(folder))
        self.manager = ExperimentManager(self.store)
        self.addCleanup(lambda: self.manager.close())

    def test_delete_old_record_and_only_its_unshared_cache(self):
        db = self.manager.db
        for identifier in ("a" * 32, "b" * 32):
            spec = json.dumps({"name": identifier, "implementation_sha256": "older implementation"})
            db.execute("INSERT INTO experiments(id, spec, status) VALUES(?, ?, 'paused')", (identifier, spec))
        db.executemany("INSERT INTO evaluations VALUES(?, '{}', ?)", [(key, b"trace") for key in ("own", "shared")])
        db.executemany("INSERT INTO results VALUES(?, 'data', 0, ?, '{}', ?)", [
            ("a" * 32, "a1", "own"), ("a" * 32, "a2", "shared"), ("a" * 32, "a3", None),
            ("b" * 32, "b1", "shared")])
        db.commit()

        self.manager.delete("a" * 32)
        with self.assertRaises(FileNotFoundError):
            self.manager.get("a" * 32)
        self.assertEqual([tuple(row) for row in db.execute("SELECT experiment, cache_key FROM results")],
                         [("b" * 32, "shared")])
        self.assertEqual([tuple(row) for row in db.execute("SELECT cache_key, trace FROM evaluations")],
                         [("shared", b"trace")])
        self.manager.delete("b" * 32)
        self.assertEqual(db.execute("SELECT count(*) FROM evaluations").fetchone()[0], 0)

    def test_inflight_evaluation_cannot_recreate_deleted_rows(self):
        collection = create_collection(self.store, {"name": "검사", "dataset_ids": ["sample-600s"],
                                       "ratios": {"TRAIN": 0, "VALID": 100, "TEST": 0}})
        payload = {"collection_id": collection["id"], "split": "VALID", "reference_id": "a",
                   "workers": 1, "request_id": "f" * 32,
                   "conditions": [{"id": "a", "label": "MEKF", "config": {
                       "initial": "direct", "gyro_profile": "MTI2_COMMON_SPEC", "mag_profile": "MTI2_COMMON_SPEC"}}]}
        identifier = self.manager.create(payload)["id"]
        entered, release = Event(), Event()

        def delayed(*args, **kwargs):
            entered.set()
            self.assertTrue(release.wait(10))
            return {"common_samples": 600}, b"late trace"

        with patch("stage2_web.experiments.EvaluationProcess.evaluate", side_effect=delayed):
            self.manager.start()
            try:
                self.assertTrue(entered.wait(10))
                self.manager.delete(identifier)
                with self.assertRaises(FileNotFoundError):
                    self.manager.get(identifier)
                with self.assertRaises(CollectionConflictError):
                    self.manager.create(payload)
            finally:
                release.set()
        # Close waits for the in-flight evaluator to hand its result back.
        self.manager.close()
        self.manager = ExperimentManager(self.store)
        self.assertEqual(self.manager.list(), [])
        for table in ("results", "evaluations"):
            self.assertEqual(self.manager.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0], 0)
