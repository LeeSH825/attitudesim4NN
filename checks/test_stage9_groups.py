"""여러 필터의 학습 예산, 센서 공유, 대기열 복원을 검사한다."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from stage2_web.collections import CollectionConflictError
from stage2_web.experiment_metrics import matrix_response
from stage2_web.filter_options import DEFAULT_GYRO_SIGMA_RAD_S, DEFAULT_MAG_SIGMA_UT
from stage2_web.stage9_jobs import TrainingJobs


@contextmanager
def source(store, kind, key, *, stage=None):
    yield dict(kind=kind, id=key, label="검사 데이터", profiles=["test"], window_s=80,
               train_windows=4, validation_windows=1, test_windows=1, fingerprint="a" * 64,
               manifest_sha256="b" * 64, split_sha256="c" * 64), store.folder, {}


class Stage9GroupTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = SimpleNamespace(folder=Path(directory.name))
        # 검증 시점과 복원 시점에 대기열의 전체 상태를 확인한다.
        pool = patch("stage2_web.stage9_jobs.ThreadPoolExecutor.submit")
        pool.start()
        self.addCleanup(pool.stop)
        opened = patch("stage2_web.stage9_jobs.training_source", source)
        opened.start()
        self.addCleanup(opened.stop)
        self.output = self.store.folder / "outputs"
        self.manager = TrainingJobs(self.store, self.output)
        self.addCleanup(lambda: self.manager.close())
        self.payload = dict(start="raw60", name="공통 조건", source_kind="dataset", source_id="test", profile="test",
                            batch=2, passes=1, rounds=None, warmup=None, validate_every=2,
                            pretrain_updates=3, threads=1, cache_mib=16)

    def test_all_methods_use_one_sensor_and_the_same_split_schedule(self):
        methods = ["c2", "c3", "c4", "c5", "c6", "c7"]
        group = self.manager.create_group({**self.payload, "methods": methods})
        self.assertEqual(set(group["methods"]), set(methods))
        self.assertEqual(len(group["jobs"]), 6)
        jobs = {job["method"]: job for job in group["jobs"]}
        modes = {"c2": ("sensor", False), "c3": ("raw", False), "c4": ("frozen", False),
                 "c5": ("frozen", True), "c6": ("joint", False), "c7": ("joint", True)}
        for method, job in jobs.items():
            with self.subTest(method=method):
                params = job["request"]
                self.assertEqual((params["mode"], params["features"]), modes[method])
                self.assertFalse(job["dependency_only"])
                expected_parent = jobs["c2"]["id"] if method in ("c4", "c5", "c6", "c7") else None
                self.assertEqual(job.get("depends_on"), expected_parent)
                if method != "c2":
                    self.assertEqual(params["rounds"], 4)
                    self.assertEqual(params["passes"], 1)
                    self.assertEqual(params["batch"], 2)
                    self.assertEqual(params["validate_every"], 2)
                    if method in ("c6", "c7"):
                        self.assertTrue(0 <= params["warmup"] < params["rounds"])
                        self.assertEqual(params["warmup"], jobs["c6"]["request"]["warmup"])
                    else:
                        self.assertEqual(params["warmup"], 0)

    def test_dependency_only_sensor_and_raw_only_restore(self):
        features = self.manager.create_group({**self.payload, "methods": ["c5", "c7"], "rounds": 2, "warmup": 1})
        by_method = {job["method"]: job for job in features["jobs"]}
        self.assertEqual(set(features["methods"]), {"c5", "c7"})
        self.assertEqual(set(by_method), {"c2", "c5", "c7"})
        self.assertTrue(by_method["c2"]["dependency_only"])
        for method in ("c5", "c7"):
            self.assertEqual(by_method[method]["depends_on"], by_method["c2"]["id"])
        self.assertEqual(by_method["c7"]["request"]["warmup"], 1)
        raw = self.manager.create_group({**self.payload, "methods": ["c3"]})
        self.assertEqual([job["method"] for job in raw["jobs"]], ["c3"])
        self.manager.cancel(raw["jobs"][0]["id"])
        self.manager.close()
        self.manager = TrainingJobs(self.store, self.output)
        self.assertEqual({group["id"] for group in self.manager.list_groups()}, {features["id"], raw["id"]})
        self.assertEqual(self.manager.get_group(raw["id"])["jobs"][0]["status"], "cancelled")
        self.assertEqual(self.manager.get_group(features["id"])["jobs"], features["jobs"])

    def test_invalid_method_or_joint_budget_does_not_queue_partial_group(self):
        for overrides in ({"methods": []}, {"methods": ["c3", "invalid"]},
                          {"methods": ["c4", "c4"]},
                          {"methods": ["c3", "c7"], "rounds": 1, "warmup": 1}):
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    self.manager.create_group({**self.payload, **overrides})
                self.assertEqual(self.manager.list_groups(), [])
                self.assertEqual(self.manager.list(), [])

    def test_repeated_request_and_cancelling_the_shared_sensor(self):
        payload = {**self.payload, "methods": ["c3", "c5"], "request_id": "1" * 32}
        group = self.manager.create_group(payload)
        again = self.manager.create_group(payload)
        self.assertEqual(group, again)
        with self.assertRaises(CollectionConflictError):
            self.manager.create_group({**payload, "rounds": 1})
        self.assertEqual(len(self.manager.list()), 3)
        self.manager.cancel(next(job["id"] for job in group["jobs"] if job["method"] == "c2"))
        statuses = {job["method"]: job["status"] for job in self.manager.get_group(group["id"])["jobs"]}
        self.assertEqual(statuses, {"c2": "cancelled", "c3": "queued", "c5": "cancelled"})

    def test_comparison_uses_only_selected_finished_weights_and_raw_reference(self):
        group = self.manager.create_group({**self.payload, "methods": ["c5"]})
        options = dict(gyro_profile="test", mag_profile="test")
        with self.assertRaises(ValueError):
            matrix_response(options, training_group=group)
        job = next(j for j in group["jobs"] if j["method"] == "c5")
        digest = "d" * 64
        job.update(status="done", result={"checkpoint_sha256": digest})
        run = {"id": job["run_id"], "label": "C5", "profile": "test", "checkpoint_sha256": digest,
               "sensor_nn": True, "options": {"start": "calibrated60"}}
        with patch("stage2_web.experiment_metrics.get_stage9_run") as lookup:
            lookup.return_value.public.return_value = run
            matrix = matrix_response(options, training_group=group)["conditions"]
            lookup.assert_called_once_with(run["id"], digest)
            lookup.side_effect = ValueError("체크포인트 변경")
            with self.assertRaisesRegex(ValueError, "체크포인트 변경"):
                matrix_response(options, training_group=group)
        self.assertEqual(matrix[0]["id"], "mekf-raw60-raw")
        for item, start in zip(matrix[1:], ("direct", "raw60", "calibrated60"), strict=True):
            self.assertEqual(item["id"], f"stage9-{start}-{run['id']}")
            self.assertEqual(item["stage9"]["options"]["start"], "calibrated60")
            expected = dict(initial=start, stage9_run=run["id"], stage9_sha256=digest, **options,
                            gyro_sigma_rad_s=DEFAULT_GYRO_SIGMA_RAD_S, mag_sigma_uT=DEFAULT_MAG_SIGMA_UT)
            self.assertEqual(item["config"], expected)

    def test_comparison_includes_each_film_job_in_order(self):
        group = self.manager.create_group({**self.payload, "methods": ["c5"],
                                           "filter_variants": [{}, {"feature_sources": ["physical"]}]})
        jobs = [job for job in group["jobs"] if job["method"] == "c5"]
        self.assertEqual(len(jobs), 2)
        for index, job in enumerate(jobs, 1):
            job.update(status="done", result={"checkpoint_sha256": str(index) * 64})

        def lookup(run_id, digest):
            run = dict(id=run_id, label="FiLM", profile="test", checkpoint_sha256=digest, sensor_nn=True)
            return SimpleNamespace(public=lambda: run)

        with patch("stage2_web.experiment_metrics.get_stage9_run", side_effect=lookup):
            conditions = matrix_response(dict(gyro_profile="test", mag_profile="test"),
                                         training_group=group)["conditions"]
        for start in ("direct", "raw60", "calibrated60"):
            self.assertEqual([row["stage9"]["id"] for row in conditions[1:] if row["config"]["initial"] == start],
                             [job["run_id"] for job in jobs])


if __name__ == "__main__":
    unittest.main()
