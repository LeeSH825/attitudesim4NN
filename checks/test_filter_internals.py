"""Verify traced replays, optional neural observations, cache reuse and concurrent workbench reads."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from importlib.util import find_spec
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from checks.compare_options_fixture import PROFILE, _dataset
from srcs.configs.paths import StorageLayout, current_layout, set_layout
from stage2_web import experiments, filter_analysis, filter_internals as internals
from stage2_web.collections import CollectionConflictError, create_collection
from stage2_web.filter_data import prepare_window
from stage2_web.filter_options import parse_filter_config


class ReplayIdentity(unittest.TestCase):
    def test_replays_reserve_independent_worker_slots(self):
        from stage2_web.cluster.resources import REPLAY_MEMORY_MIB, ResourceLedger

        store = SimpleNamespace(resources=ResourceLedger(2, 2 * REPLAY_MEMORY_MIB))
        meet = Barrier(2)

        def request(identifier):
            with internals._replay_slot(store, identifier):
                meet.wait(timeout=5)
                used = store.resources.heartbeat()["cpu_reserved"]
                meet.wait(timeout=5)
                return used

        with ThreadPoolExecutor(2) as pool:
            self.assertEqual(list(pool.map(request, ["workbench", "experiment"])), [2, 2])
        self.assertEqual(store.resources.heartbeat()["cpu_reserved"], 0)

    def test_internals_modules_stay_out_of_the_experiment_fingerprint(self):
        # Viewing internals or curves must never invalidate stored experiments.
        hashed = []
        original = experiments.sha256_file

        def record(path):
            hashed.append(Path(path).name)
            return original(path)

        with patch.object(experiments, "sha256_file", record):
            experiments._implementation_hash()
        self.assertIn("filter_analysis.py", hashed)
        self.assertIn("stage9_checkpoints.py", hashed)
        self.assertIn("data.py", hashed)
        for name in ("filter_internals.py", "filter_internals_worker.py", "training_curves.py"):
            self.assertNotIn(name, hashed)

    def test_filter_changes_invalidate_experiment_identity(self):
        from srcs.datasets.metadata import sha256_file

        current = experiments._implementation_hash()
        for changed in ("filter_options.py", "filter_analysis.py", "mag_gate.py"):
            def digest(path):
                return "0" * 64 if path.name == changed else sha256_file(path)

            with self.subTest(changed=changed), patch.object(experiments, "sha256_file", side_effect=digest):
                self.assertNotEqual(experiments._implementation_hash(), current)

    def test_angular_bound_and_equivalent_quaternion_signs(self):
        saved = dict(time_s=np.array([1.]), q_est_wxyz=np.array([[1., 0., 0., 0.]]))
        for angle in (0., 0.9e-8, 1.1e-8):
            q = -np.array([[np.cos(angle / 2), np.sin(angle / 2), 0., 0.]])
            candidate = dict(attitude_time_s=saved["time_s"], q_est_wxyz=q)
            if angle <= 1e-8:
                self.assertAlmostEqual(internals._verify_attitude(candidate, saved), angle, delta=1e-17)
            else:
                with self.assertRaises(CollectionConflictError):
                    internals._verify_attitude(candidate, saved)


@unittest.skipUnless(find_spec("torch"), "신경망 필터 검증에 PyTorch가 필요합니다.")
class FilterInternals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from srcs.filters.split_gain import build_gain
        from srcs.sensors.calibration import build_sensor
        from srcs.training.artifacts import save_checkpoint

        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        stack.callback(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        root = Path(stack.enter_context(TemporaryDirectory())).resolve()
        layout = StorageLayout(root / "runtime", root, analysis=root / "analysis")
        layout.runtime.mkdir()
        layout.analysis.mkdir()
        stack.callback(set_layout, current_layout())
        set_layout(layout)
        cls.store = SimpleNamespace(folder=layout.runtime, layout=layout)
        sample = root / "data/stage3_sample/window_600s"
        _dataset(sample, 600, ["TRAIN"], rotating=True, first=1)
        manifest = json.loads((sample / "manifest.json").read_bytes())
        manifest["source_parent_id"] = "internals-fixture"
        (sample / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        cls.folder, cls.manifest = prepare_window(sample, manifest, PROFILE, 0)
        collection = create_collection(cls.store, dict(name="필터 내부 값", dataset_ids=["sample-600s"],
                                                      ratios=dict(TRAIN=0, VALID=0, TEST=100)))
        weights = root / "weights"
        stack.enter_context(patch.dict(os.environ, BEE1012_WEIGHTS_DIR=str(weights)))
        cls.checkpoint = weights / "600s" / PROFILE / "PROPOSED.pt"
        cls.checkpoint.parent.mkdir(parents=True)
        norm = dict(gmean=[0., 0., 0.], gstd=[1., 1., 1.], gyro_cap_rad_s=0.1,
                    mmean=[0., 0., 0.], mstd=[1., 1., 1.], affine_C=torch.eye(3, dtype=torch.float64),
                    affine_d=[0.1, 0.2, -0.1], fieldscale=30., alpha=1.)
        options = dict(feature_sources=["mag_check"], injection="gain_sigmoid")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            sensor, gain = build_sensor(norm), build_gain(norm, True, options=options)
            with torch.no_grad():
                gain.split.gate_m.weight[:, -8:].fill_(0.05)
            save_checkpoint(cls.checkpoint, dict(norm=norm, gain=gain.state_dict(), sensor=sensor.state_dict(),
                                                 options=options))

        raw = dict(gyro_profile=PROFILE, mag_profile=PROFILE, initial="direct", q0=[0.99, 0.1, 0., 0.])
        corrected = dict(gyro_profile=PROFILE, mag_profile=PROFILE, initial="raw60",
                         gyro_model="PROPOSED", mag_model="PROPOSED")
        split = dict(corrected, baseline="split_kalmannet", split_gain="checkpoint", split_model="PROPOSED", film=True)
        cls.params = {"raw": raw, "corrected": corrected, "split": split,
                      "calibrated_mekf": dict(corrected, initial="calibrated60"),
                      "calibrated_split": dict(split, initial="calibrated60")}
        cls.payload = dict(collection_id=collection["id"], workers=1, split="TEST",
                    raw_noise=dict(gyro=dict(mode="dataset"), mag=dict(mode="dataset")), reference_id="raw",
                           conditions=[dict(id=k, label=k, config=v) for k, v in cls.params.items()])
        cls.manager = experiments.ExperimentManager(cls.store)
        stack.callback(cls.manager.close)
        cls.experiment = cls.manager.create(cls.payload)["id"]
        cls.manager.start()
        cls.wait(cls.experiment)

    @classmethod
    def wait(cls, experiment):
        deadline = monotonic() + 180
        while monotonic() < deadline:
            record = cls.manager.get(experiment)
            if record["status"] == "done" and record["failed"] == 0:
                return
            if record["status"] in ("failed", "done"):
                raise AssertionError([r["error"] for r in cls.manager.rows(experiment)])
            sleep(0.05)
        raise AssertionError("실험 시간 초과")

    def read(self, condition, *, hidden=False, experiment=None):
        return internals.experiment_internals(self.manager, experiment or self.experiment,
                                             "sample-600s", 0, condition, hidden=hidden)

    def test_calibrated_replay_matches_saved_experiment(self):
        for name in ("calibrated_mekf", "calibrated_split"):
            with self.subTest(condition=name):
                response = self.read(name)
                self.assertEqual(response["time_s"], list(range(61, 601)))
                self.assertLessEqual(response["max_difference_rad"], 1e-8)
                print(f"600 s {name} replay: {response['max_difference_rad']:.16g} rad")

    def test_replay_and_cache_content(self):
        for name, start in (("raw", 1), ("corrected", 61), ("split", 61)):
            with self.subTest(condition=name):
                original = self.manager._trace_row(self.experiment, "sample-600s", 0, name)
                response = self.read(name)
                self.assertEqual(response["time_s"], list(range(start, 601)))
                self.assertLessEqual(response["max_difference_rad"], 1e-8)
                self.assertEqual(response["hidden"], {})
                series = response["series"]
                if name == "split":
                    self.assertTrue(response["hidden_available"])
                    self.assertTrue(np.all((np.array(series["gain_factor"]) > 0) & (np.array(series["gain_factor"]) < 1)))
                    self.assertGreater(np.std(series["gain_factor"]), 0)
                    self.assertEqual(np.shape(series["mag_check"]), (540, 2))
                    self.assertEqual(np.shape(series["projected_mag"]), (540, 8))
                else:
                    self.assertFalse(response["hidden_available"])
                    self.assertNotIn("mag_check", series)
                    self.assertNotIn("gain_factor", series)
                    with np.load(BytesIO(original["trace"]), allow_pickle=False) as saved:
                        np.testing.assert_array_equal(series["bias_deg_h"], np.rad2deg(saved["bias_est_rad_s"]) * 3600)
                if name != "raw":
                    self.assertTrue((np.array(series["mag_variance_uT2"]) > 0).all())
                    self.assertEqual(np.shape(series["gyro_correction_deg_s"]), (540, 3))

                folder = self.store.layout.analysis / "internals" / self.experiment
                path = folder / ("0-" + experiments.fingerprint(["sample-600s", 0, name, original["cache_key"]]) + ".npz")
                with np.load(path, allow_pickle=False) as archive:
                    self.assertEqual(archive["dataset_id"].item(), "sample-600s")
                    self.assertEqual(archive["window_id"].item(), 0)
                    self.assertEqual(archive["condition_id"].item(), name)
                    self.assertTrue({"dataset_id", "window_id", "condition_id"}.isdisjoint(series))
                    self.assertFalse(any(k.startswith("hidden_") for k in archive))
                    if name == "split":
                        np.testing.assert_array_equal(archive["gain_factor"], series["gain_factor"])
                print(f"600 s {name}: {path.stat().st_size} bytes, {response['max_difference_rad']:.16g} rad")
                with (patch.object(internals, "_replay", side_effect=AssertionError("캐시 미사용")),
                      patch.object(internals, "_replay_slot", side_effect=AssertionError("캐시 읽기 중 자원 예약"))):
                    self.assertEqual(self.read(name), response)
                self.assertEqual(original["trace"], self.manager._trace_row(self.experiment, "sample-600s", 0, name)["trace"])

    def test_existing_evaluation_reuse_and_delete(self):
        from stage2_web.server import Handler

        with patch.object(experiments.EvaluationProcess, "evaluate", side_effect=AssertionError("평가 캐시 미사용")):
            experiment = self.manager.create(self.payload)["id"]
            self.wait(experiment)
        self.assertTrue(all(row["cached"] for row in self.manager.rows(experiment)))
        path = self.store.layout.analysis / "internals" / experiment
        route = "/api/experiments/" + experiment
        request = SimpleNamespace(store=self.store, command="GET", _json=lambda status, body: (status, body))
        with patch.object(self.store, "experiments", self.manager, create=True):
            status, trace = Handler._experiment_request(request, route + "/internals",
                                                       "dataset_id=sample-600s&window_id=0&condition_id=raw")
            self.assertEqual(status, 200)
            self.assertLessEqual(trace["max_difference_rad"], 1e-8)
            self.assertTrue(list(path.glob("*.npz")))
            request.command = "DELETE"
            self.assertEqual(Handler._experiment_request(request, route, ""), (200, {"id": experiment}))
        self.assertFalse(path.exists())
        with self.assertRaises(FileNotFoundError):
            self.manager.get(experiment)

    def test_changed_checkpoint_and_attitude_rejected(self):
        from srcs.training.artifacts import load_checkpoint, save_checkpoint

        self.read("split")
        original = self.checkpoint.read_bytes()
        try:
            other = load_checkpoint(self.checkpoint)
            other["gain"]["split.gate_m.bias"].add_(1.)
            save_checkpoint(self.checkpoint, other)
            with self.assertRaisesRegex(CollectionConflictError, "체크포인트"):
                self.read("split")
        finally:
            self.checkpoint.write_bytes(original)

        with patch.object(internals, "_replay", wraps=internals._replay) as replay:
            damaged = {"attitude_time_s": np.array([1.]), "q_est_wxyz": np.array([[0., 1., 0., 0.]])}
            replay.return_value = damaged
            with self.assertRaisesRegex(CollectionConflictError, "저장된 결과"):
                self.read("raw", hidden=True)

    def test_concurrent_replays_and_workbench(self):
        config = parse_filter_config(self.params["split"], self.manifest["window_s"])

        def workbench():
            return filter_analysis.analyze_window(self.folder, self.manifest, config=config)

        def hidden():
            return self.read("split", hidden=True)

        def workbench_hidden():
            return internals.workbench_internals(self.folder, self.manifest, config, hidden=True)

        expected = [run() for run in (hidden, workbench_hidden, workbench)]
        with ThreadPoolExecutor(3) as pool:
            futures = [pool.submit(run) for run in (hidden, workbench_hidden, workbench)]
            actual = [f.result() for f in futures]
        self.assertEqual(actual, expected)
        self.assertEqual(set(actual[0]["hidden"]), {"h1", "h2", "f1", "f2", "g1", "g2"})
        self.assertEqual(np.shape(actual[0]["hidden"]["h1"]), (540, 72))
        self.assertEqual(actual[0]["hidden_time_s"], actual[0]["time_s"])
        self.assertEqual(actual[1]["series"], actual[0]["series"])

    def test_long_hidden_trace_and_optional_channels(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            _dataset(root, 601, ["TRAIN"], rotating=True, first=1)
            manifest = json.loads((root / "manifest.json").read_bytes())
            folder, manifest = prepare_window(root, manifest, PROFILE, 0)
            options = dict(self.params["raw"], baseline="split_kalmannet", split_gain="initial", mag_scale_uT=30.)
            config = parse_filter_config(options, manifest["window_s"])
            result = internals.workbench_internals(folder, manifest, config, hidden=True)
        self.assertEqual(len(result["time_s"]), 601)
        self.assertEqual(result["hidden_time_s"], list(range(1, 602, 2)))
        self.assertTrue(all(len(values) == 301 for values in result["hidden"].values()))
        self.assertTrue({"mag_check", "gain_factor"}.isdisjoint(result["series"]))


if __name__ == "__main__":
    unittest.main()
