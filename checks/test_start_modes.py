"""합성 창으로 필터 시작 자세, 학습 구간과 전체 평가 시계열을 검사한다."""

from argparse import Namespace
from copy import deepcopy
from importlib import import_module
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from checks import compare_options_eval as evaluation
from checks.compare_options_fixture import PROFILE, make_dataset
from checks.compare_options_report import _condition, make_report
from checks.test_split_context_training import _activate_model
from checks.test_web_training_options import GROUP, SOURCE
from srcs.attitude.quaternion import body, qangle
from srcs.datasets.collection_split import fingerprint
from srcs.datasets.metadata import sha256_file, write_json
from srcs.filters.acquisition import initialize_raw60
from srcs.filters.sensor_nn_mekf import corrected_arrays
from srcs.filters.split_filter import run_split
from srcs.filters.split_gain import build_gain
from srcs.sensors.calibration import build_sensor
from srcs.training import runner, sensors
from srcs.training.data import TrainingData, acquisition_for_start, fit_norm, make_batch
from srcs.training.gain import _advance, _sensor_outputs, training_schedule, validate
from srcs.training.options import nondefault_options, option_fields, resolve_options
from stage2_web import stage9_checkpoints, valid_evaluation
from stage2_web.cluster import imports
from stage2_web.stage9_jobs import _group_plan
from stage2_web.stage9_worker import run as run_worker


TMP = Path(__file__).resolve().parents[1] / ".tmp"


class StartOptionsTest(unittest.TestCase):
    def test_default_request_hash_and_option_fields(self):
        # 기준 커밋 f7ddfc3에서 같은 묶음 요청으로 구한 값이다.
        expected = "61fb37ebe25883698cd4bc36d0c3c5143cbfb64d6f7837ce0c7e25a0af857dc2"
        for options in ({}, {"start": "raw60"}):
            self.assertEqual(nondefault_options(options), {})
            self.assertEqual(option_fields(options), {})
        old = json.loads(json.dumps(GROUP))
        plan = _group_plan(old, SOURCE)
        self.assertEqual(plan["request_sha256"], expected)
        for job in plan["jobs"]:
            self.assertEqual(resolve_options(option_fields(job["request"]), features=job["request"]["features"])["start"], "raw60")
        self.assertNotEqual(_group_plan(dict(old, start="raw60"), SOURCE)["request_sha256"], expected)
        for mode in ("direct", "calibrated60"):
            options = {"start": mode}
            self.assertEqual(nondefault_options(options), options)
            self.assertEqual(option_fields(dict(features=False, **options)), options)
        self.assertEqual(_condition({"start": "raw60"}, False), "특징 없음")

    def test_invalid_combinations(self):
        with self.assertRaisesRegex(ValueError, "start"):
            resolve_options({"start": "other"})
        for mode in ("direct", "calibrated60"):
            for sensor_nn, joint in ((False, False), (True, True)):
                with self.subTest(mode=mode, sensor_nn=sensor_nn, joint=joint), self.assertRaisesRegex(
                        ValueError, "[가-힣]"):
                    runner.train(None, None, sensor_nn=sensor_nn, joint=joint, options={"start": mode})
            with self.subTest(pretrain=mode), self.assertRaisesRegex(ValueError, "[가-힣]"):
                runner.pretrain(None, None, options={"start": mode})

    def test_schedule(self):
        ids = [2, 4, 6, 7, 9]
        duration, batch, passes = 100, 2, 2
        args = ids, batch, passes, duration
        self.assertEqual(list(training_schedule(*args)), list(training_schedule(*args, start="raw60")))
        for mode, first in (("direct", 0), ("raw60", 60), ("calibrated60", 60)):
            with self.subTest(mode=mode):
                schedule = list(training_schedule(*args, start=mode))
                offsets = list(range(first, duration, 10))
                lanes = (len(ids) + batch - 1) // batch
                self.assertEqual(len(schedule), passes * lanes * len(offsets))
                for epoch in range(passes):
                    order = np.random.default_rng(11 + epoch).permutation(ids)
                    expected = [(order[j:j + batch].tolist(), off)
                                for j in range(0, len(ids), batch) for off in offsets]
                    start = epoch * len(expected)
                    self.assertEqual(schedule[start:start + len(expected)], expected)


class StartTrajectoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        TMP.mkdir(exist_ok=True)
        temp = TemporaryDirectory(dir=TMP)
        cls.addClassCleanup(temp.cleanup)
        cls.ds = TrainingData(make_dataset(Path(temp.name) / "dataset", duration=100), PROFILE)
        cls.window_id = cls.ds.validation_ids[0]
        window = cls.ds.window(cls.window_id)
        cls.data = dict(window, mag_t_s=np.arange(1, cls.ds.window_s + 1),
                        gyro_t_s=np.arange(1, 10 * cls.ds.window_s + 1) / 10)
        norm = fit_norm(cls.ds)
        torch.manual_seed(29)
        cls.sensor = build_sensor(norm).eval()
        cls.gain = build_gain(norm, context=True).eval()
        with torch.no_grad():
            cls.sensor.gyro.cnn[-1].weight.normal_(std=0.005)
            for axis in cls.sensor.mag.axes:
                axis.output.weight[0].normal_(std=0.03)
            _activate_model(cls.gain)

    @torch.no_grad()
    def _compare_trajectory(self, mode, acquisition, initial):
        first = 0 if mode == "direct" else 60
        parts = [] if first == 0 else [initial["q_prefix"]]
        state = None
        for off in range(first, self.ds.window_s, 30):
            inputs, labels = make_batch(self.ds, [self.window_id], off, min(30, self.ds.window_s - off),
                                        include_qinit=state is None, acquisition=acquisition)
            if state is None:
                expected = [1., 0., 0., 0.] if first == 0 else initial["q60"]
                np.testing.assert_allclose(inputs["qinit"][0], expected, rtol=0, atol=1e-12)
                state = self.gain.initial_state(inputs["qinit"])
            outputs = _sensor_outputs(self.gain, self.sensor, inputs)
            state, q = _advance(self.gain, state, inputs, outputs, labels)
            parts.append(q[0].numpy())
        web = run_split(self.data, self.ds.sigmas, self.gain, self.sensor, chunk_s=30, initial=initial)
        reference = web["qhat_wxyz"]
        np.testing.assert_allclose(np.concatenate(parts), reference, rtol=0, atol=1e-12)
        rms = np.sqrt(np.square(np.rad2deg(qangle(reference, self.data["q_true_wxyz"][1:]))).mean())
        mean, scores = validate(self.gain, self.sensor, self.ds, [self.window_id], start=mode)
        np.testing.assert_allclose([mean, *scores], [rms, rms], rtol=0, atol=1e-12)

    def test_direct_trajectory_and_rms(self):
        with patch.object(self.ds, "acquisition", side_effect=AssertionError("원시 초기화 호출")):
            self._compare_trajectory("direct", acquisition_for_start(self.ds, "direct", self.sensor), "direct")

    def test_calibrated_acquisition_trajectory_and_rms(self):
        data = self.data
        g, m = corrected_arrays(self.sensor, data["gyro_raw_rad_s"], data["mag_raw_uT"], start_s=0)
        expected = initialize_raw60(g, m, data["B_I_uT"], self.ds.sigmas,
                                    gyro_t_s=data["gyro_t_s"], mag_t_s=data["mag_t_s"])
        acquisition = acquisition_for_start(self.ds, "calibrated60", self.sensor)
        actual = acquisition(self.window_id)
        self.assertIs(actual, acquisition(self.window_id))
        for key in ("q_prefix", "q60", "bias60", "P60"):
            np.testing.assert_allclose(actual[key], expected[key], rtol=0, atol=1e-12)
        raw = self.ds.acquisition(self.window_id)
        self.assertGreater(qangle(raw["q60"], expected["q60"]), 1e-6)
        self._compare_trajectory("calibrated60", acquisition, expected)

    def test_raw60_validation(self):
        self._compare_trajectory("raw60", self.ds.acquisition, self.ds.acquisition(self.window_id))

    @torch.no_grad()
    def test_mag_check_raw60_bitwise_against_9ac2fff(self):
        base = TMP / "base-9ac2fff"
        if not (base / "srcs/training/sensors.py").is_file():
            self.skipTest("9ac2fff 기준 사본이 필요합니다.")
        with patch.object(sys, "path", [str(TMP), *sys.path]), patch.object(sys, "dont_write_bytecode", True):
            reference = import_module(f"{base.name}.srcs.training.sensors")
        norm = fit_norm(self.ds)
        for normalization in ("legacy", "spread"):
            with self.subTest(normalization=normalization):
                options = dict(feature_sources=["hidden", "mag_check"], feature_norm=normalization,
                               injection="gain_sigmoid")
                old = build_gain(norm, context=True, options=options)
                new = deepcopy(old)
                expected = reference.refit_context(old, self.sensor, self.ds)
                actual = sensors.refit_context(new, self.sensor, self.ds, start="raw60")
                self.assertEqual(np.asarray(actual).tobytes(), np.asarray(expected).tobytes())
                for key in ("gmean", "gscale", "mmean", "mscale"):
                    self.assertEqual(getattr(new.split, key).numpy().tobytes(),
                                     getattr(old.split, key).numpy().tobytes(), key)

    @torch.no_grad()
    def test_mag_check_constants_use_selected_tracking_priors(self):
        options = dict(feature_sources=["mag_check"], feature_norm="spread", injection="gain_sigmoid")
        offsets = np.linspace(60, self.ds.window_s - 10, 8, dtype=int)
        indices = np.concatenate([off + np.arange(10) for off in offsets])
        for mode in ("direct", "calibrated60"):
            with self.subTest(mode=mode):
                gain = build_gain(fit_norm(self.ds), context=True, options=options).eval()
                samples = []
                for i in self.ds.ids("TRAIN"):
                    data = dict(self.ds.measurements(i), mag_t_s=self.data["mag_t_s"],
                                gyro_t_s=self.data["gyro_t_s"])
                    initial = mode
                    if mode == "calibrated60":
                        g, m = corrected_arrays(self.sensor, data["gyro_raw_rad_s"], data["mag_raw_uT"], start_s=0)
                        initial = initialize_raw60(g, m, data["B_I_uT"], self.ds.sigmas,
                                                   gyro_t_s=data["gyro_t_s"], mag_t_s=data["mag_t_s"])
                    result = run_split(data, self.ds.sigmas, gain, self.sensor, initial=initial, trace=True)
                    first = result["initial"]["tracking_start_s"]
                    field = data["B_I_uT"][indices]
                    magnitude = np.linalg.norm(field, axis=-1)
                    qprior = result["trace"]["qprior"][indices - first]
                    direction = body(qprior, field) / magnitude[:, None]
                    m = result["mag_used_uT"][indices]
                    perpendicular = m - (m * direction).sum(axis=1, keepdims=True) * direction
                    samples.append(np.log1p(np.column_stack((abs(np.linalg.norm(m, axis=-1) - magnitude),
                                                            np.linalg.norm(perpendicular, axis=-1)))))
                samples = np.concatenate(samples)
                expected_scale = np.maximum(samples.std(axis=0), 0.05 * np.sqrt((samples**2).mean(axis=0)))
                sensors.refit_context(gain, self.sensor, self.ds, start=mode)
                np.testing.assert_allclose(gain.split.mmean, samples.mean(axis=0), rtol=0, atol=1e-12)
                np.testing.assert_allclose(gain.split.mscale, expected_scale, rtol=0, atol=1e-12)


class StartWorkerRecordsTest(unittest.TestCase):
    def test_explicit_start_in_config_and_checkpoints(self):
        torch.set_num_threads(1)
        TMP.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=TMP) as temp:
            base = Path(temp)
            dataset = make_dataset(base / "dataset", duration=80)
            ds = TrainingData(dataset, PROFILE)
            source = dict(kind="dataset", manifest_sha256=ds.manifest_sha256, split_sha256=ds.split_sha256)
            for mode in ("raw60", "calibrated60", "direct"):
                with self.subTest(mode=mode):
                    folder = base / mode
                    gyro = "legacy_uncapped" if mode == "direct" else "legacy"
                    request = dict(name=mode, mode="frozen", profile=PROFILE, features=False, start=mode,
                                   gyro_nn=gyro, batch=2, threads=1, cache_mib=8, pretrain_updates=0,
                                   passes=1, rounds=1, warmup=0, validate_every=1)
                    write_json(base / "worker.json", dict(request=request, dataset=str(dataset), source=source,
                                                         member_roots={}, output=str(folder)))
                    run_worker(base)
                    for name in ("config.json", "web_result.json"):
                        record = json.loads((folder / name).read_bytes())
                        self.assertEqual((record["start"], record["gyro_nn"]), (mode, gyro))
                    model = stage9_checkpoints.inspect_checkpoint(folder, identifier=mode, web=True)
                    expected = {"start": mode, "gyro_nn": gyro}
                    self.assertEqual(model.public()["options"], expected)
                    origin = dict(run_id=mode, web=True, sha256=model.checkpoint_sha256)
                    with patch.object(stage9_checkpoints, "RUNS", base / "received"):
                        imported = imports._model(fingerprint(mode), folder, {"origin": origin})
                        self.assertEqual(stage9_checkpoints.get_stage9_run(imported).public()["options"], expected)
                    for name in ("pretrain_selected.pt", "joint_initial.pt", "resume.pt", "best.pt"):
                        self.assertEqual(runner.load_checkpoint(folder / name)["options"], expected)


class StartEvaluationTest(unittest.TestCase):
    def test_full_window_evaluation(self):
        torch.set_num_threads(1)
        TMP.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=TMP) as temp:
            base = Path(temp)
            dataset = make_dataset(base / "dataset", duration=3600)
            ds = TrainingData(dataset, PROFILE)
            args = Namespace(out=base / "eval", runtime=base / "runtime", dataset=dataset,
                             collection=None, max_windows=None, threads=1)
            sensor = runner.pretrain(ds, base / "sensor", batch=2, threads=1, pretrain_updates=0)
            source = dict(kind="dataset", id=dataset.name, manifest_sha256=ds.manifest_sha256,
                          split_sha256=ds.split_sha256, fingerprint=fingerprint([ds.manifest_sha256, ds.split_sha256]))
            worker_dir = base / "worker"
            worker_dir.mkdir()
            for mode in ("direct", "calibrated60"):
                with self.subTest(mode=mode):
                    folder = base / mode
                    request = dict(name=mode, mode="frozen", profile=PROFILE, features=False, start=mode,
                                   batch=2, threads=1, cache_mib=128, pretrain_updates=0, passes=1, rounds=1,
                                   warmup=0, validate_every=1, pretrained_sha256=sha256_file(sensor))
                    write_json(worker_dir / "worker.json", dict(request=request, dataset=str(dataset), source=source,
                               member_roots={}, output=str(folder), pretrained_path=str(sensor)))
                    run_worker(worker_dir)
                    self.assertEqual(json.loads((folder / "config.json").read_bytes())["start"], mode)
                    first_round = json.loads((folder / "training.jsonl").read_bytes())
                    self.assertEqual(first_round["offset"], 0 if mode == "direct" else 60)
                    with patch.object(valid_evaluation, "run_sensor_nn_mekf", wraps=valid_evaluation.run_sensor_nn_mekf) as web:
                        record = evaluation._evaluate(args, folder)
                    dest = args.out / (mode + "-" + record["checkpoint_sha256"][:12])
                    saved = json.loads((dest / "result.json").read_bytes())
                    self.assertEqual(saved["options"]["start"], mode)
                    self.assertEqual(saved["agreement_window_ids"], ds.ids("VALID"))
                    self.assertEqual(set(saved["agreement_by_method_rad"]), {"mekf", "split"})
                    self.assertLessEqual(saved["agreement_max_rad"], 1e-9)
                    self.assertEqual(web.call_count, 2)
                    if mode == "direct":
                        for call in web.call_args_list:
                            initial = call.kwargs["initial"]
                            np.testing.assert_array_equal(initial["q0"], [1., 0., 0., 0.])
                            np.testing.assert_array_equal(initial["b0"], np.zeros(3))
                            np.testing.assert_array_equal(initial["P0"], np.diag([0.01**2] * 3 + [0.001**2] * 3))
                    with np.load(dest / "attitude.npz") as attitude:
                        for key in ("split_err_deg", "mekf_err_deg"):
                            self.assertEqual(attitude[key].shape, (2, 3600))
                            self.assertTrue(np.isfinite(attitude[key]).all())
                        if mode == "calibrated60":
                            np.testing.assert_array_equal(attitude["split_err_deg"][:, :60],
                                                          attitude["mekf_err_deg"][:, :60])
                    with np.load(dest / "sensor.npz") as metrics:
                        if mode == "direct":
                            first_metrics = {key: metrics[key] for key in metrics.files}
                        else:
                            self.assertEqual(set(metrics.files), set(first_metrics))
                            for key, values in first_metrics.items():
                                np.testing.assert_array_equal(metrics[key], values)
            report = make_report(args.out, {})
            self.assertEqual(report["omitted"], [])
            self.assertEqual(len(report["groups"]), 1)
            for key in ("split_err_deg", "mekf_err_deg"):
                conditions = report["groups"][0]["tables"][key]
                for mode in ("direct", "calibrated60"):
                    self.assertIn(f"특징 없음, start={mode}", conditions)


if __name__ == "__main__":
    unittest.main()
