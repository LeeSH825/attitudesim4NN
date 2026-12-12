"""학습 행렬과 상한 없는 CNN 잔차로 자이로를 보정하는 방식(Brossard 등, 2020)을 검사한다."""

from importlib import import_module
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from checks.compare_default_training import compare_values
from checks.compare_options_fixture import PROFILE, make_dataset, make_runtime
from checks.compare_options_source import evaluation_source
from checks.remote_eval_equivalence import PROJECT, _child
from checks.stage0_runtime import BASE_COPIES, LANE_ROOT, safe_state
from checks.test_split_context import NORM
from srcs.datasets.metadata import write_json
from srcs.sensors.calibration import build_sensor, load_sensor
from srcs.sensors.gyro_nn import BrossardGyroNet, gyro_correction_parts
from srcs.sensors.timing import LEGACY_GYRO_HZ
from srcs.training import runner
from srcs.training.artifacts import load_checkpoint
from srcs.training.data import TrainingData
from srcs.training.options import checkpoint_options, validate_feature_options
from stage2_web import gyro_correction
from stage2_web.experiments import _OfflineSources
from stage2_web.stage9_sources import training_source
from stage2_web.valid_evaluation import GYRO_PARTS, combine_correction_means, correction_means, sensor_metrics


ROOT = Path(__file__).resolve().parents[1]
BASE = BASE_COPIES / "base-a4dad90"
MODE = "brossard"
EXISTING = ("legacy", "affine", "affine_cnn", "legacy_uncapped")


def setUpModule():
    torch.set_num_threads(1)
    (ROOT / ".tmp").mkdir(exist_ok=True)


def reference_module(name):
    if not (BASE / "srcs/training/runner.py").is_file():
        raise unittest.SkipTest("기준 커밋 a4dad90 사본이 필요합니다.")
    with patch.object(sys, "path", [str(BASE.parent), *sys.path]):
        return import_module(f"{BASE.name}.{name}")


def raw_rates():
    return torch.linspace(-0.17, 0.21, 72, dtype=torch.float64).reshape(1, 24, 3)


def set_head(gyro):
    head = gyro.cnn[-1]
    head.weight.fill_(1e-3)
    head.bias.copy_(head.bias.new_tensor([1e-3, 0.4, -0.3]))


def set_matrix(gyro):
    # C̃는 0에서 시작하므로, 행렬 항을 검사할 때는 0이 아닌 값을 넣는다.
    gyro.gyro_Rot.copy_(torch.tensor([[0.03, -0.02, 0.01], [0.015, -0.04, 0.025], [-0.01, 0.005, 0.02]],
                                     dtype=torch.float64))


class BrossardMath(unittest.TestCase):
    def setUp(self):
        self.norm = dict(NORM, gyro_nn=MODE)
        torch.manual_seed(31)
        self.uncapped = build_sensor(dict(NORM, gyro_nn="legacy_uncapped"))
        self.after_uncapped = torch.get_rng_state()
        torch.manual_seed(31)
        self.sensor = build_sensor(self.norm)
        self.after = torch.get_rng_state()

    def test_initial_state(self):
        # C̃만 다르고 CNN·자력계 NN의 처음 값과 그 뒤 난수 상태는 상한 없는 잔차 CNN과 같다.
        compare_values(self.after, self.after_uncapped, "난수 상태")
        new, old = self.sensor.state_dict(), self.uncapped.state_dict()
        self.assertEqual(new.keys(), old.keys())
        for key in new.keys() - {"gyro.gyro_Rot"}:
            compare_values(new[key], old[key], key)
        self.assertIsInstance(self.sensor.gyro, BrossardGyroNet)
        self.assertIn("gyro.gyro_Rot", dict(self.sensor.named_parameters()))
        self.assertNotIn("gyro.gyro_Rot", dict(self.uncapped.named_parameters()))
        self.assertTrue(torch.equal(old["gyro.gyro_Rot"], torch.zeros(3, 3, dtype=torch.float64)))
        # Brossard 등(2020)처럼 행렬은 I(C̃ = 0)에서 시작하므로, 처음 보정값은 상한 없는 잔차 CNN과 같다.
        compare_values(self.sensor.gyro.gyro_Rot.detach(), torch.zeros(3, 3, dtype=torch.float64), "C̃ 처음 값")
        raw = raw_rates()
        with torch.no_grad():
            compare_values(tuple(self.sensor.gyro(raw, details=True)[:2]),
                           tuple(self.uncapped.gyro(raw, details=True)[:2]), "처음 보정값")

    @torch.no_grad()
    def test_formula(self):
        gyro = self.sensor.gyro
        set_head(gyro)
        set_matrix(gyro)
        set_head(self.uncapped.gyro)
        raw = raw_rates()
        normalized = (raw - gyro.mean_u) / gyro.std_u
        delta = gyro.gyro_std * gyro.cnn(normalized.transpose(1, 2)).transpose(1, 2)
        matrix = torch.eye(3, dtype=torch.float64) + gyro.gyro_Rot
        expected = torch.einsum("ij,btj->bti", matrix, raw) + delta
        corrected, features, correction, ratio = gyro(raw, details=True)
        self.assertIsNone(ratio)
        torch.testing.assert_close(corrected, expected, rtol=0, atol=1e-15)
        self.assertTrue(torch.equal(correction, corrected - raw))
        # CNN 잔차와 은닉 특징은 상한 없는 잔차 CNN과 같다.
        plain, plain_features, plain_delta, _ = self.uncapped.gyro(raw, details=True)
        self.assertTrue(torch.equal(features, plain_features))
        torch.testing.assert_close(plain_delta, delta, rtol=0, atol=1e-15)
        torch.testing.assert_close(corrected - raw @ gyro.gyro_Rot.T, plain, rtol=0, atol=1e-15)
        for start in (1, 7):
            with self.subTest(active_start=start):
                late = gyro(raw, active_start=start, details=True)
                torch.testing.assert_close(late[0], corrected[:, start:], rtol=0, atol=1e-15)

    def test_matrix_gradient(self):
        gyro = self.sensor.gyro
        raw = raw_rates()
        corrected, _ = gyro(raw)
        corrected.square().sum().backward()
        expected = torch.einsum("bti,btj->ij", 2 * corrected.detach(), raw)
        self.assertTrue(gyro.gyro_Rot.grad.abs().min() > 0)
        torch.testing.assert_close(gyro.gyro_Rot.grad, expected, rtol=1e-12, atol=0)

    @torch.no_grad()
    def test_parts_sum_to_total(self):
        gyro = self.sensor.gyro
        set_head(gyro)
        set_matrix(gyro)
        raw = raw_rates()
        corrected, _, correction, _ = gyro(raw, details=True)
        delta = gyro.gyro_std * gyro.cnn(((raw - gyro.mean_u) / gyro.std_u).transpose(1, 2)).transpose(1, 2)
        learned = gyro.gyro_Rot.numpy()
        matrix, network = gyro_correction_parts(raw[0].numpy(), corrected[0].numpy(), learned)
        np.testing.assert_allclose(matrix + network, correction[0].numpy(), rtol=0, atol=1e-15)
        np.testing.assert_allclose(matrix, np.einsum("ij,tj->ti", learned, raw[0].numpy()), rtol=0, atol=1e-15)
        np.testing.assert_allclose(network, delta[0].numpy(), rtol=0, atol=1e-15)

    def test_feature_compatibility(self):
        with self.assertRaisesRegex(ValueError, f"상한 비율.*{MODE}"):
            validate_feature_options(dict(gyro_nn=MODE, feature_sources=["calibrator"]), features=True)
        options = validate_feature_options(dict(gyro_nn=MODE, feature_sources=["hidden"]), features=True)
        self.assertEqual(options["gyro_nn"], MODE)

    def test_correction_means(self):
        nan = np.full(3, np.nan)
        metrics = {GYRO_PARTS[0]: [np.array([[1., -2., 3.], nan]), np.array([[-3., 2., -1.]])],
                   GYRO_PARTS[1]: [np.array([[0.5, 0., -0.5], [9., 9., 9.]]), np.array([[-0.5, 1., 0.5]])]}
        means = correction_means(metrics)
        self.assertEqual(means, dict(matrix=[2., 2., 2.], nn=[0.5, 0.5, 0.5], observations=2))
        self.assertIsNone(correction_means({key: [np.array([nan])] for key in GYRO_PARTS}))
        other = dict(matrix=[5., 5., 5.], nn=[2., 2., 2.], observations=1)
        combined = combine_correction_means([{"gyro_correction_mean_abs_deg_s": means},
                                             {"gyro_correction_mean_abs_deg_s": other}])
        self.assertEqual(combined, dict(matrix=[3., 3., 3.], nn=[1., 1., 1.], observations=3))
        self.assertIsNone(combine_correction_means([{"gyro_correction_mean_abs_deg_s": means}, {}]))


class BrossardTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory(dir=ROOT / ".tmp")
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.ds = TrainingData(make_dataset(cls.root / "dataset", duration=122), PROFILE)
        cls.updates = []
        original = runner.pretrain_sensor

        def capture(sensor, *args, **kwargs):
            cls.initial = sensor.gyro.gyro_Rot.detach().clone()
            on_record = kwargs["on_record"]

            def record(row):
                if "step" in row:
                    cls.updates.append(sensor.gyro.gyro_Rot.detach().clone())
                on_record(row)

            result = original(sensor, *args, **dict(kwargs, on_record=record))
            cls.selected_step = result["selected_step"]
            return result

        with patch.object(runner, "pretrain_sensor", side_effect=capture):
            cls.path = runner.pretrain(cls.ds, cls.root / "sensor", pretrain_updates=3, batch=2, threads=1,
                                       options={"gyro_nn": MODE})

    def test_matrix_changes_in_pretraining(self):
        self.assertEqual(len(self.updates), 3)
        previous = self.initial
        for step, matrix in enumerate(self.updates, 1):
            with self.subTest(step=step):
                self.assertFalse(torch.equal(matrix, previous))
                previous = matrix
        saved = load_checkpoint(self.path)
        compare_values(saved["sensor"]["gyro.gyro_Rot"], self.updates[self.selected_step - 1], "선택된 C̃")

    def test_checkpoint_round_trip(self):
        saved = load_checkpoint(self.path)
        self.assertEqual(saved["options"], {"gyro_nn": MODE})
        self.assertEqual(saved["norm"]["gyro_nn"], MODE)
        self.assertEqual(checkpoint_options(saved, path=self.path)["gyro_nn"], MODE)
        loaded = load_sensor(self.path)
        self.assertIsInstance(loaded.gyro, BrossardGyroNet)
        self.assertIn("gyro.gyro_Rot", dict(loaded.named_parameters()))
        compare_values(loaded.state_dict(), saved["sensor"], "복원한 센서")

    @torch.no_grad()
    def test_sensor_metrics_parts(self):
        loaded = load_sensor(self.path)
        norm = load_checkpoint(self.path)["norm"]
        window = self.ds.window(1)
        g, m = (torch.from_numpy(window[key])[None] for key in ("gyro_raw_rad_s", "mag_raw_uT"))
        gyro, _, mag, _ = loaded({"g": g, "m": m})
        gyro, mag = gyro[0].numpy(), mag[0].numpy()
        learned = loaded.gyro.gyro_Rot.numpy()
        metrics = sensor_metrics(window, gyro, mag, dict(norm, gyro_Rot=learned.tolist()))
        total = np.rad2deg((gyro - window["gyro_raw_rad_s"]).reshape(-1, LEGACY_GYRO_HZ, 3).mean(axis=1))
        matrix, network = (metrics[key] for key in GYRO_PARTS)
        self.assertEqual(matrix.shape, (len(mag), 3))
        np.testing.assert_allclose(matrix + network, total, rtol=0, atol=1e-12)
        expected = np.rad2deg((window["gyro_raw_rad_s"] @ learned.T).reshape(-1, LEGACY_GYRO_HZ, 3).mean(axis=1))
        np.testing.assert_allclose(matrix, expected, rtol=0, atol=1e-12)
        uncapped = sensor_metrics(window, gyro, mag, dict(norm, gyro_nn="legacy_uncapped"))
        self.assertFalse(set(GYRO_PARTS) & uncapped.keys())
        self.assertEqual(uncapped.keys(), metrics.keys() - set(GYRO_PARTS))


class BrossardEvaluation(unittest.TestCase):
    """평가 작업이 두 보정량 배열과 평균 크기를 저장하고, 학습 기록 화면 자료가 그것을 읽는지 본다."""

    def test_worker_and_view(self):
        safe_state(LANE_ROOT / "evaluation")
        LANE_ROOT.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=LANE_ROOT, prefix="brossard-eval-") as directory:
            base = safe_state(directory)
            runtime = base / "runtime"
            key = make_runtime(runtime, duration=80)
            root, members, _, source = evaluation_source(runtime, base / "training", collection=key)
            ds = TrainingData(root, PROFILE, member_roots=members)
            ds.training_source = source
            run = base / "runs" / "web_stage9" / "sensor"
            model = runner.pretrain(ds, run, batch=2, pretrain_updates=1, threads=1, options={"gyro_nn": MODE})
            job, target = base / "worker", base / "worker" / "out"
            job.mkdir()
            epochs = {}
            with training_source(_OfflineSources(runtime), "collection", key, stage=job, member_epochs=epochs) as prepared:
                source, root, members = prepared
                write_json(job / "evaluation.json", dict(dataset=str(root), member_roots=members, member_epochs=epochs,
                           source=source, run=str(run), model=str(model), output=str(target), node_id=None, threads=1))
                env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
                _child(PROJECT, ["stage2_web.valid_evaluation_worker", job], env)
            record = json.loads((target / "result.json").read_bytes())
            self.assertEqual(record["state"], "complete")
            with np.load(target / "sensor.npz") as data:
                parts = [data[key] for key in GYRO_PARTS]
                self.assertEqual(parts[0].shape, parts[1].shape)
                self.assertEqual(parts[0].shape[-1], 3)
                expected = correction_means({key: list(value) for key, value in zip(GYRO_PARTS, parts)})
            self.assertEqual(record["gyro_correction_mean_abs_deg_s"], expected)
            self.assertGreater(expected["observations"], 0)
            self.assertTrue(all(value > 0 for name in ("matrix", "nn") for value in expected[name]))

            # 학습 기록 화면 자료: TEST 결과 자리에 이 평가 결과를 둔다.
            checkpoint = load_checkpoint(model)
            trained = type("Run", (), dict(id="sensor", path=model, checkpoint_sha256=_sha(model)))()
            result = dict(record, id="result-1", windows=len(record["window_ids"]))
            with patch.object(gyro_correction, "_trained", return_value=trained), \
                    patch.object(gyro_correction, "latest", return_value=dict(state="complete", id="result-1")), \
                    patch.object(gyro_correction, "saved_result", return_value=result), \
                    patch.object(gyro_correction, "result_folder", return_value=target):
                manager = SimpleNamespace(store=None)
                view = gyro_correction.run_view(manager, "sensor")
                eye = np.eye(3) + checkpoint["sensor"]["gyro.gyro_Rot"].numpy()
                np.testing.assert_array_equal(view["matrix"], eye)
                self.assertEqual(view["gyro_nn"], MODE)
                self.assertEqual(view["test"]["mean_abs_deg_s"], expected)
                self.assertEqual(len(view["test"]["window_list"]), len(record["window_ids"]))
                series = gyro_correction.window_series(manager, "sensor", 0)
                with np.load(target / "sensor.npz") as data:
                    for name, key in zip(("matrix_deg_s", "nn_deg_s"), GYRO_PARTS):
                        values = np.array(series[name], dtype=float)
                        np.testing.assert_array_equal(values, data[key][0])
                self.assertEqual(len(series["time_s"]), len(series["matrix_deg_s"]))
                with self.assertRaisesRegex(ValueError, "창을 선택"):
                    gyro_correction.window_series(manager, "sensor", len(record["window_ids"]))
                remote = dict(result, arrays={"state": "remote"})
                with patch.object(gyro_correction, "saved_result", return_value=remote), \
                        self.assertRaisesRegex(ValueError, "그래프 자료"):
                    gyro_correction.window_series(manager, "sensor", 0)


def _sha(path):
    from hashlib import sha256

    return sha256(Path(path).read_bytes()).hexdigest()


class ExistingModesUnchanged(unittest.TestCase):
    """기존 네 방식의 처음 값, 보정 출력과 짧은 사전학습 결과가 a4dad90과 비트 단위로 같다."""

    @torch.no_grad()
    def test_initial_values_and_outputs(self):
        old_build = reference_module("srcs.sensors.calibration").build_sensor
        raw = raw_rates()
        for mode in EXISTING:
            with self.subTest(gyro_nn=mode):
                norm = dict(NORM, gyro_nn=mode)
                torch.manual_seed(71)
                before = old_build(norm)
                old_rng = torch.get_rng_state()
                torch.manual_seed(71)
                after = build_sensor(norm)
                compare_values(old_rng, torch.get_rng_state(), "난수 상태")
                compare_values(before.state_dict(), after.state_dict(), "처음 값")
                self.assertEqual([k for k, _ in before.named_parameters()], [k for k, _ in after.named_parameters()])
                for start in (0, 3):
                    compare_values(tuple(before.gyro(raw, active_start=start, details=True)),
                                   tuple(after.gyro(raw, active_start=start, details=True)), f"출력 {start}")

    def test_pretraining(self):
        old = reference_module("srcs.training.runner")
        old_data = reference_module("srcs.training.data").TrainingData
        with TemporaryDirectory(dir=ROOT / ".tmp") as temporary:
            root = Path(temporary)
            ds = TrainingData(make_dataset(root / "dataset", duration=122), PROFILE)
            data = old_data(ds.path, PROFILE)
            for mode in EXISTING:
                with self.subTest(gyro_nn=mode):
                    kwargs = dict(pretrain_updates=2, batch=2, threads=1, options={"gyro_nn": mode})
                    left = old.pretrain(data, root / mode / "old", **kwargs)
                    right = runner.pretrain(ds, root / mode / "current", **kwargs)
                    before, after = load_checkpoint(left), load_checkpoint(right)
                    for name in ("sensor", "norm", "scales", "selected_step"):
                        compare_values(before[name], after[name], name)
                    self.assertEqual(before.get("options"), after.get("options"))
                    self.assertEqual((left.parent / "pretrain.jsonl").read_bytes(),
                                     (right.parent / "pretrain.jsonl").read_bytes())


if __name__ == "__main__":
    unittest.main()


class NewRequestDefault(unittest.TestCase):
    """새 학습 요청에서 자이로 방식을 생략하면 brossard를 넣고, 저장된 기록의 빈 값은 legacy로 읽는다."""

    def test_new_requests_get_brossard(self):
        from srcs.training.options import FIELDS
        from stage2_web.stage9_jobs import NEW_REQUEST_GYRO_NN, with_new_request_gyro
        self.assertEqual(NEW_REQUEST_GYRO_NN, MODE)
        self.assertEqual(FIELDS["gyro_nn"][0], "legacy")
        for payload, expected in ((dict(mode="sensor"), MODE), (dict(mode="frozen"), MODE), (dict(mode="joint"), MODE),
                                  (dict(methods=["c2", "c3", "c4"]), MODE),
                                  (dict(mode="frozen", gyro_nn="legacy_uncapped"), "legacy_uncapped"),
                                  (dict(methods=["c4"], gyro_nn=["legacy", MODE]), ["legacy", MODE])):
            with self.subTest(payload=payload):
                self.assertEqual(with_new_request_gyro(payload)["gyro_nn"], expected)
        for payload in (dict(mode="raw"), dict(methods=["c3"])):
            with self.subTest(payload=payload):
                self.assertNotIn("gyro_nn", with_new_request_gyro(payload))
        original = dict(mode="sensor")
        with_new_request_gyro(original)
        self.assertNotIn("gyro_nn", original)


class CommandLineDefault(unittest.TestCase):
    """명령줄 학습도 보정 NN을 쓰면서 자이로 방식을 생략하면 brossard를 쓴다."""

    def run_cli(self, *argv):
        from io import StringIO
        from srcs.training import __main__ as cli
        calls = {}

        def fake_pretrain(ds, out, **kwargs):
            calls["options"] = kwargs["options"]
            return "selected.pt"

        def fake_train(ds, out, sensor_nn, features, joint, **kwargs):
            calls["options"] = kwargs["options"]
            return dict(rounds=0, best_round=None, best_rms_deg=None)

        with patch.object(sys, "argv", ["training", *argv]), patch.dict(os.environ), \
                patch("srcs.training.data.TrainingData") as data, patch("srcs.training.runner.pretrain", fake_pretrain), \
                patch("srcs.training.runner.train", fake_train), \
                patch("stage2_web.heldout_evaluation.evaluate_standalone", return_value={}), \
                patch("sys.stdout", StringIO()), patch("sys.stderr", StringIO()):
            data.return_value.cache_windows = 0
            cli.main()
        return calls["options"]

    def test_default(self):
        self.assertEqual(self.run_cli("pretrain", "data", "out")["gyro_nn"], MODE)
        self.assertEqual(self.run_cli("train", "data", "out", "--sensor-nn")["gyro_nn"], MODE)
        self.assertNotIn("gyro_nn", self.run_cli("train", "data", "out"))
        self.assertEqual(self.run_cli("pretrain", "data", "out", "--gyro-nn", "legacy_uncapped")["gyro_nn"],
                         "legacy_uncapped")
