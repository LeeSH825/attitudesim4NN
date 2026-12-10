"""합성 관측으로 자력계 검사값과 이득 배율의 계산·학습·복원을 검사한다."""

from importlib import import_module
from io import BytesIO
import json
import math
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from checks.compare_default_training import compare_values
from checks.compare_options_fixture import PROFILE, make_dataset
from checks.stage0_runtime import BASE_COPIES
from srcs.filters.split_context import block_widths, context_blocks
from srcs.filters.split_filter import run_split
from srcs.filters.split_gain import build_gain, load_gain
from srcs.sensors.calibration import build_sensor
from srcs.training import data as training_data, runner, sensors
from srcs.training.artifacts import load_checkpoint
from srcs.training.data import TrainingData, fit_norm
from srcs.training.gain import _gain_parameters
from srcs.training.options import checkpoint_features, checkpoint_options, resolve_options, validate_feature_options
from srcs.training.sensors import refit_context


OPTIONS = {"feature_sources": ["mag_check"], "injection": "gain_sigmoid"}
NORM = {"alpha": 0.4, "fieldscale": 30.0}


def _reference_module(name):
    root = BASE_COPIES
    for commit in ("ca685e6", "f7ddfc3"):
        base = root / f"base-{commit}"
        try:
            if not (base / "srcs/training/sensors.py").is_file():
                continue
        except PermissionError:
            continue
        with patch.object(sys, "path", [str(root), *sys.path]), patch.object(sys, "dont_write_bytecode", True):
            return import_module(f"{base.name}.srcs.{name}")
    raise unittest.SkipTest("기준 커밋 사본이 필요합니다.")


class MagGateMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_options(self):
        for sources in (["mag_check"], ["calibrator", "mag_check"]):
            for check in (resolve_options, validate_feature_options):
                with self.subTest(sources=sources, check=check.__name__):
                    options = check(dict(OPTIONS, feature_sources=sources), features=True)
                    self.assertEqual(options["feature_sources"], sources)
                    self.assertEqual(options["injection"], "gain_sigmoid")
        for name, value in OPTIONS.items():
            with self.subTest(disabled=name), self.assertRaisesRegex(ValueError, "특징을 끈 기법"):
                validate_feature_options({name: value}, features=False)
        with self.assertRaisesRegex(ValueError, "feature_sources"):
            resolve_options({"feature_sources": ["mag_check", "calibrator"]}, features=True)

    def test_mag_check(self):
        root_half = math.sqrt(0.5)
        q = torch.tensor([[1, 0, 0, 0], [1, 0, 0, 0], [root_half, 0, 0, root_half]],
                         dtype=torch.float64, requires_grad=True)
        field = q.new_tensor([[30, 0, 40]] * 3, requires_grad=True)
        # z축 90° 회전 후의 몸체계 기준장은 (0, -30, 40)이다.
        mag = q.new_tensor([[36, 0, 48], [0, 50, 0], [0, -36, 48]], requires_grad=True)
        outputs = SimpleNamespace(mag=mag[:, None], gyro=q.new_zeros(3, 10, 3))
        g, m, _ = context_blocks(["mag_check"], outputs, field, q, 0, dt=q.new_ones(len(q)))
        self.assertEqual(block_widths("mag_check", "legacy"), (0, 2))
        self.assertEqual(g, {})
        self.assertFalse(m["mag_check"].requires_grad)
        expected = q.new_tensor([[math.log(11), 0], [0, math.log(51)], [math.log(11), 0]])
        torch.testing.assert_close(m["mag_check"], expected, rtol=0, atol=1e-12)
        with self.assertRaisesRegex(ValueError, "기준장"):
            context_blocks(["mag_check"], outputs, torch.zeros_like(field), q, 0, dt=q.new_ones(len(q)))

    @torch.no_grad()
    def test_gain_and_hidden(self):
        net = build_gain(NORM, True, options=OPTIONS).split
        plain = build_gain(NORM).split
        rng = torch.Generator().manual_seed(211)

        def sample(*shape):
            return torch.randn(*shape, dtype=torch.float64, generator=rng)

        self.assertIsNone(net.mod_g)
        self.assertIsNone(net.project_g)
        for layer, shape in ((net.mod_m, (480, 8)), (net.gate_m, (1, 44))):
            self.assertEqual(tuple(layer.weight.shape), shape)
            for p in (layer.weight, layer.bias):
                self.assertEqual(p.count_nonzero().item(), 0)
        for head in (net.l2, net.l4):
            head[-1].weight.normal_(std=0.05, generator=rng)

        f1, f2, jacobian = sample(2, 18), sample(2, 18), sample(2, 3, 3)
        projected = net.project_context(None, sample(2, 2))
        self.assertEqual(projected[0].count_nonzero().item(), 0)

        def step():
            return net(f1, f2, jacobian, projected=projected)

        first = step()
        reference = plain(f1, f2, jacobian)
        self.assertIsNone(reference.factor)
        for key in ("h1", "h2"):
            self.assertTrue(torch.equal(getattr(first, key), getattr(reference, key)))
        expected = f1.new_full((2, 1), 1 / (1 + math.exp(-2)))
        torch.testing.assert_close(first.factor, expected, rtol=0, atol=1e-12)
        unscaled = first.g1 @ jacobian.mT @ first.g2
        self.assertTrue((unscaled != 0).all())
        torch.testing.assert_close(first.gain, expected.unsqueeze(-1) * unscaled, rtol=0, atol=1e-12)

        net.gate_m.bias.fill_(-10)
        closed = step()
        self.assertTrue((closed.factor < 1e-3).all())
        for key in ("g1", "g2"):
            self.assertTrue(torch.equal(getattr(first, key), getattr(closed, key)))
        ratio = (closed.factor / first.factor).unsqueeze(-1).expand_as(first.gain)
        torch.testing.assert_close(closed.gain / first.gain, ratio, rtol=1e-12, atol=0)

        net.gate_m.weight.normal_(std=0.1, generator=rng)
        net.gate_m.bias.fill_(0.1)
        net.mod_m.weight.normal_(std=0.2, generator=rng)
        a1, a2 = net.l1[0](f1), net.l3[0](f2)
        actual1, actual2 = net.inject_context(a1, a2, *projected)
        self.assertTrue(torch.equal(actual1, a1))
        torch.testing.assert_close(actual2, a2 + net.mod_m(projected[1]), rtol=0, atol=0)
        changed = step()
        self.assertTrue(torch.equal(changed.h1, reference.h1))
        self.assertFalse(torch.equal(changed.h2, reference.h2))
        gate_input = torch.cat((changed.h2[-1], projected[1]), dim=-1)
        expected = torch.sigmoid(2 + 4 * (gate_input @ net.gate_m.weight.T + net.gate_m.bias))
        torch.testing.assert_close(changed.factor, expected, rtol=0, atol=1e-12)

    def test_existing_checkpoint_detection(self):
        for mode in (None, "film", "shift", "gain_scale", "attention"):
            with self.subTest(mode=mode):
                model = build_gain(NORM, mode is not None, options={"injection": mode} if mode else {})
                weights = model.state_dict()
                self.assertEqual("split.mod_g.weight" in weights, mode is not None)
                self.assertEqual(checkpoint_features({"gain": weights}), "split.mod_g.weight" in weights)

    @torch.no_grad()
    def test_existing_modes_match_reference(self):
        old_gain = _reference_module("filters.split_gain")
        old_parameters = _reference_module("training.gain")._gain_parameters

        def parameter_order(model, getter, branch):
            names = {id(p): name for name, p in model.named_parameters()}
            return [names[id(p)] for p in getter(model, branch)]

        rng = torch.Generator().manual_seed(43)

        def sample(*shape):
            return torch.randn(*shape, generator=rng, dtype=torch.float64)

        # 관측을 연속 세 번 반영해 어텐션 이력과 두 GRU 상태까지 비교한다.
        q = sample(2, 4)
        inputs = (0.01 * sample(2, 30, 3), sample(2, 3, 3), sample(2, 3, 3),
                  sample(2, 30, 240), sample(2, 3, 192))
        for mode in ("film", "shift", "gain_scale", "attention"):
            with self.subTest(mode=mode):
                options = {} if mode == "film" else {"injection": mode}
                original = old_gain.build_gain(NORM, True, options=options)
                current = build_gain(NORM, True, options=options)
                compare_values(original.state_dict(), current.state_dict(), "초기 가중치")
                for branch in (0, 1):
                    self.assertEqual(parameter_order(original, old_parameters, branch),
                                     parameter_order(current, _gain_parameters, branch))
                net = original.split
                for layer in (net.l2[-1], net.l4[-1], net.mod_g, net.mod_m):
                    layer.weight.normal_(std=0.04, generator=rng)
                checkpoint = {"norm": NORM, "gain": original.state_dict()}
                if options:
                    checkpoint["options"] = options
                with BytesIO() as stream:
                    torch.save(checkpoint, stream)
                    outputs = []
                    for loader in (old_gain.load_gain, load_gain):
                        stream.seek(0)
                        model = loader(stream)
                        clock = {"mag_dt_s": q.new_ones(2, 3)} if loader is load_gain else {}
                        state, attitude, trace = model(model.initial_state(q), *inputs, trace=True, **clock)
                        outputs.append((tuple(state), attitude, trace))
                compare_values(*outputs, "복원한 모델의 상태·자세·이득 기록")


class MagGateTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        tmp = TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / ".tmp")
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.ds = TrainingData(make_dataset(cls.root / "dataset", duration=100), PROFILE)
        idx = cls.ds.validation_ids[0]
        cls.data = dict(cls.ds.window(idx))
        cls.data.update(gyro_t_s=np.arange(1, 10 * cls.ds.window_s + 1) / 10,
                        mag_t_s=np.arange(1, cls.ds.window_s + 1))
        cls.initial = cls.ds.acquisition(idx)

    def trajectory(self, model, sensor, chunk):
        h1, h2, factors = [], [], []

        def record(_module, _args, result):
            h1.append(result.h1)
            h2.append(result.h2)
            factors.append(result.factor[0])

        with model.split.register_forward_hook(record):
            result = run_split(self.data, self.ds.sigmas, model, sensor, chunk_s=chunk,
                               trace=True, initial=self.initial)
        logged = torch.from_numpy(result["trace"]["gain_factor"])
        self.assertEqual(tuple(logged.shape), (self.ds.window_s - 60, 1))
        self.assertTrue(torch.equal(logged, torch.stack(factors)))
        return {"q": torch.from_numpy(result["qhat_wxyz"]), "h1": torch.stack(h1),
                "h2": torch.stack(h2), "gain_factor": logged}

    @torch.no_grad()
    def test_refit_and_tracking_ignore_true_attitude(self):
        norm = fit_norm(self.ds)
        sensor = build_sensor(norm)
        changed = TrainingData(self.ds.path, PROFILE)
        windows = {}
        rng = np.random.default_rng(503)
        for i in changed.ids("TRAIN") + changed.ids("VAL"):
            window = changed.window(i)
            q = rng.normal(size=window["q_true_wxyz"].shape)
            windows[i] = dict(window, q_true_wxyz=q / np.linalg.norm(q, axis=-1, keepdims=True))
        changed_data = dict(self.data, q_true_wxyz=windows[changed.validation_ids[0]]["q_true_wxyz"])

        for sources in (["mag_check"], ["calibrator", "mag_check"]):
            with self.subTest(sources=sources), patch.object(changed, "window", windows.__getitem__):
                options = dict(OPTIONS, feature_sources=sources)
                first, second = (build_gain(norm, True, options=options) for _ in range(2))
                scales = refit_context(first, sensor, self.ds)
                changed_scales = refit_context(second, sensor, changed)
                self.assertNotEqual(scales[1], changed_scales[1])
                for name in ("gmean", "gscale", "mmean", "mscale"):
                    compare_values(getattr(first.split, name), getattr(second.split, name), name)

                trajectories = []
                for gain, data in ((first, self.data), (second, changed_data)):
                    # 정규화 입력이 실제 배율과 자세에 반영되게 한다.
                    gain.split.gate_m.weight[:, -8:].fill_(0.05)
                    trace = run_split(data, self.ds.sigmas, gain, sensor, initial="raw60", trace=True)
                    trajectories.append((torch.from_numpy(trace["qhat_wxyz"]),
                                         torch.from_numpy(trace["trace"]["gain_factor"])))
                self.assertGreater(trajectories[0][1].std().item(), 0)
                compare_values(*trajectories, "참 자세를 바꾼 창의 추정 자세·이득 배율")

    @torch.no_grad()
    def test_refit_matches_reference_except_direction(self):
        reference = _reference_module("training.sensors")
        norm = fit_norm(self.ds)
        sensor = build_sensor(norm)
        legacy = ["hidden", "calibrator", "window", "physical"]
        cases = [[s] for s in legacy] + [legacy, legacy + ["oracle_vector", "oracle_magnitude"],
                                         ["mag_check"], ["calibrator", "mag_check"], ["physical", "mag_check"]]
        for sources in cases:
            with self.subTest(sources=sources):
                self._compare_refits(reference, norm, sensor, sources)

    def _compare_refits(self, reference, norm, sensor, sources):
        options = dict(feature_sources=sources)
        old, new = (build_gain(norm, True, options=options) for _ in range(2))
        legacy_blocks = reference.context_blocks

        def with_mag_check(selected, outputs, field, q, t, **kwargs):
            other = tuple(s for s in selected if s != "mag_check")
            gyro, mag, window = legacy_blocks(other, outputs, field, q, t, **kwargs)
            _, check, _ = context_blocks(("mag_check",), outputs, field, q, t, dt=q.new_ones(len(q)))
            mag.update(check)
            return gyro, mag, window

        # 기준 코드에 없던 검사값만 같은 참 자세로 덧붙인다.
        blocks = with_mag_check if "mag_check" in sources else legacy_blocks
        with patch.object(reference, "context_blocks", blocks):
            expected = reference.refit_context(old, sensor, self.ds)
        with patch.object(sensors, "_mag_check_priors", wraps=sensors._mag_check_priors) as rollout:
            actual = refit_context(new, sensor, self.ds)
        self.assertEqual(rollout.called, "mag_check" in sources)
        compare_values(expected, actual, "손실 척도")
        for name in ("gmean", "gscale", "mmean", "mscale"):
            a, b = getattr(old.split, name), getattr(new.split, name)
            if name.startswith("m") and "mag_check" in sources:
                self.assertNotEqual(a[-1].item(), b[-1].item(), name)
                a, b = a[:-1], b[:-1]
            compare_values(a, b, name)

    def test_spread_uses_raw60_priors_and_preserves_state(self):
        norm = fit_norm(self.ds)
        gain = build_gain(norm, True, options=dict(OPTIONS, feature_norm="spread"))
        sensor = build_sensor(norm)
        gain.train()
        gain.split.GRU1.eval()
        sensor.train()
        sensor.mag.axes[0].eval()
        models = (gain, sensor)
        flags = [m.training for model in models for m in model.modules()]
        weights = [{k: v.clone() for k, v in model.state_dict().items()} for model in models]
        cpu, numpy, python = torch.get_rng_state(), np.random.get_state(), random.getstate()
        chunks = []

        def record_chunk(_module, args):
            self.assertFalse(torch.is_grad_enabled())
            chunks.append(tuple(args[2].shape[:2]))

        ids = self.ds.ids("TRAIN")
        with (gain.register_forward_pre_hook(record_chunk),
              patch.object(sensors, "context_blocks", wraps=context_blocks) as blocks):
            refit_context(gain, sensor, self.ds)
        self.assertEqual(chunks, [(len(ids), 30), (len(ids), 10)])
        # 이득망의 상태는 되돌리고, 센서 모델은 기존 경로처럼 eval 상태로 남는다.
        gain_flags = flags[:len(list(gain.modules()))]
        self.assertEqual(gain_flags, [m.training for m in gain.modules()])
        self.assertFalse(any(m.training for m in sensor.modules()))
        compare_values(cpu, torch.get_rng_state(), "torch 난수 상태")
        np.testing.assert_equal(numpy, np.random.get_state())
        self.assertEqual(python, random.getstate())
        for model, before in zip(models, weights):
            for key, value in model.state_dict().items():
                if model is sensor or key not in ("split.mmean", "split.mscale"):
                    compare_values(before[key], value, key)

        data = dict(self.ds.window(ids[1]), gyro_t_s=self.data["gyro_t_s"], mag_t_s=self.data["mag_t_s"])
        trace = run_split(data, self.ds.sigmas, gain.eval(), sensor.eval(), initial="raw60", trace=True)["trace"]
        calls = [c.args for c in blocks.call_args_list if c.args[0] == ("mag_check",)]
        offsets = (60, 64, 68, 72, 77, 81, 85, 90)
        self.assertEqual([args[4] for args in calls], list(range(10)) * len(offsets))
        actual = torch.stack([args[3][1] for args in calls])
        indices = [off - 60 + t for off in offsets for t in range(10)]
        self.assertEqual(trace["time"][indices[0]], 61)
        torch.testing.assert_close(actual, torch.from_numpy(trace["qprior"][indices]), atol=1e-12, rtol=0)

    @torch.no_grad()
    def test_initial_priors_ignore_normalization_buffers_and_truth_files(self):
        norm = fit_norm(self.ds)
        gain = build_gain(norm, True, options=dict(OPTIONS, feature_sources=["oracle_vector", "mag_check"]))
        sensor = build_sensor(norm).eval()
        fresh = TrainingData(self.ds.path, PROFILE)
        read_arrays = training_data._verified_arrays

        def observations_only(root, path, digest, names):
            self.assertTrue(set(names).isdisjoint(("q_true_wxyz", "mag_true_B_uT", "gyro_true_rad_s")))
            return read_arrays(root, path, digest, names)

        with patch.object(training_data, "_verified_arrays", observations_only):
            ids = fresh.ids("TRAIN")
            before = sensors._mag_check_priors(gain, sensor, fresh, ids, 100)
            rng = torch.Generator().manual_seed(691)
            for name in ("gmean", "mmean", "gscale", "mscale"):
                getattr(gain.split, name).uniform_(0.1, 2.0, generator=rng)
            after = sensors._mag_check_priors(gain, sensor, fresh, ids, 100)
        compare_values(before, after, "임의 정규화 버퍼를 넣은 초기 필터의 전파 자세")

    @torch.no_grad()
    def test_chunk_boundaries(self):
        norm = fit_norm(self.ds)
        gain = build_gain(norm, True, options=OPTIONS)
        sensor = build_sensor(norm)
        rng = torch.Generator().manual_seed(127)
        for layer in (gain.split.l2[-1], gain.split.l4[-1], gain.split.mod_m, gain.split.gate_m):
            layer.weight.normal_(std=0.05, generator=rng)
        full = self.trajectory(gain, sensor, self.ds.window_s)
        split = self.trajectory(gain, sensor, 30)
        self.assertGreater(full["gain_factor"].std().item(), 0)
        for name, value in full.items():
            with self.subTest(field=name):
                torch.testing.assert_close(split[name], value, rtol=0, atol=1e-12)

    def test_training_and_checkpoint(self):
        for joint in (False, True):
            with self.subTest(joint=joint):
                folder = self.root / ("joint" if joint else "frozen")
                result = runner.train(self.ds, folder, sensor_nn=True, joint=joint, features=True,
                                      rounds=20, validate_every=20, warmup=0, pretrain_updates=0,
                                      batch=2, passes=3, threads=1, options=OPTIONS)
                self.assertEqual((result["rounds"], result["best_round"]), (20, 20))
                config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
                self.assertEqual(config["mag_check_normalization_attitude"], "raw60_initial_filter_qprior")
                rows = (folder / "validation.jsonl").read_text(encoding="utf-8").splitlines()
                self.assertEqual([json.loads(row)["round"] for row in rows], [20])
                model = result["gain"]
                self.assertIsNone(model.split.mod_g)
                for branch in (0, 1):
                    parameter_ids = {id(p) for p in _gain_parameters(model, branch)}
                    for layer in (model.split.project_m, model.split.mod_m, model.split.gate_m):
                        self.assertTrue(all(id(p) in parameter_ids for p in layer.parameters()))
                initial = load_checkpoint(folder / "joint_initial.pt")
                for name in ("weight", "bias"):
                    self.assertFalse(torch.equal(initial["gain"]["split.gate_m." + name],
                                                 getattr(model.split.gate_m, name)))
                checkpoint = folder / "best.pt"
                options = checkpoint_options(load_checkpoint(checkpoint), path=checkpoint)
                for key, value in OPTIONS.items():
                    self.assertEqual(options[key], value)
                restored = self.trajectory(load_gain(checkpoint), result["sensor"], 30)
                original = self.trajectory(model, result["sensor"], 30)
                for name, value in original.items():
                    self.assertTrue(torch.equal(restored[name], value), name)


if __name__ == "__main__":
    unittest.main()
