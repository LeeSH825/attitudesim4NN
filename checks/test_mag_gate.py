"""합성 관측으로 자력계 검사값과 이득 배율의 계산·학습·복원을 검사한다."""

from importlib import import_module
from io import BytesIO
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from checks.compare_default_training import compare_values
from checks.compare_options_fixture import PROFILE, make_dataset
from srcs.filters.split_context import block_widths, context_blocks
from srcs.filters.split_filter import run_split
from srcs.filters.split_gain import build_gain, load_gain
from srcs.sensors.calibration import build_sensor
from srcs.training import runner
from srcs.training.artifacts import load_checkpoint
from srcs.training.data import TrainingData, fit_norm
from srcs.training.gain import _gain_parameters
from srcs.training.options import checkpoint_features, checkpoint_options, resolve_options, validate_feature_options


OPTIONS = {"feature_sources": ["mag_check"], "injection": "gain_sigmoid"}
NORM = {"alpha": 0.4, "fieldscale": 30.0}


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
        g, m, _ = context_blocks(["mag_check"], outputs, field, q, 0)
        self.assertEqual(block_widths("mag_check", "legacy"), (0, 2))
        self.assertEqual(g, {})
        self.assertFalse(m["mag_check"].requires_grad)
        expected = q.new_tensor([[math.log(11), 0], [0, math.log(51)], [math.log(11), 0]])
        torch.testing.assert_close(m["mag_check"], expected, rtol=0, atol=1e-12)
        with self.assertRaisesRegex(ValueError, "기준장"):
            context_blocks(["mag_check"], outputs, torch.zeros_like(field), q, 0)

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
        base = Path(__file__).resolve().parents[1] / ".tmp/base-f7ddfc3"
        if not (base / "srcs/filters/split_gain.py").is_file():
            self.skipTest("기준 커밋 사본이 필요합니다.")
        with patch.object(sys, "path", [str(base.parent), *sys.path]), patch.object(sys, "dont_write_bytecode", True):
            old_gain = import_module(f"{base.name}.srcs.filters.split_gain")
            old_parameters = import_module(f"{base.name}.srcs.training.gain")._gain_parameters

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
                        state, attitude, trace = model(model.initial_state(q), *inputs, trace=True)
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
