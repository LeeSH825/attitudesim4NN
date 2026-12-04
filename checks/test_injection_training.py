"""합성 학습에서 전달 층의 갱신, 체크포인트 형식과 이어 학습을 검사한다."""

from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from checks.compare_default_training import compare_values
from checks.compare_options_fixture import PROFILE, make_dataset
from srcs.filters.split_gain import build_gain, load_gain
from srcs.training import runner
from srcs.training.artifacts import load_checkpoint, save_checkpoint
from srcs.training.data import TrainingData
from srcs.training.gain import _gain_parameters
from srcs.training.options import INJECTIONS, checkpoint_options, resolve_options, validate_feature_options


ROOT = Path(__file__).resolve().parents[1]
NORM = {"alpha": 0.4, "fieldscale": 30.0}
CHECKPOINTS = ("pretrain_selected.pt", "joint_initial.pt", "resume.pt", "best.pt")
LOGS = ("config.json", "pretrain.jsonl", "training.jsonl", "validation.jsonl")


def _branch_names(model, branch):
    names = {id(param): name for name, param in model.named_parameters()}
    return [names[id(p)] for p in _gain_parameters(model, branch)]


def _context_parameters(model):
    # 특징 없는 모델을 기준으로 각 전달 방식에만 생기는 파라미터를 독립적으로 찾는다.
    base = build_gain(NORM)
    return dict(model.named_parameters()).keys() - dict(base.named_parameters()).keys()


class InjectionTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        tmp = TemporaryDirectory(dir=ROOT / ".tmp")
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.ds = TrainingData(make_dataset(cls.root / "data", duration=100), PROFILE)

    def test_injection_validation(self):
        self.assertEqual(INJECTIONS, ("film", "shift", "gain_scale", "attention", "gain_sigmoid"))
        self.assertNotIn("injection", resolve_options())
        for value in INJECTIONS:
            self.assertEqual(validate_feature_options({"injection": value}, features=True)["injection"], value)
            if value != "film":
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "전달 방식"):
                    validate_feature_options({"injection": value}, features=False)
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "전달 방식"):
                    runner.train(self.ds, self.root / "invalid", sensor_nn=True, features=False,
                                 options={"injection": value})
        with self.assertRaisesRegex(ValueError, "injection"):
            resolve_options({"injection": "other"}, features=True)
        self.assertFalse((self.root / "invalid").exists())

    def test_branch_membership(self):
        for method in INJECTIONS:
            for gyro in ("legacy", "affine"):
                with self.subTest(method=method, gyro=gyro):
                    model = build_gain(NORM, True, options={"injection": method, "gyro_nn": gyro})
                    features = _context_parameters(model)
                    branches = [_branch_names(model, i) for i in (0, 1)]
                    self.assertTrue(features)
                    for names in branches:
                        self.assertEqual(len(names), len(set(names)))
                        self.assertTrue(features.issubset(names))
                    self.assertEqual(set(branches[0]) | set(branches[1]), set(dict(model.named_parameters())))

    def test_reference_parameter_order(self):
        base = ROOT / ".tmp/base-ee8906c"
        if not (base / "srcs/filters/split_gain.py").is_file():
            self.skipTest("기준 커밋 사본이 필요합니다.")
        script = """
import json
import torch
from srcs.filters.split_gain import build_gain
from srcs.training.gain import _gain_parameters
torch.set_num_threads(1)
rows = []
for mode in ("legacy", "affine"):
    model = build_gain({"alpha": 0.4, "fieldscale": 30.0}, True, options={"gyro_nn": mode})
    names = {id(p): name for name, p in model.named_parameters()}
    rows.extend([[names[id(p)] for p in _gain_parameters(model, i)] for i in (0, 1)])
print(json.dumps(rows))
"""
        result = subprocess.run([sys.executable, "-B", "-c", script], cwd=base, env=dict(os.environ, PYTHONPATH=""),
                                capture_output=True, check=True)
        current = []
        for mode in ("legacy", "affine"):
            model = build_gain(NORM, True, options={"gyro_nn": mode, "injection": "film"})
            current.extend(_branch_names(model, branch) for branch in (0, 1))
        self.assertEqual(current, json.loads(result.stdout))

    def test_context_parameters_updated(self):
        for method in INJECTIONS:
            with self.subTest(method=method):
                path = self.root / f"updates-{method}"
                model = runner.train(self.ds, path, sensor_nn=True, features=True, batch=2, rounds=8,
                                     pretrain_updates=0, validate_every=8, options={"injection": method})["gain"]
                initial = load_checkpoint(path / "joint_initial.pt")["gain"]
                final = dict(model.named_parameters())
                checked = _context_parameters(model)
                if method == "gain_sigmoid":
                    for name in ("split.project_g.weight", "split.project_g.bias"):
                        checked.remove(name)
                        self.assertTrue(torch.equal(initial[name], final[name]))
                        self.assertIsNone(final[name].grad)
                if method == "attention":
                    # 모든 칸에 더하는 키 편향은 소프트맥스에서 상쇄된다.
                    for name in ("split.key_g.bias", "split.key_m.bias"):
                        checked.remove(name)
                        self.assertIsNotNone(final[name].grad)
                        self.assertLess(final[name].grad.abs().max().item(), 1e-12)
                unchanged = [name for name in sorted(checked) if torch.equal(initial[name], final[name])]
                self.assertEqual(unchanged, [])
                for filename in CHECKPOINTS:
                    value = load_checkpoint(path / filename)
                    self.assertEqual(value.get("options", {}), {} if method == "film" else {"injection": method})

    @torch.no_grad()
    def test_key_bias_cancels_in_attention(self):
        net = build_gain(NORM, True, options={"injection": "attention"}).split
        generator = torch.Generator().manual_seed(314)
        history = torch.randn(2, 32, 16, dtype=torch.float64, generator=generator)
        count = history.new_tensor([[32.], [9.]])
        h1, h2 = net.initial_hidden(2)
        context = {}
        with ExitStack() as hooks:
            for side in ("g", "m"):
                def capture(layer, args, side=side):
                    context[side] = args[0].clone()

                hooks.enter_context(getattr(net, f"mod_{side}").register_forward_pre_hook(capture))
            activation = history.new_zeros((2, 480))

            def attend():
                net.inject_context(activation, activation, *history[:, -1].chunk(2, dim=-1), h1=h1, h2=h2,
                                   context_history=history, context_count=count)
                return context.copy()

            original = attend()
            delta = torch.linspace(-2, 3, 16, dtype=history.dtype)
            net.key_g.bias.add_(delta)
            net.key_m.bias.sub_(2 * delta)
            shifted = attend()
            for side in ("g", "m"):
                torch.testing.assert_close(shifted[side], original[side], atol=1e-13, rtol=0)

    def _equal_files(self, left, right):
        for name in (*CHECKPOINTS, *LOGS):
            with self.subTest(file=name):
                self.assertTrue((left / name).read_bytes() == (right / name).read_bytes(), name)

    def test_explicit_default_bytes(self):
        implicit, explicit = self.root / "implicit", self.root / "explicit"
        kwargs = dict(sensor_nn=True, features=True, rounds=2, batch=2, pretrain_updates=0, validate_every=2)
        runner.train(self.ds, implicit, **kwargs)
        runner.train(self.ds, explicit, **kwargs, options={"injection": "film"})
        self.assertNotIn("injection", json.loads((explicit / "config.json").read_bytes()))
        self._equal_files(implicit, explicit)

    def test_window_attention_resume(self):
        full = self.root / "continuous"
        options = dict(feature_sources=["hidden", "window"], injection="attention")
        kwargs = dict(sensor_nn=True, features=True, rounds=4, batch=2, pretrain_updates=0, validate_every=1,
                      options=options)
        runner.train(self.ds, full, **kwargs)
        train_round = runner.train_round

        for at in (1, 2):
            with self.subTest(completed=at):
                stopped = self.root / f"resumed-{at}"

                def interrupt(*args, **kw):
                    if args[6] == at:
                        raise InterruptedError
                    return train_round(*args, **kw)

                with patch.object(runner, "train_round", interrupt), self.assertRaises(InterruptedError):
                    runner.train(self.ds, stopped, **kwargs)
                saved = load_checkpoint(stopped / "resume.pt")
                self.assertEqual(saved["round"], at)
                self.assertEqual(len(saved["state"]), 13)
                history, count = saved["state"][-2:]
                self.assertEqual(tuple(history.shape), (2, 32, 16))
                self.assertTrue(torch.equal(count, torch.full_like(count, 10 * at)))
                runner.resume_training(self.ds, stopped)
                for name in CHECKPOINTS:
                    compare_values(load_checkpoint(stopped / name), load_checkpoint(full / name), name)
                for name in LOGS:
                    with self.subTest(file=name):
                        self.assertEqual((stopped / name).read_bytes(), (full / name).read_bytes())

    @torch.no_grad()
    def test_old_checkpoints_and_structure_mismatch(self):
        generator = torch.Generator().manual_seed(231)

        def sample(*shape):
            return torch.randn(shape, generator=generator, dtype=torch.float64)

        f1, f2, j = sample(2, 18), sample(2, 18), sample(2, 3, 3)
        for enabled in (False, True):
            with self.subTest(context=enabled):
                model = build_gain(NORM, enabled)
                for layer in (model.split.l2[-1], model.split.l4[-1]):
                    layer.weight.copy_(0.01 * sample(*layer.weight.shape))
                projected = (sample(2, 8), sample(2, 8)) if enabled else None
                if enabled:
                    for layer in (model.split.mod_g, model.split.mod_m):
                        layer.weight.copy_(0.01 * sample(*layer.weight.shape))
                checkpoint = {"norm": NORM, "gain": model.state_dict()}
                self.assertEqual(checkpoint_options(checkpoint)["injection"], "film")
                path = self.root / f"old-{enabled}.pt"
                save_checkpoint(path, checkpoint)
                loaded = load_gain(path)
                self.assertEqual(loaded.split.use_context, enabled)
                expected = model.split(f1, f2, j, projected=projected)
                actual = loaded.split(f1, f2, j, projected=projected)
                self.assertIsNone(expected.factor)
                self.assertIsNone(actual.factor)
                for left, right in zip(expected[:-1], actual[:-1], strict=True):
                    self.assertTrue(torch.equal(left, right))
                if enabled:
                    save_checkpoint(path, dict(checkpoint, options={"injection": "shift"}))
                    with self.assertRaisesRegex(RuntimeError, "size mismatch for split.mod_g.weight"):
                        load_gain(path)
