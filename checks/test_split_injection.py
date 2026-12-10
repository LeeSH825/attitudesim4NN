"""합성 입력으로 전달 방식별 계산, 초별 상태와 구간 연결을 검사한다."""

from collections import namedtuple
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from checks.compare_default_training import compare_values
from checks.compare_options_fixture import PROFILE, make_dataset
from srcs.filters.split_filter import (
    SplitState, SplitWindowState, restore_split_state, run_split, split_advance,
    split_initial_state, split_state_type, split_update,
)
from srcs.filters.split_gain import build_gain
from srcs.sensors.calibration import build_sensor
from srcs.training.data import TrainingData, fit_norm, make_batch
from srcs.training.gain import _advance, _sensor_outputs
from srcs.training.options import INJECTIONS


UNSCALED_AT_INIT = ("film", "shift", "gain_scale", "attention")


def _activate_heads(gain):
    generator = torch.Generator().manual_seed(211)
    for head in (gain.split.l2, gain.split.l4):
        head[-1].weight.normal_(std=0.05, generator=generator)


def _activate_context(gain):
    generator = torch.Generator().manual_seed(215)
    for name, parameter in gain.split.named_parameters():
        if name.startswith(("project_", "mod_", "query_", "key_", "value_", "lag_", "gate_")):
            parameter.normal_(std=0.08, generator=generator)


def _compare_exact(actual, expected):
    for key in ("q", "h1", "h2"):
        compare_values(actual[key], expected[key], f"초별 {key}")


def _linear(x, layer):
    return x @ layer.weight.T + layer.bias


def _attention_reference(net, side, newest_first, prior_hidden):
    query = _linear(prior_hidden[-1], getattr(net, f"query_{side}"))
    width = 8 if side == "g" else 16
    scores, values = [], []
    for age, item in enumerate(newest_first):
        features = item[:, :width]
        key = _linear(features, getattr(net, f"key_{side}")) + getattr(net, f"lag_{side}")[age]
        scores.append((key * query).sum(-1) / 4)
        values.append(_linear(features, getattr(net, f"value_{side}")))
    weights = torch.stack(scores, dim=1).softmax(dim=1)
    return (weights.unsqueeze(-1) * torch.stack(values, dim=1)).sum(dim=1)


class SplitInjection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        tmp = TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / ".tmp")
        cls.addClassCleanup(tmp.cleanup)
        cls.ds = TrainingData(make_dataset(Path(tmp.name) / "dataset", duration=100), PROFILE)
        cls.norm = fit_norm(cls.ds)
        cls.affine = fit_norm(cls.ds, gyro_nn="affine")
        cls.ids = cls.ds.validation_ids[:2]

    def models(self, method=None, sources=("hidden",), mode="legacy", control="none"):
        norm = self.norm if mode == "legacy" else dict(self.affine, gyro_nn=mode)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(29)
            sensor = build_sensor(norm)
            if mode != "affine":
                sensor.gyro.cnn[-1].weight.normal_(std=0.005)
            for axis in sensor.mag.axes:
                axis.output.weight[0].normal_(std=0.03)
            options = dict(injection=method, feature_sources=list(sources), feature_control=control) if method else {}
            gain = build_gain(norm, method is not None, options=options)
            _activate_heads(gain)
        return gain, sensor

    def lane(self, gain, sensor, ids, seconds=40, chunk=40):
        state = None
        posteriors, h1, h2, zg, zm = [], [], [], [], []

        def collect_hidden(_module, _args, factors):
            h1.append(factors.h1)
            h2.append(factors.h2)

        with gain.split.register_forward_hook(collect_hidden):
            for offset in range(60, 60 + seconds, chunk):
                length = min(chunk, 60 + seconds - offset)
                inputs, labels = make_batch(self.ds, ids, offset, length, include_qinit=state is None)
                if state is None:
                    state = gain.initial_state(inputs["qinit"])
                outputs = _sensor_outputs(gain, sensor, inputs)
                state, q, trace = _advance(gain, state, inputs, outputs, labels, trace=True)
                posteriors.append(q)
                zg.extend(row["projected_gyro"] for row in trace)
                zm.extend(row["projected_mag"] for row in trace)
        return dict(q=torch.cat(posteriors, dim=1), h1=torch.stack(h1), h2=torch.stack(h2),
                    zg=torch.stack(zg, dim=1), zm=torch.stack(zm, dim=1))

    def single(self, gain, sensor, index, chunk):
        data = dict(self.ds.window(index))
        seconds = self.ds.window_s
        data.update(gyro_t_s=np.arange(1, 10 * seconds + 1) / 10, mag_t_s=np.arange(1, seconds + 1))
        result = run_split(data, self.ds.sigmas, gain, sensor, chunk, trace=True,
                           initial=self.ds.acquisition(index), allow_diagnostic=True)
        return {key: torch.from_numpy(values).unsqueeze(0) for key, values in (
            ("q", result["qhat_wxyz"][60:]), ("zg", result["trace"]["projected_gyro"]),
            ("zm", result["trace"]["projected_mag"]))}

    def assert_path_close(self, actual, expected):
        for key, value in actual.items():
            with self.subTest(field=key):
                torch.testing.assert_close(value, expected[key], atol=1e-12, rtol=0)

    @torch.no_grad()
    def test_zero_initialization(self):
        cases = (
            ("legacy", ["hidden"], "none"), ("legacy", ["oracle_vector"], "none"),
            ("legacy", ["hidden", "window"], "none"), ("affine", ["hidden"], "none"),
            ("legacy", ["hidden", "calibrator"], "batch_roll"),
        )
        for mode, sources, control in cases:
            ids = self.ids if control == "batch_roll" else self.ids[:1]
            plain, sensor = self.models(mode=mode)
            initial = self.lane(plain, sensor, ids, seconds=34)
            for method in UNSCALED_AT_INIT:
                with self.subTest(injection=method, sources=sources, mode=mode, control=control):
                    gain, _ = self.models(method, sources, mode, control)
                    _compare_exact(self.lane(gain, sensor, ids, seconds=34), initial)
                    for mod in (gain.split.mod_g, gain.split.mod_m):
                        self.assertEqual(mod.weight.count_nonzero().item(), 0)
                        self.assertEqual(mod.bias.count_nonzero().item(), 0)

    @torch.no_grad()
    def test_zero_initialization_sensitivity(self):
        plain, sensor = self.models()
        initial = self.lane(plain, sensor, self.ids[:1], seconds=3)
        for method in UNSCALED_AT_INIT:
            for side in ("g", "m"):
                with self.subTest(injection=method, side=side):
                    gain, _ = self.models(method)
                    mod = getattr(gain.split, f"mod_{side}")
                    mod.weight.normal_(std=0.15, generator=torch.Generator().manual_seed(31))
                    with self.assertRaisesRegex(AssertionError, "초별 q 텐서 불일치"):
                        _compare_exact(self.lane(gain, sensor, self.ids[:1], seconds=3), initial)

    @torch.no_grad()
    def test_shift_equals_film_with_zero_scale(self):
        shift, sensor = self.models("shift")
        film, _ = self.models("film")
        rng = torch.Generator().manual_seed(117)
        for short, both in ((shift.split.mod_g, film.split.mod_g), (shift.split.mod_m, film.split.mod_m)):
            for src, dest in ((short.weight, both.weight), (short.bias, both.bias)):
                src.normal_(std=0.08, generator=rng)
                dest[480:].copy_(src)
        _compare_exact(self.lane(shift, sensor, self.ids), self.lane(film, sensor, self.ids))

    @torch.no_grad()
    def test_gain_scale_factors_and_hidden(self):
        gain, _ = self.models("gain_scale")
        plain, _ = self.models()
        _activate_context(gain)
        net = gain.split
        rng = torch.Generator().manual_seed(125)

        def sample(*shape):
            return torch.randn(*shape, dtype=torch.float64, generator=rng)

        h1, h2 = net.initial_hidden(2)
        for _ in range(34):
            f1, f2, jacobian = sample(2, 18), sample(2, 18), sample(2, 3, 3)
            zg, zm = sample(2, 8), sample(2, 8)
            plain_step = plain.split(f1, f2, jacobian, h1, h2)
            scaled = net(f1, f2, jacobian, h1, h2, (zg, zm))
            h1, h2 = scaled.h1, scaled.h2
            for field in ("h1", "h2", "g1", "g2"):
                compare_values(getattr(scaled, field), getattr(plain_step, field), field)
            ug, um = (3 * (_linear(z, layer) / 3).tanh() for z, layer in ((zg, net.mod_g), (zm, net.mod_m)))
            self.assertTrue((ug.abs() < 3).all() and (um.abs() < 3).all())
            reference = (torch.diag_embed(ug.exp()) @ plain_step.g1 @ jacobian.mT
                         @ plain_step.g2 @ torch.diag_embed(um.exp()))
            torch.testing.assert_close(scaled.gain, reference, atol=1e-12, rtol=0)

    @torch.no_grad()
    def test_attention_context_and_history(self):
        gain, _ = self.models("attention", control="batch_roll")
        net = gain.split
        for lag in (net.lag_g, net.lag_m):
            self.assertEqual(lag.shape, (32, 16))
            self.assertEqual(lag.count_nonzero().item(), 0)
        _activate_context(gain)
        rng = torch.Generator().manual_seed(307)

        def sample(*shape):
            return torch.randn(*shape, dtype=torch.float64, generator=rng)

        state = gain.initial_state(sample(2, 4))
        # 빈 칸을 큰 값으로 채워 가림이 누락되면 첫 초부터 드러나게 한다.
        state = state._replace(context_history=1e3 * sample(2, 32, 16))
        chronological = []
        contexts = {}
        with ExitStack() as hooks:
            for side in ("g", "m"):
                def record(_module, args, side=side):
                    contexts[side] = args[0]
                hooks.enter_context(getattr(net, f"mod_{side}").register_forward_pre_hook(record))
            for step in range(35):
                last = state
                raw_g, raw_m = sample(2, 240), sample(2, 192)
                projected = torch.cat(net.project_context(raw_g, raw_m), dim=-1)
                chronological.append(projected)
                state, _ = split_update(gain, tuple(state), sample(2, 3), sample(2, 3), raw_g, raw_m, dt=raw_g.new_ones(2))
                count = min(step + 1, 32)
                self.assertTrue(torch.equal(state.context_count, state.q.new_full((2, 1), count)))
                recent = chronological[-count:]
                self.assertTrue(torch.equal(state.context_history[:, -count:], torch.stack(recent, dim=1)))
                for side, h in (("g", last.h1), ("m", last.h2)):
                    expected = _attention_reference(net, side, reversed(recent), h)
                    torch.testing.assert_close(contexts[side], expected, atol=1e-12, rtol=0)

    def test_attention_gradient_through_history(self):
        gain, _ = self.models("attention")
        with torch.no_grad():
            _activate_context(gain)
        state = gain.initial_state([[1., 0., 0., 0.]])
        field = state.q.new_tensor([[15, -3, 20]])
        mag = state.q.new_tensor([[10, 5, 21]])
        raw_g = torch.linspace(-1, 1, 240, dtype=state.q.dtype).reshape(1, -1).requires_grad_()
        raw_m = torch.linspace(1, -1, 192, dtype=state.q.dtype).reshape(1, -1).requires_grad_()
        first, record = split_update(gain, state, mag, field, raw_g, raw_m, dt=mag.new_ones(len(mag)))
        # 첫 초에서 오는 미분 경로 중 투영 이력만 연결한다.
        isolated = type(first)(*(v if name == "context_history" else v.detach()
                                 for name, v in zip(first._fields, first, strict=True)))
        # 두 번째 입력은 0이므로 투영 가중치 기울기는 첫 초에서만 생긴다.
        next_state = split_update(gain, isolated, mag, field, raw_g.detach() * 0, raw_m.detach() * 0,
                                  dt=mag.new_ones(len(mag)), trace=False)
        targets = (raw_g, raw_m, record["projected_gyro"], record["projected_mag"],
                   gain.split.project_g.weight, gain.split.project_m.weight)
        for grad in torch.autograd.grad(next_state.q.sum(), targets):
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().max().item(), 0)

    @torch.no_grad()
    def test_lane_and_inference(self):
        for method in INJECTIONS:
            for mode, sources in (("legacy", ["hidden"]), ("legacy", ["oracle_vector"]),
                                  ("affine_cnn", ["hidden", "window", "physical"])):
                with self.subTest(injection=method, sources=sources, mode=mode):
                    gain, sensor = self.models(method, sources, mode)
                    _activate_context(gain)
                    expected = self.lane(gain, sensor, self.ids[:1])
                    self.assert_path_close(self.single(gain, sensor, self.ids[0], 40), expected)

    @torch.no_grad()
    def test_chunk_boundaries(self):
        for method in INJECTIONS:
            for sources, control in ((["hidden"], "none"), (["hidden", "window"], "none"),
                                     (["hidden", "calibrator"], "batch_roll")):
                with self.subTest(injection=method, sources=sources, control=control):
                    gain, sensor = self.models(method, sources, control=control)
                    _activate_context(gain)
                    ids = self.ids if control == "batch_roll" else self.ids[:1]
                    full = self.lane(gain, sensor, ids)
                    if control == "none":
                        web = self.single(gain, sensor, ids[0], 40)
                    for chunk in (30, 10, 7):
                        with self.subTest(chunk=chunk):
                            self.assert_path_close(self.lane(gain, sensor, ids, chunk=chunk), full)
                            if control == "none":
                                self.assert_path_close(self.single(gain, sensor, ids[0], chunk), web)

    @torch.no_grad()
    def test_state_layout_and_public_updates(self):
        q = torch.tensor([[1., 0., 0., 0.]], dtype=torch.float64)
        mag, field = q.new_tensor([[10, 11, 12]]), q.new_tensor([[5, 8, 17]])
        gyro = q.new_zeros(1, 10, 3)
        for method in (None, *INJECTIONS):
            for sources in ([["hidden"]] if method is None else [["hidden"], ["hidden", "window"]]):
                with self.subTest(injection=method, sources=sources):
                    gain, _ = self.models(method, sources)
                    state = split_initial_state(gain, q60=q)
                    window = "window" in sources
                    fields = SplitWindowState._fields if window else SplitState._fields
                    if method == "attention":
                        fields += ("context_history", "context_count")
                        self.assertEqual(state.context_history.shape, (1, 32, 16))
                        self.assertEqual(state.context_count.shape, (1, 1))
                        for value in (state.context_history, state.context_count):
                            self.assertEqual(value.dtype, q.dtype)
                            self.assertEqual(value.count_nonzero().item(), 0)
                        with self.assertRaises(ValueError):
                            restore_split_state(tuple(state))
                    else:
                        self.assertIs(type(state), SplitWindowState if window else SplitState)
                        self.assertIs(type(restore_split_state(tuple(state))), type(state))
                    self.assertEqual(state._fields, fields)
                    self.assertIs(type(state), split_state_type(gain))
                    self.assertIs(type(restore_split_state(tuple(state), gain)), type(state))
                    with self.assertRaises(ValueError):
                        restore_split_state(tuple(state)[:-1], gain)
                    fake = namedtuple("WrongFields", (*fields[:-1], "bad_field"))(*state)
                    with self.assertRaisesRegex(ValueError, "상태"):
                        gain(fake, gyro, mag[:, None], field[:, None], q.new_zeros(1, 10, 240), q.new_zeros(1, 1, 192),
                             mag_dt_s=q.new_ones(1, 1))
                    if window:
                        self.assertEqual(state.ema_gyro.numel() + state.ema_mag.numel() + state.recent_y.numel(), 0)
                        with self.assertRaisesRegex(ValueError, "이동 통계"):
                            gain.update(state, q, mag, field, q.new_zeros(1, 245), q.new_zeros(1, 195), dt=q.new_ones(1))
                    if method == "attention" and not window:
                        hg, hm = q.new_zeros(1, 10, 240), q.new_zeros(1, 1, 192)
                        next_state = split_update(gain, tuple(state), mag, field, hg[:, -1], hm[:, 0],
                                                  dt=q.new_ones(1), trace=False)
                        attitude, advanced = split_advance(gain, tuple(state), gyro, mag[:, None], field[:, None], hg, hm,
                                                           mag_dt_s=q.new_ones(1, 1))
                        compare_values(attitude[:, 0], next_state.q, "첫 자세")
                        self.assertIs(type(next_state), type(advanced))
                        compare_values(next_state, advanced, "첫 갱신 상태")


if __name__ == "__main__":
    unittest.main()
