"""기존 10 Hz 격자에서 조각 묶음과 기존 묶음의 학습·추론을 대조한다."""

from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from checks.compare_default_training import compare_values
from checks.compare_options_fixture import PROFILE, make_dataset
from checks.test_split_context_training import _activate_model
from srcs.filters.mag_gate import MagGate
from srcs.filters.split_gain import build_gain
from srcs.sensors.calibration import build_sensor
from srcs.sensors.timing import window_timing
from srcs.training import data
from srcs.training.gain import SEGMENT_SECONDS, _advance, make_optimizers, train_round
from srcs.training.sensors import losses_from_outputs, sensor_outputs


def _use_pieces(windows, offsets, length_s, *, sensor_only, dt_input, raw_prefix):
    # 입력과 물리적 dt는 그대로 두고 make_batch의 묶음 표현만 일반 경로로 바꾼다.
    timings = [window_timing(window) for window in windows]
    assert all(timing.legacy for timing in timings)
    return data._padded_gyro_batch(windows, timings, offsets, length_s, sensor_only=sensor_only,
                                   raw_prefix=raw_prefix)


class ForcedGrid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        ds = data.TrainingData(make_dataset(Path(folder.name), duration=70), PROFILE)
        cls.ds = ds
        norm = data.fit_norm(ds)
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(29)
            cls.sensor = build_sensor(norm)
            cls.sensor.gyro.cnn[-1].weight.normal_(std=0.005)
            cls.gain = build_gain(norm, context=True, mag_gate=MagGate("log_linear"))
            _activate_model(cls.gain)

    def batches(self, offset):
        ids = self.ds.ids("TRAIN")[:2]
        regular = data.make_batch(self.ds, ids, offset, SEGMENT_SECONDS)
        with patch.object(data, "_gyro_batch", _use_pieces):
            packed = data.make_batch(self.ds, ids, offset, SEGMENT_SECONDS)
        normal, general = regular[0], packed[0]
        compare_values(normal["g"], general["g"], "같은 자이로 입력")
        self.assertNotIn("pieces", normal)
        self.assertTrue(general["gyro_mask"].all())
        self.assertTrue(general["pieces"]["mask"].all())
        self.assertEqual(general["g_lengths"], [normal["g"].shape[1]] * len(ids))
        self.assertIs(general["pieces"], packed[1]["pieces"])
        return regular, packed

    def training_values(self, batch):
        sensor = deepcopy(self.sensor).train()
        inputs, labels = batch
        moments, dropout = [], []
        dropout_rng = []

        def before_dropout(layer, args):
            dropout_rng.append(torch.get_rng_state())

        def bn_input(layer, args):
            values = args[0].detach().transpose(1, 2)
            samples = values[args[1]] if len(args) > 1 and args[1] is not None else values.flatten(0, 1)
            variance, mean = torch.var_mean(samples, dim=0, correction=0)
            moments.append((len(samples), mean, variance))

        def dropout_mask(layer, args, output):
            keep = output.detach() != 0
            self.assertTrue(((args[0] != 0) & ~keep).any())
            self.assertTrue(keep.any())
            dropout.append(keep)

        with ExitStack() as hooks, torch.random.fork_rng(devices=[]):
            for layer in sensor.gyro.cnn:
                if isinstance(layer, torch.nn.BatchNorm1d):
                    hooks.enter_context(layer.register_forward_pre_hook(bn_input))
                if isinstance(layer, torch.nn.Dropout):
                    hooks.enter_context(layer.register_forward_pre_hook(before_dropout))
                    hooks.enter_context(layer.register_forward_hook(dropout_mask))
            torch.manual_seed(91)
            outputs = sensor_outputs(sensor, inputs, details=True)
            losses = losses_from_outputs(outputs, labels)
            sum(losses).backward()
        running = {}
        for name, layer in sensor.gyro.named_modules():
            if isinstance(layer, torch.nn.BatchNorm1d):
                self.assertEqual(layer.num_batches_tracked.item(), 1)
                running[name] = (layer.running_mean, layer.running_var, layer.num_batches_tracked)
        self.assertEqual((len(moments), len(running), len(dropout)), (4, 4, 4))
        gradients = {k: p.grad for k, p in sensor.named_parameters()}
        self.assertTrue(sensor.gyro.cnn[1].weight.grad.abs().any())
        return dict(outputs=outputs._asdict(), losses=losses, gradients=gradients, moments=moments,
                    running=running, dropout=dropout, dropout_rng=dropout_rng)

    def test_sensor_training_and_dropout(self):
        regular, packed = self.batches(10)
        compare_values(self.training_values(regular), self.training_values(packed), "센서 학습")

    @torch.no_grad()
    def test_split_eval_trace(self):
        def run(batch):
            inputs, labels = batch
            outputs = sensor_outputs(self.sensor, inputs, details=True)
            return _advance(self.gain, self.gain.initial_state(inputs["qinit"]), inputs, outputs, labels,
                            trace=True)

        for offset in (0, 51):
            with self.subTest(offset=offset):
                regular, packed = self.batches(offset)
                compare_values(run(regular), run(packed), "추론 상태·자세·추적 기록")

    def test_gain_round(self):
        def run(batch):
            gain, sensor = deepcopy(self.gain), deepcopy(self.sensor)
            optimizers = make_optimizers(gain)
            old = deepcopy(gain.state_dict())
            state, records = train_round(gain, sensor, optimizers, *batch, state=None, round_index=0,
                                         joint=False, warmup=0, scales=(1., 1., 1.))
            self.assertEqual([r["phase"] for r in records], ["gain"])
            self.assertTrue(any(not torch.equal(old[k], v) for k, v in gain.state_dict().items()))
            return state, records, gain.state_dict(), optimizers[0].state_dict()

        regular, packed = self.batches(10)
        compare_values(run(regular), run(packed), "이득 학습 한 라운드")
