"""불규칙 자이로에서 학습형 필터의 인과성, 회전과 묶음 채움을 확인한다."""

from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np
import torch

from srcs.attitude.quaternion import body, qangle, qexp, qmul
from srcs.filters.mag_gate import MagGate
from srcs.filters.split_filter import SplitKalmanNet, run_split
from srcs.sensors.calibration import build_sensor
from srcs.training.data import calibrated_acquisition, make_batch
from srcs.training.gain import _advance, _attitude_loss
from srcs.training.sensors import _mag_check_priors, losses_from_outputs, sensor_outputs


def window(end, mag):
    gyro = np.tile([0., 0.02, 0.], (len(end), 1))
    field = np.tile([30., 5., -2.], (len(mag), 1))
    return dict(gyro_t_s=end, mag_t_s=mag, gyro_nominal_hz=8,
                gyro_raw_rad_s=gyro, gyro_true_rad_s=gyro.copy(),
                B_I_uT=field, mag_raw_uT=field.copy(), mag_true_B_uT=field.copy(),
                q_true_wxyz=qexp(np.outer(np.r_[0., mag], [0., 0.02, 0.])))


def calibrated_sensor():
    norm = dict(gmean=[0.] * 3, gstd=[1.] * 3, gyro_cap_rad_s=0.05, mmean=[0.] * 3, mstd=[30.] * 3,
                affine_C=np.eye(3), affine_d=[0.] * 3, gyro_dt_input="normalized",
                gyro_dt_mean_s=0.125, gyro_dt_std_s=0.001)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(235)
        sensor = build_sensor(norm)
        with torch.no_grad():
            sensor.gyro.cnn[-1].weight.normal_(std=0.01)
    return sensor


class Windows:
    window_s = 4
    gyro_dt_input = "normalized"

    def __init__(self):
        self.rows = [window(np.arange(1, n + 1) * (4 / n), np.arange(4) + 0.598) for n in (31, 33)]

    def window(self, i):
        return self.rows[i]

    def measurements(self, i):
        return self.rows[i]

    def mag_disturbance_mask(self, i):
        return np.zeros(len(self.rows[i]["mag_raw_uT"]), dtype=bool)


class SplitTiming(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_constant_rate(self):
        end = np.arange(1, 33) / 8
        gain = SplitKalmanNet(30., initial_gain_scale=0.)
        q0 = qexp(np.array([0.03, -0.01, 0.2]))
        for mag in (np.arange(1, 5), np.arange(4) + 0.598):
            data = window(end, mag)
            estimate = run_split(data, {}, gain, q0=q0, chunk_s=1)["qhat_wxyz"]
            expected = qmul(q0, qexp(np.outer(mag, [0., 0.02, 0.])))
            self.assertLess(np.max(qangle(expected, estimate)), 1e-12)

    def test_future_values(self):
        rng = np.random.default_rng(28)
        end = np.cumsum(rng.uniform(0.1215, 0.1285, 33))
        data = window(end, np.arange(4) + 0.598)
        for sensor in (None, calibrated_sensor()):
            gain = SplitKalmanNet(30., context=sensor is not None,
                                  mag_gate=MagGate("log_linear") if sensor is not None else None)
            def estimate(gyro):
                return run_split(dict(data, gyro_raw_rad_s=gyro), {}, gain, sensor, trace=True)
            raw = data["gyro_raw_rad_s"]
            reference = estimate(raw)
            altered = raw.copy()
            altered[end > data["mag_t_s"][1]] = rng.normal(size=altered[end > data["mag_t_s"][1]].shape)
            result = estimate(altered)
            for key, values in reference["trace"].items():
                np.testing.assert_array_equal(result["trace"][key][:2], values[:2], err_msg=key)
            np.testing.assert_array_equal(reference["qhat_wxyz"][:2], result["qhat_wxyz"][:2])
            altered[0] += 0.01
            self.assertFalse(np.array_equal(estimate(altered)["qhat_wxyz"][0], reference["qhat_wxyz"][0]))

    def test_eval_mixed_windows(self):
        ds = Windows()
        self.check_batch(ds)
        ds.rows[0] = window(np.arange(1, 41) / 10, np.arange(1, 5))
        for row in ds.rows:
            row["gyro_nominal_hz"] = 10
        self.check_batch(ds)

    def assert_relative(self, actual, expected, key):
        if key in ("q", "qprior", "qpost", "previous_prior_q", "previous_post_q", "older_post_q"):
            self.assertLessEqual(np.max(qangle(actual.numpy(), expected.numpy())), 1e-12, key)
        else:
            error = torch.linalg.vector_norm(actual - expected)
            self.assertLessEqual(error, 1e-12 * torch.linalg.vector_norm(expected), key)

    def check_batch(self, ds):
        gain = SplitKalmanNet(30., context=True, mag_gate=MagGate("log_linear"),
                              options={"feature_sources": ["hidden", "calibrator", "window", "physical", "mag_check"]})
        sensor = calibrated_sensor()
        def evaluate(ids):
            inputs, labels = make_batch(ds, ids, list(ids), 3)
            outputs = sensor_outputs(sensor, inputs, details=True)
            result = gain(gain.initial_state(inputs["qinit"]), outputs.gyro, outputs.mag, inputs["BI"],
                          outputs.hg, outputs.hm, outputs=outputs, labels=labels, mag_dt_s=inputs["mag_dt_s"],
                          pieces=inputs.get("pieces"), trace=True)
            return *result, outputs
        with torch.no_grad():
            state, attitude, records, sensors = evaluate([0, 1])
            for i in (0, 1):
                single, expected, trace, lone = evaluate([i])
                self.assert_relative(attitude[i], expected[0], "q")
                for key, a, b in zip(sensors._fields, sensors, lone):
                    if a is not None:
                        self.assert_relative(a[i, :b.shape[1]], b[0], key)
                for j, key in enumerate(state._fields):
                    row = state[j][:, i:i+1] if key in ("h1", "h2") else state[j][i:i+1]
                    self.assert_relative(row, single[j], key)
                for actual, wanted in zip(records, trace):
                    for key in wanted:
                        self.assert_relative(actual[key][i], wanted[key][0], key)

    def test_raw_and_affine_batch(self):
        ds = Windows()
        ds.gyro_dt_input = None
        norm = dict(gyro_nn="affine", gyro_S_inv=np.eye(3), gyro_b=[0.001, 0.002, 0.003],
                    mmean=[0.] * 3, mstd=[30.] * 3, affine_C=np.eye(3), affine_d=[0.] * 3)
        for sensor in (None, build_sensor(norm).eval()):
            gain = SplitKalmanNet(30.)
            def run(ids):
                inputs, labels = make_batch(ds, ids, list(ids), 3)
                inputs["g"][~inputs["gyro_mask"]] = torch.nan
                outputs = sensor_outputs(sensor, inputs) if sensor is not None else None
                return _advance(gain, gain.initial_state(inputs["qinit"]), inputs, outputs, labels)[1]
            with torch.no_grad():
                attitude = run([0, 1])
                for i in (0, 1):
                    self.assert_relative(attitude[i], run([i])[0], "q")

    def test_priors_in_one_batch(self):
        ds = Windows()
        sensor = calibrated_sensor()
        gain = SplitKalmanNet(30., context=True, options={"feature_sources": ["mag_check"]})
        with torch.no_grad():
            expected = torch.cat([_mag_check_priors(gain, sensor, ds, [i], 4, start="direct") for i in (0, 1)])
            calls = []
            def record(module, args):
                calls.append((type(module).__name__, args[0].shape[0]))
            with (sensor.gyro.cnn[1].register_forward_pre_hook(record),
                  sensor.mag.register_forward_pre_hook(record), gain.split.l1[0].register_forward_pre_hook(record)):
                actual = _mag_check_priors(gain, sensor, ds, [0, 1], 4, start="direct")
            self.assertEqual(calls, [("Conv1d", 2), ("MagHNN", 2)] + [("Linear", 2)] * 4)
            self.assert_relative(actual, expected, "qprior")

    @torch.no_grad()
    def test_calibrated_start_priors_in_one_batch(self):
        ds = Windows()
        ds.window_s = 64
        ds.sigmas = {"gyro_rad_s": 1e-5, "mag_uT": 0.1}
        mag = np.arange(ds.window_s) + 0.598
        ds.rows = [window(np.arange(1, n+1) * (ds.window_s/n), mag) for n in (508, 513)]
        sensor = calibrated_sensor()
        gain = SplitKalmanNet(30., context=True, options={"feature_sources": ["mag_check"]})
        expected_q, expected_priors = [], []
        for w in ds.rows:
            field = np.stack([30*np.cos(mag/20), 25*np.sin(mag/20), 10+mag/10], axis=-1)
            w["B_I_uT"] = field
            w["mag_raw_uT"] = body(w["q_true_wxyz"][1:], field)
            initial = calibrated_acquisition(w, ds.sigmas, sensor)
            expected_q.append(initial["q60"])
            result = run_split(w, ds.sigmas, gain, sensor, initial=initial, trace=True)
            expected_priors.append(result["trace"]["qprior"])
        gyro_calls, mag_shapes = [], []
        with (sensor.gyro.cnn[1].register_forward_pre_hook(lambda module, args: gyro_calls.append(len(args[0]))),
              sensor.mag.register_forward_pre_hook(lambda module, args: mag_shapes.append(args[0].shape[:2])),
              patch.object(gain, "initial_state", wraps=gain.initial_state) as initial_state):
            actual = _mag_check_priors(gain, sensor, ds, [0, 1], ds.window_s, start="calibrated60")
        self.assertEqual(gyro_calls, [2, 2])
        self.assertEqual(mag_shapes, [(2, 60), (2, 4)])
        self.assertLessEqual(qangle(initial_state.call_args.args[0], np.stack(expected_q)).max(), 1e-12)
        self.assert_relative(actual, torch.from_numpy(np.stack(expected_priors)), "qprior")

    def test_padding_excluded_from_training(self):
        inputs, labels = make_batch(Windows(), [0, 1], 0, 4)
        model = calibrated_sensor().train()
        gain = SplitKalmanNet(30., context=True, mag_gate=MagGate("log_linear")).train()

        def train(sensor, gain, batch):
            moments = []
            def record_bn(module, args):
                x, mask = args
                actual = x.detach().transpose(1, 2)[mask]
                variance, mean = torch.var_mean(actual, dim=0, correction=0)
                moments.extend((mean, variance))
            for layer in sensor.gyro.cnn:
                if isinstance(layer, torch.nn.BatchNorm1d):
                    layer.register_forward_pre_hook(record_bn)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(91)
                predicted = sensor_outputs(sensor, batch, details=True)
                initial = gain.initial_state(inputs["qinit"])
                _, posterior = _advance(gain, initial, batch, predicted, labels)
                attitude = _attitude_loss(posterior, labels["q"][:, 1:])
                gyro_loss, mag_loss = losses_from_outputs(predicted, labels)
                objective = attitude + 0.1 * gyro_loss + 0.1 * mag_loss
                objective.backward()
            self.assertEqual(len(moments), 8)
            result = dict(posterior=posterior, attitude=attitude, gyro_loss=gyro_loss, mag_loss=mag_loss,
                          objective=objective, **{k: v for k, v in predicted._asdict().items() if v is not None})
            result.update({f"bn_{i}": v for i, v in enumerate(moments)})
            result.update({name: v for name, v in sensor.named_buffers()
                           if "running_" in name or "num_batches" in name})
            for name, net in (("sensor", sensor), ("gain", gain)):
                gradients = {f"{name}.{k}": p.grad for k, p in net.named_parameters() if p.grad is not None}
                self.assertTrue(any(torch.count_nonzero(v) for v in gradients.values()), name)
                result.update(gradients)
            return result
        mask = ~inputs["gyro_mask"]
        self.assertTrue(mask.any())
        changed = {**inputs, "g": inputs["g"].clone(), "gyro_dt": inputs["gyro_dt"].clone()}
        changed["g"][mask] = torch.nan
        changed["gyro_dt"][mask] = torch.nan
        expected = train(deepcopy(model), deepcopy(gain), inputs)
        actual = train(model, gain, changed)
        self.assertEqual(actual.keys(), expected.keys())
        for key, tensor in actual.items():
            reference = expected[key]
            self.assertEqual((tensor.shape, tensor.dtype), (reference.shape, reference.dtype), key)
            self.assertTrue(torch.isfinite(tensor).all(), key)
            data = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
            wanted = reference.detach().contiguous().reshape(-1).view(torch.uint8)
            self.assertTrue(torch.equal(data, wanted), key)

    def test_batch_norm_includes_each_rows_left_replication(self):
        ds = Windows()
        inputs, _ = make_batch(ds, [0, 1], [0, 1], 3)
        raw = inputs["g"]
        raw.copy_(torch.randn(raw.shape, generator=torch.Generator().manual_seed(12), dtype=raw.dtype))
        sensor = calibrated_sensor().train()
        calls = []
        def check_moments(layer, args, output):
            x, valid = args
            # 단독 CNN의 각 합성곱 뒤에 남는 왼쪽 복제부터 마지막 실제 표본까지 잇는다.
            left = x.shape[-1] - raw.shape[1]
            lengths = inputs["g_lengths"]
            rows = [x[i, :, :left+n].T for i, n in enumerate(lengths)]
            real = torch.cat(rows)
            expected_mask = torch.zeros_like(valid)
            for i, n in enumerate(lengths):
                expected_mask[i, :left+n] = True
            self.assertTrue(torch.equal(expected_mask, valid))
            mu, var = real.mean(0), real.var(0, correction=0)
            normalized = ((real - mu) * (var + layer.eps).rsqrt()) * layer.weight + layer.bias
            torch.testing.assert_close(output.transpose(1, 2)[valid], normalized, atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(layer.running_mean, mu * layer.momentum, atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(layer.running_var, (1-layer.momentum) + real.var(0) * layer.momentum,
                                       atol=1e-12, rtol=1e-12)
            self.assertEqual(int(layer.num_batches_tracked), 1)
            calls.append(len(real))
        for layer in sensor.gyro.cnn:
            if isinstance(layer, torch.nn.BatchNorm1d):
                layer.register_forward_hook(check_moments)
        sensor_outputs(sensor, inputs)
        self.assertEqual(calls, [sum(inputs["g_lengths"]) + len(raw) * left for left in (504, 480, 384, 0)])
