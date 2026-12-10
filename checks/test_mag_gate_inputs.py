"""보정 센서로 계산하는 자력계 배율, 추적 상태와 학습 척도를 검사한다."""

from hashlib import sha256
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from checks.compare_options_fixture import PROFILE, make_dataset
from checks.compare_default_training import compare_values
from srcs.attitude.quaternion import body, qexp, qmul, qnormalize
from srcs.filters.mag_gate import MagGate, mag_gate_step, read_mag_gate, save_mag_gate
from srcs.filters.sensor_nn_mekf import sensor_chunk
from srcs.filters.split_filter import restore_split_state, run_split
from srcs.filters.split_gain import build_gain
from srcs.sensors.calibration import build_sensor
from srcs.training.data import TrainingData, calibrated_acquisition, fit_norm, make_batch
from srcs.training.gain import mag_gate_scales


TRACE_FIELDS = ("gain_factor", "mag_gate_d1_uT", "mag_gate_d3_uT", "mag_gate_age_s")
FORMS = ("log_linear", "square_linear", "mlp")
REFERENCE = Path(r"C:\Users\Xynus_Main\Downloads\Thesis\my_filter\output\calib_feature_20261207\gate_learning\reference")


def setUpModule():
    torch.set_num_threads(1)


class MagGateFormula(unittest.TestCase):
    def test_initial_forms_and_rng(self):
        names = (("u",), ("c", "beta"), ("net.0.weight", "net.0.bias", "net.2.weight", "net.2.bias"))
        x = torch.tensor([4.0, 160.0], dtype=torch.float64)
        for form, expected_names in zip(FORMS, names):
            with self.subTest(form=form):
                before = torch.get_rng_state()
                gate = MagGate(form, seed=13)
                self.assertTrue(torch.equal(before, torch.get_rng_state()))
                self.assertEqual(tuple(dict(gate.named_parameters())), expected_names)
                w = gate(x, torch.zeros_like(x))
                self.assertEqual(w.dtype, torch.float64)
                if form == "square_linear":
                    self.assertAlmostEqual(w[0].item(), 0.5, places=14)
                    self.assertEqual(w[1].item(), gate(x[:1] * 25, x[:1] * 0).item())
                else:
                    np.testing.assert_allclose(w.detach().numpy(), 1 / (1 + math.exp(-2)), rtol=0, atol=1e-15)

    def test_hand_calculation_and_reset(self):
        gate = MagGate("square_linear", scales=(3., 2.))
        c = np.array([[3., 2., 7.], [21., -1., 2.]])
        b = np.array([[9., 8., 0.], [20., 0., 1.]])
        age = np.array([11., 179.5])
        state = tuple(torch.tensor(v) for v in (c, b, age[:, None]))
        theta = np.array([0.3, -0.6])
        dq = torch.tensor(np.column_stack((np.cos(theta/2), np.zeros((2, 2)), np.sin(theta/2))))
        for t in range(5):
            mag = np.array([[12. + t, 5. + t, 2.], [70. - 10*t, -3., 1.]])
            field = np.array([[13., 3. + t, 2.], [19., 2., 2. - t]])
            first = np.array([t == 0, t == 2])
            w = np.empty(2)
            d1 = np.empty(2)
            d3 = np.empty(2)
            for i, angle in enumerate(theta):
                cs, sn = math.cos(angle), math.sin(angle)
                p = np.array([[cs, sn, 0], [-sn, cs, 0], [0, 0, 1]]) @ c[i]
                r, delta = mag[i] - p, field[i] - b[i]
                d1[i] = abs(np.linalg.norm(mag[i]) - np.linalg.norm(field[i]))
                if first[i]:
                    w[i], d1[i], d3[i] = 1., 0., 0.
                    c[i], b[i], age[i] = mag[i], field[i], 0.
                    continue
                d3[i] = abs(np.linalg.norm(r) - np.linalg.norm(delta))
                x1 = min((d1[i] / 3.)**2, 100.)
                x3 = min(d3[i]**2 / (4. + (0.05 * age[i])**2), 100.)
                w[i] = 1 / (1 + math.exp(-8. + 2.*x1 + 2.*x3))
                c[i] = p + 0.3 * w[i] * r
                b[i] += 0.3 * w[i] * delta
                age[i] = (1 - w[i]) * (age[i] + 1)
                if age[i] >= 180.:
                    c[i], b[i], age[i] = mag[i], field[i], 0.
            actual = mag_gate_step(gate, torch.tensor(mag), torch.tensor(field), dq, state, torch.tensor(first),
                                   dt=dq.new_ones(len(dq)))
            state = actual[-1]
            if t == 0:
                self.assertEqual(age[1], 0.)
                self.assertLess(w[1], 1e-10)
            for value, expected in zip((*actual[:4], *state), (w, d1, d3, age, c, b, age[:, None])):
                np.testing.assert_allclose(value.detach().numpy(), expected, atol=1e-12, rtol=0)

    def test_detached_tracking_inputs(self):
        gate = MagGate("log_linear")
        with torch.no_grad():
            gate.u.copy_(gate.u.new_tensor([0.1, -0.2, -0.12]))
        mag = torch.tensor([[3., 5., 2.]], dtype=torch.float64, requires_grad=True)
        field = torch.tensor([[1., 4., 2.]], dtype=torch.float64, requires_grad=True)
        dq = torch.tensor([[1., 0., 0., 0.]], dtype=torch.float64, requires_grad=True)
        state = (field.detach().clone(), field.detach().clone(), mag.new_zeros((1, 1)))
        w, d1, d3, age, state = mag_gate_step(gate, mag, field, dq, state, torch.tensor([False]), dt=mag.new_ones(1))
        self.assertFalse(any(v.requires_grad for v in (d1, d3, age, *state)))
        w.sum().backward()
        self.assertTrue((gate.u.grad != 0).all())
        self.assertTrue(all(v.grad is None for v in (mag, field, dq)))


class MagGateTrajectory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1] / ".tmp"
        root.mkdir(exist_ok=True)
        tmp = TemporaryDirectory(dir=root)
        cls.addClassCleanup(tmp.cleanup)
        cls.ds = TrainingData(make_dataset(Path(tmp.name) / "dataset", duration=100), PROFILE)
        cls.norm = fit_norm(cls.ds)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(11)
            cls.sensor = build_sensor(cls.norm).eval()
        cls.gain = build_gain(cls.norm, mag_gate=MagGate("square_linear", scales=(0.7, 0.4)))
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(13)
            for axis in cls.sensor.mag.axes:
                axis.output.weight[0].normal_(std=2.0)
            cls.sensor.gyro.cnn[-1].weight.normal_(std=0.5)
            for layer in (cls.gain.split.l2[-1], cls.gain.split.l4[-1]):
                layer.weight.normal_(std=0.1)
        cls.data = dict(cls.ds.window(1), gyro_t_s=np.arange(1, 1001) / 10, mag_t_s=np.arange(1, 101))

    @torch.no_grad()
    def test_gain_and_state_with_context(self):
        inputs, _ = make_batch(self.ds, [1, 2], 60, 4, include_qinit=False)
        o = self.sensor.outputs(inputs["g"], inputs["m"], active_start=inputs["active_start"], details=True)
        for injection, source in (("film", "hidden"), ("shift", "window"), ("gain_scale", "window"),
                                  ("attention", "hidden"), ("attention", "window")):
            with self.subTest(injection=injection, source=source):
                opts = {"injection": injection, "feature_sources": [source]}
                gate = MagGate("log_linear")
                gain = build_gain(self.norm, True, options=opts, mag_gate=gate)
                q = [[1., 0., 0., 0.], [0., 1., 0., 0.]]
                state = gain.initial_state(q)
                base = build_gain(self.norm, True, options=opts).initial_state(q)
                self.assertEqual(state._fields, (*base._fields, "gate_c", "gate_b", "gate_age"))
                raw_gains = []
                with gain.split.register_forward_hook(lambda m, args, out: raw_gains.append(out.gain)):
                    state, _, trace = gain(state, o.gyro, o.mag, inputs["BI"], o.hg, o.hm, mag_dt_s=inputs["mag_dt_s"],
                                           outputs=o, trace=True)
                self.assertIs(type(restore_split_state(tuple(state), gain)), type(state))
                for raw, row in zip(raw_gains, trace):
                    expected = row["gain_factor"].unsqueeze(-1) * raw
                    self.assertTrue(torch.equal(expected, row["gain_normalized"]))
                self.assertLess(trace[1]["gain_factor"].max().item(), 1.)
                self.assertGreater(raw_gains[1].abs().sum().item(), 0.)

    @torch.no_grad()
    def test_attitude_independence(self):
        def run(q):
            return run_split(self.data, self.ds.sigmas, self.gain, self.sensor, initial="direct",
                             q0=q, chunk_s=30, trace=True)

        full = run([1, 0, 0, 0])
        changed = run([0, 0, 1, 0])
        self.assertFalse(np.array_equal(full["qhat_wxyz"], changed["qhat_wxyz"]))
        self.assertEqual(full["trace"]["gain_factor"][0].item(), 1.)
        self.assertGreater(np.ptp(full["trace"]["gain_factor"][1:]), 0.)
        for name in TRACE_FIELDS:
            with self.subTest(field=name):
                compare_values(torch.from_numpy(full["trace"][name]), torch.from_numpy(changed["trace"][name]), name)

    @torch.no_grad()
    def test_run_split_calibrated_sensor_chunks(self):
        initial = calibrated_acquisition(self.data, self.ds.sigmas, self.sensor)
        result = run_split(self.data, self.ds.sigmas, self.gain, self.sensor, initial=initial, chunk_s=30, trace=True)
        first = 60
        np.testing.assert_array_equal(result["qhat_wxyz"][:first], initial["q_prefix"])
        np.testing.assert_array_equal(result["trace"]["time"], self.data["mag_t_s"][first:])
        self.assertEqual([result["trace"][key][0].item() for key in TRACE_FIELDS], [1., 0., 0., 0.])
        raw_g, raw_m, field = (torch.from_numpy(np.array(self.data[key]))[None] for key in
                                ("gyro_raw_rad_s", "mag_raw_uT", "B_I_uT"))
        state = self.gain.initial_state(torch.as_tensor(initial["q60"])[None])
        for lo in range(first, self.ds.window_s, 30):
            hi = min(lo + 30, self.ds.window_s)
            g, _, m, _ = sensor_chunk(self.sensor, raw_g, raw_m, lo, hi, return_hidden=False)
            state, q, trace = self.gain(state, g, m, field[:, lo:hi], mag_dt_s=m.new_ones(m.shape[:2]), trace=True)
            compare_values(q[0], torch.from_numpy(result["qhat_wxyz"][lo:hi]), "자세")
            for key in TRACE_FIELDS:
                expected = torch.stack([row[key][0] for row in trace])
                compare_values(expected, torch.from_numpy(result["trace"][key][lo-first:hi-first]), key)
        for key in ("gate_c", "gate_b", "gate_age"):
            compare_values(getattr(state, key), getattr(result["final_state"], key), key)

    @torch.no_grad()
    def test_forward_chunks_and_first_rows(self):
        inputs, _ = make_batch(self.ds, [0, 1], 60, 20, include_qinit=False)
        outputs = self.sensor.outputs(inputs["g"], inputs["m"], active_start=inputs["active_start"])
        gain = self.gain
        q0 = [[1., 0., 0., 0.], [0., 1., 0., 0.]]
        first = gain.initial_state(q0)
        initial, _, _ = gain(first, outputs.gyro[:, :10], outputs.mag[:, :1], inputs["BI"][:, :1],
                                   mag_dt_s=inputs["mag_dt_s"][:, :1], trace=True)
        # 한 행만 이미 추적 중인 경우도 첫 초의 초기화를 행마다 적용한다.
        initial = initial._replace(update_count=initial.update_count.new_tensor([[0.], [1.]]))

        def advance(state, start, stop):
            return gain(state, outputs.gyro[:, 10*start:10*stop], outputs.mag[:, start:stop],
                        inputs["BI"][:, start:stop], mag_dt_s=inputs["mag_dt_s"][:, start:stop], trace=True)

        final, attitude, trace = advance(initial, 1, 20)
        self.assertEqual(trace[0]["gain_factor"][0].item(), 1.)
        self.assertEqual(trace[0]["mag_gate_d3_uT"][0].item(), 0.)
        self.assertGreater(trace[0]["mag_gate_d3_uT"][1].item(), 0.)
        end, chunks, records = initial, [], []
        for lo in range(1, 20, 7):
            end, q, rows = advance(end, lo, min(lo + 7, 20))
            chunks.append(q)
            records.extend(rows)
        compare_values(attitude, torch.cat(chunks, dim=1), "자세")
        compare_values(final, end, "필터 상태")
        for expected, actual in zip(trace, records, strict=True):
            for name in TRACE_FIELDS:
                compare_values(expected[name], actual[name], name)

    @torch.no_grad()
    def test_scales_exclude_masked_and_apply_floor(self):
        ds = self.ds
        train = ds.ids("TRAIN")
        window = {}
        masks = {}
        expected = []
        for i in train:
            t = np.arange(ds.window_s)
            mag = np.zeros((ds.window_s, 3))
            mag[:, 0] = 50. + 0.01*t + i
            mag[60, 0] += 12.
            mag[-1, 0] += 1000.
            field = np.zeros_like(mag)
            field[:, 0] = 30.
            window[i] = dict(ds.window(i), mag_raw_uT=mag, B_I_uT=field,
                             gyro_raw_rad_s=np.zeros((ds.window_s*10, 3)))
            masks[i] = t == ds.window_s - 1
            expected.extend(mag[61:-1, 0] + 4. - 30.)
        with torch.random.fork_rng(devices=[]):
            sensor = build_sensor(dict(self.norm, affine_C=np.eye(3), affine_d=[4., 0., 0.]))
        with patch.object(ds, "window", window.__getitem__), patch.object(ds, "mag_disturbance_mask", masks.__getitem__):
            actual = mag_gate_scales(sensor, ds, start="calibrated60", batch=2)
        s1 = np.quantile(expected, 0.99)
        np.testing.assert_allclose([actual["s1"], actual["s3"]], [s1, s1/2], atol=1e-12, rtol=0)

    @torch.no_grad()
    def test_scales_follow_masked_seconds_and_use_gyro_history(self):
        ds = self.ds
        ids = ds.ids("TRAIN")
        windows = {}
        masks = {}
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(13)
            sensor = build_sensor(dict(self.norm, gyro_cap_rad_s=0.02))
            sensor.gyro.cnn[-1].weight.normal_(std=0.3)
        for i in ids:
            window = ds.window(i)
            mag = window["mag_raw_uT"].copy()
            mag[::9, 0] *= -1
            windows[i] = dict(window, mag_raw_uT=mag)
            masks[i] = (np.arange(ds.window_s) + i) % 9 == 0
        with patch.object(ds, "window", windows.__getitem__), patch.object(ds, "mag_disturbance_mask", masks.__getitem__):
            actual = mag_gate_scales(sensor, ds, start="direct", batch=4)
            d1, d3 = [], []
            for off in range(0, ds.window_s, 30):
                length = min(30, ds.window_s - off)
                inputs, _ = make_batch(ds, ids, off, length, include_qinit=False)
                corrected = sensor.outputs(inputs["g"], inputs["m"], active_start=inputs["active_start"],
                                           return_hidden=False)
                inc = qexp(corrected.gyro.numpy() * 0.1).reshape(len(ids), length, 10, 4)
                turns = inc[:, :, 0]
                for k in range(1, 10):
                    turns = qnormalize(qmul(turns, inc[:, :, k]))
                for j in range(length):
                    t = off + j
                    m = corrected.mag[:, j].numpy()
                    field = inputs["BI"][:, j].numpy()
                    keep = np.array([not masks[i][t] for i in ids])
                    if t == 0:
                        c, b = m.copy(), field.copy()
                    else:
                        d1.extend(np.abs(np.linalg.norm(m, axis=-1) - np.linalg.norm(field, axis=-1))[keep])
                        p = body(turns[:, j], c)
                        r, delta = m - p, field - b
                        d3.extend(np.abs(np.linalg.norm(r, axis=-1) - np.linalg.norm(delta, axis=-1))[keep])
                        c, b = p + 0.3*r, b + 0.3*delta
        s1, s3 = np.quantile(d1, 0.99), np.quantile(d3, 0.99)
        self.assertGreater(s3, s1/2)
        np.testing.assert_allclose([actual["s1"], actual["s3"]], [s1, s3], rtol=0, atol=1e-12)


class MagGateReference(unittest.TestCase):
    @torch.no_grad()
    def check_reference(self, number, *, tmax=False):
        directory = Path(os.environ.get("MAG_GATE_REFERENCE_DIR", REFERENCE))
        pt = directory / f"gate_ref_form{number}.pt"
        arrays = directory / (pt.stem + ("_tmax.npz" if tmax else ".npz"))
        try:
            digest = sha256(pt.read_bytes()).hexdigest()
            with np.load(arrays, allow_pickle=False) as z:
                values = {key: torch.as_tensor(z[key]) for key in ("mag", "field", "turn", "w", "d1", "d3", "age")}
                first = torch.from_numpy(np.array(z["first"]))
            gate, _ = read_mag_gate(pt, FORMS[number-1], digest)
        except OSError as exc:
            self.skipTest(f"참조 파일을 읽을 수 없습니다. {exc}")
        mag = values["mag"]
        rows, length, _ = mag.shape
        if first.ndim == 0:
            first = first.expand(rows)
        self.assertEqual(first.shape, (rows,))
        self.assertTrue(((0 <= first) & (first < length) & (first == first.long())).all())
        state = (mag.new_zeros(rows, 3), mag.new_zeros(rows, 3), mag.new_zeros(rows, 1))
        tracked = torch.arange(length)[None, :] >= first[:, None]
        names = ("w", "d1", "d3", "age")
        actual = {key: torch.empty_like(values[key]) for key in names}
        for t in range(int(first.min()), length):
            w, d1, d3, age, state = mag_gate_step(gate, mag[:, t], values["field"][:, t], values["turn"][:, t],
                                                  state, t == first, dt=mag.new_ones(rows))
            for key, output in zip(names, (w, d1, d3, age)):
                actual[key][:, t] = output
        for key in names:
            with self.subTest(file=arrays.name, field=key):
                torch.testing.assert_close(actual[key][tracked], values[key][tracked], rtol=0, atol=1e-12)
        if tmax:
            for t in (1179, 1360):
                self.assertGreater(actual["age"][0, t-1].item(), 0.)
                self.assertEqual(actual["age"][0, t].item(), 0.)

    def test_log_linear(self):
        self.check_reference(1)

    def test_different_first_per_row(self):
        first = np.array([1, 3])
        shape = (2, 5)
        mag = np.tile([3., 4., 0.], (*shape, 1))
        field = np.tile([1., 0., 0.], (*shape, 1))
        turn = np.tile([1., 0., 0., 0.], (*shape, 1))
        factor = 1 / (1 + math.exp(-2.))
        w, d1, d3, age = (np.full(shape, np.nan) for _ in range(4))
        for i, start in enumerate(first):
            w[i, start], d1[i, start], d3[i, start:], age[i, start] = 1., 0., 0., 0.
            for t in range(start + 1, shape[1]):
                w[i, t], d1[i, t] = factor, 4.
                age[i, t] = (1 - factor) * (age[i, t-1] + 1)
        tmp = Path(__file__).resolve().parents[1] / ".tmp"
        tmp.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=tmp) as folder, patch.dict(os.environ, MAG_GATE_REFERENCE_DIR=folder):
            path = Path(folder) / "gate_ref_form1.pt"
            save_mag_gate(path, MagGate("log_linear"), "합성 창")
            np.savez(path.with_suffix(".npz"), mag=mag, field=field, turn=turn, first=first,
                     w=w, d1=d1, d3=d3, age=age)
            self.check_reference(1)

    def test_square_linear(self):
        self.check_reference(2)

    def test_square_linear_tmax(self):
        self.check_reference(2, tmax=True)

    def test_mlp(self):
        self.check_reference(3)
