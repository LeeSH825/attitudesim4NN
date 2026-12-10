"""믿을 초로 시작하는 창의 학습 시각, 손실과 단일 창 검증을 확인한다."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from checks.compare_default_training import compare_values
from checks.compare_options_fixture import PROFILE, _dataset
from srcs.attitude.quaternion import body, qangle
from srcs.datasets.metadata import sha256_file, write_json
from srcs.filters.mag_gate import MagGate
from srcs.filters.split_dynamics import qconj, qlog, qmul
from srcs.filters.split_filter import restore_split_state, run_split
from srcs.filters.split_gain import build_gain
from srcs.sensors.calibration import build_sensor
from srcs.training.artifacts import save_checkpoint
from srcs.training.data import TrainingData, acquisition_for_start, fit_norm, make_batch
from srcs.training.gain import (_advance, _sensor_outputs, lane_attitudes, make_optimizers, train_round,
                                training_schedule, trusted_round, validate)
from srcs.training.runner import _start_record, train
from srcs.training.sensors import ATTITUDE_LOSS_SCALE, refit_context
from stage2_web.model_evaluation import evaluation_window, matches
from stage2_web.stage9_jobs import _settings
from stage2_web.valid_evaluation import evaluate_job


class TrustedWindowTrainingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        tmp = Path(__file__).resolve().parents[1] / ".tmp"
        tmp.mkdir(exist_ok=True)
        temp = TemporaryDirectory(dir=tmp)
        cls.addClassCleanup(temp.cleanup)
        directory = Path(temp.name) / "data"
        _dataset(directory, 110, ["TRAIN"] * 3 + ["VAL"] * 3 + ["TEST"], True)
        cls.norm = fit_norm(TrainingData(directory, PROFILE))
        manifest = json.loads((directory / "manifest.json").read_bytes())
        for row in manifest["records"]:
            profile = row["profiles"][PROFILE]
            raw = directory / profile["path"]
            with np.load(raw, allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
            arrays["mag_raw_uT"][:(row["id"] % 3) * 10] *= 2
            np.savez(raw, **arrays)
            profile["sha256"] = sha256_file(raw)
        write_json(directory / "manifest.json", manifest)
        ds = cls.ds = TrainingData(directory, PROFILE)
        torch.manual_seed(19)
        cls.sensor = build_sensor(cls.norm).eval()
        gate = MagGate("log_linear", scales=(1., 2.))
        with torch.no_grad():
            gate.u.copy_(torch.tensor([0., -2., 0.]))
        cls.start_gate = gate.state_dict()
        cls.acquire = staticmethod(acquisition_for_start(ds, "trusted60", cls.sensor, start_gate=cls.start_gate))

    def model(self, *, proposed=False, normalization="legacy"):
        options = dict(start="trusted60")
        if proposed:
            options.update(feature_sources=["mag_check"], injection="gain_sigmoid", feature_norm=normalization)
        gain = build_gain(self.norm, context=proposed, options=options)
        gain.start_gate = self.start_gate
        return gain

    def web_data(self, i):
        n = self.ds.window_s
        return dict(self.ds.window(i), mag_t_s=np.arange(1, n + 1), gyro_t_s=np.arange(1, n * 10 + 1) / 10)

    def test_schedule_inactive_gradients_and_empty_round(self):
        ds = self.ds
        ids = ds.ids("TRAIN")
        self.assertEqual(list(training_schedule(ids, 3, 1, ds.window_s, start="trusted60")),
                         list(training_schedule(ids, 3, 1, ds.window_s, start="calibrated60")))
        self.assertEqual(_start_record(ids, self.acquire),
                         dict(tracking_start_s=[60, 70, 80], fallback_all_count=0))
        gain = self.model()
        reference = deepcopy(gain)
        optimizer, _ = make_optimizers(gain)
        reference_opt, _ = make_optimizers(reference)
        with patch.object(optimizer, "step", wraps=optimizer.step) as step:
            state, phases = trusted_round(gain, self.sensor, optimizer, ds, ids[1:], 60, None, self.acquire,
                                          0, ATTITUDE_LOSS_SCALE)
            self.assertEqual(state, {})
            self.assertTrue(phases[0]["skipped"])
            self.assertFalse(step.called)
            self.assertFalse(optimizer.state)
        # 시작하지 않은 두 창의 참값이 NaN이어도 손실·기울기는 첫 창만 사용한 값과 동일하다.
        original = ds.window

        def with_missing_truth(i):
            data = dict(original(i))
            if i:
                data["q_true_wxyz"] = np.full_like(data["q_true_wxyz"], np.nan)
            return data

        with patch.object(ds, "window", with_missing_truth):
            state, phases = trusted_round(gain, self.sensor, optimizer, ds, ids, 60, {}, self.acquire,
                                          0, ATTITUDE_LOSS_SCALE)
        _, expected = trusted_round(reference, self.sensor, reference_opt, ds, ids[:1], 60, {}, self.acquire,
                                    0, ATTITUDE_LOSS_SCALE)
        self.assertEqual(phases, expected)
        self.assertEqual(phases[0]["included_seconds"], 10)
        for p, ref in zip(gain.parameters(), reference.parameters(), strict=True):
            self.assertTrue(torch.equal(p, ref))
            if ref.grad is not None:
                self.assertTrue(torch.equal(p.grad, ref.grad))

    def test_trusted_start_rejects_rolled_features(self):
        message = "다른 창의 특징으로 바꿔 넣기는 믿을 초 60개 시작과 함께 쓸 수 없습니다."
        options = dict(feature_control="batch_roll")
        with self.assertRaises(ValueError) as error:
            train(self.ds, self.ds.path.parent / "invalid", sensor_nn=True, features=True,
                  options=dict(options, start="trusted60"))
        self.assertEqual(str(error.exception), message)

        gain = build_gain(self.norm, context=True, options=options)
        optimizer, _ = make_optimizers(gain)
        with self.assertRaises(ValueError) as error:
            trusted_round(gain, self.sensor, optimizer, self.ds, self.ds.ids("TRAIN"), 60, {},
                          self.acquire, 0, ATTITUDE_LOSS_SCALE)
        self.assertEqual(str(error.exception), message)
        initial = self.acquire(self.ds.ids("VAL")[0])
        for start in ("trusted60", initial):
            with self.assertRaisesRegex(ValueError, "batch_roll"):
                run_split(self.web_data(self.ds.ids("VAL")[0]), self.ds.sigmas, gain, self.sensor,
                          initial=start, allow_diagnostic=True)

    def test_disturbance_exclusion_requires_joint_training(self):
        options = dict(start="trusted60", mag_disturbance_loss="exclude")
        message = "자력계 교란 초 제외는 센서와 이득망의 연계 학습에서만 선택할 수 있습니다."
        with self.assertRaises(ValueError) as cli:
            train(self.ds, self.ds.path.parent / "invalid", sensor_nn=True, joint=False, options=options)
        with self.assertRaises(ValueError) as web:
            _settings(dict(mode="frozen", profile=PROFILE, features=False, **options), dict(profiles=[PROFILE], test_windows=1))
        self.assertEqual(str(cli.exception), message)
        self.assertEqual(str(web.exception), message)

    def test_loss_averages_every_active_window_second(self):
        ds, gain = self.ds, self.model()
        ids = ds.ids("TRAIN")
        # 70초에는 먼저 시작한 두 창과 막 시작한 한 창이 같은 라운드에 참여한다.
        calibrated = acquisition_for_start(ds, "calibrated60", self.sensor)
        starts = {i: self.acquire(i) for i in ids[:2]}
        starts[ids[2]] = dict(T=60, q_T=calibrated(ids[2])["q60"])
        optimizer, _ = make_optimizers(gain)
        state, _ = trusted_round(gain, self.sensor, optimizer, ds, ids, 60, {}, starts.__getitem__,
                                 0, ATTITUDE_LOSS_SCALE)
        with torch.no_grad():
            errors = []
            for first, members in [(60, [ids[0], ids[2]]), (70, [ids[1]])]:
                inputs, labels = make_batch(ds, members, 70, 10, include_qinit=False)
                initial = (restore_split_state(state[60], gain) if first == 60 else
                           gain.initial_state(starts[ids[1]]["q_T"][None]))
                outputs = _sensor_outputs(gain, self.sensor, inputs)
                _, q = _advance(gain, initial, inputs, outputs, labels)
                error = qlog(qmul(qconj(q), labels["q"][:, 1:]))
                errors.append(error.square().sum(-1).flatten())
            expected = torch.cat(errors).mean().item()
            self.assertNotEqual(expected, torch.stack([e.mean() for e in errors]).mean().item())
        with patch.object(ds, "mag_disturbance_mask", side_effect=AssertionError("이득 손실의 마스크 접근")):
            state, phases = trusted_round(gain, self.sensor, optimizer, ds, ids, 70, state,
                                         starts.__getitem__, 1, ATTITUDE_LOSS_SCALE)
        self.assertEqual(set(state), {60, 70})
        self.assertEqual(phases[0]["active_seconds"], 30)
        self.assertEqual(phases[0]["att"], expected)

    def test_calibrated_rounds_match_bitwise_with_and_without_gate(self):
        ds = self.ds
        ids = list(reversed(ds.ids("TRAIN")))
        calibrated = acquisition_for_start(ds, "calibrated60", self.sensor)
        starts = {i: dict(T=60, q_T=calibrated(i)["q60"]) for i in ids}
        for form in (None, "log_linear"):
            with self.subTest(gate=form):
                gate = MagGate(form) if form else None
                reference = build_gain(self.norm, mag_gate=gate, mag_gate_training="attitude")
                gain = deepcopy(reference)
                reference_opts = make_optimizers(reference)
                optimizer, _ = make_optimizers(gain)
                state, reference_state = {}, None
                for index, off in enumerate(range(60, 100, 10)):
                    with self.subTest(off=off):
                        inputs, labels = make_batch(ds, ids, off, 10, include_qinit=reference_state is None,
                                                    acquisition=calibrated)
                        reference_state, expected = train_round(
                            reference, self.sensor, reference_opts, inputs, labels, reference_state, index,
                            joint=False, warmup=0, scales=(ATTITUDE_LOSS_SCALE, 1., 1.))
                        if form:
                            previous_u = gain.mag_gate.u.detach().clone()
                        state, phases = trusted_round(gain, self.sensor, optimizer, ds, ids, off, state,
                                                      starts.__getitem__, index, ATTITUDE_LOSS_SCALE)
                        self.assertEqual(phases[0]["branch"], index % 2)
                        for key in ("att", "objective", "gradient_norm", "clip"):
                            self.assertEqual(phases[0][key].hex(), expected[0][key].hex(), key)
                        compare_values(gain.state_dict(), reference.state_dict(), "이득망")
                        compare_values(optimizer.state_dict(), reference_opts[0].state_dict(), "옵티마이저")
                        compare_values(state[60], tuple(reference_state), "다음 상태")
                        if form:
                            self.assertFalse(torch.equal(previous_u, gain.mag_gate.u))

    @torch.no_grad()
    def test_validation_matches_three_independent_windows_bitwise(self):
        gain = self.model(proposed=True)
        ds, ids = self.ds, self.ds.ids("VAL")
        starts = [self.acquire(i)["T"] for i in ids]
        self.assertEqual(starts, [60, 70, 80])
        parts = list(lane_attitudes(gain, self.sensor, ds, ids, start="trusted60", acquisition=self.acquire))
        estimates = torch.cat([q for q, _ in parts], dim=1).numpy()
        rms = []
        for pos, (i, first) in enumerate(zip(ids, starts)):
            initial = self.acquire(i)
            result = run_split(self.web_data(i), ds.sigmas, gain, self.sensor, initial=initial, chunk_s=30)
            q = result["qhat_wxyz"]
            np.testing.assert_array_equal(q.view(np.uint64), estimates[pos].view(np.uint64))
            self.assertTrue(np.isnan(q[:first]).all())
            self.assertTrue(np.isfinite(q[first:]).all())
            np.testing.assert_allclose(result["initial_state"].q[0], initial["q_T"], rtol=0, atol=3e-16)
            truth = ds.window(i)["q_true_wxyz"][first + 1:]
            rms.append(np.sqrt(np.square(np.rad2deg(qangle(q[first:], truth))).mean()))
        mean, scores = validate(gain, self.sensor, ds, ids, batch=3, start="trusted60", acquisition=self.acquire)
        np.testing.assert_array_equal(np.asarray(scores).view(np.uint64), np.asarray(rms).view(np.uint64))
        self.assertEqual(mean, np.mean(rms))
        self.assertEqual((mean, scores), validate(gain, self.sensor, ds, ids, batch=1, start="trusted60",
                                                 acquisition=self.acquire))

    @torch.no_grad()
    def test_feature_moments_follow_each_window_start(self):
        for normalization in ("legacy", "spread"):
            with self.subTest(normalization=normalization):
                gain = self.model(proposed=True, normalization=normalization)
                samples = []
                for i in self.ds.ids("TRAIN"):
                    initial = self.acquire(i)
                    first = initial["T"]
                    offsets = ((first,) if normalization == "legacy" else
                               np.linspace(first, self.ds.window_s - 10, 8, dtype=int))
                    indices = np.concatenate([off + np.arange(10) for off in offsets])
                    data = self.web_data(i)
                    result = run_split(data, self.ds.sigmas, gain, self.sensor, initial=initial, trace=True)
                    mag = result["mag_used_uT"][indices]
                    field = data["B_I_uT"][indices]
                    magnitude = np.linalg.norm(field, axis=-1)
                    direction = body(result["trace"]["qprior"][indices - first], field) / magnitude[:, None]
                    perpendicular = mag - (mag * direction).sum(axis=1, keepdims=True) * direction
                    samples.extend(np.log1p(np.column_stack((abs(np.linalg.norm(mag, axis=-1) - magnitude),
                                                             np.linalg.norm(perpendicular, axis=-1)))))
                refit_context(gain, self.sensor, self.ds, start="trusted60")
                np.testing.assert_allclose(gain.split.mmean, np.mean(samples, axis=0), rtol=0, atol=1e-12)

    @torch.no_grad()
    def test_valid_job_and_window_chart_read_checkpoint_alone(self):
        ds = self.ds
        ids = ds.ids("VALID")
        gain = self.model(proposed=True)
        options = dict(start="trusted60", feature_sources=["mag_check"], injection="gain_sigmoid")
        run_id = "1" * 32
        run = ds.path.parent / run_id
        run.mkdir()
        output = run / "evaluation"
        dataset = dict(profile=PROFILE, manifest_sha256=ds.manifest_sha256, split_sha256=ds.split_sha256)
        write_json(run / "config.json", dict(sensor_nn=True, joint=False, features=True, dataset=dataset, **options))
        save_checkpoint(run / "best.pt", dict(norm=self.norm, gain=gain.state_dict(), sensor=self.sensor.state_dict(),
                                              start_gate=self.start_gate, options=options))
        write_json(run / "evaluation.json", dict(dataset=str(ds.path), run=str(run), model=str(run / "best.pt"),
                   output=str(output), threads=1, node_id=None, member_roots={}, source=dict(
                       kind="dataset", id="fixture", fingerprint="a" * 64)))
        result = evaluate_job(run)
        self.assertEqual(result["state"], "complete")
        self.assertTrue(matches(output, result))
        self.assertEqual(result["tracking_start_s"], [60, 70, 80])
        self.assertEqual(result["fallback_windows"], 0)
        manager = SimpleNamespace(output=run.parent)
        rms = []
        with np.load(output / "attitude.npz", allow_pickle=False) as arrays:
            for pos, i in enumerate(ids):
                initial = self.acquire(i)
                first = initial["T"]
                expected = run_split(self.web_data(i), ds.sigmas, gain, self.sensor, initial=initial)["qhat_wxyz"]
                truth = ds.window(i)["q_true_wxyz"][1:]
                error = np.full(ds.window_s, np.nan)
                error[first:] = np.rad2deg(qangle(expected[first:], truth[first:]))
                rms.append(np.sqrt(np.square(error[first:]).mean()))
                np.testing.assert_array_equal(arrays["split_q_wxyz"][pos].view(np.uint64), expected.view(np.uint64))
                np.testing.assert_array_equal(arrays["split_err_deg"][pos].view(np.uint64), error.view(np.uint64))
                chart = evaluation_window(manager, "web_stage9/" + run_id, pos)
                self.assertEqual(chart["windows"][pos], dict(id=i, start_s=first, fallback_all=False))
                self.assertEqual(chart["fallback_windows"], result["fallback_windows"])
                self.assertEqual(chart["q_wxyz"], [None] * first + expected[first:].tolist())
                self.assertEqual(chart["error_deg"], [None] * first + error[first:].tolist())
        self.assertEqual(result["rms_deg"], result["split_rms_deg"])
        self.assertEqual(result["rms_deg"], np.mean(rms))


if __name__ == "__main__":
    unittest.main()
