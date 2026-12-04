"""합성 창에서 전달 특징의 정규화, 묶음 전파와 이어 학습을 검사한다."""

from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from checks.compare_default_training import compare_values
from checks.compare_options_fixture import PROFILE, make_dataset
from srcs.attitude.quaternion import body, qexp, qlog, qmul, qnormalize
from srcs.filters.split_filter import run_split
from srcs.filters.split_gain import build_gain
from srcs.sensors.calibration import build_sensor
from srcs.training import runner
from srcs.training.artifacts import load_checkpoint
from srcs.training.data import TrainingData, fit_norm, make_batch
from srcs.training.gain import _advance, _sensor_outputs
from srcs.training.options import FEATURE_SOURCES
from srcs.training.sensors import loss_scales, refit_context, sensor_outputs


def _reference_samples(sensor, inputs, labels, qprior):
    outputs = sensor_outputs(sensor, inputs, details=True)
    dim = outputs.mag.shape[:2]
    g = outputs.gyro.numpy().reshape(*dim, 10, 3)
    m = outputs.mag.numpy()
    field = inputs["BI"].numpy()
    y = np.linalg.norm(m, axis=-1) - np.linalg.norm(field, axis=-1)
    x = np.linalg.norm(g, axis=-1).mean(axis=-1)
    delta = outputs.gyro_correction.numpy().reshape(*dim, 10, 3)
    ratio = outputs.gyro_ratio.numpy().reshape(*dim, 10, 3)
    gerr = (g - labels["gyro"].numpy().reshape(g.shape)).mean(axis=2)
    merr = m - labels["mag"].numpy()
    increments = qexp(0.1 * g)
    q = qnormalize(increments[:, :, 0])
    for k in range(1, 10):
        q = qnormalize(qmul(q, increments[:, :, k]))
    predicted = body(labels["q"][:, 1:].numpy(), field)
    direction = body(qprior, field) / np.linalg.norm(field, axis=-1, keepdims=True)
    perpendicular = np.linalg.norm(np.cross(m, direction), axis=-1)
    # SVD의 우측 영공간에서 독립적으로 얻은 정규직교 기저다.
    _, _, vh = np.linalg.svd(predicted[..., None, :], full_matrices=True)
    basis = vh[..., 1:, :]
    log_var = outputs.log_variance.numpy()
    precision = (basis * np.exp(-log_var)[..., None, :]) @ np.swapaxes(basis, -2, -1)
    confidence = np.sort(-np.log(np.linalg.eigvalsh(precision)), axis=-1)
    return (
        [outputs.hg.numpy(), np.concatenate([delta.mean(2), ratio.mean(2)], axis=-1),
         np.concatenate([g.std(2), x[..., None], x[..., None]], axis=-1),
         qlog(q), gerr, np.linalg.norm(gerr, axis=-1, keepdims=True)],
        [outputs.hm.numpy(), np.concatenate([outputs.mu.numpy(), log_var, y[..., None]], axis=-1),
         np.stack([y, y], axis=-1), y.std(axis=-1, keepdims=True), confidence,
         merr, np.linalg.norm(merr, axis=-1, keepdims=True), np.log1p(np.stack((abs(y), perpendicular), axis=-1))],
    )


def _activate_model(gain):
    """자세와 투영 기록 양쪽에서 특징 연결 오류를 확인할 수 있게 한다."""
    net = gain.split
    if net.gmean.numel():
        net.project_g.weight.normal_(std=0.03)
    net.project_m.weight.normal_(std=0.03)
    for layer in (net.mod_g, net.mod_m, net.l2[-1], net.l4[-1]):
        layer.weight.normal_(std=0.02)


class SplitContextTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.tmp = TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / ".tmp")
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.ds = TrainingData(make_dataset(cls.root / "dataset", duration=100), PROFILE)
        cls.norm = fit_norm(cls.ds)
        cls.affine = fit_norm(cls.ds, gyro_nn="affine")

    def sensor(self, mode):
        norm = self.norm if mode == "legacy" else dict(self.affine, gyro_nn=mode)
        torch.manual_seed(29)
        sensor = build_sensor(norm)
        with torch.no_grad():
            if mode != "affine":
                sensor.gyro.cnn[-1].weight.normal_(std=0.005)
            for axis in sensor.mag.axes:
                axis.output.weight[0].normal_(std=0.03)
        return norm, sensor

    @torch.no_grad()
    def test_normalization(self):
        norm, sensor = self.sensor("legacy")
        scales = loss_scales(sensor, self.ds)
        ids = self.ds.ids("TRAIN")
        reference = build_gain(norm, True, options=dict(feature_sources=list(FEATURE_SOURCES)))
        seconds = self.ds.window_s
        priors = []
        for i in ids:
            data = dict(self.ds.window(i), gyro_t_s=np.arange(1, 10 * seconds + 1) / 10,
                        mag_t_s=np.arange(1, seconds + 1))
            output = run_split(data, self.ds.sigmas, reference, sensor, initial="raw60", trace=True,
                               allow_diagnostic=True)
            priors.append(output["trace"]["qprior"])
        qprior = np.stack(priors)
        for method in ("legacy", "spread"):
            with self.subTest(normalization=method):
                options = dict(feature_sources=list(FEATURE_SOURCES), feature_norm=method)
                net = build_gain(norm, True, options=options)
                self.assertEqual(refit_context(net, sensor, self.ds), scales)
                samples = defaultdict(list)
                # 창 길이 100초에서 floor(linspace(60, 90, 8))인 위치들.
                offsets = [60] if method == "legacy" else [60, 64, 68, 72, 77, 81, 85, 90]
                for off in offsets:
                    args = make_batch(self.ds, ids, off, 10, include_qinit=False)
                    prior = qprior[:, off - 60:off - 60 + 10]
                    for side, columns in enumerate(_reference_samples(sensor, *args, prior)):
                        for k, column in enumerate(columns):
                            samples[side, k].append(column.reshape(-1, column.shape[-1]))
                for side, (mean, scale) in enumerate(((net.split.gmean, net.split.gscale),
                                                       (net.split.mmean, net.split.mscale))):
                    pos = 0
                    for (s, k), parts in samples.items():
                        if s != side:
                            continue
                        values = np.concatenate(parts)
                        second = np.square(values).mean(axis=0)
                        floor = (max(0.05 * np.sqrt(second.mean()), 1e-3) if k == 0 else
                                 np.maximum(0.05 * np.sqrt(second), 1e-12))
                        section = slice(pos, pos + values.shape[-1])
                        np.testing.assert_allclose(mean[section], values.mean(axis=0), atol=1e-12, rtol=1e-12)
                        np.testing.assert_allclose(scale[section], np.maximum(values.std(0), floor),
                                                   atol=1e-12, rtol=1e-12)
                        pos = section.stop
                    self.assertEqual(pos, len(mean))

    def _lane(self, gain, sensor, ids, *, chunk=99, end=100):
        state = None
        parts, gyro, mag = [], [], []
        for off in range(60, end, chunk):
            inputs, labels = make_batch(self.ds, ids, off, min(chunk, end - off), include_qinit=state is None)
            if state is None:
                state = gain.initial_state(inputs["qinit"])
            out = _sensor_outputs(gain, sensor, inputs)
            state, q, records = _advance(gain, state, inputs, out, labels, trace=True)
            parts.append(q)
            gyro.extend(row["projected_gyro"] for row in records)
            mag.extend(row["projected_mag"] for row in records)
        return torch.cat(parts, dim=1), torch.stack(gyro, dim=1), torch.stack(mag, dim=1)

    def _single(self, gain, sensor, i, *, chunk=99, end=100):
        source = self.ds.window(i)
        data = {key: value[:10 * end if key.startswith("gyro") else end] for key, value in source.items()}
        data.update(gyro_t_s=np.arange(1, 10 * end + 1) / 10, mag_t_s=np.arange(1, end + 1))
        output = run_split(data, self.ds.sigmas, gain, sensor, chunk, trace=True,
                           initial=self.ds.acquisition(i), allow_diagnostic=True)
        return (output["qhat_wxyz"][60:], output["trace"]["projected_gyro"], output["trace"]["projected_mag"])

    def _initial_states(self, gain, sensor, ids):
        # 같은 비영 이득 머리로 두 GRU의 차이가 자세까지 전달되게 한다.
        generator = torch.Generator().manual_seed(109)
        for head in (gain.split.l2, gain.split.l4):
            head[-1].weight.normal_(std=0.02, generator=generator)
        states = []
        state = None
        for off in range(60, 63):
            inputs, labels = make_batch(self.ds, ids, off, 1, include_qinit=state is None)
            if state is None:
                state = gain.initial_state(inputs["qinit"])
            outputs = _sensor_outputs(gain, sensor, inputs)
            state, _ = _advance(gain, state, inputs, outputs, labels)
            states.append({"h1": state.h1, "h2": state.h2, "q": state.q})
        return states

    @torch.no_grad()
    def test_initial_and_trained_paths(self):
        i = self.ds.validation_ids[0]
        for mode in ("legacy", "affine", "affine_cnn"):
            norm, sensor = self.sensor(mode)
            plain = self._initial_states(build_gain(norm), sensor, [i])
            combinations = [[name] for name in FEATURE_SOURCES] + [list(FEATURE_SOURCES)]
            for sources in combinations:
                for normalization in (("legacy", "spread") if sources == ["hidden"] else ("legacy",)):
                    with self.subTest(gyro=mode, sources=sources, normalization=normalization):
                        options = dict(gyro_nn=mode, feature_sources=sources, feature_norm=normalization)
                        gain = build_gain(norm, True, options=options)
                        compare_values(self._initial_states(gain, sensor, [i]), plain, "초별 초기 상태")
                        _activate_model(gain)
                        lane = self._lane(gain, sensor, [i], end=65)
                        for expected, web in zip(lane, self._single(gain, sensor, i, end=65), strict=True):
                            np.testing.assert_allclose(expected[0], web, rtol=0, atol=1e-12)
                        self.assertGreater(lane[2].abs().max().item(), 0.)
                        if mode == "affine" and sources in (["hidden"], ["calibrator"]):
                            self.assertTrue(torch.equal(lane[1], torch.zeros_like(lane[1])))

    @torch.no_grad()
    def test_chunk_state_and_donors(self):
        norm, sensor = self.sensor("legacy")
        ids = self.ds.ids("TRAIN")[:3]
        plain = self._initial_states(build_gain(norm), sensor, ids)
        for control in ("none", "batch_roll"):
            gain = build_gain(norm, True, options=dict(feature_sources=list(FEATURE_SOURCES),
                                                       feature_control=control))
            compare_values(self._initial_states(gain, sensor, ids), plain, "초별 초기 묶음 상태")
            _activate_model(gain)
            full = self._lane(gain, sensor, ids)
            for chunk in (30, 10, 7):
                for expected, actual in zip(full, self._lane(gain, sensor, ids, chunk=chunk), strict=True):
                    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=0)
                if control == "none":
                    for expected, web in zip(full, self._single(gain, sensor, ids[0], chunk=chunk), strict=True):
                        np.testing.assert_allclose(expected[0], web, atol=1e-12, rtol=0)
            if control == "batch_roll":
                with self.assertRaisesRegex(ValueError, "batch_roll"):
                    self._lane(gain, sensor, [ids[0]], end=61)
                project = gain.split.project_context
                with patch.object(gain.split, "feature_control", "none"), patch.object(
                        gain.split, "project_context", side_effect=lambda g, m: project(g[[1, 2, 0]], m[[1, 2, 0]])):
                    for expected, manual in zip(full, self._lane(gain, sensor, ids), strict=True):
                        self.assertTrue(torch.equal(expected, manual))

    def test_training_rejects_singleton_lanes(self):
        options = dict(feature_control="batch_roll")
        for train, valid, batch in ((4, 2, 1), (1, 2, 4), (5, 2, 4), (4, 1, 4), (4, 5, 4)):
            with self.subTest(train=train, valid=valid, batch=batch), patch.object(
                    self.ds, "ids", return_value=list(range(train))), patch.object(
                    self.ds, "validation_ids", list(range(valid))), self.assertRaisesRegex(ValueError, "batch_roll"):
                runner.train(self.ds, self.root / "invalid", sensor_nn=True, features=True,
                             batch=batch, options=options)
        self.assertFalse((self.root / "invalid").exists())

    def test_window_resume(self):
        full, stopped = self.root / "full", self.root / "stopped"
        options = dict(feature_sources=["hidden", "window"], feature_control="batch_roll")
        kwargs = dict(sensor_nn=True, features=True, joint=True, pretrain_updates=0, warmup=0,
                      rounds=2, batch=2, validate_every=1, options=options)
        runner.train(self.ds, full, **kwargs)
        train_round = runner.train_round

        def interrupt(*args, **kw):
            if args[6] == 1:
                raise InterruptedError
            return train_round(*args, **kw)

        with patch.object(runner, "train_round", interrupt), self.assertRaises(InterruptedError):
            runner.train(self.ds, stopped, **kwargs)
        self.assertGreater(len(load_checkpoint(stopped / "resume.pt")["state"]), 8)
        runner.resume_training(self.ds, stopped)
        for name in ("pretrain_selected.pt", "joint_initial.pt", "resume.pt", "best.pt"):
            actual = load_checkpoint(stopped / name)
            self.assertEqual(actual["options"], options)
            compare_values(actual, load_checkpoint(full / name), name)
        for name in ("training.jsonl", "validation.jsonl"):
            self.assertEqual((stopped / name).read_bytes(), (full / name).read_bytes())
