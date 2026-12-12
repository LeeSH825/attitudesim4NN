"""독립 계산과 합성 교란 창으로 자력계 배율의 선택·저장·재개를 확인한다."""

from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from checks.compare_default_training import compare_values
from checks.compare_options_fixture import PROFILE, make_dataset
from srcs.datasets.metadata import sha256_file, write_json
from srcs.filters.mag_gate import MagGate, read_mag_gate
from srcs.filters.split_dynamics import body, qexp, qmul, qnormalize
from srcs.sensors.calibration import build_sensor
from srcs.training import mag_gate_pretraining as pretraining, runner
from srcs.training.artifacts import load_checkpoint
from srcs.training.data import TrainingData, fit_norm, make_batch


ROOT = Path(__file__).resolve().parents[1]


def setUpModule():
    torch.set_num_threads(1)
    (ROOT / ".tmp").mkdir(exist_ok=True)


def _reference(train, selection, s1, s3):
    """실험 도구의 꼴 1 추적과 주기별 전체 배치 갱신을 독립적으로 수행한다."""
    u = torch.nn.Parameter(torch.zeros(3, dtype=torch.float64))
    optimizer = torch.optim.Adam([u], lr=1e-2)

    def logits(x1, x3):
        return 2 + 4 * (u[0] + u[1] * x1.log1p() + u[2] * x3.log1p())

    @torch.no_grad()
    def track(data):
        mag, field, turn, _, size = (torch.as_tensor(v) for v in data)
        c, b = mag[:, 60].clone(), field[:, 60].clone()
        age = torch.zeros_like(c[:, 0])
        xs, ys = [], []
        for i in range(61, mag.shape[1]):
            m, f = mag[:, i], field[:, i]
            p = body(turn[:, i], c)
            r, delta = m - p, f - b
            d1 = (m.norm(dim=-1) - f.norm(dim=-1)).abs()
            d3 = (r.norm(dim=-1) - delta.norm(dim=-1)).abs()
            x1 = (d1 / s1).square()
            x3 = d3.square() / (s3 ** 2 + (0.05 * age).square())
            w = torch.sigmoid(logits(x1, x3)).detach()
            follow = (0.3 * w).unsqueeze(-1)
            age = (1 - w) * (age + 1)
            reset = age >= 180
            c = torch.where(reset.unsqueeze(-1), m, p + follow * r)
            b = torch.where(reset.unsqueeze(-1), f, b + follow * delta)
            age = torch.where(reset, 0.0, age)
            xs.append(x1)
            ys.append(x3)
        size = size[:, 61:]
        mask = (size == 0) | (size >= 2)
        labels = (size[mask] == 0).double()
        opened = int(labels.sum())
        closed = labels.numel() - opened
        weights = torch.where(labels.bool(), 0.5 / opened * torch.ones_like(labels),
                              0.5 / closed * torch.ones_like(labels))
        return torch.stack(xs, dim=1)[mask], torch.stack(ys, dim=1)[mask], labels, weights

    def loss(features, backward=False):
        xs, ys, labels, weights = features
        total = 0.0
        with torch.set_grad_enabled(backward):
            for start in range(0, len(xs), 65536):
                part = slice(start, start + 65536)
                value = F.binary_cross_entropy_with_logits(logits(xs[part], ys[part]), labels[part],
                                                           weight=weights[part], reduction="sum")
                if backward:
                    value.backward()
                total += value.item()
        return total

    history, chosen, best = [], 0, math.inf
    for cycle in range(1, 61):
        features = track(train)
        for _ in range(100):
            optimizer.zero_grad(set_to_none=True)
            loss(features, backward=True)
            optimizer.step()
        train_loss = loss(features)
        selection_loss = loss(track(selection))
        history.append(dict(cycle=cycle, train_loss=train_loss, selection_loss=selection_loss,
                            parameters=dict(u=u.detach().tolist())))
        if selection_loss < best:
            chosen, best = cycle, selection_loss
        if cycle - chosen >= 5:
            break
    return history, chosen


class GateCalculations(unittest.TestCase):
    def test_logits_preserve_original_forward(self):
        x1 = torch.tensor([0., 0.25, 4., 121.], dtype=torch.float64)
        x3 = x1.flip([0])
        for form in ("log_linear", "square_linear", "mlp"):
            gate = MagGate(form, seed=31)
            with torch.no_grad():
                for i, p in enumerate(gate.parameters()):
                    p.add_(0.123 * (i + 1))
            if form == "square_linear":
                b1, b3 = F.softplus(gate.beta).unbind()
                previous = gate.c - b1 * x1.clamp_max(100) - b3 * x3.clamp_max(100)
            else:
                l1, l3 = torch.log1p(x1), torch.log1p(x3)
                if form == "log_linear":
                    score = gate.u[0] + gate.u[1] * l1 + gate.u[2] * l3
                else:
                    score = gate.net(torch.stack((l1, l3), dim=-1)).squeeze(-1)
                previous = 2 + 4 * score
            self.assertTrue(torch.equal(gate.logits(x1, x3), previous), form)
            self.assertTrue(torch.equal(gate(x1, x3), torch.sigmoid(previous)), form)

    def test_reference_cycles(self):
        rng = np.random.default_rng(13)

        def data(n):
            field = rng.normal(size=(n, 70, 3))
            mag = field + rng.normal(size=field.shape)
            angles = torch.from_numpy(rng.normal(scale=0.03, size=field.shape))
            size = rng.choice([0., 0.5, 2., 3.], size=field.shape[:2])
            return mag, field, qexp(angles), np.ones_like(size), size

        train, selection = data(4), data(3)
        scales = dict(s1=2.36, s3=1.31)
        history, chosen = _reference(train, selection, **scales)
        state = torch.get_rng_state()
        gate, source, actual = pretraining.fit_mag_gate(train, selection, form="log_linear", seed=11, scales=scales)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(history, actual)
        self.assertEqual(source["best_cycle"], chosen)
        self.assertEqual(gate.u.tolist(), history[chosen - 1]["parameters"]["u"])


def disturbed_dataset(target):
    """4초마다 크기 2 µT 교란과 0.25 µT 교란이 든 100초 합성 창을 만든다."""
    root = make_dataset(target, duration=100)
    manifest = json.loads((root / "manifest.json").read_bytes())
    for row in manifest["records"]:
        folder = Path(row["truth"]).parent
        path = folder / "disturbance.npz"
        delta = np.zeros((100, 3))
        delta[61::4, :2] = [1.2, 1.6]
        delta[62::4, 1] = 0.25
        np.savez(root / path, mag_disturbance_uT=delta)
        profile = row["profiles"][PROFILE]
        raw = root / profile["path"]
        with np.load(raw, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        arrays["mag_raw_uT"] += delta
        np.savez(raw, **arrays)
        profile["sha256"] = sha256_file(raw)
        row["disturbance"] = dict(files={PROFILE: dict(path=path.as_posix(), sha256=sha256_file(root / path))})
    lock = json.loads((root / "split_lock.json").read_bytes())
    lock["validation_selection_ids"] = lock["valid"][-1:]
    write_json(root / "split_lock.json", lock)
    manifest["split_sha256"] = sha256_file(root / "split_lock.json")
    write_json(root / "manifest.json", manifest)
    return root


class PretrainingRuns(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory(dir=ROOT / ".tmp")
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.ds = TrainingData(disturbed_dataset(cls.root / "input"), PROFILE)

    def test_sensor_stream(self):
        ds = self.ds
        sensor = build_sensor(fit_norm(ds)).eval()
        with torch.no_grad():
            sensor.gyro.cnn[-1].weight.fill_(0.03)
            for axis in sensor.mag.axes:
                axis.output.weight.fill_(0.05)
            ids = ds.ids("TRAIN")[:2]
            mag, field, turn, dt = pretraining.sensor_stream(sensor, ds, ids)
            for lo, hi in [(60, 90), (90, 100)]:
                inputs, _ = make_batch(ds, ids, lo, hi - lo, include_qinit=False)
                out = sensor.outputs(inputs["g"], inputs["m"], active_start=inputs["active_start"])
                inc = qexp(out.gyro * 0.1).reshape(2, hi - lo, 10, 4)
                expected = inc[:, :, 0]
                for j in range(1, 10):
                    expected = qnormalize(qmul(expected, inc[:, :, j]))
                for left, right in ((mag, out.mag), (field, inputs["BI"]), (turn, expected), (dt, inputs["mag_dt_s"])):
                    self.assertTrue(torch.equal(left[:, lo:hi], right))

    def test_chunk_keeps_each_windows_previous_observation_time(self):
        ds = self.ds
        ids = ds.ids("TRAIN")[:2]
        sensor = build_sensor(fit_norm(ds)).eval()
        windows = {i: dict(ds.window(i)) for i in ids}
        for lane, w in enumerate(windows.values(), 1):
            ticks = np.arange(1, ds.window_s + 1, dtype=np.float64)
            times = ticks - .4 + (ticks % 2) * lane * .0002
            w.update(mag_t_s=times, gyro_t_s=np.arange(1, 10 * ds.window_s + 1) / 10,
                     gyro_nominal_hz=10)
        with patch.object(ds, "window", side_effect=windows.__getitem__):
            _, _, _, intervals = pretraining.sensor_stream(sensor, ds, ids)
        for lane, w in enumerate(windows.values()):
            expected = np.diff(w["mag_t_s"], prepend=0.)
            np.testing.assert_array_equal(intervals[lane, 60:].numpy(), expected[60:])

    def test_trusted_start_gate_files_and_resume(self):
        ds = self.ds
        common = dict(sensor_nn=True, threads=1, batch=2, pretrain_updates=0, validate_every=1)
        frozen = dict(mag_gate="log_linear", mag_gate_training="frozen")
        reference = self.root / "calibrated"
        runner.train(ds, reference, rounds=1, options={"start": "calibrated60"},
                     mag_gate=frozen, pretrain_mag_gate=True, **common)
        reference_file = (reference / pretraining.PRETRAINED_GATE).read_bytes()
        reference_log = (reference / pretraining.PRETRAIN_LOG).read_bytes()

        for form, method in (("log_linear", "frozen"), ("log_linear", "finetune"), ("mlp", "frozen"), (None, None)):
            with self.subTest(form=form, method=method):
                out = self.root / f"trusted-{form}-{method}"
                shared = form == "log_linear"
                kwargs = (dict(mag_gate=dict(mag_gate=form, mag_gate_training=method), pretrain_mag_gate=True)
                          if form else {})
                saved_first_round = []
                train_segment = runner.trusted_round

                def capture(*args, **kwargs):
                    if args[8] == 1:
                        saved_first_round.append((out / "resume.pt").read_bytes())
                    return train_segment(*args, **kwargs)

                with (patch.object(runner, "trusted_round", capture),
                      patch.object(pretraining, "pretrain_gate", wraps=pretraining.pretrain_gate) as trained):
                    runner.train(ds, out, rounds=2, options={"start": "trusted60"}, **kwargs, **common)
                self.assertEqual(trained.call_count, 2 if form == "mlp" else 1)
                self.assertTrue(all(c.kwargs["start"] == "calibrated60" for c in trained.call_args_list))
                cfg = json.loads((out / "config.json").read_bytes())
                name = pretraining.PRETRAINED_GATE if shared else pretraining.START_GATE
                log = pretraining.PRETRAIN_LOG if shared else pretraining.START_LOG
                self.assertEqual(cfg["start_gate_file"], name)
                self.assertIs(cfg["start_gate_shared"], shared)
                self.assertEqual(cfg["start_gate_sha256"], sha256(reference_file).hexdigest())
                path = out / name
                self.assertEqual(path.read_bytes(), reference_file)
                self.assertEqual((out / log).read_bytes(), reference_log)
                self.assertEqual((out / pretraining.START_GATE).is_file(), not shared)
                self.assertEqual((out / pretraining.PRETRAINED_GATE).is_file(), bool(form))
                gate, _ = read_mag_gate(path, "log_linear", cfg["start_gate_sha256"])
                for model in ("joint_initial.pt", "resume.pt", "best.pt"):
                    state = load_checkpoint(out / model)["start_gate"]
                    self.assertEqual(state.keys(), gate.state_dict().keys())
                    for key, value in gate.state_dict().items():
                        self.assertTrue(torch.equal(state[key], value))
                if method == "finetune":
                    # 실행 배율이 바뀌어도 시작용 상태는 사전학습 결과로 고정한다.
                    final = load_checkpoint(out / "resume.pt")
                    self.assertFalse(torch.equal(final["gain"]["mag_gate.u"], final["start_gate"]["u"]))
                if form is None:
                    expected = load_checkpoint(out / "resume.pt")
                    expected_logs = [(out / key).read_bytes() for key in ("training.jsonl", "validation.jsonl")]
                    (out / "resume.pt").write_bytes(saved_first_round[0])
                    path.write_bytes(reference_file + b"!")
                    with self.assertRaisesRegex(ValueError, "SHA-256"):
                        runner.resume_training(ds, out)
                    path.write_bytes(reference_file)
                    with patch.object(pretraining, "pretrain_gate", side_effect=AssertionError("재개 중 사전학습")):
                        runner.resume_training(ds, out)
                    compare_values(expected, load_checkpoint(out / "resume.pt"), "믿을 초 재개")
                    self.assertEqual(expected_logs, [(out / key).read_bytes()
                                                     for key in ("training.jsonl", "validation.jsonl")])

    def test_missing_class_before_any_training(self):
        ds = self.ds
        original = ds.mag_disturbance_size
        for ids in (ds.ids("TRAIN"), ds.validation_ids):
            for value, message in ((0., "2 µT 이상 교란 초"), (2., "교란 없는 초")):
                def sizes(i):
                    size = original(i)
                    if i in ids:
                        size[61:] = value
                    return size

                with patch.object(ds, "mag_disturbance_size", sizes), self.assertRaisesRegex(ValueError, message):
                    runner.train(ds, self.root / "rejected", sensor_nn=True, threads=1, rounds=1,
                                 mag_gate=dict(mag_gate="log_linear", mag_gate_training="frozen"),
                                 pretrain_mag_gate=True)
                with patch.object(ds, "mag_disturbance_size", sizes), self.assertRaisesRegex(ValueError, message):
                    runner.train(ds, self.root / "rejected", sensor_nn=True, threads=1, rounds=1,
                                 options={"start": "trusted60"})
                self.assertFalse((self.root / "rejected").exists())

    def test_artifacts_freeze_finetune_and_resume(self):
        ds = self.ds
        original = runner.train_round
        for method in ("frozen", "finetune"):
            with self.subTest(method=method):
                out = self.root / method
                saved_round = []

                def record(*args, **kwargs):
                    if args[6] == 1:
                        saved_round.append((out / "resume.pt").read_bytes())
                    return original(*args, **kwargs)

                pretrained = None if method == "frozen" else self.root / "frozen/pretrain_selected.pt"
                with patch.object(runner, "train_round", record):
                    runner.train(ds, out, sensor_nn=True, threads=1, rounds=2, validate_every=1,
                                 batch=2, pretrain_updates=1, pretrained=pretrained, pretrain_mag_gate=True,
                                 mag_gate=dict(mag_gate="log_linear", mag_gate_training=method))
                cfg = json.loads((out / "config.json").read_bytes())
                path = out / pretraining.PRETRAINED_GATE
                raw = path.read_bytes()
                self.assertEqual(cfg["mag_gate_file"], path.name)
                self.assertEqual(cfg["mag_gate_sha256"], sha256(raw).hexdigest())
                gate, source = read_mag_gate(path, "log_linear", cfg["mag_gate_sha256"])
                self.assertEqual(source, cfg["mag_gate_source"])
                self.assertEqual(source["train_counts"], dict(windows=4, open_seconds=76, closed_seconds=40))
                self.assertEqual(source["selection_counts"], dict(windows=2, open_seconds=38, closed_seconds=20))
                self.assertEqual((source["steps_per_cycle"], source["lr"]), (100, 0.01))
                rows = [json.loads(line) for line in (out / pretraining.PRETRAIN_LOG).read_bytes().splitlines()]
                self.assertEqual(len(rows), source["cycles"])
                chosen = min(rows, key=lambda row: row["selection_loss"])
                self.assertEqual(chosen["parameters"], {"u": gate.u.tolist()})
                self.assertEqual((chosen["cycle"], chosen["selection_loss"]), (source["best_cycle"], source["selection_loss"]))
                initial = load_checkpoint(out / "joint_initial.pt")["gain"]["mag_gate.u"]
                self.assertTrue(torch.equal(initial, gate.u))
                expected = load_checkpoint(out / "resume.pt")
                self.assertEqual(torch.equal(initial, expected["gain"]["mag_gate.u"]), method == "frozen")
                expected_logs = [(out / name).read_bytes() for name in ("training.jsonl", "validation.jsonl")]
                (out / "resume.pt").write_bytes(saved_round[0])
                path.write_bytes(raw + b"!")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    runner.resume_training(ds, out)
                path.write_bytes(raw)
                with patch.object(pretraining, "fit_mag_gate", side_effect=AssertionError("재개 중 사전학습")):
                    runner.resume_training(ds, out)
                compare_values(expected, load_checkpoint(out / "resume.pt"), "재개")
                self.assertEqual(expected_logs, [(out / name).read_bytes() for name in ("training.jsonl", "validation.jsonl")])
                if method == "finetune":
                    self.assertEqual(raw, (self.root / "frozen" / path.name).read_bytes())
