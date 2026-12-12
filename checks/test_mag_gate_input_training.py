"""작은 합성 창에서 배율 학습, 체크포인트 복원, 기본 경로의 기록을 확인한다."""

from copy import deepcopy
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from checks.compare_default_training import compare_values
from checks.compare_options_fixture import PROFILE, compare_recorded_artifact, make_dataset
from checks.stage0_runtime import BASE_COPIES
from srcs.filters.mag_gate import MagGate, read_mag_gate, save_mag_gate
from srcs.filters.sensor_nn_mekf import run_sensor_nn_mekf
from srcs.filters.split_filter import run_split
from srcs.filters.split_gain import load_gain
from srcs.sensors.calibration import load_sensor
from srcs.training import runner
from srcs.training.artifacts import load_checkpoint
from srcs.training.data import TrainingData, calibrated_acquisition
from srcs.training.options import (FEATURE_FIELDS, FIELDS, MAG_GATE_FIELDS, WEB_FIELDS, WEB_RECORDED,
                                   checkpoint_options, mag_gate_settings, option_fields, resolve_mag_gate)
from stage2_web import stage9_worker
from stage2_web.stage9_checkpoints import _models


ROOT = Path(__file__).resolve().parents[1]
BASE = BASE_COPIES / "base-1208bac"
FORMS = ("log_linear", "square_linear", "mlp")
METHODS = ("attitude", "frozen", "finetune")
FILES = ("joint_initial.pt", "resume.pt", "best.pt")
LOGS = ("config.json", "training.jsonl", "validation.jsonl")


def setUpModule():
    torch.set_num_threads(1)
    (ROOT / ".tmp").mkdir(exist_ok=True)


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def reference_module(name):
    if not (BASE / "srcs/training/runner.py").is_file():
        raise unittest.SkipTest("기준 커밋 1208bac 사본이 필요합니다.")
    with patch.object(sys, "path", [str(BASE.parent), *sys.path]):
        return import_module(f"{BASE.name}.{name}")


class GateTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory(dir=ROOT / ".tmp")
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.ds = TrainingData(make_dataset(cls.root / "input", duration=90), PROFILE)
        cls.sensor_path = runner.pretrain(cls.ds, cls.root / "sensor", pretrain_updates=0, batch=2, threads=1)

    def gate_source(self, form):
        return dict(fixture=form, dataset=dict(profile=PROFILE, manifest_sha256=self.ds.manifest_sha256,
                                               split_sha256=self.ds.split_sha256),
                    validation_windows=len(self.ds.ids("VALID")))

    def gate_file(self, form):
        gate = MagGate(form, seed=13, scales=(1.5, 0.8), constants=(0.28, 0.07, 174.))
        with torch.no_grad():
            for param in gate.parameters():
                param.add_(0.01)
        path = self.root / f"{form}.pt"
        save_mag_gate(path, gate, self.gate_source(form))
        return gate, path

    def _roundtrip(self, form, method):
        with TemporaryDirectory(dir=self.root) as temporary:
            plain, interrupted = (Path(temporary) / name for name in ("full", "continued"))
            start = dict(attitude="raw60", frozen="direct", finetune="calibrated60")[method]
            kwargs = dict(sensor_nn=True, threads=1, rounds=2, batch=2, validate_every=1,
                          pretrained=self.sensor_path, options={"start": start},
                          mag_gate={"mag_gate": form, "mag_gate_training": method})
            if method != "attitude":
                original, path = self.gate_file(form)
                kwargs.update(mag_gate_file=path, mag_gate_sha256=file_sha(path))
            models, deltas = [], []
            train_round = runner.train_round

            def capture(gain, *args, **kw):
                before = {k: p.detach().clone() for k, p in gain.mag_gate.named_parameters()}
                result = train_round(gain, *args, **kw)
                deltas.append(any(not torch.equal(before[k], p) for k, p in gain.mag_gate.named_parameters()))
                models.append(deepcopy(gain))
                return result

            with patch.object(runner, "train_round", side_effect=capture):
                result = runner.train(self.ds, plain, **kwargs)
            self.assertEqual(deltas, [method != "frozen"] * 2)
            config = json.loads((plain / "config.json").read_bytes())
            self.assertEqual((config["mag_gate"], config["mag_gate_training"]), (form, method))
            initial = load_checkpoint(plain / FILES[0])
            gate = result["gain"].mag_gate
            if method != "attitude":
                for k, p in original.named_parameters():
                    compare_values(initial["gain"][f"mag_gate.{k}"], p.detach(), k)
                self.assertEqual(config["mag_gate_sha256"], file_sha(path))
                self.assertEqual(config["mag_gate_source"], self.gate_source(form))
                self.assertEqual(gate.scales, original.scales)
                self.assertEqual(gate.constants, original.constants)
            else:
                self.assertNotIn("mag_gate_sha256", config)
                self.assertNotIn("mag_gate_source", config)
            self.assertEqual(config["mag_gate_scales"], gate.scales)
            self.assertEqual(config["mag_gate_constants"], gate.constants)
            for filename in FILES:
                saved = load_checkpoint(plain / filename)
                self.assertEqual(saved["mag_gate"], initial["mag_gate"])
                self.assertFalse(MAG_GATE_FIELDS.keys() & checkpoint_options(saved, config=config).keys())
            with self.assertRaisesRegex(ValueError, "배율|mag_gate"):
                load_gain(plain / "best.pt")
            _, web_model = _models(plain / "best.pt", file_sha(plain / "best.pt"), "split", False, True)
            selected = load_gain(plain / "best.pt", allow_mag_gate=True)
            expected = models[result["best_round"] - 1]
            compare_values(selected.state_dict(), expected.state_dict(), "선택된 모델")
            data = dict(self.ds.window(0), gyro_t_s=np.arange(1, 901) / 10, mag_t_s=np.arange(1, 91))
            initial = calibrated_acquisition(data, self.ds.sigmas, result["sensor"]) if start == "calibrated60" else start

            def infer(model):
                out = run_split(data, self.ds.sigmas, model, result["sensor"], initial=initial, trace=True)
                return (torch.from_numpy(out["qhat_wxyz"]),
                        {k: torch.from_numpy(v) for k, v in out["trace"].items()})
            compare_values(infer(expected), infer(selected), "선택된 모델의 추론")
            compare_values(infer(expected), infer(web_model), "웹에 복원한 배율 모델의 추론")

            def stop_after_first(*args, **kw):
                if args[6] == 1:
                    raise InterruptedError
                return train_round(*args, **kw)

            with patch.object(runner, "train_round", side_effect=stop_after_first), self.assertRaises(InterruptedError):
                runner.train(self.ds, interrupted, **kwargs)
            self.assertEqual(load_checkpoint(interrupted / "resume.pt")["round"], 1)
            runner.resume_training(self.ds, interrupted)
            for name in FILES:
                compare_values(load_checkpoint(plain / name), load_checkpoint(interrupted / name), name)
            for name in LOGS:
                self.assertEqual((plain / name).read_bytes(), (interrupted / name).read_bytes(), name)

    def test_log_linear(self):
        for method in METHODS:
            with self.subTest(method=method):
                self._roundtrip("log_linear", method)

    def test_square_linear(self):
        for method in METHODS:
            with self.subTest(method=method):
                self._roundtrip("square_linear", method)

    def test_mlp(self):
        for method in METHODS:
            with self.subTest(method=method):
                self._roundtrip("mlp", method)

    def test_invalid_training(self):
        _, path = self.gate_file("mlp")
        base = dict(sensor_nn=True, mag_gate={"mag_gate": "log_linear"})
        frozen = dict(mag_gate={"mag_gate": "log_linear", "mag_gate_training": "frozen"})
        for changes in (
            dict(sensor_nn=False), dict(joint=True), dict(features=True, options={"injection": "gain_sigmoid"}),
            dict(mag_gate_file=path), dict(mag_gate_sha256="a" * 64), frozen,
            dict(frozen, mag_gate_file=path), dict(frozen, mag_gate_sha256=file_sha(path)),
            dict(frozen, mag_gate_file=path, mag_gate_sha256=file_sha(path)),
            dict(mag_gate={"mag_gate": "mlp", "mag_gate_training": "frozen"},
                 mag_gate_file=path, mag_gate_sha256="a" * 64),
            dict(mag_gate={"mag_gate_training": "finetune"}), dict(mag_gate={"mag_gate": "unknown"}),
            dict(mag_gate={"mag_gate_training": "unknown"}), dict(mag_gate={"other": True}),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                runner.train(self.ds, self.root / "invalid", **(base | changes))
        self.assertFalse((self.root / "invalid").exists())
        self.assertEqual(resolve_mag_gate(), {"mag_gate": "none", "mag_gate_training": "attitude", **mag_gate_settings()})
        for fields in (FIELDS, WEB_FIELDS, WEB_RECORDED, FEATURE_FIELDS):
            self.assertTrue(set(fields).isdisjoint(MAG_GATE_FIELDS))

    def test_file_interchange(self):
        for form in FORMS:
            with self.subTest(form=form):
                gate, path = self.gate_file(form)
                saved = load_checkpoint(path)
                self.assertEqual(saved["form"], 1 + FORMS.index(form))
                with patch.object(torch, "load", side_effect=AssertionError("해시 검사 전 파일 해석")):
                    with self.assertRaisesRegex(ValueError, "SHA-256"):
                        read_mag_gate(path, form, "0" * 64)
                saved.update(form=form, state={k: p.float() for k, p in saved["state"].items()},
                             scales=torch.tensor(list(gate.scales.values()), dtype=torch.float64),
                             constants=list(gate.constants.values()))
                torch.save(saved, path)
                restored, source = read_mag_gate(path, form, file_sha(path))
                self.assertEqual(source, self.gate_source(form))
                self.assertEqual((restored.scales, restored.constants), (gate.scales, gate.constants))
                for k, p in restored.named_parameters():
                    compare_values(saved["state"][k].double(), p.detach(), k)
                if form == "square_linear":
                    scalar = saved["state"]["c"]
                    for shape in ((1,), (1, 1), (2,)):
                        torch.save(dict(saved, state={**saved["state"], "c": scalar.expand(shape)}), path)
                        if shape == (1,):
                            compare_values(read_mag_gate(path, form, file_sha(path))[0].c.detach(), scalar.double(), "c")
                        else:
                            with self.assertRaisesRegex(ValueError, "모양"):
                                read_mag_gate(path, form, file_sha(path))
                saved["constants"] = {"alpha": 0.28, "gamma": 0.07, "T_max": 174.}
                saved["scales"] = [1.5, 0.8]
                torch.save(saved, path)
                self.assertEqual(read_mag_gate(path, form, file_sha(path))[0].constants, gate.constants)
                key = next(iter(saved["state"]))
                for corrupted in ({k: v for k, v in saved.items() if k != "source"},
                                  dict(saved, state={}), dict(saved, state={**saved["state"], key: torch.ones(7)})):
                    torch.save(corrupted, path)
                    with self.assertRaises(ValueError):
                        read_mag_gate(path, form, file_sha(path))

    def test_default_training_against_reference(self):
        old = reference_module("srcs.training.runner")
        data = reference_module("srcs.training.data").TrainingData(self.ds.path, PROFILE)
        old_gain = reference_module("srcs.filters.split_gain").load_gain
        old_sensor = reference_module("srcs.sensors.calibration").load_sensor
        old_split = reference_module("srcs.filters.split_filter").run_split
        old_mekf = reference_module("srcs.filters.sensor_nn_mekf").run_sensor_nn_mekf
        for features in (False, True):
            with self.subTest(features=features), TemporaryDirectory(dir=self.root) as temporary:
                left, right = (Path(temporary) / name for name in ("old", "current"))
                options = {"feature_sources": ["mag_check"], "injection": "gain_sigmoid"} if features else {}
                kwargs = dict(sensor_nn=True, features=features, options=options, threads=1, batch=2,
                              pretrain_updates=0, rounds=20, passes=4, validate_every=10)
                previous = old.train(data, left, **kwargs)
                rng = torch.get_rng_state()
                # 저장소 지문을 같게 한 시험에서 직렬화 형식과 모든 바이트를 대조한다.
                with patch.object(runner, "code_sha256", return_value=old.code_sha256()):
                    current = runner.train(self.ds, right, **kwargs)
                compare_values(rng, torch.get_rng_state(), "난수 상태")
                compare_values(previous["gain"].state_dict(), current["gain"].state_dict(), "이득 상태")
                self.assertEqual(sorted(p.name for p in left.iterdir()), sorted(p.name for p in right.iterdir()))
                for name in (*LOGS, *FILES, "pretrain.jsonl", "pretrain_selected.pt"):
                    if name in ("config.json", "pretrain_selected.pt", "resume.pt"):
                        compare_recorded_artifact(left / name, right / name, len(self.ds.ids("TEST")))
                    else:
                        self.assertEqual(file_sha(left / name), file_sha(right / name), name)
                checkpoint = left / "best.pt"
                previous_gain, current_gain = old_gain(checkpoint), load_gain(checkpoint, allow_mag_gate=True)
                previous_sensor, current_sensor = old_sensor(checkpoint), load_sensor(checkpoint)
                for i in self.ds.validation_ids:
                    window = dict(self.ds.window(i), gyro_t_s=self.ds._gyro_t, mag_t_s=self.ds._mag_t)
                    before = old_split(window, data.sigmas, previous_gain, previous_sensor, initial="raw60", trace=True)
                    after = run_split(window, data.sigmas, current_gain, current_sensor, initial="raw60", trace=True)
                    np.testing.assert_array_equal(before["qhat_wxyz"], after["qhat_wxyz"], strict=True)
                    self.assertEqual(before["trace"].keys(), after["trace"].keys())
                    if "gain_factor" in before["trace"]:
                        np.testing.assert_array_equal(before["trace"]["gain_factor"], after["trace"]["gain_factor"], strict=True)
                    if not features:
                        before = old_mekf(window, data.sigmas, previous_sensor, trace=True)
                        after = run_sensor_nn_mekf(window, data.sigmas, current_sensor, trace=True)
                        np.testing.assert_array_equal(before["qhat_wxyz"], after["qhat_wxyz"], strict=True)


class WorkerOptions(unittest.TestCase):
    def test_passthrough(self):
        with TemporaryDirectory(dir=ROOT / ".tmp") as temp:
            root = Path(temp)
            request = dict(profile=PROFILE, features=False, mode="frozen", start="calibrated60", gyro_nn="affine_cnn",
                           name="fixture", cache_mib=0, threads=1, batch=2, seed=11, passes=1, rounds=2, warmup=0,
                           validate_every=1, pretrain_updates=0, pretrained_sha256="sensor-digest")
            job = dict(request=request, dataset="fixture", source={"kind": "collection"}, member_roots={},
                       output=str(root), pretrained_path="sensor.pt")
            config = dict(start=request["start"], gyro_nn=request["gyro_nn"], selected_step=None, pretrain_updates=0)
            (root / "config.json").write_text(json.dumps(config), encoding="utf8")
            def calls(worker, fields=option_fields):
                data = SimpleNamespace()
                train = Mock(return_value=dict(rounds=2, best_round=2, best_rms_deg=0.1))
                worker._train(root, Mock(return_value=data), None, train, fields)
                return train.call_args

            worker_file = root / "worker.json"
            worker_file.write_text(json.dumps(job), encoding="utf8")
            baseline = worker_file.read_bytes()
            before = calls(reference_module("stage2_web.stage9_worker"), reference_module("srcs.training.options").option_fields)
            after = calls(stage9_worker)
            self.assertEqual(before, after)
            self.assertEqual(worker_file.read_bytes(), baseline)
            self.assertTrue({"mag_gate", "mag_gate_file", "mag_gate_sha256"}.isdisjoint(after.kwargs))
            for target, key, value in ((request, "mag_gate", "mlp"), (request, "mag_gate_training", "frozen"),
                                       (request, "mag_gate_sha256", "digest"), (job, "mag_gate_path", "gate.pt")):
                with self.subTest(key=key):
                    target[key] = value
                    worker_file.write_text(json.dumps(job), encoding="utf8")
                    passed = calls(stage9_worker).kwargs
                    self.assertEqual(passed["mag_gate"], {key: value} if key in MAG_GATE_FIELDS else {})
                    self.assertEqual(passed["mag_gate_file"], job.get("mag_gate_path"))
                    self.assertEqual(passed["mag_gate_sha256"], request.get("mag_gate_sha256"))
                    del target[key]
            request.update(mag_gate="mlp", mag_gate_training="finetune", mag_gate_sha256="gate-digest")
            job["mag_gate_path"] = "gate.pt"
            worker_file.write_text(json.dumps(job), encoding="utf8")
            expected = dict(after.kwargs, mag_gate={"mag_gate": "mlp", "mag_gate_training": "finetune"},
                            mag_gate_file="gate.pt", mag_gate_sha256="gate-digest")
            self.assertEqual(calls(stage9_worker).kwargs, expected)
            del job["mag_gate_path"], request["mag_gate_sha256"]
            for method in ("attitude", "frozen", "finetune"):
                request["mag_gate_training"] = method
                worker_file.write_text(json.dumps(job), encoding="utf8")
                passed = calls(stage9_worker).kwargs
                self.assertEqual(passed["mag_gate"], dict(mag_gate="mlp", mag_gate_training=method))
                self.assertEqual(passed.get("pretrain_mag_gate", False), method in ("frozen", "finetune"))
