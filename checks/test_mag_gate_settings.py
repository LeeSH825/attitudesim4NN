"""자력계 배율 w의 설정 입력: 처음 값, 범위 검사, 노드 전달, 기록과 a4dad90 동일성을 확인한다."""

from copy import deepcopy
from importlib import import_module
import json
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from checks.compare_default_training import compare_values
from checks.compare_options_fixture import PROFILE
from checks.stage0_runtime import BASE_COPIES
from checks.test_mag_gate_pretraining import disturbed_dataset
from srcs.filters.mag_gate import read_mag_gate
from srcs.sensors.calibration import load_sensor
from srcs.training import mag_gate_pretraining as pretraining, runner
from srcs.training.artifacts import load_checkpoint
from srcs.training.data import TrainingData
from srcs.training.gain import mag_gate_scales
from srcs.training.options import (MAG_GATE_FIELDS, MAG_GATE_SETTINGS, gate_tracking, mag_gate_settings, option_fields,
                                   resolve_mag_gate)
from stage2_web import stage9_worker
from stage2_web.cluster.errors import ClusterError
from stage2_web.cluster.jobs import validate_spec
from stage2_web.mag_gate_options import web_mag_gate
from stage2_web.stage9_jobs import _group_plan, _settings, _source_for_submission
from stage2_web.stage9_sources import _gate_class_check


ROOT = Path(__file__).resolve().parents[1]
BASE = BASE_COPIES / "base-a4dad90"
# 입력란이 생기기 전 코드에 고정돼 있던 값(지시서의 목록).
DEFAULTS = dict(mag_gate_min_disturbance_uT=2, mag_gate_quantile=0.99, mag_gate_change_floor=0.5,
                mag_gate_alpha=0.3, mag_gate_gamma_uT_s=0.05, mag_gate_t_max_s=180.0, mag_gate_lr=0.01,
                mag_gate_steps_per_cycle=100, mag_gate_max_cycles=60, mag_gate_patience=5)
CHANGED = dict(mag_gate_min_disturbance_uT=0.2, mag_gate_quantile=0.9, mag_gate_change_floor=0.25,
               mag_gate_alpha=0.2, mag_gate_gamma_uT_s=0.1, mag_gate_t_max_s=100, mag_gate_lr=0.02,
               mag_gate_steps_per_cycle=10, mag_gate_max_cycles=3, mag_gate_patience=1)
INVALID = dict(
    mag_gate_min_disturbance_uT=[0, -1, "2", True, None, math.nan, math.inf],
    mag_gate_quantile=[0, -0.5, 1.01, math.nan],
    mag_gate_change_floor=[-0.1, math.inf],
    mag_gate_alpha=[-0.01, 1.01],
    mag_gate_gamma_uT_s=[-0.1, "0.05"],
    mag_gate_t_max_s=[0, -5, math.inf],
    mag_gate_lr=[0, -1e-3, math.nan],
    mag_gate_steps_per_cycle=[0, -1, 1.5, 100.0, True],
    mag_gate_max_cycles=[0, 2.0],
    mag_gate_patience=[0, "5"],
)
BOUNDARY = dict(mag_gate_quantile=1, mag_gate_change_floor=0, mag_gate_alpha=1, mag_gate_gamma_uT_s=0,
                mag_gate_steps_per_cycle=1, mag_gate_max_cycles=1, mag_gate_patience=1)
SOURCE = dict(kind="dataset", id="sample", label="자료", profiles=["profile"], window_s=80,
              train_windows=8, validation_windows=2, manifest_sha256="a" * 64, split_sha256="b" * 64, test_windows=1)
SINGLE = dict(name="조건", source_kind="dataset", source_id="sample", profile="profile", batch=2, threads=1,
              cache_mib=2, pretrain_updates=2, passes=1, rounds=None, validate_every=2, mode="frozen", features=False)
GATE = dict(mag_gate="log_linear", mag_gate_training="attitude")


def setUpModule():
    torch.set_num_threads(1)
    (ROOT / ".tmp").mkdir(exist_ok=True)


def reference_module(name):
    if not (BASE / "srcs/training/runner.py").is_file():
        raise unittest.SkipTest("기준 커밋 a4dad90 사본이 필요합니다.")
    with patch.object(sys, "path", [str(BASE.parent), *sys.path]):
        return import_module(f"{BASE.name}.{name}")


class SettingsOptions(unittest.TestCase):
    def test_defaults_are_previous_constants(self):
        self.assertEqual(mag_gate_settings(), DEFAULTS)
        self.assertEqual({k: v[0] for k, v in MAG_GATE_SETTINGS.items()}, DEFAULTS)
        self.assertEqual(resolve_mag_gate(), dict(mag_gate="none", mag_gate_training="attitude", **DEFAULTS))
        self.assertEqual(list(MAG_GATE_FIELDS), ["mag_gate", "mag_gate_training", *DEFAULTS])
        old = reference_module("srcs.filters.mag_gate").MagGate("log_linear")
        self.assertEqual(old.constants, dict(zip(("alpha", "gamma", "t_max"), gate_tracking(DEFAULTS))))
        resolved = resolve_mag_gate(dict(GATE, **CHANGED))
        self.assertEqual(mag_gate_settings(resolved), CHANGED)
        self.assertEqual(gate_tracking(resolved), (0.2, 0.1, 100))

    def test_range_errors(self):
        for name, values in INVALID.items():
            label = MAG_GATE_SETTINGS[name][3]
            for value in values:
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(ValueError, re.escape(label)):
                        resolve_mag_gate(dict(GATE, **{name: value}))
                    with self.assertRaisesRegex(ValueError, re.escape(label)):
                        web_mag_gate(dict(GATE, **{name: value}), frozen=True)
                    with self.assertRaisesRegex(ValueError, re.escape(label)):
                        _settings(dict(SINGLE, **GATE, **{name: value}), SOURCE)
        for name, value in BOUNDARY.items():
            with self.subTest(boundary=name):
                self.assertEqual(resolve_mag_gate(dict(GATE, **{name: value}))[name], value)

    def test_settings_need_a_gate(self):
        for name in DEFAULTS:
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "mag_gate를 선택"):
                    resolve_mag_gate({name: DEFAULTS[name]})
                with self.assertRaisesRegex(ValueError, "자력계 배율을 선택"):
                    web_mag_gate(dict(mag_gate="none", **{name: DEFAULTS[name]}), frozen=True)
                with self.assertRaisesRegex(ValueError, "자력계 배율을 선택"):
                    _settings(dict(SINGLE, **{name: DEFAULTS[name]}), SOURCE)

    def test_requests_keep_given_settings(self):
        self.assertEqual(web_mag_gate(GATE, frozen=True), GATE)
        self.assertEqual(web_mag_gate(dict(GATE, **CHANGED), frozen=True), dict(GATE, **CHANGED))
        params = _settings(dict(SINGLE, **GATE, **CHANGED), SOURCE)
        self.assertEqual({k: params[k] for k in MAG_GATE_FIELDS}, dict(GATE, **CHANGED))
        payload = {k: v for k, v in SINGLE.items() if k not in ("mode", "features")}
        group = _group_plan(dict(payload, methods=["c2", "c3", "c4"], request_id="1" * 32, **GATE, **CHANGED), SOURCE)
        self.assertEqual(group["options"], dict(GATE, **CHANGED))
        for job in group["jobs"]:
            with self.subTest(method=job["method"]):
                given = {k: job["request"][k] for k in MAG_GATE_FIELDS if k in job["request"]}
                self.assertEqual(given, dict(GATE, **CHANGED) if job["method"] == "c4" else {})

    def test_screen_initial_values_match_server(self):
        script = (ROOT / "stage2_web/static/stage9-training.js").read_text(encoding="utf-8")
        found = dict(re.findall(r'\{key:"(mag_gate_\w+)", label:"[^"]+", value:([0-9.]+)', script))
        self.assertEqual({k: float(v) for k, v in found.items()}, {k: float(v) for k, v in DEFAULTS.items()})
        labels = dict(re.findall(r'\{key:"(mag_gate_\w+)", label:"([^"]+)"', script))
        self.assertEqual(labels, {k: v[3] for k, v in MAG_GATE_SETTINGS.items()})

    def test_labels_follow_threshold(self):
        size = torch.tensor([[9.] * 61 + [0., 0.25, 1., 2., 3., 0.]])
        for threshold, expected in ((2, [1., 0., 0., 1.]), (0.2, [1., 0., 0., 0., 0., 1.]), (1, [1., 0., 0., 0., 1.])):
            with self.subTest(threshold=threshold):
                mask, labels, counts = pretraining._labels(size, threshold=threshold)
                self.assertEqual(labels.tolist(), expected)
                self.assertEqual((counts["open_seconds"], counts["closed_seconds"]),
                                 (expected.count(1.), expected.count(0.)))
        with self.assertRaisesRegex(ValueError, "3.5 µT 이상 교란 초가 없어"):
            pretraining._labels(size, threshold=3.5)


class SettingsTransport(unittest.TestCase):
    def test_worker_passes_settings(self):
        with TemporaryDirectory(dir=ROOT / ".tmp") as temp:
            root = Path(temp)
            request = dict(profile=PROFILE, features=False, mode="frozen", start="calibrated60", name="fixture",
                           cache_mib=0, threads=1, batch=2, seed=11, passes=1, rounds=2, warmup=0, validate_every=1,
                           pretrain_updates=0, pretrained_sha256="sensor-digest", mag_gate="mlp",
                           mag_gate_training="frozen", **CHANGED)
            job = dict(request=request, dataset="fixture", source={"kind": "collection"}, member_roots={},
                       output=str(root), pretrained_path="sensor.pt")
            (root / "worker.json").write_text(json.dumps(job), encoding="utf8")
            (root / "config.json").write_text(json.dumps(dict(start="calibrated60", gyro_nn="legacy", selected_step=None,
                                                              pretrain_updates=0)), encoding="utf8")
            train = Mock(return_value=dict(rounds=2, best_round=2, best_rms_deg=0.1))
            stage9_worker._train(root, Mock(return_value=SimpleNamespace()), None, train, option_fields)
            passed = train.call_args.kwargs
            self.assertEqual(passed["mag_gate"], dict(mag_gate="mlp", mag_gate_training="frozen", **CHANGED))
            self.assertTrue(passed["pretrain_mag_gate"])

    def test_start_check_uses_threshold(self):
        sizes = np.array([0.] * 61 + [0., 0.5, 0.])
        windows = [[(None, {})], [(None, {})]]
        with patch("srcs.datasets.mag_disturbance.mag_disturbance_size", return_value=sizes):
            with self.assertRaisesRegex(ValueError, "이 데이터에는 2 µT 이상 교란 초가 없어"):
                _gate_class_check(windows, "profile", 64, 1)
            _gate_class_check(windows, "profile", 64, 1, 0.5)
            with self.assertRaisesRegex(ValueError, "이 데이터에는 0.6 µT 이상 교란 초가 없어"):
                _gate_class_check(windows, "profile", 64, 1, 0.6)
        opened = Mock()
        payload = dict(SINGLE, mag_gate="mlp", mag_gate_training="frozen")
        with patch("stage2_web.stage9_jobs.training_source", opened):
            _source_for_submission(None, payload)
            _source_for_submission(None, dict(payload, mag_gate_min_disturbance_uT=0.5))
            with self.assertRaisesRegex(ValueError, re.escape(MAG_GATE_SETTINGS["mag_gate_min_disturbance_uT"][3])):
                _source_for_submission(None, dict(payload, mag_gate_min_disturbance_uT=0))
        self.assertEqual([call.kwargs for call in opened.call_args_list],
                         [dict(gate_profile="profile", gate_threshold=2), dict(gate_profile="profile", gate_threshold=0.5)])

    def test_remote_spec_accepts_and_checks_settings(self):
        rows = json.loads((ROOT / "checks/fixtures/stage5_jobs.json").read_bytes())
        for row in rows:
            spec = row["spec"]
            cfg = spec["params"]["training"]
            cfg.update(batch=2, **GATE, **CHANGED)
            if spec["kind"] == "train_single":
                cfg.update(mode="frozen", features=False, pretrain_updates=1)
            else:
                spec["params"]["methods"] = ["c2", "c4"]
                cfg.pop("filter_variants", None)
            with self.subTest(kind=spec["kind"]):
                self.assertEqual(validate_spec(deepcopy(spec)), spec)
                for name, value in (("mag_gate_alpha", 2), ("mag_gate_patience", 0)):
                    broken = deepcopy(spec)
                    broken["params"]["training"][name] = value
                    with self.assertRaises(ClusterError) as rejected:
                        validate_spec(broken)
                    self.assertEqual(rejected.exception.status, 400)


class SettingsTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory(dir=ROOT / ".tmp")
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.ds = TrainingData(disturbed_dataset(cls.root / "input"), PROFILE)

    @staticmethod
    def _common():
        return dict(sensor_nn=True, threads=1, batch=2, pretrain_updates=0, validate_every=1, rounds=1)

    def _compare(self, left, right):
        """설정 기록만 더해졌고 나머지 파일·가중치·기록은 기준 커밋과 같은지 본다."""
        self.assertEqual(sorted(p.name for p in left.iterdir()), sorted(p.name for p in right.iterdir()))
        for path in sorted(left.iterdir()):
            other = right / path.name
            with self.subTest(file=path.name):
                if path.suffix == ".json":
                    before, after = (json.loads(p.read_bytes()) for p in (path, other))
                elif path.suffix == ".pt" and "config" in load_checkpoint(path):
                    before, after = load_checkpoint(path), load_checkpoint(other)
                    config_before, config_after = before.pop("config"), after.pop("config")
                    compare_values(before, after, path.name)
                    before, after = config_before, config_after
                else:
                    self.assertEqual(path.read_bytes(), other.read_bytes())
                    continue
                if "mag_gate" in after and after["mag_gate"] != "none":
                    self.assertEqual(mag_gate_settings(after), DEFAULTS)
                    after = {k: v for k, v in after.items() if k not in DEFAULTS}
                compare_values(before, after, path.name)

    def test_default_training_matches_reference(self):
        old = reference_module("srcs.training.runner")
        data = reference_module("srcs.training.data").TrainingData(self.ds.path, PROFILE)
        cases = (
            ("B", dict(options={"start": "calibrated60"}, pretrain_mag_gate=True,
                       mag_gate=dict(mag_gate="log_linear", mag_gate_training="frozen"))),
            ("B-trusted-shared", dict(options={"start": "trusted60"}, pretrain_mag_gate=True,
                                      mag_gate=dict(mag_gate="log_linear", mag_gate_training="frozen"))),
            ("B-trusted-mlp", dict(options={"start": "trusted60"}, pretrain_mag_gate=True,
                                   mag_gate=dict(mag_gate="mlp", mag_gate_training="frozen"))),
            ("A", dict(options={"start": "raw60"}, mag_gate=dict(GATE))),
            ("trusted-only", dict(options={"start": "trusted60"})),
        )
        for name, kwargs in cases:
            with self.subTest(case=name), TemporaryDirectory(dir=self.root) as temporary:
                left, right, implicit = (Path(temporary) / n for n in ("old", "explicit", "implicit"))
                old.train(data, left, **self._common(), **kwargs)
                explicit = deepcopy(kwargs)
                if "mag_gate" in explicit:
                    explicit["mag_gate"].update(DEFAULTS)
                with patch.object(runner, "code_sha256", return_value=old.code_sha256()):
                    runner.train(self.ds, right, **self._common(), **explicit)
                    runner.train(self.ds, implicit, **self._common(), **kwargs)
                self._compare(left, right)
                self._compare(left, implicit)

    def test_changed_settings_take_effect(self):
        out = self.root / "changed"
        gate = dict(mag_gate="mlp", mag_gate_training="frozen", **CHANGED)
        runner.train(self.ds, out, **self._common(), options={"start": "trusted60"}, mag_gate=gate,
                     pretrain_mag_gate=True)
        config = json.loads((out / "config.json").read_bytes())
        self.assertEqual(mag_gate_settings(config), CHANGED)
        expected_constants = dict(alpha=0.2, gamma=0.1, t_max=100.0)
        self.assertEqual(config["mag_gate_constants"], expected_constants)
        sensor = load_sensor(out / "pretrain_selected.pt")
        scales = mag_gate_scales(sensor, self.ds, start="calibrated60", batch=2, quantile=0.9, floor=0.25,
                                 constants=(0.2, 0.1, 100))
        self.assertEqual(config["mag_gate_scales"], scales)
        default_scales = mag_gate_scales(sensor, self.ds, start="calibrated60", batch=2)
        self.assertNotEqual(scales, default_scales)
        floor = mag_gate_scales(sensor, self.ds, start="calibrated60", batch=2, floor=1e6)
        self.assertEqual(floor["s3"], floor["s1"] * 1e6)
        for filename, log_name, sha_key in ((pretraining.PRETRAINED_GATE, pretraining.PRETRAIN_LOG, "mag_gate_sha256"),
                                           (pretraining.START_GATE, pretraining.START_LOG, "start_gate_sha256")):
            with self.subTest(file=filename):
                form = "mlp" if filename == pretraining.PRETRAINED_GATE else "log_linear"
                module, source = read_mag_gate(out / filename, form, config[sha_key])
                self.assertEqual(module.constants, expected_constants)
                self.assertEqual(module.scales, scales)
                self.assertEqual((source["min_disturbance_uT"], source["lr"], source["steps_per_cycle"]),
                                 (0.2, 0.02, 10))
                # 0.25 µT 교란 초도 닫힘 정답에 들어간다(2 µT 기준이면 빠짐).
                seconds = self.ds.window_s - pretraining.FIRST - 1
                windows = source["train_counts"]["windows"]
                self.assertEqual(source["train_counts"]["closed_seconds"], 2 * windows * math.ceil(seconds / 4))
                rows = [json.loads(line) for line in (out / log_name).read_bytes().splitlines()]
                self.assertLessEqual(len(rows), 3)
                self.assertEqual(source["cycles"], len(rows))
                best = source["best_cycle"]
                self.assertTrue(len(rows) == 3 or len(rows) == best + 1)

    def test_threshold_above_every_disturbance(self):
        gate = dict(mag_gate="log_linear", mag_gate_training="frozen", mag_gate_min_disturbance_uT=2.5)
        with self.assertRaisesRegex(ValueError, "2.5 µT 이상 교란 초가 없어"):
            runner.train(self.ds, self.root / "rejected", **self._common(), mag_gate=gate, pretrain_mag_gate=True)
        self.assertFalse((self.root / "rejected").exists())



if __name__ == "__main__":
    unittest.main()
