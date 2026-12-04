"""옵션의 저장 형식, 제약과 중단 후 재개의 재현성을 검사한다."""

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
from srcs.filters.split_gain import load_gain
from srcs.sensors.calibration import load_sensor
from srcs.training import TrainingData
from srcs.training.artifacts import load_checkpoint
from srcs.training.options import (canonical_feature_sources, checkpoint_options, config_options, diagnostic_reason,
                                   is_default_option, nondefault_options, option_fields, resolve_options)
from srcs.training import runner
from stage2_web.stage9_checkpoints import Stage9Run, inspect_checkpoint


class CalibrationOptionsTest(unittest.TestCase):
    def test_public_catalog_shape(self):
        fields = dict(id="run", label="센서", filename="pretrain_selected.pt", profile=PROFILE, kind="sensor",
                      sensor_nn=True, features=False, joint=False, warmup=0, window_s=120, pretrain_updates=3,
                      selected_step=3, best_round=None, checkpoint_sha256="0" * 64, manifest_sha256="1" * 64,
                      split_sha256="2" * 64, training_source=None)
        self.assertEqual(Stage9Run(**fields).public(), fields)
        supplied = dict(fields, options={"seed": 12})
        self.assertEqual(Stage9Run(**supplied).public(), supplied)

    def test_field_table(self):
        defaults = {"seed": 11, "gyro_nn": "legacy", "mag_nn": "legacy", "mag_disturbance_loss": "include"}
        self.assertEqual(resolve_options(), defaults)
        self.assertEqual(nondefault_options(defaults), {})
        self.assertEqual(config_options({"rounds": 5, "seed": 0}), dict(defaults, seed=0))
        self.assertEqual(resolve_options({"seed": 2**31 - 1})["seed"], 2**31 - 1)
        for bad in ({"seed": False}, {"seed": -1}, {"seed": 2**31}, {"seed": 1.5}, {"gyro_nn": []},
                    {"mag_nn": "angle"}, {"foo": 12}, []):
            with self.subTest(options=bad), self.assertRaises(ValueError):
                resolve_options(bad)
        self.assertEqual(checkpoint_options({"norm": {}}), resolve_options(defaults, features=False))
        with self.assertRaisesRegex(ValueError, "norm"):
            checkpoint_options({"norm": {"gyro_nn": "affine"}})
        with self.assertRaisesRegex(ValueError, "seed"):
            checkpoint_options({"config": {"seed": 12}, "norm": {}})
        with self.assertRaisesRegex(ValueError, "options"):
            checkpoint_options({"options": None})
        with self.assertRaisesRegex(ValueError, "특징을 끈"):
            checkpoint_options({"gain": {}, "options": {"feature_control": "none"}})

    def test_incompatible_models(self):
        for kwargs in (dict(options={"gyro_nn": "affine"}), dict(options={"mag_nn": "direction"}),
                       dict(sensor_nn=True, features=True, options={"feature_sources": []}),
                       dict(sensor_nn=True, options={"feature_sources": ["window"]}),
                       dict(sensor_nn=True, options={"feature_control": "batch_roll"}),
                       dict(sensor_nn=True, options={"feature_norm": "spread"})):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                runner.train(None, None, **kwargs)

    def test_feature_options(self):
        self.assertEqual(canonical_feature_sources(["physical", "hidden", "window", "hidden"]),
                         ["hidden", "window", "physical"])
        for bad in (None, "hidden", ["window", "hidden"], ["hidden", "hidden"], [123], ["other"], [[]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                resolve_options({"feature_sources": bad}, features=True)
        for features, sources in ((False, []), (True, ["hidden"])):
            opts = dict(feature_sources=sources, feature_control="none", feature_norm="legacy")
            self.assertTrue(is_default_option("feature_sources", sources, features=features))
            self.assertFalse(is_default_option("feature_sources", sources, features=not features))
            self.assertEqual(option_fields(dict(features=features, **opts)), {})
            self.assertEqual(nondefault_options(opts, features=features), {})
            self.assertEqual(resolve_options(features=features)["feature_sources"], sources)
        with self.assertRaises(TypeError):
            is_default_option("feature_sources", ["hidden"])
        self.assertIsNone(diagnostic_reason({}))
        self.assertIn("batch_roll", diagnostic_reason({"feature_control": "batch_roll"}))
        self.assertIn("oracle_magnitude", diagnostic_reason({"feature_sources": ["oracle_magnitude"]}))

    def test_default_request_bytes(self):
        from checks.test_web_training_options import SINGLE, SOURCE
        from stage2_web.stage9_jobs import _settings

        base = Path(__file__).resolve().parents[1] / ".tmp/base-0373150"
        if not (base / "stage2_web/stage9_jobs.py").is_file():
            self.skipTest("기준 커밋 사본이 필요합니다.")
        cases = [dict(SINGLE, features=on, mode=mode, warmup=0)
                 for on, mode in ((False, "frozen"), (True, "frozen"), (True, "joint"))]
        script = ("import json,sys; from stage2_web.stage9_jobs import _settings; "
                  "cases,source=json.load(sys.stdin); "
                  "sys.stdout.buffer.write(json.dumps([_settings(c,source) for c in cases]).encode())")
        expected = subprocess.run([sys.executable, "-B", "-c", script], cwd=base, capture_output=True, check=True,
                                  input=json.dumps([cases, SOURCE]).encode(), env=dict(os.environ, PYTHONPATH="")).stdout
        for explicit in (False, True):
            requests = []
            for case in cases:
                options = dict(feature_control="none", feature_norm="legacy",
                               feature_sources=["hidden"] if case["features"] else []) if explicit else {}
                requests.append(_settings(dict(case, **options), SOURCE))
            self.assertEqual(json.dumps(requests).encode(), expected)

    def test_resume_uses_recorded_options_and_seed(self):
        with TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / ".tmp") as directory:
            root = Path(directory)
            ds = TrainingData(make_dataset(root / "data"), PROFILE)
            options = dict(gyro_nn="affine", mag_nn="direction", seed=12)
            source = runner.pretrain(ds, root / "pre", options=options, pretrain_updates=1, batch=2)
            kwargs = dict(pretrained=source, sensor_nn=True, batch=2, rounds=2, validate_every=1,
                          options=dict(options, seed=13), joint=True, warmup=0)
            for altered in (dict(options, gyro_nn="legacy"), dict(options, mag_nn="legacy")):
                with self.subTest(options=altered), self.assertRaisesRegex(ValueError, "체크포인트"):
                    runner.train(ds, root / "bad", **dict(kwargs, options=altered))
            runner.train(ds, root / "complete", **kwargs)
            interrupted = root / "restarted"
            original = runner.train_round

            def interrupt(*args, **kw):
                if args[6] == 1:
                    raise InterruptedError
                return original(*args, **kw)

            with patch.object(runner, "train_round", interrupt), self.assertRaises(InterruptedError):
                runner.train(ds, interrupted, **kwargs)
            runner.resume_training(ds, interrupted)
            for name in ("resume.pt", "best.pt", "joint_initial.pt"):
                actual = load_checkpoint(interrupted / name)
                self.assertEqual(actual["options"], kwargs["options"])
                compare_values(actual, load_checkpoint(root / "complete" / name), name)
            for name in ("training.jsonl", "validation.jsonl"):
                self.assertEqual((interrupted / name).read_bytes(), (root / "complete" / name).read_bytes())
            cfg_path = interrupted / "config.json"
            cfg = json.loads(cfg_path.read_bytes())
            self.assertEqual(config_options(cfg), resolve_options(kwargs["options"], features=False))
            cfg_path.write_text(json.dumps(dict(cfg, seed=27)), encoding="utf-8")
            for loader in (load_sensor, load_gain):
                with self.assertRaisesRegex(ValueError, "seed"):
                    loader(interrupted / "best.pt")
            with self.assertRaisesRegex(ValueError, "seed"):
                inspect_checkpoint(interrupted, identifier="검사", web=False)

    def test_equivalence_detects_one_bit(self):
        x = torch.tensor([1.0], dtype=torch.float64)
        y = x.clone()
        y.view(torch.int64).add_(1)
        with self.assertRaisesRegex(AssertionError, "weight"):
            compare_values({"weight": x}, {"weight": y}, "best.pt")
