"""옵션의 저장 형식, 제약과 중단 후 재개의 재현성을 검사한다."""

import json
from pathlib import Path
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
from srcs.training.options import checkpoint_options, config_options, nondefault_options, resolve_options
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
        defaults = {"seed": 11, "gyro_nn": "legacy", "mag_nn": "legacy"}
        self.assertEqual(resolve_options(), defaults)
        self.assertEqual(nondefault_options(defaults), {})
        self.assertEqual(config_options({"rounds": 5, "seed": 0}), dict(defaults, seed=0))
        self.assertEqual(resolve_options({"seed": 2**31 - 1})["seed"], 2**31 - 1)
        for bad in ({"seed": False}, {"seed": -1}, {"seed": 2**31}, {"seed": 1.5}, {"gyro_nn": []},
                    {"mag_nn": "angle"}, {"foo": 12}, []):
            with self.subTest(options=bad), self.assertRaises(ValueError):
                resolve_options(bad)
        self.assertEqual(checkpoint_options({"norm": {}}), defaults)
        with self.assertRaisesRegex(ValueError, "norm"):
            checkpoint_options({"norm": {"gyro_nn": "affine"}})
        with self.assertRaisesRegex(ValueError, "seed"):
            checkpoint_options({"config": {"seed": 12}, "norm": {}})
        with self.assertRaisesRegex(ValueError, "options"):
            checkpoint_options({"options": None})

    def test_incompatible_models(self):
        for kwargs in (dict(options={"gyro_nn": "affine"}), dict(options={"mag_nn": "direction"}),
                       dict(sensor_nn=True, features=True, options={"gyro_nn": "affine"})):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                runner.train(None, None, **kwargs)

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
            self.assertEqual(config_options(cfg), kwargs["options"])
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
