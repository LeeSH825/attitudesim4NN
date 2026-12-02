"""학습 실행을 필터 화면에서 선택한 결과와 단독 추론을 비교한다."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from checks.compare_options_fixture import PROFILE, make_dataset
from srcs.datasets import to_run_input
from srcs.datasets.metadata import write_json
from srcs.filters.sensor_nn_mekf import sensor_chunk
from srcs.filters.split_filter import run_split
from srcs.filters.split_gain import build_gain, load_gain
from srcs.sensors.calibration import build_sensor, load_sensor
from srcs.training import TrainingData, train
from srcs.training.artifacts import load_checkpoint, save_checkpoint
from stage2_web import filter_analysis, stage9_checkpoints as catalog
from stage2_web.filter_options import parse_filter_config


class FeatureCheckpointPaths(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scratch = TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / ".tmp")
        cls.addClassCleanup(cls.scratch.cleanup)
        cls.root = Path(cls.scratch.name)
        dataset = make_dataset(cls.root / "dataset", duration=80)
        ds = TrainingData(dataset, PROFILE)
        cls.runs = cls.root / "runs"
        train(ds, cls.runs / "trained", sensor_nn=True, features=True, batch=2, rounds=2,
              pretrain_updates=1, validate_every=1,
              options={"feature_sources": ["calibrator", "window", "physical"]})
        cls.saved = load_checkpoint(cls.runs / "trained/best.pt")
        cls.config = json.loads((cls.runs / "trained/config.json").read_bytes())
        cls.window = dataset / "windows" / f"{ds.validation_ids[0]:04d}"
        cls.manifest = dict(json.loads((dataset / "manifest.json").read_bytes()), gyro_rate_hz=10, mag_rate_hz=1,
                            sensor_profiles={"gyro": [PROFILE], "mag": [PROFILE]})
        cls.sigmas = ds.sigmas

    def test_filter_screen_matches_single_window(self):
        file = self.runs / "trained/best.pt"
        with patch.object(catalog, "RUNS", self.runs):
            cfg = parse_filter_config({"stage9_run": "trained"}, self.manifest["window_s"])
            result = filter_analysis.analyze_window(self.window, self.manifest, config=cfg,
                                                    prepared=filter_analysis.EvaluationWindow(), attitude_only=True)
        data = to_run_input(self.window, PROFILE)
        direct = run_split(data, self.sigmas, load_gain(file), load_sensor(file), initial="raw60")
        np.testing.assert_array_equal(result["q_est_wxyz"], direct["qhat_wxyz"])
        sensor = load_sensor(file)
        mixed = filter_analysis._SelectedSensors(sensor, build_sensor(self.saved["norm"]), None)
        with self.assertRaisesRegex(ValueError, "같은 학습 모델"):
            sensor_chunk(mixed, torch.zeros(1, 10, 3), torch.zeros(1, 1, 3), 0, 1, details=True)

    def test_diagnostic_screen_reason(self):
        for options, token in (({"feature_sources": ["oracle_vector"]}, "oracle_vector"),
                               ({"feature_control": "batch_roll"}, "batch_roll")):
            with self.subTest(token=token), patch.object(catalog, "RUNS", self.runs):
                folder = self.runs / token
                folder.mkdir()
                cfg = {k: v for k, v in self.config.items() if k != "feature_sources"}
                write_json(folder / "config.json", dict(cfg, **options))
                gain = build_gain(self.saved["norm"], True, options=options)
                save_checkpoint(folder / "best.pt", dict(self.saved, gain=gain.state_dict(), options=options))
                with self.assertRaisesRegex(ValueError, token):
                    load_gain(folder / "best.pt")
                selected = parse_filter_config({"stage9_run": token}, self.manifest["window_s"])
                with self.assertRaisesRegex(ValueError, token):
                    filter_analysis.analyze_window(self.window, self.manifest, config=selected)
                run = catalog.get_stage9_run(token)
                with self.assertRaisesRegex(ValueError, token):
                    catalog.stage9_models(run)
                sensor, gain = catalog.stage9_models(run, allow_diagnostic=True)
                with self.assertRaisesRegex(ValueError, token):
                    run_split({}, self.sigmas, gain, sensor)
                if token == "batch_roll":
                    with self.assertRaisesRegex(ValueError, token):
                        run_split({}, self.sigmas, gain, sensor, allow_diagnostic=True)

    def test_old_files_and_conflicting_config(self):
        norm = self.saved["norm"]
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                folder = self.root / f"standalone-{enabled}"
                folder.mkdir()
                model = build_gain(norm, enabled)
                save_checkpoint(folder / "best.pt", dict(norm=norm, gain=model.state_dict()))
                loaded = load_gain(folder / "best.pt")
                self.assertEqual(loaded.split.use_context, enabled)
                for key, tensor in model.state_dict().items():
                    self.assertTrue(torch.equal(tensor, loaded.state_dict()[key]), key)
                if enabled:
                    path = folder / "best.pt"
                    args = (path, filter_analysis._weight_signature(path), filter_analysis.FILM_CHECKPOINT)
                    disabled = filter_analysis._gain_model(*args, False)
                    active = filter_analysis._gain_model(*args, True)
                    self.assertFalse(disabled.split.use_context)
                    self.assertTrue(active.split.use_context)
                    self.assertEqual(active.split.feature_sources, ("hidden",))
                write_json(folder / "config.json", dict(self.config, features=not enabled))
                with self.assertRaisesRegex(ValueError, "features"):
                    load_gain(folder / "best.pt")
                with self.assertRaisesRegex(ValueError, "features"):
                    catalog.inspect_checkpoint(folder, identifier=folder.name, web=False)
