import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from checks.test_web_filters import rotating_window
from stage2_web import filter_analysis
from stage2_web.experiment_metrics import evaluate_window


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required for neural filters")
class ExperimentReuseTest(unittest.TestCase):
    def test_trusted_workbench_and_comparison_match_single_window(self):
        import json
        import torch
        from checks.compare_options_fixture import PROFILE, make_dataset
        from srcs.attitude.quaternion import qangle
        from srcs.datasets.metadata import write_json
        from srcs.filters.mag_gate import MagGate
        from srcs.filters.split_filter import run_split
        from srcs.filters.split_gain import build_gain
        from srcs.sensors.calibration import build_sensor
        from srcs.training.artifacts import save_checkpoint
        from srcs.training.data import TrainingData, fit_norm
        from stage2_web import stage9_checkpoints
        from stage2_web.filter_data import prepare_window
        from stage2_web.filter_options import parse_filter_config
        from stage2_web.experiment_metrics import matrix_response
        from stage2_web.experiment_view import attitude_curves

        gate = MagGate("log_linear").state_dict()
        gate["u"].zero_()
        options = dict(start="trusted60")
        with tempfile.TemporaryDirectory() as temp, patch.object(stage9_checkpoints, "RUNS", Path(temp), create=True):
            torch.set_num_threads(1)
            ds = TrainingData(make_dataset(Path(temp) / "dataset", duration=100), PROFILE)
            norm = fit_norm(ds)
            window_id = ds.validation_ids[0]
            window = ds.window(window_id)
            data = dict(window, mag_t_s=np.arange(1, ds.window_s + 1),
                        gyro_t_s=np.arange(1, ds.window_s * 10 + 1) / 10)
            with torch.random.fork_rng():
                torch.manual_seed(41)
                sensor, gain = build_sensor(norm).eval(), build_gain(norm, context=True).eval()
            root = Path(temp) / "trusted-model"
            root.mkdir()
            cfg = dict(options, dataset=dict(profile=PROFILE, manifest_sha256=ds.manifest_sha256,
                       split_sha256=ds.split_sha256), window_s=ds.window_s, sensor_nn=True, features=True,
                       joint=False, rounds=1, pretrain_updates=1, selected_step=1, start_gate_sha256="a" * 64)
            write_json(root / "config.json", cfg)
            save_checkpoint(root / "best.pt", dict(norm=norm, gain=gain.state_dict(), round=1,
                            sensor=sensor.state_dict(), options=options, start_gate=gate, config=cfg))
            params = dict(initial="trusted60", stage9_run=root.name, start_gate_sha256="a" * 64)
            config = parse_filter_config(params, ds.window_s)
            run = stage9_checkpoints.get_stage9_run(root.name).public()
            models = [run, dict(run, id="sensor", kind="sensor"), dict(run, id="other", start_gate_sha256=None)]
            with patch("stage2_web.experiment_metrics.filter_options", return_value=dict(stage9_runs=models, stage9_warnings=[])):
                matrix = matrix_response(dict(include_stage9="true", gyro_profile=PROFILE, mag_profile=PROFILE))
            candidates = [c for c in matrix["conditions"] if c["config"]["initial"] == "trusted60"]
            self.assertEqual([c["config"]["stage9_run"] for c in candidates], [run["id"]])
            self.assertEqual(candidates[0]["config"]["start_gate_sha256"], run["start_gate_sha256"])
            self.assertTrue(all("start_gate_sha256" not in json.dumps(c)
                                for c in matrix["conditions"] if c["config"]["initial"] != "trusted60"))
            with self.assertRaisesRegex(ValueError, "시작용 배율"):
                parse_filter_config(dict(params, start_gate_sha256="b" * 64), ds.window_s)
            manifest = json.loads((ds.path / "manifest.json").read_bytes())
            folder, meta = prepare_window(ds.path, manifest, PROFILE, window_id)
            with patch.object(gain, "start_gate", gate, create=True):
                expected = run_split(data, ds.sigmas, gain, sensor, initial="trusted60")
            start = expected["initial"]["T"]
            workbench = filter_analysis.analyze_window(folder, meta, config=config)
            self.assertEqual(workbench["settings"]["tracking_start_s"], start)
            self.assertEqual(workbench["series"]["attitude_error_deg"][:start], [None] * start)
            metrics, trace = evaluate_window(folder, meta, params, start + 10)
            self.assertEqual(metrics["common_samples"], ds.window_s - start - 10)
            self.assertEqual(metrics["fallback_all"], expected["initial"]["fallback_all"])
            self.assertTrue(np.isnan(trace["q_est_wxyz"][:start]).all())
            np.testing.assert_array_equal(trace["q_est_wxyz"].view(np.uint64), expected["qhat_wxyz"].view(np.uint64))
            expected_error = np.rad2deg(qangle(expected["qhat_wxyz"][start:], data["q_true_wxyz"][1 + start:]))
            np.testing.assert_array_equal(trace["attitude_error_deg"][start:].view(np.uint64), expected_error.view(np.uint64))
            self.assertEqual(workbench["series"]["attitude_error_deg"][start:], expected_error.tolist())
            self.assertEqual(attitude_curves(trace)["estimate_rpy_deg"][:start], [[None] * 3] * start)

    def test_shared_inputs_truth_and_raw60_match_independent_filters(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            seconds = 64
            manifest = rotating_window(folder, seconds)
            with np.load(folder / "test.npz") as source:
                arrays = dict(source)
            arrays.update(gyro_t_s=120 + np.arange(1, 10 * seconds + 1) / 10,
                          gyro_raw_rad_s=np.tile(arrays["gyro_raw_rad_s"][0], (10 * seconds, 1)))
            np.savez(folder / "test.npz", **arrays)
            manifest["gyro_rate_hz"] = 10
            mekf = {"gyro_profile": "test", "mag_profile": "test", "initial": "raw60"}
            split = {**mekf, "baseline": "split_kalmannet", "split_gain": "initial", "mag_scale_uT": 30.0}
            configs = [mekf, split, {**mekf, "gyro_sigma_rad_s": 0.11}]
            expected = [evaluate_window(folder, manifest, config, 60) for config in configs]

            prepared = filter_analysis.EvaluationWindow()
            with (patch.object(filter_analysis, "to_run_input", wraps=filter_analysis.to_run_input) as load,
                  patch.object(filter_analysis, "initialize_raw60", wraps=filter_analysis.initialize_raw60) as initialize):
                actual = [evaluate_window(folder, manifest, config, 60, prepared=prepared) for config in configs]
                self.assertEqual(load.call_count, 1)
                self.assertEqual(initialize.call_count, 2)
            for (metrics, series), (old_metrics, old_series) in zip(actual, expected):
                self.assertEqual(metrics, old_metrics)
                self.assertIs(series["q_true_wxyz"], prepared.truth)
                for name in series:
                    np.testing.assert_array_equal(series[name], old_series[name])

    def test_sensor_chunks_share_channels_across_modes_without_losing_film_history(self):
        import torch
        from srcs.filters.sensor_nn_mekf import sensor_chunk
        from srcs.sensors import build_sensor

        norm = {"gmean": [0, 0, 0], "gstd": [1, 1, 1], "gyro_cap_rad_s": 0.1,
                "mmean": [0, 0, 0], "mstd": [1, 1, 1], "affine_C": np.eye(3), "affine_d": [0, 0, 0]}
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(17)
            sensor = build_sensor(norm)
            sensor.gyro.cnn[-1].weight.normal_(std=0.1)
            gyro = torch.randn(1, 730, 3, dtype=torch.float64)
            mag = torch.randn(1, 73, 3, dtype=torch.float64)
            reference = sensor_chunk(sensor, gyro, mag, 60, 73)
            prepared = filter_analysis.EvaluationWindow()
            gyro_only = filter_analysis._SelectedSensors(sensor, None, prepared)
            both = filter_analysis._SelectedSensors(sensor, sensor, prepared)
            with patch.object(sensor.gyro, "forward", wraps=sensor.gyro.forward) as forward:
                first = sensor_chunk(gyro_only, gyro, mag, 60, 73, return_hidden=False)
                second = sensor_chunk(both, gyro, mag, 60, 73, return_hidden=False)
                self.assertEqual(forward.call_count, 1)
                self.assertEqual(forward.call_args.kwargs, {"return_hidden": False, "active_start": 510})
                self.assertIs(first[0], second[0])
                self.assertIsNone(second[1])
                self.assertIsNone(second[3])
                film = sensor_chunk(both, gyro, mag, 60, 73, return_hidden=True)
                self.assertEqual(forward.call_count, 2)
            torch.testing.assert_close(second[0], reference[0], rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(second[2], reference[2], rtol=1e-12, atol=1e-12)
            for actual, old in zip(film, reference):
                torch.testing.assert_close(actual, old, rtol=1e-12, atol=1e-12)
