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
