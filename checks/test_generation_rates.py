"""생성 주파수, 창 경계, 실제 표본 시각에 대응하는 응답과 교란을 검사한다."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

import numpy as np

from srcs.configs.truth import SamplingRates, resolve_truth_config
from srcs.datasets import write_dataset
from srcs.datasets.metadata import sha256_file
from srcs.datasets.windows import to_run_input
from srcs.disturbances.dataset import write_dataset as write_disturbed
from srcs.sensors.processes import temperature_series
from srcs.sensors.timing import window_timing


def truth(left, right, hz):
    edges = np.arange(left * hz.gyro, right * hz.gyro + 1) / hz.gyro
    t = np.arange(left * hz.mag + 1, right * hz.mag + 1) / hz.mag
    field = np.column_stack((t, 2 * t, 3 * t))
    q = np.column_stack((np.cos(edges), np.sin(edges), np.zeros((len(edges), 2))))
    return dict(t_gyro_edges_s=edges, q_true_wxyz=q, omega_true_BI_B=np.zeros((len(edges) - 1, 3)),
                t_mag_s=t, mag_true_B_uT=field, B_I_uT=field, r_I_m=np.ones_like(field))


class GenerationRates(unittest.TestCase):
    def test_missing_fraction_negative_and_nonmultiple(self):
        for gyro, mag in ((None, 1), (10, None), (.5, 1), (1, 0), (False, 1), (20, 1.5), (5, 2)):
            with self.subTest(gyro=gyro, mag=mag), self.assertRaisesRegex(ValueError, "정수"):
                resolve_truth_config({"truth": {"gyro_rate_hz": gyro, "mag_rate_hz": mag}})
        self.assertEqual(resolve_truth_config({"truth": {"gyro_rate_hz": 3, "mag_rate_hz": 3}})["mag_rate_hz"], 3)

    def test_timestamped_windows_across_chunks(self):
        with TemporaryDirectory() as temp:
            for rates in (SamplingRates(10, 1), SamplingRates(8, 1), SamplingRates(20, 2), SamplingRates(9, 3)):
                with self.subTest(rates=rates):
                    root = Path(temp) / str(rates.gyro)
                    chunks = [truth(0, 1, rates), truth(1, 3, rates), truth(3, 4, rates)]
                    profile = {"rng_id": 3, "gyro_asd_deg_s_sqrt_hz": 0.09, "mag_output_rms_uT": .5}
                    manifest = write_dataset(root, chunks, 4, window_s=2, window_policy="scenario_group",
                                             profiles={"profiles": {"p": profile}}, epoch_utc="2026-01-01T00:00:00Z")
                    protocol = json.loads((root / "protocol.json").read_bytes())
                    self.assertEqual((protocol["gyro_rate_hz"], protocol["mag_rate_hz"]), rates)
                    self.assertEqual(manifest["protocol_sha256"], sha256_file(root / "protocol.json"))
                    self.assertEqual(manifest["profile_sigmas"]["p"]["gyro_rad_s"],
                                     np.deg2rad(.09) * np.sqrt(rates.gyro / 2))
                    folder = root / "windows" / "0001"
                    with np.load(folder / "truth.npz") as f:
                        expected = truth(2, 4, rates)["q_true_wxyz"][::rates.gyro // rates.mag]
                        np.testing.assert_array_equal(f["q_true_wxyz"], expected)
                    with np.load(folder / "p.npz") as f:
                        if rates == (10, 1):
                            self.assertNotIn("gyro_start_s", f.files)
                            self.assertEqual(f["mag_t_s"][0], 3.)
                        else:
                            np.testing.assert_array_equal(f["gyro_t_s"], f["gyro_arrival_s"])
                            np.testing.assert_array_equal(f["gyro_start_s"][1:], f["gyro_t_s"][:-1])
                            self.assertEqual(f["gyro_start_s"][0], 0.)
                    timing = window_timing(to_run_input(folder, "p"))
                    self.assertEqual(timing.legacy, rates == (10, 1))
                    self.assertEqual(len(timing.mag), 2 * rates.mag)
                    self.assertEqual(timing.mag[-1], 2.)
                    self.assertEqual(timing.nominal_hz, rates.gyro)

    def test_fractional_temperature_matches_thermal_solution(self):
        cfg = dict(sunlit_C=35., eclipse_C=5., tau_s=4.)
        gyro, mag = temperature_series(np.array([True, False]), cfg, previous=10., gyro_hz=8, mag_hz=2)
        np.testing.assert_allclose(gyro, 35 - 25 * np.exp(-((np.arange(8) + .5) / 8) / 4), atol=1e-14)
        np.testing.assert_allclose(mag, 35 - 25 * np.exp(-np.array([.5, 1.]) / 4), atol=1e-14)

    def test_fractional_spike_in_second_window(self):
        rates = SamplingRates(20, 2)
        event = dict(kind="spike", sensor="mag", profile="p", axis="x", unit="uT",
                     time_s=2.49, length_samples=2, magnitude=3.)
        with TemporaryDirectory() as temp:
            root = Path(temp) / "dataset"
            write_disturbed(root, truth(0, 4, rates), 4, window_s=2, window_policy="scenario_group",
                            profiles={"profiles": {"p": dict(rng_id=3, gyro_asd_deg_s_sqrt_hz=0., mag_output_rms_uT=0.)}},
                            epoch_utc="2026-01-01T00:00:00Z",
                            disturbances=dict(version=1, init_window="allow", manual=[event]))
            report = json.loads((root / "disturbances.json").read_bytes())["disturbances"][0]
            self.assertEqual(report["applied_intervals"], [dict(start_s=2.5, end_s=3.)])
            self.assertEqual(report["samples"], {"p": 2})
            with np.load(root / "windows/0001/disturbance_p.npz") as f:
                np.testing.assert_array_equal(f["mag_disturbance_ids"][:, 0], [1, 1, 0, 0])
