"""3b 잡음 전용 저장 경로의 배열과 압축 NPZ를 독립적으로 재현한다."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from srcs.configs import stage3
from srcs.datasets import split, write_dataset


def truth_window(left, right):
    """정수 초 경계에서 잘라도 임무 전체에서 같은 값이 되는 2c 참값을 만든다."""
    hz = stage3.GYRO_HZ
    edges = np.arange(left * hz, right * hz + 1) / hz
    t = edges[1:]
    m = np.arange(left + 1, right + 1, dtype=float)
    field = np.column_stack((m, 2 * m, -m))
    return {
        "t_gyro_edges_s": edges,
        "q_true_wxyz": np.tile([1., 0., 0., 0.], (len(edges), 1)),
        "omega_true_BI_B": np.column_stack((t / 10, -t / 7, t / 3)),
        "t_mag_s": m,
        "mag_true_B_uT": field,
        "B_I_uT": field.copy(),
        "r_I_m": np.tile([7e6, 0., 0.], (len(m), 1)),
    }


def expected_arrays(truth, profile, seed, window_id, scale):
    """센서 코드와 독립적으로 창마다 PCG64 잡음과 raw = truth + σ·z를 계산한다."""
    gyro, mag = truth["omega_true_BI_B"], truth["mag_true_B_uT"]
    entropy = [seed, profile["rng_id"], window_id]
    gyro_rng = np.random.Generator(np.random.PCG64([*entropy, stage3.GYRO_WHITE_ID]))
    mag_rng = np.random.Generator(np.random.PCG64([*entropy, stage3.MAG_WHITE_ID]))
    gyro_asd = np.deg2rad(profile["gyro_asd_deg_s_sqrt_hz"])
    gyro_sigma = gyro_asd * np.sqrt(stage3.GYRO_HZ / 2) * scale
    mag_sigma = profile["mag_output_rms_uT"] * scale
    return {
        "gyro_t_s": truth["t_gyro_edges_s"][1:],
        "gyro_raw_rad_s": gyro + gyro_rng.standard_normal(gyro.shape) * gyro_sigma,
        "mag_t_s": truth["t_mag_s"],
        "mag_raw_uT": mag + mag_rng.standard_normal(mag.shape) * mag_sigma,
    }


class NoiseOnlyDatasetTest(unittest.TestCase):
    def test_window_noise_and_compressed_bytes(self):
        profile = {"rng_id": 8, "gyro_asd_deg_s_sqrt_hz": 0.09, "mag_output_rms_uT": 0.75}
        seed = 41
        width = 2
        with TemporaryDirectory() as temp, patch.object(split, "GUARD_WINDOWS", 1):
            for scale in (0., 1.5):
                with self.subTest(noise_scale=scale):
                    root = Path(temp) / str(scale)
                    manifest = write_dataset(
                        root, truth_window, duration_s=8, receipt_s=[2.5, 6.5],
                        profiles={"profiles": {"flat": profile}}, window_s=width, seed=seed,
                        epoch_utc="2026-01-01T00:00:00Z", noise_scale=scale,
                    )
                    self.assertEqual(manifest["sensor_model"], "noise_only")
                    # 0, 2번은 GUARD다. 저장 순번 0, 1 대신 전역 창 번호 1, 3을 시드에 쓴다.
                    self.assertEqual([row["id"] for row in manifest["records"]], [1, 3])
                    for window_id in (1, 3):
                        truth = truth_window(width * window_id, width * (window_id + 1))
                        expected = expected_arrays(truth, profile, seed, window_id, scale)
                        path = root / "windows" / f"{window_id:04d}" / "flat.npz"
                        with np.load(path, allow_pickle=False) as saved:
                            self.assertEqual(saved.files, list(expected))
                            for name, array in expected.items():
                                np.testing.assert_array_equal(saved[name], array)
                        buffer = BytesIO()
                        np.savez_compressed(buffer, **expected)
                        self.assertEqual(path.read_bytes(), buffer.getvalue())
