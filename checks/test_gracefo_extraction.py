"""원본 파일 없이 GRACE-FO 표본 변환을 검사한다."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.gracefo.native import (
    US, channel_angles, gyro_intervals, mag_new, merge_days, nominal_start, read_table, sca_reference,
)


def limits():
    return dict(max_gyro_gap_s=.2, gyro_time_flag_bad=True, wrap_candidate_deg=1000,
                wrap_width_deg={"1": 11514.155876}, wrap_rate_tolerance_deg_s=.01, max_gyro_rate_deg_s=1)


class ExtractionTests(unittest.TestCase):
    def test_wrap(self):
        ticks = np.arange(8, dtype=np.int64) * 125000
        angles = ticks / US * .2
        angles[4:] -= limits()["wrap_width_deg"]["1"]
        imu = dict(t=ticks, gyro=np.ones(len(ticks)), flag=np.zeros(len(ticks), dtype=int), angle=angles)
        _, a, good = channel_angles(imu, 1, ticks[0], ticks[-1], ticks[3], limits())
        np.testing.assert_allclose(np.diff(a), .025, atol=3e-12)
        self.assertTrue(good.all())
        imu["angle"][4:] += 1
        with self.assertRaisesRegex(ValueError, "이어지지"):
            channel_angles(imu, 1, ticks[0], ticks[-1], ticks[3], limits())

    def test_new_mag(self):
        f = [597643, 97643, 597643, 97643, 597642]
        self.assertEqual(mag_new(f).tolist(), [False, False, True, False, True])
        fields = np.array([[1], [1], [2], [2], [3]])
        self.assertEqual(mag_new(f, fields).tolist(), [False, False, True, False, True])
        with self.assertRaisesRegex(ValueError, "위치"):
            mag_new(f, fields[::-1])
        self.assertEqual(mag_new(f[1:]).tolist(), [False, True, False, True])

    def test_midnight_owner(self):
        first = dict(t=np.array([-1, 0]), b=np.array([10, 14]), new=np.array([True, True]))
        second = dict(t=np.array([0, 1]), b=np.array([15, 18]), new=np.array([False, True]))
        merged = merge_days([first, second], [[False, True], [False, False]], "MAG1B")
        np.testing.assert_array_equal(merged["t"], [-1, 0, 1])
        np.testing.assert_array_equal(merged["b"], [10, 15, 18])
        np.testing.assert_array_equal(merged["new"], [True, False, True])

    def test_torquer_columns_follow_new_magnetic_observations(self):
        rows = []
        for i, (sec, us) in enumerate([(4, 598000), (5, 98000), (5, 598000), (6, 98000), (6, 598000)]):
            field = [i // 2, 12, 15]
            current = [10 * i + channel for channel in range(6)]
            rows.append(" ".join(map(str, [sec, us, "C", "G", *field, *current, 1, 2, 3, 4, "00000000"])))
        payload = ("# End of YAML header\n" + "\n".join(rows) + "\n").encode("ascii")
        with TemporaryDirectory() as temp:
            path = Path(temp) / "MAG1B.txt"
            path.write_bytes(payload)
            digest = hashlib.md5(payload, usedforsecurity=False).hexdigest()
            (path.parent / "checksum").write_text(f"{digest}  {path.name}\n", encoding="ascii")
            mag, _ = read_table(path, "MAG1B", "C", verify_phase=True)
        new = mag["new"]
        np.testing.assert_array_equal(mag["t"][new], [5598000, 6598000])
        np.testing.assert_array_equal(mag["b"][new], [[1, 12, 15], [2, 12, 15]])
        np.testing.assert_array_equal(mag["current"][new], [[20, 21, 22, 23, 24, 25], [40, 41, 42, 43, 44, 45]])

    def test_body_geometry_and_available(self):
        # 네 축의 마지막 필요 표본은 끝점보다 늦고 공칭 몸체 회전은 한 축에 국한하지 않는다.
        base = np.arange(-4, 14) * 125000
        axes = np.array([1, 2, 3, 4])
        ticks = base[:, None] + [-3000, -2000, -1000, 0]
        H = np.vstack((np.eye(3), np.array([1, 1, 1]) / np.sqrt(3)))
        R = Rotation.from_rotvec([.2, .3, -.1]).as_matrix()
        body = np.array([.2, -.3, .1])
        angles = ticks / US * (H @ R.T @ body)
        imu = dict(t=ticks.ravel(), angle=angles.ravel(), flag=np.zeros(ticks.size, dtype=int),
                   gyro=np.tile(axes, len(base)))
        s, e, a, rate = gyro_intervals(imu, -250000, 0, US, H, R, limits())
        np.testing.assert_array_equal(s, np.arange(-250000, US, 125000))
        np.testing.assert_array_equal(e, s + 125000)
        np.testing.assert_array_equal(a, e + 124000)
        np.testing.assert_allclose(rate, np.broadcast_to(np.deg2rad(body), rate.shape), atol=1e-15)

    def test_sca_slerp_and_interval_means(self):
        t = np.arange(-1, 3, dtype=np.int64) * US
        omega = np.array([.03, .05, -.02])
        q = Rotation.from_rotvec((t / US)[:, None] * omega).as_quat()[:, [3, 0, 1, 2]]
        q[1::2] *= -1
        begin = np.array([-125000, 0, 900000])
        end = np.array([0, 130000, 1020000])
        query = np.array([0, 598000, 1598000])
        wxyz, rot, rates = sca_reference(t, q, begin, end, query)
        np.testing.assert_allclose(rates, np.broadcast_to(omega, rates.shape), atol=1e-15)
        np.testing.assert_allclose(rot.as_rotvec(), query[:, None] / US * omega, atol=1e-15)
        self.assertTrue(np.all(np.sum(wxyz[1:] * wxyz[:-1], axis=1) > 0))

    def test_sca_sign_across_half_turn(self):
        t = np.arange(8, dtype=np.int64) * US
        rotations = Rotation.from_euler("z", np.arange(8) * 65, degrees=True)
        q = rotations.as_quat(canonical=True)[:, [3, 0, 1, 2]]
        q[1::2] *= -1
        query = np.arange(0, t[-1] + 1, US//2)
        wxyz, _, _ = sca_reference(t, q, t[:-1], t[1:], query)
        self.assertTrue(np.all(np.sum(wxyz[1:] * wxyz[:-1], axis=1) > 0))
        q[0] = 0
        with self.assertRaisesRegex(ValueError, "자세 기준"):
            sca_reference(t, q, t[:-1], t[1:], query)

    def test_nominal_axes(self):
        r = np.array([0., 0., -6500000.])
        q = nominal_start(r, r + [130000., 0., 100.])
        basis = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
        x = np.array([130000., 0., 100.])
        np.testing.assert_allclose(basis[:, 0], x/np.linalg.norm(x), atol=1e-15)
        np.testing.assert_allclose(basis[:, 1], [0, 1, 0], atol=1e-15)
        self.assertGreater(basis[2, 2], .999)


if __name__ == "__main__":
    unittest.main()
