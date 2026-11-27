"""Check the rate signs, ZYX convention, clocks, and Euler singularities."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from stage2_web.gyro_euler import euler_rates_at_attitude


class EulerRateTest(unittest.TestCase):
    def test_body_update_matches_wrapped_attitude_derivative(self):
        # Include yaw and roll at the principal-angle seam.
        rotation = Rotation.from_euler("ZYX", [[180., 20., 45.], [-20., -15., 180.]], degrees=True)
        body = np.array([[0.21, 0.32, -0.17], [-0.13, 0.3, 0.42]])
        step = 1.e-6
        right = (rotation * Rotation.from_rotvec(body * step)).as_euler("ZYX")[:, ::-1]
        left = (rotation * Rotation.from_rotvec(-body * step)).as_euler("ZYX")[:, ::-1]
        diff = np.arctan2(np.sin(right - left), np.cos(right - left)) / (2. * step)
        quats = rotation.as_quat(scalar_first=True)
        for sign in (1, -1):
            _, rates = euler_rates_at_attitude([1, 2], body, [1, 2], sign * quats)
            np.testing.assert_allclose(rates, diff, atol=2e-9, rtol=0)

    def test_only_coincident_samples_and_no_extrapolation(self):
        body_times = [0.9, np.nextafter(1., 2.), 1.9, np.nextafter(3., 2.)]
        body = np.arange(12.).reshape(4, 3)
        quats = np.tile([1., 0., 0., 0.], (5, 1))
        times, rates = euler_rates_at_attitude(body_times, body, np.arange(5), quats)
        np.testing.assert_array_equal(times, [1., 3.])
        np.testing.assert_array_equal(rates, body[[1, 3]])
        for source_times, source_rates in (([], []), ([1.51], [[0, 0, 1]])):
            times, rates = euler_rates_at_attitude(source_times, source_rates, np.arange(5), quats)
            self.assertEqual(times.shape, (0,))
            self.assertEqual(rates.shape, (0, 3))

    def test_gimbal_lock_is_missing_and_other_samples_are_finite(self):
        pitch = [-90., -89.99, 89.99, 90.]
        rotation = Rotation.from_euler("Y", pitch, degrees=True)
        times = np.arange(len(pitch))
        _, rates = euler_rates_at_attitude(times, np.ones((4, 3)), times, rotation.as_quat(scalar_first=True))
        self.assertTrue(np.isnan(rates[[0, -1]]).all())
        self.assertTrue(np.isfinite(rates[1:3]).all())
