import math
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from stage2_web.comparison_curves import MAX_POINTS, axis_error_deg, comparison_curves, curve_values


def reference_axis_error(e, t):
    """Scalar axisError(e, t) from the comparison page."""
    a = [e[0], -e[1], -e[2], -e[3]]
    w = a[0]*t[0] - a[1]*t[1] - a[2]*t[2] - a[3]*t[3]
    x = a[0]*t[1] + a[1]*t[0] + a[2]*t[3] - a[3]*t[2]
    y = a[0]*t[2] - a[1]*t[3] + a[2]*t[0] + a[3]*t[1]
    z = a[0]*t[3] + a[1]*t[2] - a[2]*t[1] + a[3]*t[0]
    return np.rad2deg([
        math.atan2(2 * (y*z - w*x), 1 - 2 * (x*x + y*y)),
        -math.asin(max(-1, min(1, 2 * (x*z + w*y)))),
        math.atan2(2 * (x*y - w*z), 1 - 2 * (y*y + z*z)),
    ])


class ComparisonCurves(unittest.TestCase):
    def test_axis_error_100_pairs(self):
        rng = np.random.default_rng(8791)
        pairs = rng.normal(size=(2, 100, 4))
        e, t = pairs / np.linalg.norm(pairs, axis=-1, keepdims=True)
        expected = [reference_axis_error(left, right) for left, right in zip(e, t)]
        np.testing.assert_allclose(axis_error_deg(e, t), expected, rtol=0, atol=1e-9)

    def test_display_reduction_and_full_resolution_cursor(self):
        times = np.arange(2 * MAX_POINTS)
        values = times ** 2
        kwargs = dict(start=0, end=times[-1])
        t, v = curve_values(times, values, sensor=True, **kwargs)
        np.testing.assert_equal(t, times.reshape(-1, 2).mean(axis=1))
        np.testing.assert_equal(v, values.reshape(-1, 2).mean(axis=1))
        t, v = curve_values(times, values, sensor=False, **kwargs)
        np.testing.assert_equal(v, np.square(t))
        self.assertEqual(curve_values(times, values, sensor=True, at=1, **kwargs), ([1], [1]))
        self.assertEqual(curve_values(times, values, sensor=True, at=1.5, **kwargs), ([], []))

    def test_calibrated_gyro_precedes_filter_rate_and_split_has_no_bias(self):
        native = np.array([0.5, 1., 1.5, 2.])
        raw = np.deg2rad(np.array([[4, 0, 0], [6, 0, 0], [12, 0, 0], [14, 0, 0]]))
        store = SimpleNamespace(experiments=Mock())
        store.experiments.gyro_trace.return_value = dict(gyro_time_s=native,
            rate_est_rad_s=np.deg2rad(np.ones((4, 3))), bias_time_s=np.empty(0), bias_est_rad_s=np.empty((0, 3)))
        spec = {"id":"exp", "conditions":[{"id":"nn", "label":"Split", "config":{}, "stage9":{"sensor_nn":True}}]}
        from srcs.sensors.timing import window_timing
        timing = window_timing({"gyro_t_s": native, "mag_t_s": native[1::2]}, 2)
        diagnostics = {"time_s":[1., 2.], "series":{"gyro_correction_deg_s":[[.5,0,0], [1.25,0,0]]}}
        with patch("stage2_web.filter_internals.experiment_internals", return_value=diagnostics), patch(
                "stage2_web.comparison_curves._window_sensor_data",
                return_value=nullcontext((None, None, None, native, raw, raw, None, timing))):
            result = comparison_curves(store, spec, "dataset", 0, {"view":"rate", "condition_id":"nn"})
            estimate, corrected = result["lines"]
            np.testing.assert_allclose(estimate["values"], [1., 1., 1., 1.])
            np.testing.assert_allclose(corrected["times"], [1., 2.])
            np.testing.assert_allclose(corrected["values"], [4.5, 11.75])
            self.assertEqual(comparison_curves(store, spec, "dataset", 0, {"view":"bias", "condition_id":"nn"})["lines"], [])
            spec["conditions"][0]["stage9"]["sensor_nn"] = False
            raw_only = comparison_curves(store, spec, "dataset", 0, {"view":"rate", "condition_id":"nn"})
            self.assertEqual([s["key"] for s in raw_only["lines"]], ["estimate"])
