"""실측과 같은 시각에서 창별 재생의 잡음·응답·온도 선택을 검증한다."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import unittest

import numpy as np

from srcs.configs import stage3
from srcs.sensors.common import make_rng
from srcs.sensors.gracefo_replay import _stationary_bias, replay_window, temperature_terms_status
from srcs.sensors.profiles import load_sensor_config


def quiet_profile():
    profile = load_sensor_config()["profiles"]["BNO086_RAW_REFERENCE"]
    for sensor in (profile["gyro"], profile["mag"]):
        for key, value in sensor.items():
            if isinstance(value, list):
                sensor[key] = [0., 0., 0.]
        sensor["use_temperature"] = False
    profile["gyro"]["noise_asd_deg_s_sqrt_hz"] = 0.
    profile["mag"]["noise_rms_uT"] = 0.
    return profile


def sample_window(durations, mag_time):
    end = -.5 + np.cumsum(durations)
    start = np.r_[-.5, end[:-1]]
    timing = dict(gyro_start_s=start, gyro_t_s=end, gyro_arrival_s=end.copy(), mag_t_s=mag_time)
    truth = dict(gyro_true_rad_s=np.zeros((len(end), 3)), mag_true_B_uT=np.zeros((len(mag_time), 3)))
    field = dict(mag_torquer_current_mA=np.zeros((len(mag_time), 6)))
    return timing, truth, field


def generate(profile, inputs, *, seed=9, realization=3, window=12, disable=False):
    return replay_window(profile, *inputs, seed=seed, realization=realization, window_id=window,
                         no_temperature_terms=disable)


class GracefoReplay(unittest.TestCase):
    def test_same_window_independent_of_order_parallelism_and_other_streams(self):
        profile = quiet_profile()
        profile["gyro"].update(noise_asd_deg_s_sqrt_hz=.02, slow_bias_sd_deg_s=[.01, .03, .05])
        profile["mag"].update(noise_rms_uT=.5, slow_bias_sd_uT=[.2, .8, .4])
        inputs = sample_window(np.tile([.12, .13], 30), .598 + np.arange(7))
        result = generate(profile, inputs)
        with ThreadPoolExecutor(max_workers=2) as pool:
            windows = list(pool.map(lambda i: generate(profile, inputs, window=i), (16, 12, 14)))
        for key in result:
            np.testing.assert_array_equal(result[key], windows[1][key])
            for different in (windows[0], generate(profile, inputs, seed=10),
                              generate(profile, inputs, realization=4),
                              generate(dict(profile, rng_id=profile["rng_id"] + 1), inputs)):
                self.assertFalse(np.array_equal(result[key], different[key]))
        profile["gyro"]["slow_bias_sd_deg_s"] = [0., 0., 0.]
        np.testing.assert_array_equal(result["mag_raw_uT"], generate(profile, inputs)["mag_raw_uT"])

    def test_white_gyro_variance_tracks_each_interval_duration(self):
        profile = quiet_profile()
        asd = .13
        profile["gyro"]["noise_asd_deg_s_sqrt_hz"] = asd
        durations = np.tile([.0625, .1875], 60000)
        inputs = sample_window(durations, .598 + np.arange(14999))
        rates = generate(profile, inputs)["gyro_raw_rad_s"]
        for dt in np.unique(durations):
            sigma = np.deg2rad(asd) * np.sqrt(1 / (2 * dt))
            np.testing.assert_allclose(rates[durations == dt].std(axis=0), sigma, rtol=.015)
        expected = make_rng(9, profile["rng_id"], 12, 3, stage3.GYRO_WHITE_ID).standard_normal(rates.shape)
        expected *= (np.deg2rad(asd) * np.sqrt(1 / (2 * durations)))[:, None]
        np.testing.assert_array_equal(rates, expected)

    def test_initial_bias_and_actual_gyro_and_mag_time_differences(self):
        profile = quiet_profile()
        profile["gyro"].update(slow_bias_sd_deg_s=[.3, .2, .1], slow_bias_tau_s=.7)
        profile["mag"].update(slow_bias_sd_uT=[.4, .8, .2], slow_bias_tau_s=1.2)
        mag_time = .598 + np.arange(7) + np.tile([0., .0005], 4)[:7]
        inputs = sample_window(np.tile([.12, .13], 30), mag_time)
        result = generate(profile, inputs)
        for key, times, sd, tau, channel in (
                ("gyro_raw_rad_s", inputs[0]["gyro_t_s"], np.deg2rad([.3, .2, .1]), .7, stage3.GYRO_BIAS_ID),
                ("mag_raw_uT", mag_time, np.array([.4, .8, .2]), 1.2, stage3.MAG_BIAS_ID)):
            with self.subTest(key=key):
                rng = make_rng(9, profile["rng_id"], 12, 3, channel)
                expected = [sd * rng.standard_normal(3)]
                for step in np.diff(times):
                    phi = np.exp(-step / tau)
                    expected.append(phi * expected[-1] + sd * np.sqrt(1 - phi**2) * rng.standard_normal(3))
                np.testing.assert_allclose(result[key], expected, rtol=1e-13, atol=1e-15)

    def test_stationary_variance_and_lag_correlation(self):
        durations = np.tile([.125, .75], 40000)
        times = np.r_[0., np.cumsum(durations)]
        sd, tau = np.array([.6, 1., .2]), .58
        bias = _stationary_bias(times, sd, tau, make_rng(91))
        np.testing.assert_allclose(bias.var(axis=0), sd**2, rtol=.035)
        for dt in np.unique(durations):
            prev, curr = bias[:-1][durations == dt], bias[1:][durations == dt]
            phi = (prev * curr).sum(axis=0) / (prev**2).sum(axis=0)
            np.testing.assert_allclose(phi, np.exp(-dt / tau), atol=.016, rtol=0.)

    def test_temperature_choice_zeroes_only_thermal_and_platform_terms(self):
        base = quiet_profile()
        base["mag"]["nonlinear_a2_uT_at_50uT"] = [.6, -.4, .9]
        inputs = sample_window(np.ones(24) / 8, np.array([.598, 1.598]))
        inputs[1]["mag_true_B_uT"][:] = [25., -50., 10.]
        for disabled in (False, True):
            self.assertEqual(temperature_terms_status(base, no_temperature_terms=disabled), "해당 항 없음")
        clean = generate(base, inputs)
        field = inputs[1]["mag_true_B_uT"]
        np.testing.assert_allclose(clean["mag_raw_uT"], field + [.6, -.4, .9] * (field / 50.)**2)
        for kind, factor in (("gyro", "ks_percent_per_C"), ("mag", "kb_uT_per_C"),
                             ("mag", "platform_sunlit_uT"), ("mag", "platform_heater_uT")):
            profile = deepcopy(base)
            profile[kind][factor] = [0., .1, -.2]
            thermal = factor in ("ks_percent_per_C", "kb_uT_per_C")
            if thermal:
                self.assertEqual(temperature_terms_status(profile, no_temperature_terms=False), "해당 항 없음")
                profile[kind]["use_temperature"] = True
            with self.subTest(kind=kind, factor=factor):
                with self.assertRaisesRegex(ValueError, "기준 온도"):
                    generate(profile, inputs)
                self.assertEqual(temperature_terms_status(profile, no_temperature_terms=True), "적용")
                muted = generate(profile, inputs, disable=True)
                for key in clean:
                    np.testing.assert_array_equal(muted[key], clean[key])

    def test_recorded_current_is_applied_on_corresponding_magnetometer_rows(self):
        profile = quiet_profile()
        coefficient = np.arange(18.).reshape(3, 6) / 3.
        profile["mag"]["torquer_C_uT_per_mA"] = coefficient.tolist()
        inputs = sample_window(np.ones(24) / 8, np.array([.598, 1.598]))
        currents = np.arange(12.).reshape(2, 6) - 5.
        inputs[2]["mag_torquer_current_mA"] = currents
        result = generate(profile, inputs)
        np.testing.assert_allclose(result["mag_raw_uT"], currents @ coefficient.T)


if __name__ == "__main__":
    unittest.main()
