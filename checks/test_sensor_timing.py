"""구간 평균 각속도의 각도 보존, 실시간 갱신과 파일 시각 검증."""

from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from srcs.attitude.quaternion import body, qangle, qexp, qmul
from srcs.datasets.windows import to_run_input
from srcs.filters.sensor_nn_mekf import run_sensor_nn_mekf
from srcs.filters.tracking import run_mekf_from_initial, run_mekf_window
from srcs.filters.trusted_start import initialize_trusted60
from srcs.sensors.calibration import build_sensor
from srcs.sensors.timing import HOLD, REMAINDER, pack_pieces, piece_rates, stored_window_timing, window_timing


def observations(end, mag, rates):
    q0 = qexp([.05, -.1, .08])
    reference = np.tile([20., -12., 30.], (len(mag), 1))
    q = qmul(q0, qexp(mag[:, None] * rates[0]))
    data = dict(gyro_t_s=end, mag_t_s=mag, gyro_nominal_hz=8., gyro_raw_rad_s=rates,
                mag_raw_uT=body(q, reference), B_I_uT=reference)
    return data, dict(q0=q0, b0=np.zeros(3), P0=np.eye(6) * 1e-3), q


class SensorTimingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_uniform_rotation(self):
        end = np.arange(1, 41) / 8
        rates = np.tile([0., 0., .17], (len(end), 1))
        for shift in (0., .598):
            mag = np.arange(1, 5) + shift
            data, initial, expected = observations(end, mag, rates)
            result = run_mekf_window(data, dict(gyro_rad_s=0., mag_uT=.1), initial=initial)
            self.assertLess(qangle(result["qhat_wxyz"], expected).max(), 1e-12)

    def test_jitter_conserves_every_interval_and_tail(self):
        rng = np.random.default_rng(109)
        end = np.cumsum(rng.uniform(.1215, .1285, 50))
        mag = np.arange(6) + .598
        rates = rng.normal(size=(len(end), 3))
        timing = window_timing(dict(gyro_t_s=end, mag_t_s=mag, gyro_nominal_hz=8))
        sums = np.zeros_like(rates)
        for group in [*timing.groups, timing.tail]:
            for piece in group:
                sums[piece.index] += piece.rate(rates) * piece.dt
        np.testing.assert_allclose(sums, rates * (timing.end - timing.start)[:, None], rtol=1e-12)
        duration = [sum(p.dt for p in group) for group in timing.groups]
        np.testing.assert_allclose(duration, np.diff(np.r_[0., mag]), rtol=1e-14)
        rates[:, :2] = 0
        angle = sum(p.rate(rates)[2] * p.dt for group in [*timing.groups, timing.tail] for p in group)
        self.assertAlmostEqual(angle, np.dot(rates[:, 2], timing.end - timing.start), places=13)

    def test_several_magnetic_updates_before_first_arrival(self):
        timing = window_timing(dict(gyro_t_s=[2.7, 3.], mag_t_s=[.2, 1.2, 2.2], gyro_nominal_hz=1.))
        gyro = np.array([[.2, -.1, .3], [.04, .5, -.15]])
        self.assertEqual([g[0].kind for g in timing.groups], [HOLD] * 3)
        self.assertEqual(timing.tail[0].kind, REMAINDER)
        np.testing.assert_allclose(timing.tail[0].dt * timing.tail[0].rate(gyro), 2.7 * gyro[0], rtol=1e-15)
        packed = {k: torch.from_numpy(v) for k, v in pack_pieces([timing], 0, 3).items()}
        np.testing.assert_array_equal(piece_rates(torch.from_numpy(gyro)[None, :0], packed), np.zeros((1, 3, 1, 3)))

    def test_acquisition_uses_sixtieth_magnetic_observation(self):
        end = np.arange(1, 489) / 8
        t = np.arange(61) + .598
        rates = np.tile([0., 0., .021], (len(end), 1))
        data, _, expected = observations(end, t, rates)
        field = np.column_stack((20. + np.cos(t / 10), 25 * np.sin(t / 12), 16 + np.cos(t / 8)))
        data.update(B_I_uT=field, mag_raw_uT=body(expected, field))
        sigmas = dict(gyro_rad_s=1e-5, mag_uT=.2)
        result = run_mekf_window(data, sigmas, initial="raw60", trace=True)
        np.testing.assert_array_equal(result["trace_mag_t_s"], t[60:])
        self.assertLess(qangle(result["initial"]["q60"], expected[59]), 1e-12)
        self.assertLess(qangle(result["qhat_wxyz"][60], expected[60]), 1e-12)
        gate = dict(u=np.zeros(3), s1=1., s3=1., alpha=.5, gamma=.01, t_max=20)
        trusted = initialize_trusted60(rates, data["mag_raw_uT"], field, sigmas, gate, timing=window_timing(data))
        self.assertEqual(trusted["T"], 60)
        self.assertLess(qangle(trusted["q_T"], expected[59]), 1e-12)

    def test_future_gyro_has_no_effect(self):
        rng = np.random.default_rng(54)
        end = np.cumsum(rng.uniform(.1215, .1285, 40))
        mag = np.arange(4) + .598
        data, initial, _ = observations(end, mag, rng.normal(scale=.1, size=(len(end), 3)))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(99)
            norm = dict(gmean=np.zeros(3), gstd=np.ones(3), gyro_cap_rad_s=.1,
                        mmean=np.zeros(3), mstd=np.ones(3) * 30, affine_C=np.eye(3), affine_d=np.zeros(3))
            sensor = build_sensor(norm).eval()
            with torch.no_grad():
                sensor.gyro.cnn[-1].weight.normal_(std=.1)
        n = 2
        future = data["gyro_raw_rad_s"].copy()
        future[end > mag[n - 1]] = rng.normal(size=future[end > mag[n - 1]].shape)
        past = future.copy()
        past[0] += .1
        sigmas = dict(gyro_rad_s=.00123, mag_uT=.3)
        for filter_fn, args in ((run_mekf_window, ()), (run_sensor_nn_mekf, (sensor,))):
            def run(g):
                return filter_fn({**data, "gyro_raw_rad_s": g}, sigmas, *args, initial=initial, trace=True)
            original, changed = run(data["gyro_raw_rad_s"]), run(future)
            for key, values in original["trace"].items():
                np.testing.assert_array_equal(values[:n].view(np.uint64), changed["trace"][key][:n].view(np.uint64))
            np.testing.assert_array_equal(original["qhat_wxyz"][:n].view(np.uint64), changed["qhat_wxyz"][:n].view(np.uint64))
            self.assertFalse(np.array_equal(run(past)["qhat_wxyz"][:n], original["qhat_wxyz"][:n]))

    def test_time_validation(self):
        values = dict(gyro_t_s=np.arange(1, 25) / 8, mag_t_s=np.arange(2) + .598, gyro_nominal_hz=8)
        for key, value in (("gyro_arrival_s", values["gyro_t_s"] - .001), ("gyro_start_s", values["gyro_t_s"]),
                           ("gyro_nominal_hz", None), ("gyro_nominal_hz", False), ("gyro_nominal_hz", np.inf),
                           ("mag_t_s", [0., 1.]), ("mag_t_s", [1.5, 1.4]), ("mag_t_s", [1., 2.0011]),
                           ("time_s", values["mag_t_s"] + .001)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                window_timing({**values, key: value})
        window_timing({**values, "mag_t_s": [1., 2.001]})
        with self.assertRaises(ValueError):
            window_timing(values, window_s=1.)

    def test_recorded_arrivals_are_checked_before_rounding(self):
        left = 100.
        end = left + np.arange(1, 31) / 10
        arrival = end.copy()
        raw = dict(gyro_t_s=end, gyro_arrival_s=arrival, mag_t_s=left + np.arange(1, 4))
        timing = stored_window_timing(raw, raw["mag_t_s"], left, 3)
        self.assertFalse(np.shares_memory(timing.arrival, timing.end))
        np.testing.assert_array_equal(timing.arrival, np.arange(1, 31) / 10)
        np.testing.assert_array_equal(timing.counts[1:], np.searchsorted(timing.arrival, timing.mag, side="right"))
        arrival[9] = np.nextafter(end[9], np.inf)
        delayed = stored_window_timing(raw, raw["mag_t_s"], left, 3, 10)
        self.assertFalse(delayed.legacy)
        self.assertEqual(delayed.counts[1], 9)
        self.assertEqual(delayed.arrival[9], arrival[9] - left)

    def test_v1_integer_rates_against_reference_reader(self):
        reference = Path(__file__).resolve().parents[1] / ".tmp/base-026e6cc/srcs/datasets/windows.py"
        if not reference.is_file():
            self.skipTest("026e6cc 기준 창 읽기 코드가 없습니다.")
        spec = spec_from_file_location("srcs.datasets.reference_windows", reference)
        previous = module_from_spec(spec)
        spec.loader.exec_module(previous)
        with TemporaryDirectory() as tmp:
            for rate in (7, 8, 10):
                for exported in (False, True):
                    with self.subTest(rate=rate, exported=exported):
                        dataset = Path(tmp) / f"{rate}-{exported}"
                        folder = dataset / ("copied" if exported else "windows") / "0001"
                        folder.mkdir(parents=True)
                        if exported:
                            # 독립적인 창과 무관한 상위 폴더의 목록은 읽지 않는다.
                            (dataset / "manifest.json").write_text("해당 창의 목록이 아님", encoding="utf-8")
                        else:
                            (dataset / "manifest.json").write_text('{"window_s": 2}', encoding="utf-8")
                            (folder / "receipt.json").write_text('{"start_s": 61, "end_s": 63}', encoding="utf-8")
                        left, width = 61, 2
                        end = np.arange(left * rate + 1, (left + width) * rate + 1) / rate
                        mag = left + np.arange(1, width + 1)
                        g = np.arange(len(end) * 3).reshape(-1, 3)
                        m = np.arange(len(mag) * 3).reshape(-1, 3)
                        np.savez(folder / "gyro.npz", gyro_t_s=end, gyro_raw_rad_s=g, mag_t_s=mag, mag_raw_uT=m)
                        np.savez(folder / "mag.npz", mag_t_s=mag, mag_raw_uT=m + 1)
                        np.savez(folder / "field_reference.npz", time_s=mag, B_I_uT=m + 2)
                        before = previous.to_run_input(folder, "gyro", mag_profile="mag")
                        after = to_run_input(folder, "gyro", mag_profile="mag")
                        self.assertEqual(set(after) - set(before), set() if rate == 10 else {"gyro_nominal_hz"})
                        self.assertEqual(window_timing(after).nominal_hz, rate)
                        for key, value in before.items():
                            np.testing.assert_array_equal(after[key].view(np.uint64), value.view(np.uint64))

    def test_irregular_files_require_their_dataset_manifest(self):
        with TemporaryDirectory() as tmp:
            dataset = Path(tmp)
            folder = dataset / "windows" / "0000"
            folder.mkdir(parents=True)
            end = np.arange(1, 17) / 8
            mag = np.array([.598, 1.598])
            np.savez(folder / "sensor.npz", gyro_t_s=end, mag_t_s=mag,
                     gyro_raw_rad_s=np.zeros((16, 3)), mag_raw_uT=np.zeros((2, 3)))
            np.savez(folder / "field_reference.npz", time_s=mag, B_I_uT=np.ones((2, 3)))
            with self.assertRaisesRegex(ValueError, "공칭"):
                to_run_input(folder, "sensor")
            manifest = dict(window_s=2, gyro_nominal_hz=8)
            (dataset / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            data = to_run_input(folder, "sensor")
            np.testing.assert_array_equal(data["gyro_arrival_s"], end)
            np.testing.assert_array_equal(data["mag_t_s"], mag)

    def test_boundary_roundoff_cannot_make_a_future_sample_available(self):
        left = 200.
        mag = left + np.arange(1, 3)
        original = left + np.arange(1, 21) / 10
        for direction, count, kind in ((np.inf, 9, HOLD), (-np.inf, 10, HOLD)):
            end = original.copy()
            end[9] = np.nextafter(end[9], direction)
            raw = dict(gyro_t_s=end, mag_t_s=mag)
            timing = stored_window_timing(raw, mag, left, 2, 10)
            self.assertFalse(timing.legacy)
            self.assertEqual(timing.counts[1], count)
            self.assertEqual(timing.groups[0][-1].kind, kind)
            if direction == np.inf:
                with self.assertRaisesRegex(ValueError, "도착"):
                    stored_window_timing({**raw, "gyro_arrival_s": original}, mag, left, 2, 10)
            else:
                delayed = stored_window_timing({**raw, "gyro_arrival_s": original}, mag, left, 2, 10)
                self.assertEqual(delayed.counts[1], 10)
        timing = stored_window_timing(dict(gyro_t_s=original, mag_t_s=mag), mag, left, 2)
        self.assertTrue(timing.legacy)

    def test_initial_time_does_not_imply_nominal_rate(self):
        left = 60.
        end = left + np.arange(1, 21) / 10
        rates = np.zeros((len(end), 3))
        data, initial, _ = observations(end, left + np.array([1., 2.]), rates)
        del data["gyro_nominal_hz"]
        args = dict(Q=0., R=.1, t0_s=left, **initial)
        result = run_mekf_from_initial(data, **args)
        np.testing.assert_array_equal(result["mag_t_s"], [61., 62.])
        shifted = {**data, "mag_t_s": left + np.array([.598, 1.598])}
        with self.assertRaisesRegex(ValueError, "공칭"):
            run_mekf_from_initial(shifted, **args)
        shifted["gyro_nominal_hz"] = 10
        self.assertEqual(len(run_mekf_from_initial(shifted, **args)["mag_t_s"]), 2)

    def test_stale_timing_is_revalidated(self):
        end = np.arange(1, 25) / 8
        mag = np.array([.598, 1.598])
        timing = window_timing(dict(gyro_t_s=end, mag_t_s=mag, gyro_nominal_hz=8))
        data = dict(_timing=timing, gyro_start_s=timing.start, gyro_t_s=timing.end,
                    gyro_arrival_s=timing.arrival, mag_t_s=timing.mag, gyro_nominal_hz=8)
        self.assertIs(window_timing(data), timing)
        end[0] = 99.
        self.assertEqual(timing.end[0], .125)
        for changed in (dict(gyro_arrival_s=end), dict(mag_t_s=[1., 1.5]), dict(time_s=mag + .1)):
            with self.assertRaises(ValueError):
                window_timing({**data, **changed})
        with self.assertRaises(ValueError):
            window_timing(data, window_s=.6)

    def test_absolute_and_relative_file_times(self):
        t = np.arange(1, 17) / 8
        for left in (0., 200.):
            g = dict(gyro_t_s=t + left, mag_t_s=np.array([.598, 1.598]) + left,
                     gyro_start_s=np.r_[0., t[:-1]] + left, gyro_arrival_s=t + left)
            timing = stored_window_timing(g, g["mag_t_s"], 200, 2, 8.)
            np.testing.assert_array_equal(timing.end, t)
            np.testing.assert_allclose(timing.mag, [.598, 1.598], atol=2e-14, rtol=0)


if __name__ == "__main__":
    unittest.main()
