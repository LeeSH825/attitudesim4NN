"""창 앞 자이로가 실제 센서 이력으로만 쓰이고 학습·평가가 같은 측정을 보정하는지 확인한다."""

from copy import deepcopy
import unittest

import numpy as np
import torch

from checks.test_split_timing import Windows, calibrated_sensor, window
from srcs.attitude.quaternion import qangle
from srcs.filters.sensor_nn_mekf import corrected_arrays
from srcs.filters.split_filter import SplitKalmanNet, run_split
from srcs.sensors.gyro_nn import GYRO_HISTORY_SAMPLES
from srcs.sensors.timing import HOLD, window_timing
from srcs.training.data import fit_norm, make_batch
from srcs.training.sensors import sensor_outputs


class HistoryWindows(Windows):
    window_s = 4
    sigmas = {"gyro_rad_s": .001, "mag_uT": .2}

    def __init__(self):
        self.rows = []
        rng = np.random.default_rng(410)
        for past in (512, 16):
            end = np.arange(-past + 1, 33) / 8 - .04
            data = window(end, np.arange(4) + .598)
            data["gyro_start_s"] = np.r_[end[0] - .125, end[:-1]]
            data["gyro_arrival_s"] = end + .03
            data["gyro_raw_rad_s"] = rng.normal(0., .1, (len(end), 3))
            self.rows.append(data)

    def ids(self, split):
        assert split == "TRAIN"
        return [0, 1]


class GyroHistory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    @torch.no_grad()
    def test_training_and_evaluation_use_the_same_history(self):
        ds = HistoryWindows()
        sensor = calibrated_sensor().eval()
        gain = SplitKalmanNet(30., context=True)
        inputs, labels = make_batch(ds, [0, 1], 0, ds.window_s)
        outputs = sensor_outputs(sensor, inputs)
        _, attitude = gain(gain.initial_state(inputs["qinit"]), outputs.gyro, outputs.mag, inputs["BI"],
                           outputs.hg, outputs.hm, mag_dt_s=inputs["mag_dt_s"], pieces=inputs["pieces"])
        for i, row in enumerate(ds.rows):
            with self.subTest(i=i):
                timing = window_timing(row)
                first = timing.gyro_slice_start(0, ds.window_s)
                last = timing.counts[-1]
                actual = min(first, GYRO_HISTORY_SAMPLES)
                self.assertEqual(inputs["active_start"][i], actual)
                np.testing.assert_array_equal(inputs["g"][i, :actual], row["gyro_raw_rad_s"][first-actual:first])
                corrected, _ = corrected_arrays(sensor, row["gyro_raw_rad_s"], row["mag_raw_uT"],
                                                start_s=0, timing=timing, chunk_s=1)
                np.testing.assert_allclose(outputs.gyro[i, :last-first], corrected[first:last], rtol=1e-12, atol=1e-15)
                replay = run_split(row, ds.sigmas, gain, sensor, chunk_s=1)
                self.assertLess(qangle(replay["qhat_wxyz"], attitude[i].numpy()).max(), 1e-12)
                self.assertFalse(labels["active_mask"][i, :timing.counts[0]-first].any())
                self.assertFalse(any(p.kind == HOLD and p.hold_index == -1 for g in timing.groups for p in g))
                changed = row["gyro_raw_rad_s"].copy()
                changed[timing.end <= 0.] += 1.
                alternate, _ = corrected_arrays(sensor, changed, row["mag_raw_uT"], start_s=0, timing=timing)
                self.assertGreater(np.max(abs(alternate[timing.counts[0]] - corrected[timing.counts[0]])), 0.)

    def test_measured_evaluation_uses_recorded_noise_and_observations(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from checks.test_gracefo_import import PROFILE, TEST_FILTER_NOISE, fixed_extract
        from srcs.datasets.gracefo_import import _source_records, _write_bundle
        from stage2_web.experiment_metrics import evaluate_window
        from stage2_web.filter_analysis import EvaluationWindow, filter_settings
        from stage2_web.filter_data import prepare_window
        from stage2_web.filter_internals import _verify_attitude
        from stage2_web.filter_options import parse_filter_config

        with TemporaryDirectory() as temp:
            root = Path(temp)
            fixed_extract(root)
            dest = root / "시험용 잡음"
            manifest = _write_bundle(_source_records(root, "GF1"), dest, "GF1", TEST_FILTER_NOISE)
            folder, manifest = prepare_window(dest, manifest, PROFILE, 1)
            params = dict(profile=PROFILE, method="raw_mekf", initial="raw60")
            config = parse_filter_config(params, manifest["window_s"], manifest=manifest)
            settings = filter_settings(manifest, config=config)
            self.assertEqual(settings["Q"], TEST_FILTER_NOISE["gyro_rad_s"]**2 / 8)
            self.assertEqual(settings["R"], TEST_FILTER_NOISE["mag_uT"]**2)
            metrics, series = evaluate_window(folder, manifest, params, 60, prepared=EvaluationWindow())
            self.assertEqual(metrics["common_samples"], 10)
            self.assertEqual(len(series["gyro_time_s"]), (70 + 64) * 8)
            times = series["time_s"]
            self.assertAlmostEqual(times[60], 60.598)
            q = series["q_est_wxyz"].copy()
            q[:60] = np.nan
            diff = _verify_attitude(dict(attitude_time_s=times, time_s=times[60:], q_est_wxyz=q),
                                    dict(time_s=times, q_est_wxyz=q), trusted=True)
            self.assertEqual(diff, 0.)

    def test_history_enters_batch_norm_and_stays_out_of_training_targets(self):
        ds = HistoryWindows()
        original, _ = make_batch(ds, [0, 1], 0, ds.window_s)
        norm = fit_norm(ds, gyro_dt_input="normalized")
        for row in ds.rows:
            row["gyro_raw_rad_s"][row["gyro_t_s"] <= 0.] += 1.
        self.assertEqual(norm, fit_norm(ds, gyro_dt_input="normalized"))
        self.assertEqual(norm["samples"]["gyro"], sum(np.count_nonzero(w["gyro_t_s"] > 0) for w in ds.rows))
        changed, _ = make_batch(ds, [0, 1], 0, ds.window_s)
        sensor = calibrated_sensor().train()
        alternate = deepcopy(sensor)
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(21)
            sensor_outputs(sensor, original)
            torch.manual_seed(21)
            sensor_outputs(alternate, changed)
        bn = next(m for m in sensor.gyro.cnn if isinstance(m, torch.nn.BatchNorm1d))
        other = next(m for m in alternate.gyro.cnn if isinstance(m, torch.nn.BatchNorm1d))
        self.assertFalse(torch.equal(bn.running_mean, other.running_mean))
        self.assertEqual(int(bn.num_batches_tracked), 1)

    @torch.no_grad()
    def test_bn_samples_match_physical_history_in_mixed_batch(self):
        from contextlib import ExitStack
        from torch.nn import functional as F

        ds = HistoryWindows()
        # 마지막 과거 행 하나는 유지값 출력에도 필요하므로 그 앞의 이력을 센다.
        ds.rows = []
        rng = np.random.default_rng(23)
        for past in (511, 17):
            end = np.arange(-past + 1, 33) / 8 - .04
            row = window(end, np.arange(4) + .598)
            row.update(gyro_start_s=np.r_[end[0] - .125, end[:-1]], gyro_arrival_s=end + .03,
                       gyro_raw_rad_s=rng.normal(size=(len(end), 3)))
            ds.rows.append(row)
        old = window(np.arange(1, 41) / 10, np.arange(1, 5))
        old.update(gyro_nominal_hz=10, gyro_raw_rad_s=rng.normal(size=(40, 3)))
        ds.rows.append(old)
        inputs, _ = make_batch(ds, [0, 1, 2], [0, 0, 2], 2, sensor_only=True)
        self.assertEqual(inputs["active_start"], [510, 16, 20])
        sensor = calibrated_sensor().train()
        rows = []
        for i, missing in enumerate([0, 510 - 16, 510]):
            n = inputs["g_lengths"][i]
            _, x = sensor.gyro._inputs(inputs["g"][i:i+1, :n], inputs["gyro_dt"][i:i+1, :n])
            rows.append(F.pad(x.transpose(1, 2), (missing, 0), mode="replicate"))
        # 행별로 합성곱한 뒤 모든 유효 위치를 이어 BN을 계산한 결과와 대조한다.
        expected, actual = [], []
        def capture(layer, args):
            x, mask = args
            selected = x.transpose(1, 2)[mask]
            variance, mean = torch.var_mean(selected, dim=0, correction=0)
            actual.append((mask.sum(1), variance, mean))

        with ExitStack() as hooks:
            for layer in list(sensor.gyro.cnn)[1:]:
                if isinstance(layer, torch.nn.BatchNorm1d):
                    hooks.enter_context(layer.register_forward_pre_hook(capture))
                    combined = torch.cat([r.transpose(1, 2)[0] for r in rows])
                    var, mean = torch.var_mean(combined, dim=0, correction=0)
                    expected.append((torch.tensor([r.shape[-1] for r in rows]), var, mean, layer))
                    rows = [((r - mean[:, None]) * (var + layer.eps).rsqrt()[:, None]) * layer.weight[:, None]
                            + layer.bias[:, None] for r in rows]
                elif isinstance(layer, torch.nn.Dropout):
                    # 통계 대조에서만 행별 실행과 묶음 실행의 난수 마스크 차이를 없앤다.
                    layer.p = 0.
                else:
                    rows = [layer(r) for r in rows]
            sensor_outputs(sensor, inputs)
        self.assertEqual(len(actual), 4)
        for (counts, variance, mean), (want_n, want_var, want_mean, bn) in zip(actual, expected, strict=True):
            torch.testing.assert_close(counts, want_n, rtol=0, atol=0)
            torch.testing.assert_close(mean, want_mean, atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(variance, want_var, atol=1e-12, rtol=1e-12)
            self.assertEqual(int(bn.num_batches_tracked), 1)
            total = want_n.sum().item()
            torch.testing.assert_close(bn.running_mean, bn.momentum * want_mean, atol=1e-12, rtol=1e-12)
            unbiased = want_var * total / (total - 1)
            torch.testing.assert_close(bn.running_var, 1 - bn.momentum + bn.momentum * unbiased,
                                       atol=1e-12, rtol=1e-12)
