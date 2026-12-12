"""고정 자료의 실제 시각, 묶음 정보 및 워크벤치 가중치의 주파수를 검사한다."""

from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from checks.test_gracefo_import import PROFILE, TEST_FILTER_NOISE, fixed_extract
from srcs.datasets.gracefo_import import _source_records, _write_bundle
from stage2_web import comparison_curves as curves, experiment_view
from stage2_web.filter_analysis import _sensor_nn_reason, _timing_reason
from stage2_web.filter_data import gracefo_metadata, prepare_window


class GracefoWeb(unittest.TestCase):
    def test_recorded_clocks_and_source(self):
        with TemporaryDirectory() as temporary:
            source = Path(temporary) / "source"
            fixed_extract(source)
            root = Path(temporary) / "data"
            manifest = _write_bundle(_source_records(source, "GF1"), root, "GF1", TEST_FILTER_NOISE)
            row = manifest["records"][1]
            spec = dict(collection_id="fixture", gyro_profile=PROFILE, split="VALID")
            with patch.object(experiment_view, "get_collection"), patch.object(experiment_view, "verify_member",
                    return_value=dict(scenario_id="fixture", epoch_utc=row["t0_utc"])), patch.object(
                    experiment_view, "open_dataset", return_value=nullcontext((root, manifest, {}))):
                truth = experiment_view.window_truth(None, spec, "fixture", row["id"], full=True)
                with experiment_view._window_sensor_data(None, spec, "fixture", row["id"], "gyro", with_timing=True) as data:
                    timing = data[-1]
                    np.testing.assert_array_equal(truth["time_s"], np.r_[0, timing.mag])
                    np.testing.assert_array_equal(data[3], timing.end)
                    self.assertLess(timing.end[0], 0.)
                    self.assertEqual(timing.mag[0], .598)
                    rates = np.arange(len(timing.end), dtype=float)
                    expected = [rates[(timing.end > 0) & (left < timing.arrival) & (timing.arrival <= right)].mean()
                                for left, right in zip(np.r_[0., timing.mag[:-1]], timing.mag)]
                    np.testing.assert_array_equal(curves.gyro_update_means(rates, timing, timing.mag), expected)
                    with self.assertRaisesRegex(ValueError, "관측 시각"):
                        curves.gyro_update_means(rates, timing, timing.mag + .1)
            _, prepared = prepare_window(root, manifest, PROFILE, row["id"])
            self.assertEqual(prepared["gyro_rate_hz"], 8)
            info = gracefo_metadata([manifest])["gracefo"]
            self.assertEqual(info["field_model"], "시험용 자기장")
            self.assertEqual(info["reference"], "기준(SCA1B)")
            self.assertEqual(info["profile_sigmas"][PROFILE], TEST_FILTER_NOISE)
            synthetic = dict(manifest, data_kind="합성", seed=0, realization=2, temperature_terms_status="적용",
                             source_manifest_sha256="a" * 64)
            self.assertEqual(gracefo_metadata([synthetic])["gracefo"]["realization"], 2)
            self.assertEqual(gracefo_metadata([{"schema": "bee-profile-data-v1"}]), {})

    def test_checkpoint_frequency(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "weights.pt"
            manifest = dict(schema="bee-profile-data-v2", gyro_nominal_hz=8)
            torch.save({"norm": {"gyro_nominal_hz": 8}}, path)
            self.assertEqual(_sensor_nn_reason(manifest, path), "")
            self.assertEqual(_timing_reason(manifest, path, "Split 이득"), "")
            # 같은 파일에 바로 다시 저장하면 크기와 수정 시각이 같아 앞 결과의 캐시를 읽을 수 있다.
            path = Path(temporary) / "weights_10hz.pt"
            torch.save({"norm": {}}, path)
            self.assertIn("10 Hz 자이로로 학습되어 8 Hz", _sensor_nn_reason(manifest, path))
            self.assertEqual(_sensor_nn_reason(dict(gyro_rate_hz=8, mag_rate_hz=1), path),
                             "센서 보정 NN에는 10 Hz 자이로와 1 Hz 자력계 데이터가 필요합니다.")

    def test_cursor_uses_native_sample(self):
        spec = {"conditions": [{"id": "nn", "label": "시험", "config": {}}]}
        store = SimpleNamespace(experiments=Mock())
        times = np.array([.118, .249, .382, .501])
        rates = np.ones((4, 3))
        store.experiments.gyro_trace.return_value = dict(gyro_time_s=times, rate_est_rad_s=rates)
        lines = curves.comparison_curves(store, spec, "data", 1,
            dict(view="rate", condition_id="nn", at_s=.38, snap_line="estimate"))["lines"]
        self.assertTrue(lines[0]["irregular"])
        self.assertEqual(lines[0]["times"], [.382])
