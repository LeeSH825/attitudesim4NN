"""실행하지 않고 저장한 VALID 창별 수치와 원본 지문으로 짝 비교를 확인한다."""

from contextlib import ExitStack, contextmanager, nullcontext
import csv
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from srcs.datasets.metadata import sha256_file
from stage2_web import gracefo_pairs as pairs


@contextmanager
def saved_results(directory, store=None):
    """자세 필터나 창 NPZ를 열지 않고 실제 API에서 읽을 두 실험의 결과를 만든다."""
    datasets, specs, results, collections = {}, {}, {}, {}
    for key, kind, profile in (("m", "실측", "원본 센서"), ("s", "합성", "재생 센서")):
        root = Path(directory) / key
        root.mkdir()
        (root / "manifest.json").write_text(kind, encoding="utf-8")
        digest = sha256_file(root / "manifest.json")
        names = [dict(id=i, split="TEST", window_name=f"공통 창 {i}", t0_gps=1000*i,
                      truth_sha256=str(i), field_sha256=str(i)) for i in range(1, 48)]
        names.append(dict(id=48, split="VAL"))
        manifest = dict(schema="bee-profile-data-v2", window_s=70, name=f"GF1 {kind}" + (" 실현 1" if key == "s" else ""),
                        window_list_sha256="공통", satellite="GF1", data_kind=kind, records=names,
                        profile_sigmas={profile: dict(gyro_rad_s=.001, mag_uT=.04)})
        if key == "s":
            manifest["source_manifest_sha256"] = collections["m"]["members"][0]["manifest_sha256"]
        datasets[key] = (root, manifest, {})
        member = dict(id=key, split="TEST", windows=[dict(id=i, source_split="TEST") for i in range(1, 48)],
                      manifest_sha256=digest)
        collections[key] = {"members": [member]}
        config = dict(initial="direct", baseline="mekf", gyro_profile=profile, mag_profile=profile)
        specs[key] = dict(id=key, name="고정 결과", split="TEST", collection_id=key, gyro_profile=profile,
                          mag_profile=profile, conditions=[dict(id="raw", label="원시 MEKF", config=config)])
        results[key] = [dict(dataset_id=key, condition_id="raw", window_id=i, split="TEST",
                             status="done", manifest_sha256=digest, checkpoint_sha256={}, common_start_s=0,
                             metrics=dict(window_rmse_deg=i * (1 if key == "s" else 2)))
                        for i in range(1, 48)]
    manager = store.experiments if store is not None else SimpleNamespace()
    store = store or SimpleNamespace(experiments=manager)
    with ExitStack() as mocks:
        mocks.enter_context(patch.object(manager, "list", return_value=list(specs.values()), create=True))
        mocks.enter_context(patch.object(manager, "get", side_effect=specs.__getitem__, create=True))
        mocks.enter_context(patch.object(manager, "rows", side_effect=lambda ident, **_: results[ident], create=True))
        mocks.enter_context(patch.object(pairs, "get_collection", side_effect=lambda _, k: collections[k]))
        mocks.enter_context(patch.object(pairs, "open_dataset", side_effect=lambda _, k: nullcontext(datasets[k])))
        yield store, datasets, specs, results, collections


class GracefoPairs(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.store, self.datasets, self.specs, self.results, self.collections = self.enterContext(saved_results(directory))
        choices = pairs.pair_choices(self.store)["choices"]
        self.params = dict(measured=choices[0]["id"], synthetic=choices[1]["id"], metric="window_rmse_deg")

    def compare(self):
        return pairs.compare_pairs(self.store, self.params)

    def test_values_names_ci_csv_and_original_split(self):
        self.results["s"].reverse()
        with patch.object(np, "load", side_effect=AssertionError("창 파일 접근")):
            result = self.compare()
        self.assertEqual([row["window_id"] for row in result["rows"]], list(range(1, 48)))
        self.assertEqual(result["rows"][-1], dict(window_id=47, name="공통 창 47", measured=94, synthetic=47, difference=47))
        self.assertEqual(result["mean"], dict(measured=48, synthetic=24, difference=24))
        self.assertEqual(result["median"], result["mean"])
        self.assertEqual(result["ci95"], pairs._interval(np.arange(1, 48)))
        stream = StringIO()
        pairs.write_pairs_csv(stream, result)
        lines = list(csv.reader(StringIO(stream.getvalue())))
        self.assertEqual(len(lines), 50)
        self.assertEqual(lines[47][:3], ["47", "공통 창 47", "창 전체 자세 오차 RMS"])
        self.assertIn("기존 값", pairs.pair_choices(self.store)["choices"][0]["label"])

    def test_scope_and_conditions(self):
        right = self.datasets["s"][1]
        config = self.specs["s"]["conditions"][0]["config"]
        for mapping, key, value, message in (
            (right, "source_manifest_sha256", "다른 원본", "원본 실측"),
            (right, "satellite", "GF2", "같은 위성"),
            (config, "initial", "raw60", "초기 상태"),
            (config, "mag_sigma_uT", .2, "필터 잡음"),
            (config, "attitude_scale_deg", .2, "CNN 크기"),
            (config, "gyro_cnn_scale_deg_s", [.1, .1, .1], "CNN 크기"),
            (self.results["s"][0], "checkpoint_sha256", {"a": "다른 모델"}, "가중치"),
        ):
            with self.subTest(key=key), patch.dict(mapping, {key: value}), self.assertRaisesRegex(ValueError, message):
                self.compare()
        with patch.dict(config, dict(gyro_sigma_rad_s=.001, mag_sigma_uT=.04)):
            self.assertEqual(len(self.compare()["rows"]), 47)
        alternate = dict(initial="direct", method="raw_mekf", profile=config["gyro_profile"])
        with patch.dict(config, alternate, clear=True):
            self.assertEqual(len(self.compare()["rows"]), 47)

    def test_incomplete_window_sets_rejected(self):
        self.results["s"].pop()
        with self.assertRaisesRegex(ValueError, "완료된 결과"):
            self.compare()
        self.collections["s"]["members"][0]["windows"].pop()
        with self.assertRaisesRegex(ValueError, "번호 집합"):
            self.compare()

    def test_legacy_collection_with_locked_window_rejected(self):
        self.collections["s"]["members"][0]["windows"].append(dict(id=48, source_split="VAL"))
        with patch.object(np, "load", side_effect=AssertionError("창 파일 접근")):
            self.assertEqual(len(pairs.pair_choices(self.store)["choices"]), 1)
            with self.assertRaisesRegex(ValueError, "분할"):
                self.compare()

    def test_v2_reference_series_preserve_clocks(self):
        from checks.test_gracefo_import import fixed_extract, TEST_FILTER_NOISE, PROFILE
        from srcs.datasets.gracefo_import import _source_records, _write_bundle
        from stage2_web import experiment_view as view

        tmp = Path(self.enterContext(TemporaryDirectory()))
        source, root = tmp / "고정", tmp / "실측"
        fixed_extract(source)
        manifest = _write_bundle(_source_records(source, "GF1"), root, "GF1", TEST_FILTER_NOISE)
        member = dict(id="실측", split="VALID", manifest_sha256=sha256_file(root / "manifest.json"),
                      scenario_id="시험", epoch_utc="2019-01-01", windows=[dict(id=2, source_split="VAL")])
        spec = dict(collection_id="시험", split="VALID", gyro_profile=PROFILE, mag_profile=PROFILE)
        with (patch.object(view, "get_collection", return_value={"members": [member]}),
              patch.object(view, "open_dataset", side_effect=lambda *_: nullcontext((root, manifest, {})))):
            attitude = view.window_truth(None, spec, "실측", 2, full=True)
            gyro = view.window_gyro_reference(None, spec, "실측", 2)
            mag = view.window_mag_reference(None, spec, "실측", 2)
        np.testing.assert_array_equal(attitude["time_s"], np.r_[0., np.arange(70) + .598])
        np.testing.assert_array_equal(gyro["gyro_time_s"], np.arange(-511, 561) / 8)
        np.testing.assert_array_equal(mag["mag_time_s"], np.arange(70) + .598)

    def test_old_grid_replay_implementation(self):
        from srcs.datasets.collection_split import fingerprint
        from stage2_web import experiments

        with patch.object(experiments, "fingerprint", wraps=fingerprint) as hash_data:
            previous = experiments._implementation_hash(previous_grid=True)
        versions, files = hash_data.call_args.args[0]
        # 8449663의 _implementation_hash에 들어간 소스 지문 사전 전체.
        self.assertEqual(fingerprint(files), "4621e42f1eb9a06b4181ce89f91e7eeaa1ff0322f17459d27b2fb576dc700708")
        self.assertEqual(previous, fingerprint([versions, files]))
        self.assertNotEqual(previous, experiments._implementation_hash())
        with patch.object(experiments, "fingerprint", wraps=fingerprint) as hash_data:
            explicit = experiments._implementation_hash(non_gracefo=True)
        versions, files = hash_data.call_args.args[0]
        # bd3073c에서 모델 단위를 명시한 기존 자료 요청의 전체 소스 지문.
        self.assertEqual(fingerprint(files), "d268fd32d4354d7c96b06210b4f6eecdaa468471c0db27edbc61f96d37532956")
        self.assertEqual(explicit, fingerprint([versions, files]))
        # 시각 배열을 쓰는 창에는 실제 간격으로 계산한 새 구현 지문을 적용한다.
        self.assertFalse(experiments._sampled_generation(dict(schema="bee-profile-data-v1")))
        self.assertTrue(experiments._sampled_generation(dict(schema="bee-profile-data-v1", gyro_nominal_hz=8)))
        self.assertNotIn(experiments._implementation_hash(variable_sampling=True), (previous, explicit))

    def test_v2_reference_clock_matches_saved_observation(self):
        from stage2_web import experiment_metrics as metrics
        from types import SimpleNamespace
        times = np.arange(4.) + .598
        series = dict(time_s=times, attitude_error_deg=np.arange(4.))
        prepared = SimpleNamespace(inputs=lambda *_: {"mag_t_s": times.copy()})
        config = SimpleNamespace(tracking_start_s=0, initial="direct")
        with (patch.object(metrics, "parse_filter_config", return_value=config),
              patch.object(metrics, "analyze_window", return_value=series)):
            manifest = dict(window_s=4, schema="bee-profile-data-v2")
            result, _ = metrics.evaluate_window(None, manifest, {}, 0, prepared=prepared)
            self.assertEqual(result["common_samples"], 4)
            with patch.dict(series, time_s=np.arange(1., 5.)), self.assertRaisesRegex(ValueError, "관측 시각"):
                metrics.evaluate_window(None, manifest, {}, 0, prepared=prepared)
