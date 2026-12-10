"""웹 실행·묶음·원격 요청에서 기록된 시작 자세와 수치의 전달을 검사한다."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from checks.test_gracefo_import import PROFILE, TEST_FILTER_NOISE, fixed_extract
from srcs.datasets import gracefo_import as importer
from srcs.datasets.windows import to_run_input
from srcs.filters.tracking import run_mekf_window
from srcs.training.options import RECORDED_STARTS
from stage2_web.cluster import training_spec
from stage2_web.cluster.errors import ClusterError
from stage2_web.filter_analysis import EvaluationWindow, analyze_window
from stage2_web.filter_data import dataset_details
from stage2_web.filter_options import parse_filter_config
from stage2_web.stage9_jobs import _group_plan, _settings, expand_group_payload


STATE = dict(attitude_std_deg=[1., 2., 3.], bias_rad_s=[.001, -.002, .003],
             bias_std_rad_s=.004, qb_rad2_s3=4.e-8)
SOURCE = dict(kind="dataset", id="fixture", label="시험용 자료", profiles=[PROFILE], window_s=70,
              train_windows=1, validation_windows=1, test_windows=1)
GROUP = dict(gyro_cnn_scale_deg_s=[.0002] * 3, attitude_scale_deg=.2, methods=["c2", "c3", "c4", "c5", "c6", "c7"], profile=PROFILE, batch=1, threads=1,
             cache_mib=0, pretrain_updates=1, passes=1, rounds=2, warmup=1, validate_every=1)


class RecordedStartWeb(unittest.TestCase):
    def test_group_children_and_legacy_requests(self):
        source = dict(SOURCE, recorded_starts=list(RECORDED_STARTS), gracefo_measured=True)
        group = dict(GROUP, start=["direct", *RECORDED_STARTS], initial_state=STATE, rounds=1,
                     methods=["c2", "c3", "c4", "c5"])
        requests = expand_group_payload(group)
        self.assertEqual(len(requests), 3)
        self.assertEqual(len({r["request_id"] for r in requests}), 3)
        for req in requests:
            plan = _group_plan(req, source)
            for child in plan["jobs"]:
                params = child["request"]
                if req["start"] in RECORDED_STARTS:
                    self.assertEqual((params["start"], params["initial_state"]), (req["start"], STATE))
                else:
                    self.assertNotIn("initial_state", params)
                self.assertNotIn("recorded_starts", child["source"])
        plan = _group_plan(dict(GROUP, start="nominal", initial_state=STATE), source)
        self.assertEqual([c["request"]["start"] for c in plan["jobs"]], ["nominal"] * 6)
        with self.assertRaisesRegex(ValueError, "자료에는"):
            _group_plan(dict(GROUP, start="nominal", initial_state=STATE), SOURCE)
        with self.assertRaisesRegex(ValueError, "초기 상태"):
            _group_plan(dict(GROUP, start="raw60", initial_state=STATE), source)

    def test_single_and_remote_require_the_four_values(self):
        source = dict(SOURCE, recorded_starts=list(RECORDED_STARTS))
        base = dict(gyro_cnn_scale_deg_s=[.0002] * 3, attitude_scale_deg=.2, mode="raw", features=False, profile=PROFILE, start="reference_first", initial_state=STATE,
                    name="참고", batch=1, threads=1, cache_mib=0, passes=1, rounds=1, validate_every=1)
        local = _settings(base, source)
        training = {k:v for k,v in local.items() if k not in ("name", "source_kind", "source_id")}
        digest = "a" * 64
        pin = dict(kind="dataset", origin_node_id="11111111-1111-4111-8111-111111111111", origin_local_id="fixture",
                   fingerprint=digest, manifest_sha256=digest, split_sha256=digest)
        def wire(config):
            training_spec.validate("train_single", {"source":digest}, dict(name="참고", source=pin, training=config))
        wire(training)
        for field in STATE:
            partial = {k:v for k,v in STATE.items() if k != field}
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    _settings(dict(base, initial_state=partial), source)
                with self.assertRaises(ClusterError):
                    wire(dict(training, initial_state=partial))
        with self.assertRaises(ValueError):
            _settings({**base, "start":"direct"}, source)

    def test_sparse_units_in_remote_result_and_history(self):
        from stage2_web.cluster import catalog
        from stage2_web.model_evaluation import matches_recorded_start

        digest = "a" * 64
        base = dict(method=None, status="done", selected_step=None, selected_round=1, best_rms_deg=1.,
                    rounds=1, checkpoint_sha256=digest, result_asset_id=digest, error=None)
        result = dict(node_id="11111111-1111-4111-8111-111111111111", local_id="fixture",
                      assets=dict(source=digest))
        both = dict(gyro_cnn_scale_deg_s=[1., 2., 5.], attitude_scale_deg=2.)
        for scales in ({}, {"attitude_scale_deg": 2.}, {"gyro_cnn_scale_deg_s": [1., 2., 5.]}, both):
            with self.subTest(scales=scales):
                history = {**scales}
                if scales:
                    history["scale_usage"] = dict.fromkeys(scales, "사용")
                catalog._history(history, "training", "fixture")
                training_spec.validate_result("train_single", dict(result, run={**base, **history}), "succeeded",
                                              training={"mode": "frozen", **scales})
                self.assertTrue(matches_recorded_start({"options": scales}, scales))
                if scales:
                    with self.assertRaises(ClusterError):
                        training_spec.validate_result("train_single", dict(result, run={**base, **scales}),
                                                      "succeeded", training={"mode": "frozen", **scales})
                different = both if scales != both else {}
                self.assertFalse(matches_recorded_start({"options": different}, scales))
                with self.assertRaises(ClusterError):
                    training_spec.validate_result("train_single", dict(result, run={**base, **different}), "succeeded",
                                                  training={"mode": "frozen", **scales})
        with self.assertRaises(ClusterError):
            catalog._history({"scale_usage": dict.fromkeys(both, "사용")}, "training", "fixture")

    def test_compare_evaluator_and_report_with_explicit_scale(self):
        from argparse import Namespace
        import torch

        from checks.compare_options_eval import _evaluate
        from checks.compare_options_fixture import PROFILE as sensor_name, make_dataset
        from checks.compare_options_report import _reference, make_report
        from srcs.datasets.metadata import write_json
        from srcs.sensors.calibration import build_sensor
        from srcs.training.data import TrainingData, fit_norm

        torch.set_num_threads(1)
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = make_dataset(root / "dataset", duration=80)
            ds = TrainingData(dataset, sensor_name)
            identity = dict(profile=sensor_name, manifest_sha256=ds.manifest_sha256, split_sha256=ds.split_sha256)
            args = Namespace(runtime=root / "runtime", dataset=dataset, collection=None,
                             out=root / "evaluation", max_windows=1)
            both = dict(gyro_cnn_scale_deg_s=[.0002] * 3, attitude_scale_deg=.2)
            self.assertEqual(_reference("gyro_cnn_scale_deg_s=[0.0002,0.0002,0.0002],attitude_scale_deg=0.2"), both)
            for index, scales in enumerate(({}, {"attitude_scale_deg": .2}, both)):
                run = root / f"run-{index}"
                run.mkdir()
                norm = fit_norm(ds, filter_scales=scales)
                options = dict(start="direct", **scales)
                write_json(run / "config.json", dict(dataset=identity, **options))
                sensor = build_sensor(norm)
                torch.save(dict(norm=norm, options=options, sensor=sensor.state_dict()), run / "pretrain_selected.pt")
                result = _evaluate(args, run)
                self.assertEqual({k: v for k, v in result["options"].items() if k in both}, scales)
            report = make_report(args.out, {"start": "direct", "attitude_scale_deg": .2})
            self.assertFalse(report["omitted"])
            group, = report["groups"]
            self.assertEqual(len(group["conditions"]), 3)
            self.assertEqual(group["conditions"][group["reference"]]["attitude_scale_deg"], .2)
            self.assertNotIn("gyro_cnn_scale_deg_s", group["conditions"][group["reference"]])

    def test_remote_result_checks_start_and_explicit_state(self):
        digest = "a" * 64
        run = dict(method=None, status="done", selected_step=None, selected_round=1, best_rms_deg=1.,
                   rounds=1, checkpoint_sha256=digest, result_asset_id=digest, error=None,
                   start="nominal", initial_state=STATE, gyro_nominal_hz=8)
        result = dict(node_id="11111111-1111-4111-8111-111111111111", local_id="fixture",
                      assets=dict(source=digest), run=run)
        options = dict(start="nominal", initial_state=STATE)

        def check(fields, expected):
            training_spec.validate_result("train_single", dict(result, run=fields), "succeeded",
                                          training=expected, gyro_nominal_hz=8)

        check(run, options)
        for expected in (dict(options, start="reference_first"), dict(start="raw60"),
                         dict(options, initial_state=dict(STATE, qb_rad2_s3=0.))):
            with self.assertRaises(ClusterError):
                check(run, expected)
        with self.assertRaises(ClusterError):
            check({k: v for k, v in run.items() if k != "initial_state"}, None)
        with self.assertRaises(ClusterError):
            check(dict(run, start="raw60", initial_state=None), None)

    def test_cached_evaluation_matches_model_start_and_state_use(self):
        from srcs.training.options import initial_state_record
        from stage2_web.cluster.cache_validation import CacheValidationError, check_evaluation_source, evaluation_source

        digest = "b" * 64
        identity = dict(fingerprint=digest, manifest_sha256=digest, split_sha256=digest)
        config = dict(dataset=identity, training_source=identity, start="reference_first", initial_state=STATE)
        for uses_covariance in (True, False):
            model = config if uses_covariance else dict(config, sensor_nn=True)
            expected = evaluation_source(model)
            options = dict(start="reference_first", initial_state=STATE)
            record = initial_state_record("reference_first", STATE, uses_covariance=uses_covariance)
            doc = dict(identity, options=options, **record)
            check_evaluation_source(doc, expected)
            for altered in (dict(doc, options=dict(options, start="nominal")),
                            dict(doc, initial_state=dict(STATE, qb_rad2_s3=0.)),
                            dict(doc, initial_state_usage="사용 안 함")):
                with self.assertRaises(CacheValidationError):
                    check_evaluation_source(altered, expected)

    def test_workbench_uses_stored_q_and_same_mekf_propagation(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            fixed_extract(root)
            dest = root / "시험용_잡음"
            manifest = importer._write_bundle(importer._source_records(root, "GF1"), dest, "GF1", TEST_FILTER_NOISE)
            manifest.update(gyro_rate_hz=8, mag_rate_hz=1)
            folder = dest / "windows" / "0001"
            # 같은 시험 창에 서로 구별되는 공칭·기준 첫 자세를 둔다.
            path = folder / "field_reference.npz"
            with np.load(path, allow_pickle=False) as f:
                arrays = dict(f)
            arrays["q_nominal_start_wxyz"] = np.array([0., 1., 0., 0.])
            np.savez(path, **arrays)
            prepared = EvaluationWindow()
            self.assertEqual(dataset_details({"source":"fixture"}, manifest)["recorded_starts"], list(RECORDED_STARTS))
            for start in RECORDED_STARTS:
                with self.subTest(start=start):
                    params = dict(initial=start, initial_state=STATE, profile=PROFILE, method="raw_mekf")
                    config = parse_filter_config(params, 70, manifest=manifest)
                    actual = analyze_window(folder, manifest, config=config, prepared=prepared)
                    settings = actual["settings"]
                    self.assertEqual(settings["initial_state"], STATE)
                    self.assertEqual(settings["Qb"], STATE["qb_rad2_s3"])
                    self.assertEqual(settings["tracking_start_s"], 0)
                    data = to_run_input(folder, PROFILE, start=start)
                    expected = run_mekf_window(data, TEST_FILTER_NOISE, initial=start, initial_state=STATE)
                    np.testing.assert_array_equal(settings["initial_q_wxyz"], expected["initial"]["q0"])
                    np.testing.assert_array_equal(actual["series"]["q_est_wxyz"], expected["qhat_wxyz"])
                    self.assertEqual(actual["series"]["tracking_time_s"][0], data["mag_t_s"][0])
                    with self.assertRaisesRegex(ValueError, "자료에는"):
                        parse_filter_config(params, 70, manifest={"schema":"bee-profile-data-v1"})
            direct = parse_filter_config(dict(initial="direct", profile=PROFILE), 70, manifest=manifest)
            self.assertNotIn("initial_state", direct.document())
