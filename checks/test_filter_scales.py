"""모델 단위의 기록과 기존 단위의 재생을 작은 TRAIN 자료에서 확인한다."""

import inspect
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from checks.compare_default_training import compare_values
from checks.compare_options_fixture import PROFILE, _dataset, make_dataset
from srcs.filters.split_gain import build_gain
from srcs.sensors.calibration import build_sensor
from srcs.training.data import TrainingData, fit_norm
from srcs.training.options import (checkpoint_options, resolve_options, scale_description, scale_values,
                                   validate_feature_options)
from srcs.training.runner import _config, _saved_options, pretrain, resume_training, train
from stage2_web.stage9_jobs import _group_plan, _settings, expand_group_payload, fingerprint


LEGACY_SCALES = dict(gyro_cnn_scale_deg_s=[1., 2., 5.], attitude_scale_deg=2.)
SMALL_SCALES = dict(gyro_cnn_scale_deg_s=[.0002, .0003, .0004], attitude_scale_deg=.2)
SOURCE = dict(kind="dataset", id="test", label="시험", profiles=["profile"], train_windows=2,
              validation_windows=2, window_s=80, test_windows=1)
GROUP = dict(profile="profile", batch=2, threads=1, cache_mib=0, pretrain_updates=1, passes=1, rounds=1,
             validate_every=1, methods=["c2", "c3", "c4"], request_id="1" * 32, start="raw60")


def _capture_saved_model(checkpoint, output, create):
    import numpy as np
    import torch
    from srcs.filters.split_filter import run_split
    from srcs.filters.split_gain import build_gain, load_gain
    from srcs.sensors.calibration import build_sensor, load_sensor

    torch.set_num_threads(1)
    torch.manual_seed(51)
    if create:
        norm = dict(gmean=[0.] * 3, gstd=[1.] * 3, mmean=[0.] * 3, mstd=[10.] * 3,
                    affine_C=np.eye(3).tolist(), affine_d=[0.] * 3,
                    gyro_cap_rad_s=.02, fieldscale=24., alpha=.6)
        sensor = build_sensor(norm)
        gain = build_gain(norm, context=True)
        with torch.no_grad():
            sensor.gyro.cnn[-1].bias.copy_(torch.tensor([.3, -.2, .4]))
            for layer in (gain.split.project_m, gain.split.project_g, gain.split.l2[-1], gain.split.l4[-1]):
                layer.weight.normal_(std=.01)
        torch.save(dict(norm=norm, gain=gain.state_dict(), sensor=sensor.state_dict()), checkpoint)
    sensor = load_sensor(checkpoint)
    gain = load_gain(checkpoint)
    rng = np.random.default_rng(13)
    data = dict(gyro_t_s=np.arange(1, 31) / 10, mag_t_s=np.arange(1., 4.),
                gyro_raw_rad_s=rng.normal(size=(30, 3)) * .01, mag_raw_uT=rng.normal(size=(3, 3)) + 12.,
                B_I_uT=rng.normal(size=(3, 3)) + 12.)
    with torch.no_grad():
        result = run_split(data, {"gyro_rad_s": .001, "mag_uT": .02}, gain, sensor,
                           initial="direct", trace=True)
    assert np.any(result["gyro_used_rad_s"] != data["gyro_raw_rad_s"])
    assert np.any(result["qhat_wxyz"][:, 1:])
    saved = {key: torch.as_tensor(result[key]) for key in ("qhat_wxyz", "gyro_used_rad_s", "mag_used_uT")}
    saved["trace"] = {key: torch.as_tensor(value) for key, value in result["trace"].items()}
    torch.save(saved, output)


class FilterScales(unittest.TestCase):
    def test_pretraining_reuse_and_resume_keep_only_requested_scales(self):
        def check_record(record, requested):
            self.assertEqual({k: record[k] for k in LEGACY_SCALES if k in record}, requested)

        def check_model(path, requested):
            snapshot = torch.load(path, map_location="cpu", weights_only=True)
            check_record(snapshot["norm"], requested)
            check_record(snapshot.get("options", {}), requested)
            config = json.loads((path.parent / "config.json").read_bytes())
            for record in [config] + ([snapshot["config"]] if "config" in snapshot else []):
                check_record(record, requested)
                if requested:
                    self.assertEqual(set(record["scale_usage"]), set(requested))
                else:
                    self.assertNotIn("scale_usage", record)
            checkpoint_options(snapshot, config=config)

        with TemporaryDirectory(dir=os.environ["TEMP"]) as temporary:
            root = Path(temporary)
            _dataset(root / "data", 80, ["TRAIN", "VAL", "TEST"], rotating=True)
            ds = TrainingData(root / "data", PROFILE)
            gyro = {"gyro_cnn_scale_deg_s": LEGACY_SCALES["gyro_cnn_scale_deg_s"]}
            sensor = pretrain(ds, root / "sensor", pretrain_updates=0, batch=1, threads=1, options=gyro)
            check_model(sensor, gyro)
            for name, requested in (("implicit", {}), ("explicit", {"attitude_scale_deg": .2})):
                with self.subTest(name=name):
                    out = root / name
                    train(ds, out, sensor_nn=True, pretrained=sensor, rounds=1, validate_every=1,
                          batch=1, threads=1, options=requested)
                    check_model(out / "best.pt", requested)
                    check_model(out / "resume.pt", requested)
                    resume_training(ds, out)
                    check_model(out / "best.pt", requested)
                    check_model(out / "resume.pt", requested)

    def test_inference_from_the_same_legacy_checkpoint(self):
        project = Path(__file__).resolve().parents[1]
        baseline = project / ".tmp" / "base-026e6cc"
        try:
            (baseline / "srcs/filters/split_gain.py").stat()
        except OSError as exc:
            self.skipTest(f"기준 사본을 읽을 수 없습니다. {exc}")
        command = ("import sys\n" + inspect.getsource(_capture_saved_model)
                   + "\n_capture_saved_model(sys.argv[1], sys.argv[2], sys.argv[3] == 'create')")
        with TemporaryDirectory(dir=os.environ["TEMP"]) as tmp:
            folder = Path(tmp)
            checkpoint = folder / "legacy.pt"
            for root, label in ((baseline, "create"), (project, "restore")):
                subprocess.run([sys.executable, "-B", "-c", command, str(checkpoint), str(folder / label), label],
                               cwd=root, check=True, timeout=75, env={**os.environ, "PYTHONPATH": ""})
            before, after = (torch.load(folder / label, weights_only=True) for label in ("create", "restore"))
            compare_values(before, after, "같은 이전 체크포인트 추론")

    def test_sparse_requests_and_archived_fingerprints(self):
        self.assertTrue(LEGACY_SCALES.keys().isdisjoint(resolve_options()))
        self.assertEqual(scale_values({}), LEGACY_SCALES)
        self.assertIn("기존 값", scale_description({}, uses_cnn=True, uses_gain=True))
        plan = _group_plan(GROUP, SOURCE)
        self.assertEqual(plan["request_sha256"], "5b9c6582b09f23e2b6878fdfa645a0efec96c976af56f86592992428f2651a10")
        request = _settings(dict(GROUP, mode="frozen", features=False), SOURCE)
        self.assertEqual(fingerprint(request), "a36aa869e994a45fa19db272ebb483e34e9d86d60f6a8a4754c7a79e30840592")
        self.assertTrue(LEGACY_SCALES.keys().isdisjoint(request))
        other = dict(SOURCE, recorded_starts=["nominal", "reference_first"], gracefo_measured=False)
        self.assertEqual(request, _settings(dict(GROUP, mode="frozen", features=False), other))

    def test_required_positive_axes_and_group_forwarding(self):
        source = dict(SOURCE, gracefo={"satellite": "GF1"})
        for key in SMALL_SCALES:
            incomplete = dict(SMALL_SCALES)
            del incomplete[key]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "모두 입력"):
                _group_plan(dict(GROUP, **incomplete), source)
        for bad in ([], [0., 1., 1.], [float("nan"), 1., 1.], [1., 1., True]):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "세 축"):
                resolve_options(dict(gyro_cnn_scale_deg_s=bad))
        for bad in (0, True, float("inf"), "2"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "단위 D"):
                resolve_options(dict(attitude_scale_deg=bad))
        payloads = expand_group_payload(dict(GROUP, **SMALL_SCALES, seed=[42, 43]))
        self.assertEqual(len(payloads), 2)
        for group in payloads:
            for job in _group_plan(group, source)["jobs"]:
                self.assertEqual(scale_values(job["request"], required=True), SMALL_SCALES)
                self.assertEqual(job["gracefo"], source["gracefo"])
                self.assertNotIn("gracefo", job["source"])

    def test_remote_request_and_result_use_the_same_units(self):
        from stage2_web.cluster import training_spec
        from stage2_web.cluster.errors import ClusterError
        from stage2_web.model_evaluation import matches_recorded_start

        digest = "a" * 64
        node = "11111111-1111-4111-8111-111111111111"
        source = dict(kind="dataset", origin_node_id=node, origin_local_id="test", fingerprint=digest,
                      manifest_sha256=digest, split_sha256=digest, gracefo=True)
        local = _settings(dict(GROUP, mode="raw", features=False, **SMALL_SCALES), SOURCE)
        training = {k: v for k, v in local.items() if k not in ("name", "source_kind", "source_id")}
        spec = dict(name="시험", source=source, training=training)
        training_spec.validate("train_single", {"source": digest}, spec)
        missing = {k: v for k, v in training.items() if k != "attitude_scale_deg"}
        with self.assertRaises(ClusterError):
            training_spec.validate("train_single", {"source": digest}, dict(spec, training=missing))
        run = dict(method=None, status="done", selected_step=None, selected_round=1, best_rms_deg=1., rounds=1,
                   checkpoint_sha256=digest, result_asset_id=digest, error=None, **SMALL_SCALES,
                   scale_usage=dict(gyro_cnn_scale_deg_s="이 모델에는 쓰이지 않음", attitude_scale_deg="사용"))
        result = dict(node_id=node, local_id="test", assets={"source": digest}, run=run)
        training_spec.validate_result("train_single", result, "succeeded", training=training)
        with self.assertRaises(ClusterError):
            training_spec.validate_result("train_single", dict(result, run=dict(run, attitude_scale_deg=5.)),
                                          "succeeded", training=training)
        self.assertTrue(matches_recorded_start({"options": SMALL_SCALES}, training))
        self.assertFalse(matches_recorded_start({"options": LEGACY_SCALES}, training))

    def test_gyro_output_gain_unit_and_alpha(self):
        torch.set_num_threads(1)
        with TemporaryDirectory(dir=os.environ["TEMP"]) as tmp:
            ds = TrainingData(make_dataset(Path(tmp) / "data", duration=80), PROFILE)
            original = fit_norm(ds)
            legacy = fit_norm(ds, filter_scales=LEGACY_SCALES)
            norm = fit_norm(ds, filter_scales=SMALL_SCALES)
            self.assertEqual(legacy["alpha"], original["alpha"])
            maximum = max(np.linalg.norm(ds.window(i)["B_I_uT"][::60], axis=1).max() for i in ds.ids("TRAIN"))
            self.assertEqual(norm["alpha"], .5 / ((np.deg2rad(.2)**2 * maximum**2 + ds.sigmas["mag_uT"]**2)
                                                   / norm["fieldscale"]**2))
            compare_values(build_gain(norm).split.D, torch.full((3,), math.radians(.2), dtype=torch.float64), "D")
            compare_values(build_sensor(norm).gyro.gyro_std,
                           (torch.tensor(SMALL_SCALES["gyro_cnn_scale_deg_s"], dtype=torch.float32)
                            * math.pi / 180).double(), "축별 출력 크기")
            torch.manual_seed(19)
            old = build_sensor(original)
            torch.manual_seed(19)
            explicit = build_sensor(legacy)
            compare_values(old.state_dict(), explicit.state_dict(), "기존 체크포인트 가중치")
            gyro = torch.arange(30, dtype=torch.float64).reshape(1, 10, 3)
            with torch.no_grad():
                compare_values(old.gyro(gyro), explicit.gyro(gyro), "기존 센서 추론")
            opts = validate_feature_options(SMALL_SCALES, features=False)
            for sensor, gain in ((False, True), (True, False)):
                cfg = _config(ds, 1, 1, opts, features=False, sensor_nn=sensor, sensor_only=not gain,
                              record_web_options=True)
                recorded = _saved_options(opts, cfg)
                self.assertEqual(scale_values(cfg, required=True), SMALL_SCALES)
                self.assertEqual(scale_values(checkpoint_options(dict(norm=norm, **recorded), config=cfg)), SMALL_SCALES)
                self.assertEqual(cfg["scale_usage"]["gyro_cnn_scale_deg_s" if gain else "attitude_scale_deg"],
                                 "이 모델에는 쓰이지 않음")
                with self.assertRaisesRegex(ValueError, "자세 단위 D"):
                    checkpoint_options(dict(norm=legacy, **recorded), config=cfg)
