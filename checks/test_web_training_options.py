"""웹 학습 요청의 호환성, 조합 펼치기와 제출 전 검사를 확인한다."""

from contextlib import ExitStack, contextmanager
from functools import partial
from http.server import HTTPServer
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from checks.stage0_runtime import BASE_COPIES
from srcs.training.options import config_options, option_fields
from stage2_web.cluster.errors import ClusterError
from stage2_web.cluster.jobs import validate_spec
from stage2_web.collections import CollectionConflictError
from stage2_web.server import Handler
from stage2_web.stage9_jobs import TrainingJobs, _group_plan, _settings, expand_group_payload, preview_group_payload


ROOT = Path(__file__).resolve().parents[1]
BASE = BASE_COPIES / "base-6f1b968"
FEATURE_BASE = BASE_COPIES / "base-0373150"
INJECTION_BASE = BASE_COPIES / "base-ee8906c"
SOURCE = dict(kind="dataset", id="sample", label="자료", profiles=["profile"], window_s=80,
              train_windows=8, validation_windows=2, manifest_sha256="a" * 64, split_sha256="b" * 64, test_windows=1)
ARCHIVED_SOURCE = {key: value for key, value in SOURCE.items() if key != "test_windows"}
GROUP = dict(name="조건", source_kind="dataset", source_id="sample", profile="profile",
             batch=2, threads=1, cache_mib=2, pretrain_updates=2, passes=1, rounds=None, validate_every=2,
             methods=["c2", "c3", "c4", "c5", "c6", "c7"], request_id="1" * 32)
SINGLE = dict(GROUP, mode="frozen", features=False)
CHOICES = dict(seed=[13, 11, 12], gyro_nn=["affine_cnn", "legacy", "affine"],
               mag_nn=["direction", "legacy"], methods=["c3", "c4", "c6"])
FILM_DEFAULTS = dict(feature_sources=["hidden"], feature_control="none", feature_norm="legacy")
SIX_VARIANTS = [{**sources, **control} for sources, control in
                product(({}, {"feature_sources": ["hidden", "calibrator"]}, {"feature_sources": ["oracle_vector"]}),
                        ({}, {"feature_control": "batch_roll"}))]
INJECTION_MODES = ("film", "shift", "gain_scale", "attention")
INJECTION_VARIANTS = [{**sources, **injection} for sources, injection in
                      product(({}, {"feature_sources": ["oracle_vector"]}),
                              ({}, {"injection": "shift"}, {"injection": "gain_scale"}, {"injection": "attention"}))]


@contextmanager
def opened(store, kind, key, *, stage=None):
    yield SOURCE, store.folder, {}


class WebTrainingOptionsTest(unittest.TestCase):
    @unittest.skipUnless((BASE / "stage2_web/stage9_jobs.py").is_file(), "기준 커밋 사본이 필요합니다.")
    def test_default_params_and_group_digest_against_base(self):
        code = """import json,sys
from stage2_web.stage9_jobs import _settings, _group_plan
single, group, source = json.load(sys.stdin)
plan = _group_plan(group, source)
print(json.dumps([_settings(single,source), [j['request'] for j in plan['jobs']], plan['request_sha256']]))
"""
        result = subprocess.run([sys.executable, "-B", "-c", code], cwd=BASE,
                                input=json.dumps([SINGLE, GROUP, ARCHIVED_SOURCE]).encode("ascii"), capture_output=True,
                                env=dict(os.environ, PYTHONPATH="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                                         OPENBLAS_NUM_THREADS="1"), check=True)
        expected = json.loads(result.stdout)
        for extra in ({}, dict(seed=11, gyro_nn="legacy", mag_nn="legacy")):
            plan = _group_plan(dict(GROUP, **extra), SOURCE)
            self.assertNotIn("options", plan)
            self.assertEqual([_settings(dict(SINGLE, **extra), SOURCE),
                              [j["request"] for j in plan["jobs"]], plan["request_sha256"]], expected)

    def test_single_and_shared_sensor_options(self):
        opts = dict(seed=19, gyro_nn="affine_cnn", mag_nn="direction")
        self.assertEqual(option_fields(_settings(dict(SINGLE, **opts), SOURCE)), opts)
        self.assertEqual(option_fields(_settings(dict(SINGLE, mode="raw", seed=18), SOURCE)), {"seed": 18})
        group = _group_plan(dict(GROUP, **opts), SOURCE)
        self.assertEqual(group["options"], opts)
        for j in group["jobs"]:
            self.assertEqual(option_fields(j["request"]), {"seed": 19} if j["method"] == "c3" else opts)
        for invalid in (dict(seed=True), dict(seed=-1), dict(seed=2**31), dict(seed=[12]), dict(gyro_nn="unsupported"),
                        dict(mode="raw", mag_nn="direction")):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                _settings(dict(SINGLE, **invalid), SOURCE)
        self.assertEqual(_settings(dict(SINGLE, features=True, gyro_nn="affine"), SOURCE)["gyro_nn"], "affine")
        group = _group_plan(dict(GROUP, gyro_nn="affine"), SOURCE)
        self.assertTrue(all(j["request"]["gyro_nn"] == "affine" for j in group["jobs"] if j["method"] != "c3"))

    def test_required_start_and_actual_job_options(self):
        tmp = ROOT / ".tmp"
        tmp.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=tmp) as directory, patch("stage2_web.stage9_jobs.training_source", opened):
            store = SimpleNamespace(folder=Path(directory))
            manager = TrainingJobs(store, store.folder / "runs", start=False)
            with self.assertRaisesRegex(ValueError, "초기화 방식"):
                manager.submit(SINGLE)
            starts = ["raw60", "calibrated60", "direct"]
            payload = dict(GROUP, start=starts, gyro_nn=["legacy_uncapped"])
            preview = preview_group_payload(store, payload)
            self.assertEqual([row["options"]["start"] for row in preview["groups"]], starts)
            for start, row in zip(starts, preview["groups"], strict=True):
                saved = manager.create_group(row["payload"])
                disk = json.loads((manager.group_folder / (saved["id"] + ".json")).read_bytes())
                for actual, job in zip(row["jobs"], disk["jobs"], strict=True):
                    method, request = job["method"], job["request"]
                    expected = start if method in ("c4", "c5") or (method == "c2" and start == "calibrated60") else "raw60"
                    gyro = "legacy" if method == "c3" else "legacy_uncapped"
                    self.assertEqual((request["start"], request["gyro_nn"]), (expected, gyro))
                    self.assertEqual((actual["start"], actual["gyro_nn"]), (expected, gyro))
                    if method == "c4":
                        self.assertEqual(request["rounds"], 32 if start == "direct" else 8)
                job = manager.submit(dict(SINGLE, start=start, gyro_nn="legacy_uncapped"))
                request = json.loads((manager.folder / job["id"] / "job.json").read_bytes())["request"]
                self.assertEqual((request["start"], request["gyro_nn"]), (start, "legacy_uncapped"))
            mixed = dict(GROUP, methods=["c4", "c6"], start=["raw60", "direct"],
                         mag_disturbance_loss=["include", "exclude"])
            variants = expand_group_payload(mixed)
            self.assertEqual(len({entry["request_id"] for entry in variants}), 4)
            for entry in variants:
                for job in _group_plan(entry, SOURCE)["jobs"]:
                    request = job["request"]
                    self.assertEqual(request["start"], entry["start"] if job["method"] == "c4" else "raw60")
                    self.assertEqual(request.get("mag_disturbance_loss"),
                                     entry.get("mag_disturbance_loss") if job["method"] == "c6" else None)
            sensor = manager.create_group(dict(GROUP, methods=["c2"], start="calibrated60"))
            self.assertEqual(sensor["jobs"][0]["request"]["start"], "calibrated60")
            # C3에는 보정 NN이 없어 보정값 60초 대신 원시 60초로 시작한다.
            mixed_raw = manager.create_group(dict(GROUP, methods=["c2", "c3"], start="calibrated60", request_id="c" * 32))
            self.assertEqual({job["method"]: job["request"]["start"] for job in mixed_raw["jobs"]},
                             {"c2": "calibrated60", "c3": "raw60"})
            raw_only = manager.create_group(dict(GROUP, methods=["c3"], start="calibrated60", request_id="d" * 32))
            self.assertEqual([job["request"]["start"] for job in raw_only["jobs"]], ["raw60"])
            with self.assertRaisesRegex(ValueError, "센서 고정"):
                manager.create_group(dict(GROUP, methods=["c7"], start="calibrated60"))
            for mode in ("joint", "sensor", "raw"):
                with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "센서 고정"):
                    manager.submit(dict(SINGLE, start="direct", mode=mode))
            with self.assertRaisesRegex(ValueError, "calibrator"):
                manager.submit(dict(SINGLE, start="direct", gyro_nn="legacy_uncapped", features=True,
                                    feature_sources=["calibrator"]))
            with self.assertRaisesRegex(ValueError, "calibrator"):
                manager.create_group(dict(payload, filter_variants=[{"feature_sources": ["calibrator"]}]))
            with self.assertRaisesRegex(ValueError, "원시 센서"):
                manager.submit(dict(SINGLE, start="raw60", gyro_nn="legacy_uncapped", mode="raw"))

    def test_pretrained_options_allow_a_different_seed(self):
        request = dict(SINGLE, pretrained="trained/sensor", pretrained_sha256="c" * 64, seed=17)
        with patch("stage2_web.stage9_checkpoints.get_stage9_run") as lookup:
            model = lookup.return_value
            model.validation_window_count = SOURCE["validation_windows"]
            model.kind, model.profile = "sensor", SINGLE["profile"]
            model.manifest_sha256, model.split_sha256 = SOURCE["manifest_sha256"], SOURCE["split_sha256"]
            model.public.return_value = dict(options=dict(seed=13, gyro_nn="affine_cnn", mag_nn="direction"))
            with self.assertRaisesRegex(ValueError, "보정 옵션"):
                _settings(request, SOURCE)
            request.update(gyro_nn="affine_cnn", mag_nn="direction")
            self.assertEqual(_settings(request, SOURCE)["seed"], 17)
            # 구형 센서 정보에는 options가 없다.
            model.public.return_value = {}
            self.assertNotIn("gyro_nn", _settings(dict(request, gyro_nn="legacy", mag_nn="legacy"), SOURCE))

    def _assert_default_requests_match(self, base, explicit):
        script = """import json, sys
from types import SimpleNamespace
from unittest.mock import patch
from stage2_web.stage9_jobs import _group_plan, _settings
s, g, src = json.load(sys.stdin)
with patch('stage2_web.stage9_jobs.uuid4', side_effect=[SimpleNamespace(hex=str(i)*32) for i in range(7)]), \
     patch('stage2_web.stage9_jobs.datetime') as clock:
    clock.now.return_value.isoformat.return_value = 'timestamp'
    print(json.dumps([_group_plan(g, src), [_settings(dict(s, features=f), src) for f in (False,True)]]))
"""
        baseline = subprocess.run([sys.executable, "-B", "-c", script], cwd=base,
                                  input=json.dumps([SINGLE, GROUP, ARCHIVED_SOURCE]).encode("ascii"),
                                  capture_output=True, check=True, env=dict(os.environ, PYTHONPATH=""))
        expected_group, singles = json.loads(baseline.stdout)
        for record in [expected_group, *expected_group["jobs"]]:
            record["source"]["test_windows"] = SOURCE["test_windows"]
        for extra in ({}, {"filter_variants": [{}]}, {"filter_variants": [explicit]}):
            with self.subTest(extra=extra), patch("stage2_web.stage9_jobs.datetime") as clock, patch(
                    "stage2_web.stage9_jobs.uuid4", side_effect=[SimpleNamespace(hex=str(i)*32) for i in range(7)]):
                clock.now.return_value.isoformat.return_value = "timestamp"
                self.assertEqual(json.dumps(_group_plan(dict(GROUP, **extra), SOURCE)), json.dumps(expected_group))
            self.assertEqual(expand_group_payload(dict(GROUP, **extra)), [GROUP])
        for features, expected in zip((False, True), singles):
            defaults = dict(explicit)
            if not features and "feature_sources" in defaults:
                defaults["feature_sources"] = []
            for extra in ({}, defaults):
                params = _settings(dict(SINGLE, features=features, **extra), SOURCE)
                self.assertEqual(json.dumps(params), json.dumps(expected))

    @unittest.skipUnless((FEATURE_BASE / "stage2_web/stage9_jobs.py").is_file(), "기준 커밋 사본이 필요합니다.")
    def test_feature_defaults_against_calibration_base(self):
        self._assert_default_requests_match(FEATURE_BASE, FILM_DEFAULTS)

    @unittest.skipUnless((INJECTION_BASE / "stage2_web/stage9_jobs.py").is_file(), "기준 커밋 사본이 필요합니다.")
    def test_injection_defaults_against_feature_base(self):
        self._assert_default_requests_match(INJECTION_BASE, {"injection": "film"})

    @unittest.skipUnless((BASE_COPIES / "base-1208bac/stage2_web/stage9_jobs.py").is_file(), "기준 사본이 필요합니다.")
    def test_gate_omission_and_none_match_base(self):
        base = BASE_COPIES / "base-1208bac"
        script = """import json,sys
from types import SimpleNamespace
from unittest.mock import patch
from stage2_web.stage9_jobs import _settings, _group_plan
s,g,src = json.load(sys.stdin)
with patch('stage2_web.stage9_jobs.uuid4', side_effect=[SimpleNamespace(hex=str(i)*32) for i in range(7)]):
    plan = _group_plan(g, src)
    print(json.dumps([_settings(s, src), [j['request'] for j in plan['jobs']], plan['request_sha256']]))
"""
        single, group = dict(SINGLE, start="raw60"), dict(GROUP, start="raw60")
        def requests(directory, gate):
            return subprocess.check_output([sys.executable, "-B", "-c", script], cwd=directory,
                input=json.dumps([dict(single, **gate), dict(group, **gate), SOURCE if directory == ROOT else ARCHIVED_SOURCE]).encode(),
                env=dict(os.environ, PYTHONPATH=""))
        expected = requests(base, {})
        for gate in ({}, {"mag_gate": "none"}):
            self.assertEqual(requests(ROOT, gate), expected)

    def test_gate_group_applies_only_to_frozen_children(self):
        gate = dict(mag_gate="square_linear", mag_gate_training="finetune")
        for entry in expand_group_payload(dict(GROUP, **gate, seed=[11, 12])):
            group = _group_plan(entry, SOURCE)
            self.assertEqual({k: group["options"][k] for k in gate}, gate)
            for child in group["jobs"]:
                if child["method"] in ("c4", "c5"):
                    self.assertEqual({k: child["request"][k] for k in gate}, gate)
                    self.assertIn("자력계 배율 꼴 2 · 방법 C", child["name"])
                else:
                    self.assertTrue(gate.keys().isdisjoint(child["request"]))
        with self.assertRaisesRegex(ValueError, "고정한 Split-KalmanNet"):
            _group_plan(dict(GROUP, methods=["c2", "c6"], **gate), SOURCE)
        with self.assertRaisesRegex(ValueError, "이득 배율 0–1"):
            _group_plan(dict(GROUP, **gate, filter_variants=[{}, {"injection": "gain_sigmoid"}]), SOURCE)

    def test_single_injection_options(self):
        for mode in ("frozen", "joint"):
            request = dict(SINGLE, mode=mode, features=True, warmup=0)
            default = _settings(request, SOURCE)
            for value in INJECTION_MODES[1:]:
                with self.subTest(mode=mode, value=value):
                    self.assertEqual(_settings(dict(request, injection=value), SOURCE), dict(default, injection=value))
                    with self.assertRaisesRegex(ValueError, "전달 방식"):
                        _settings(dict(request, features=False, injection=value), SOURCE)
        with self.assertRaisesRegex(ValueError, "injection"):
            _settings(dict(SINGLE, features=True, injection="other"), SOURCE)

    def test_injection_variants_share_sensor_across_methods(self):
        supplied = [dict(feature_sources=[source], injection=mode)
                    for source, mode in product(("hidden", "oracle_vector"), INJECTION_MODES)]
        payload = dict(GROUP, methods=["c7", "c4", "c5"], filter_variants=supplied, seed=[11, 12, 13], name="긴" * 100)
        entries = expand_group_payload(payload)
        self.assertEqual(len(entries), 3)
        for seed, entry in zip((11, 12, 13), entries, strict=True):
            group = _group_plan(entry, SOURCE)
            jobs = group["jobs"]
            self.assertEqual(group["filter_variants"], INJECTION_VARIANTS)
            self.assertEqual([j["method"] for j in jobs], ["c2", "c4"] + ["c5"] * 8 + ["c7"] * 8)
            self.assertEqual([j["depends_on"] for j in jobs[1:]], [jobs[0]["id"]] * 17)
            sensor_options = {} if seed == 11 else {"seed": seed}
            for job in jobs[:2]:
                self.assertEqual(option_fields(job["request"]), sensor_options)
            for variant, job in zip(INJECTION_VARIANTS * 2, jobs[2:], strict=True):
                self.assertEqual(option_fields(job["request"]), {**sensor_options, **variant})
                self.assertLessEqual(len(job["name"]), 100)
                labels = {"shift": "이동", "gain_scale": "이득 배율", "attention": "어텐션"}
                if "injection" in variant:
                    suffix = "전달 " + labels[variant["injection"]]
                    if "feature_sources" in variant:
                        suffix = "특징 참값 벡터 · " + suffix + " · 진단용"
                    self.assertTrue(job["name"].endswith(suffix), job["name"])
                else:
                    self.assertNotIn("전달 ", job["name"])

    def test_injection_filter_count_limit(self):
        variants = [dict(v, feature_norm=norm) for v, norm in product(INJECTION_VARIANTS, ("legacy", "spread"))]
        payload = dict(GROUP, methods=["c5", "c7"], filter_variants=variants)
        jobs = _group_plan(payload, SOURCE)["jobs"]
        self.assertEqual(len([j for j in jobs if j["method"] != "c2"]), 32)
        with self.assertRaisesRegex(ValueError, "32개"):
            _group_plan(dict(payload, methods=["c4", "c5", "c7"]), SOURCE)

    def test_trusted_start_rejects_roll_in_single_and_group_requests(self):
        message = "다른 창의 특징으로 바꿔 넣기는 믿을 초 60개 시작과 함께 쓸 수 없습니다."
        roll = dict(feature_control="batch_roll")
        group = dict(GROUP, filter_variants=[{}, roll])
        with self.assertRaises(ValueError) as single:
            _settings(dict(SINGLE, features=True, start="trusted60", **roll), SOURCE)
        with self.assertRaises(ValueError) as plan:
            _group_plan(dict(group, start="trusted60"), SOURCE)
        with self.assertRaises(ValueError) as expanded:
            expand_group_payload(dict(group, start=["calibrated60", "trusted60"]))
        for error in (single, plan, expanded):
            self.assertEqual(str(error.exception), message)

        for row in json.loads((ROOT / "checks/fixtures/stage5_jobs.json").read_bytes()):
            spec = row["spec"]
            cfg = spec["params"]["training"]
            cfg.update(batch=2, start="calibrated60", gyro_nn="legacy")
            if spec["kind"] == "train_single":
                cfg.update(mode="frozen", features=True, pretrain_updates=1, **roll)
            else:
                cfg["filter_variants"] = [{}, roll]
            with self.subTest(kind=spec["kind"]):
                self.assertEqual(validate_spec(spec), spec)
                cfg["start"] = "trusted60"
                with self.assertRaises(ClusterError) as rejected:
                    validate_spec(spec)
                self.assertEqual(rejected.exception.status, 400)
                self.assertEqual(rejected.exception.payload()["error"], message)

    def test_single_features_and_batch_shape(self):
        options = {"feature_sources": ["physical", "hidden"], "feature_norm": "spread"}
        settings = _settings(dict(SINGLE, features=True, **options), SOURCE)
        self.assertEqual(option_fields(settings), dict(options, feature_sources=["hidden", "physical"]))
        for extra in (dict(feature_sources=["hidden"]), dict(feature_control="batch_roll"), dict(feature_norm="spread"),
                      dict(features=True, feature_sources=[]), dict(features=True, feature_sources=None),
                      dict(features=True, feature_sources=["hidden", "hidden"]), dict(features=True, feature_sources=["?"]),
                      dict(features=True, feature_norm=["legacy"]), dict(filter_variants=[{}])):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                _settings(dict(SINGLE, **extra), SOURCE)
        rolled = {"feature_control": "batch_roll"}
        for batch, train, valid in [(1, 8, 2), (3, 7, 3), (4, 8, 1), (4, 8, 5)]:
            source = dict(SOURCE, train_windows=train, validation_windows=valid)
            with self.subTest(batch=batch, train=train, valid=valid):
                with self.assertRaisesRegex(ValueError, "batch_roll"):
                    _settings(dict(SINGLE, features=True, batch=batch, **rolled), source)
                with self.assertRaisesRegex(ValueError, "batch_roll"):
                    _group_plan(dict(GROUP, batch=batch, filter_variants=[{}, rolled]), source)

    def test_film_variants_share_one_checkpoint(self):
        request = dict(GROUP, methods=["c5", "c4"], filter_variants=SIX_VARIANTS, seed=[11, 12, 13], name="긴" * 100)
        entries = expand_group_payload(request)
        self.assertEqual(len(entries), 3)
        for seed, entry in zip((11, 12, 13), entries):
            group = _group_plan(entry, SOURCE)
            jobs = group["jobs"]
            self.assertEqual(group["filter_variants"], SIX_VARIANTS)
            self.assertEqual([j["method"] for j in jobs], ["c2", "c4"] + ["c5"] * 6)
            self.assertEqual([job["depends_on"] for job in jobs[1:]], [jobs[0]["id"]] * 7)
            baseline = _group_plan({k: v for k, v in entry.items() if k != "filter_variants"}, SOURCE)
            self.assertNotEqual(group["request_sha256"], baseline["request_sha256"])
            self.assertEqual([j["request"] for j in jobs[:3]], [j["request"] for j in baseline["jobs"]])
            for variant, job in zip(SIX_VARIANTS, jobs[2:]):
                expected = {"seed": seed} if seed != 11 else {}
                self.assertEqual(option_fields(job["request"]), {**expected, **variant})
                self.assertLessEqual(len(job["name"]), 100)
                self.assertIn("C5 · 센서 고정 + Split FiLM", job["name"])
                self.assertEqual("진단용" in job["name"], "oracle_vector" in variant.get("feature_sources", [])
                                 or variant.get("feature_control") == "batch_roll")
            self.assertIn("특징 은닉+보정량 · 대조군 다른 창", jobs[5]["name"])
        canonical = [{"feature_sources": ["hidden", "physical"]}, {}]
        supplied = [dict(feature_sources=["physical", "hidden"], feature_norm="legacy"), FILM_DEFAULTS]
        for helper in (lambda p: expand_group_payload(p)[0], lambda p: _group_plan(p, SOURCE)):
            self.assertEqual(helper(dict(GROUP, filter_variants=supplied))["filter_variants"], canonical)

    def test_remote_source_preview_checks_catalog_batch_shape(self):
        digest = "e" * 64
        # calibrator 특징에는 상한 있는 자이로 방식이 필요하므로 legacy를 직접 적는다.
        payload = dict(GROUP, start="raw60", gyro_nn="legacy", name="", source_id="asset:" + digest,
                       filter_variants=SIX_VARIANTS)
        alias = dict(kind="dataset", usable_for_training=True, display_name="원격 자료", summary=dict(SOURCE))
        asset = dict(usable_for_training=True, aliases=[alias], asset_id=digest)
        cluster = object()
        with patch("stage2_web.cluster.training_spec._asset", return_value=asset) as lookup, patch(
                "stage2_web.stage9_jobs.training_source", side_effect=AssertionError("로컬 자료 열기")):
            row = preview_group_payload(None, payload, cluster=cluster)["groups"][0]
            lookup.assert_called_with(cluster, "dataset", digest)
            self.assertEqual(row["name"], "원격 자료 · profile")
            self.assertEqual(row["method_counts"], dict(c3=1, c4=1, c5=6, c6=1, c7=6))
            alias["summary"]["validation_windows"] = 1
            with self.assertRaisesRegex(ValueError, "batch_roll"):
                preview_group_payload(None, payload, cluster=cluster)

    def test_pure_expansion(self):
        self.assertEqual(expand_group_payload(GROUP), [GROUP])
        request = {**GROUP, **CHOICES, "name": "긴이름" * 40}
        before = json.loads(json.dumps(request))
        entries = expand_group_payload(request)
        self.assertEqual(request, before)
        expected = list(product((13, 11, 12), ("legacy", "affine", "affine_cnn"), ("legacy", "direction"), ("include",)))
        self.assertEqual([tuple(config_options(r).values()) for r in entries], expected)
        for item in entries:
            self.assertLessEqual(len(item["name"]), 100)
            self.assertRegex(item["request_id"], "^[a-f0-9]{32}$")
            options = config_options(item)
            self.assertTrue(item["name"].endswith(f"자이로 {options['gyro_nn']} · 자력계 {options['mag_nn']} · 시드 {options['seed']}"))
        self.assertEqual(len({r["request_id"] for r in entries}), 18)
        self.assertEqual(entries, expand_group_payload(dict(request, mag_nn=["legacy", "direction"])))
        for invalid in (dict(gyro_nn=[]), dict(seed=[11, 12, 11]), dict(seed=list(range(65)))):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                expand_group_payload({**GROUP, **invalid})

    def test_preview_create_replay_and_atomic_validation_over_http(self):
        tmp = ROOT / ".tmp"
        tmp.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=tmp) as directory, patch("stage2_web.stage9_jobs.training_source", opened):
            store = SimpleNamespace(folder=Path(directory))
            store.training = TrainingJobs(store, Path(directory) / "runs", start=False)
            class QuietHandler(Handler):
                def log_message(self, *args):
                    pass
            with HTTPServer(("127.0.0.1", 0), partial(QuietHandler, store=store)) as server, ExitStack() as cleanup:
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()
                cleanup.callback(thread.join)
                cleanup.callback(server.shutdown)
                def post(suffix, payload):
                    url = f"http://127.0.0.1:{server.server_port}/api/stage9/groups" + suffix
                    request = Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
                    with urlopen(request, timeout=15) as response:
                        return response.status, json.load(response)
                group_request = dict(GROUP, start="raw60")
                group = {**group_request, **CHOICES}
                for endpoint in ("", "/expand"):
                    with self.assertRaises(HTTPError) as error:
                        post(endpoint, GROUP)
                    self.assertEqual(error.exception.code, 400)
                    self.assertIn("초기화 방식", json.load(error.exception)["error"])
                    error.exception.close()
                with urlopen(f"http://127.0.0.1:{server.server_port}/api/stage9/options", timeout=15) as response:
                    self.assertEqual(json.load(response), {"defaults": {**config_options({}), **FILM_DEFAULTS,
                                                                        "feature_sources": None, "injection": "film", "start": None}})
                for issue in (dict(seed=list(range(65))), dict(methods=["c3"])):
                    for endpoint in ("", "/expand"):
                        with self.assertRaises(HTTPError) as error:
                            post(endpoint, dict(group, **issue))
                        self.assertEqual(error.exception.code, 400)
                        error.exception.close()
                    self.assertEqual(store.training.groups, {})
                sixteen = [dict(feature_sources=[source], feature_control=control, feature_norm=norm)
                           for source, control, norm in product(("hidden", "window", "physical", "calibrator"),
                                                                ("none", "batch_roll"), ("legacy", "spread"))]
                invalid = [
                    dict(methods=["c4", "c5", "c7"], filter_variants=sixteen), dict(filter_variants=[]),
                    dict(filter_variants=[{}, FILM_DEFAULTS]), dict(filter_variants=[{"feature_sources": []}]),
                    dict(filter_variants=[{"feature_sources": ["physical", "hidden"]},
                                          {"feature_sources": ["hidden", "physical"]}]),
                    dict(filter_variants=[{"seed": 12}]), dict(feature_sources=["hidden"]),
                    dict(injection="film"), dict(injection="attention"), dict(filter_variants=[{}, {"injection": "film"}]),
                    dict(methods=["c4"], filter_variants=[{"injection": "attention"}]),
                    dict(filter_variants=[{"injection": "other"}]),
                    dict(methods=["c4"], filter_variants=SIX_VARIANTS),
                    dict(batch=1, filter_variants=SIX_VARIANTS),
                ]
                for issue, endpoint in product(invalid, ("", "/expand")):
                    with self.subTest(issue=issue, endpoint=endpoint), self.assertRaises(HTTPError) as error:
                        post(endpoint, dict(group_request, **issue))
                    self.assertEqual(error.exception.code, 400)
                    error.exception.close()
                    self.assertFalse(store.training.groups)
                    self.assertFalse(store.training.records)
                film = dict(group_request, methods=["c4", "c5"], seed=[11, 12, 13], filter_variants=INJECTION_VARIANTS,
                            request_id="4" * 32)
                filters = post("/expand", dict(film, methods=["c5"]))[1]["groups"]
                self.assertEqual([(r["filter_count"], r["method_counts"]) for r in filters], [(8, {"c5": 8})] * 3)
                proposed = post("/expand", film)[1]["groups"]
                self.assertEqual(len(proposed), 3)
                for row in proposed:
                    self.assertEqual(row["filter_count"], 9)
                    self.assertEqual(row["method_counts"], {"c4": 1, "c5": 8})
                    self.assertEqual(row["filter_variants"], INJECTION_VARIANTS)
                self.assertFalse(store.training.groups)
                response = post("", film)[1]
                self.assertEqual(response["count"], 3)
                self.assertEqual([g["id"] for g in response["groups"]], [r["request_id"] for r in proposed])
                self.assertEqual(response, post("", film)[1])
                status, preview = post("/expand", group)
                self.assertEqual((status, preview["count"]), (200, 18))
                self.assertEqual(len(store.training.groups), 3)
                status, response = post("", group)
                self.assertEqual((status, response["count"]), (202, 18))
                self.assertEqual([g["id"] for g in response["groups"]], [g["request_id"] for g in preview["groups"]])
                self.assertEqual([g["name"] for g in response["groups"]], [g["name"] for g in preview["groups"]])
                self.assertEqual(post("", group)[1], response)
                _, single = post("", group_request)
                self.assertIn("jobs", single)
                self.assertNotIn("groups", single)
                # 자이로 방식을 적지 않은 새 요청에는 brossard가 기록된다.
                self.assertEqual(single["options"], {"start": "raw60", "gyro_nn": "brossard"})
                unnamed = dict(group_request, name="  ", request_id="3" * 32)
                proposed = post("/expand", unnamed)[1]["groups"][0]
                saved = post("", proposed["payload"])[1]
                self.assertEqual((proposed["name"], proposed["request_id"]), (saved["name"], saved["id"]))
                _, one = post("", dict(group_request, seed=[12], request_id="2" * 32))
                self.assertEqual(one["count"], 1)
                # 같은 ID에서 예산이 충돌하면 앞의 새 조합도 만들지 않는다.
                before = set(store.training.groups)
                with self.assertRaises(CollectionConflictError):
                    store.training.create_group(dict(group, seed=[99, 12], rounds=1))
                self.assertEqual(set(store.training.groups), before)
