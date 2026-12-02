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

from srcs.training.options import config_options, option_fields
from stage2_web.collections import CollectionConflictError
from stage2_web.server import Handler
from stage2_web.stage9_jobs import TrainingJobs, _group_plan, _settings, expand_group_payload


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / ".tmp" / "base-6f1b968"
SOURCE = dict(kind="dataset", id="sample", label="자료", profiles=["profile"], window_s=80,
              train_windows=8, validation_windows=2, manifest_sha256="a" * 64, split_sha256="b" * 64)
GROUP = dict(name="조건", source_kind="dataset", source_id="sample", profile="profile",
             batch=2, threads=1, cache_mib=2, pretrain_updates=2, passes=1, rounds=None, validate_every=2,
             methods=["c2", "c3", "c4", "c5", "c6", "c7"], request_id="1" * 32)
SINGLE = dict(GROUP, mode="frozen", features=False)
CHOICES = dict(seed=[13, 11, 12], gyro_nn=["affine_cnn", "legacy", "affine"],
               mag_nn=["direction", "legacy"], methods=["c3", "c4", "c6"])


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
                                input=json.dumps([SINGLE, GROUP, SOURCE]).encode("ascii"), capture_output=True,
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
                        dict(mode="raw", mag_nn="direction"), dict(features=True, gyro_nn="affine")):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                _settings(dict(SINGLE, **invalid), SOURCE)
        with self.assertRaisesRegex(ValueError, "FiLM"):
            _group_plan(dict(GROUP, gyro_nn="affine"), SOURCE)

    def test_pretrained_options_allow_a_different_seed(self):
        request = dict(SINGLE, pretrained="trained/sensor", pretrained_sha256="c" * 64, seed=17)
        with patch("stage2_web.stage9_checkpoints.get_stage9_run") as lookup:
            model = lookup.return_value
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

    def test_pure_expansion(self):
        self.assertEqual(expand_group_payload(GROUP), [GROUP])
        request = {**GROUP, **CHOICES, "name": "긴이름" * 40}
        before = json.loads(json.dumps(request))
        entries = expand_group_payload(request)
        self.assertEqual(request, before)
        expected = list(product((13, 11, 12), ("legacy", "affine", "affine_cnn"), ("legacy", "direction")))
        self.assertEqual([tuple(config_options(r).values()) for r in entries], expected)
        for item in entries:
            self.assertLessEqual(len(item["name"]), 100)
            self.assertRegex(item["request_id"], "^[a-f0-9]{32}$")
            options = config_options(item)
            self.assertTrue(item["name"].endswith(f"자이로 {options['gyro_nn']} · 자력계 {options['mag_nn']} · 시드 {options['seed']}"))
        self.assertEqual(len({r["request_id"] for r in entries}), 18)
        self.assertEqual(entries, expand_group_payload(dict(request, mag_nn=["legacy", "direction"])))
        for invalid in (dict(gyro_nn=[]), dict(seed=[11, 12, 11]), dict(seed=list(range(65))),
                        dict(gyro_nn=["legacy", "affine"], methods=["c5"])):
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
                group = {**GROUP, **CHOICES}
                with urlopen(f"http://127.0.0.1:{server.server_port}/api/stage9/options", timeout=15) as response:
                    self.assertEqual(json.load(response), {"defaults": config_options({})})
                for issue in (dict(seed=list(range(65))), dict(methods=["c7"]), dict(methods=["c3"])):
                    for endpoint in ("", "/expand"):
                        with self.assertRaises(HTTPError) as error:
                            post(endpoint, dict(group, **issue))
                        self.assertEqual(error.exception.code, 400)
                        error.exception.close()
                    self.assertEqual(store.training.groups, {})
                status, preview = post("/expand", group)
                self.assertEqual((status, preview["count"]), (200, 18))
                self.assertFalse(store.training.groups)
                status, response = post("", group)
                self.assertEqual((status, response["count"]), (202, 18))
                self.assertEqual([g["id"] for g in response["groups"]], [g["request_id"] for g in preview["groups"]])
                self.assertEqual([g["name"] for g in response["groups"]], [g["name"] for g in preview["groups"]])
                self.assertEqual(post("", group)[1], response)
                _, single = post("", GROUP)
                self.assertIn("jobs", single)
                self.assertNotIn("groups", single)
                self.assertNotIn("options", single)
                unnamed = dict(GROUP, name="  ", request_id="3" * 32)
                proposed = post("/expand", unnamed)[1]["groups"][0]
                saved = post("", proposed["payload"])[1]
                self.assertEqual((proposed["name"], proposed["request_id"]), (saved["name"], saved["id"]))
                _, one = post("", dict(GROUP, seed=[12], request_id="2" * 32))
                self.assertEqual(one["count"], 1)
                # 같은 ID에서 예산이 충돌하면 앞의 새 조합도 만들지 않는다.
                before = set(store.training.groups)
                with self.assertRaises(CollectionConflictError):
                    store.training.create_group(dict(group, seed=[99, 12], rounds=1))
                self.assertEqual(set(store.training.groups), before)
