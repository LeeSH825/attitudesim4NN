"""합성 창에서 자력계 교란 구간의 연계 학습 손실을 확인한다."""

from contextlib import contextmanager
from functools import partial
from http.server import HTTPServer
from importlib import import_module
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import torch

from checks.compare_default_training import compare_values
from checks.compare_options_fixture import compare_recorded_artifact
from checks.compare_options_fixture import PROFILE, make_dataset
from checks.test_disturbance_identity import fixture as disturbance_dataset
from srcs.datasets.metadata import sha256_file, write_json
from srcs.filters.split_gain import build_gain
from srcs.sensors.calibration import build_sensor
from srcs.training import gain as gain_training, runner
from srcs.training.artifacts import load_checkpoint
from srcs.training.data import TrainingData, fit_norm, make_batch
from stage2_web.cluster import jobs
from stage2_web.cluster.errors import ClusterError
from stage2_web.server import Handler
from stage2_web.stage9_jobs import TrainingJobs, _group_plan, _settings, expand_group_payload


ROOT = Path(__file__).resolve().parents[1]
KEY = "mag_disturbance_loss"


class DisturbanceMask(unittest.TestCase):
    def test_saved_components_and_collection_member(self):
        with TemporaryDirectory(dir=ROOT / ".tmp") as temporary:
            root = Path(temporary) / "member"
            event = dict(kind="external_field", sensor="mag", profile=PROFILE, unit="uT",
                         vector=[0, 2, 0], start_s=26, duration_s=5, period_s=2, duty=0.5)
            settings = dict(version=1, init_window="allow", field_injection="output", manual=[event])
            manifest = disturbance_dataset(root, False, "beacon", ("gyro", "mag"), settings, duration=56, width=8)
            ds = TrainingData(root, PROFILE)
            row = next(r for r in manifest["records"] if r["disturbance"]["files"])
            entry = row["disturbance"]["files"][PROFILE]
            path = root / entry["path"]
            with np.load(path, allow_pickle=False) as saved:
                expected = np.any(saved["mag_disturbance_uT"] != 0, axis=1)
                self.assertTrue(np.any(np.any(saved["mag_disturbance_ids"] != 0, axis=1) & ~expected))
            np.testing.assert_array_equal(np.flatnonzero(expected), [1, 3, 5])
            np.testing.assert_array_equal(ds.mag_disturbance_mask(row["id"]), expected, strict=True)
            clean = ds.ids("VALID")[0]
            np.testing.assert_array_equal(ds.mag_disturbance_mask(clean), np.zeros(8, dtype=bool), strict=True)
            with self.assertRaises(PermissionError):
                ds.mag_disturbance_mask(ds.ids("TEST")[0])

            # 묶음의 새 창 번호와 멤버의 원래 창 번호가 다른 투영을 확인한다.
            stage = Path(temporary) / "projection"
            stage.mkdir()
            lock = stage / "split_lock.json"
            write_json(lock, dict(window_s=8, train=[0], valid=[], test=[], guard=[], validation_selection_ids=[]))
            record = dict(row, id=0, source_dataset="member", source_window_id=row["id"])
            write_json(stage / "manifest.json", dict(manifest, records=[record], split_sha256=sha256_file(lock)))
            member = TrainingData(stage, PROFILE, member_roots={"member": root})
            np.testing.assert_array_equal(member.mag_disturbance_mask(0), expected, strict=True)
            with path.open("ab") as stream:
                stream.write(b"!")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                member.mag_disturbance_mask(0)


class DisturbanceLoss(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        temp = TemporaryDirectory(dir=ROOT / ".tmp")
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.ds = TrainingData(make_dataset(cls.root / "synthetic", duration=80), PROFILE)
        cls.norm = fit_norm(cls.ds)

    def test_include_matches_previous_training(self):
        archive = subprocess.run(["git", "-C", str(ROOT), "archive", "80adb16", "srcs"], capture_output=True)
        if archive.returncode:
            self.skipTest("기준 커밋 80adb16이 필요합니다.")
        base = self.root / "previous"
        with tarfile.open(fileobj=BytesIO(archive.stdout)) as files:
            files.extractall(base, filter="data")
        with patch.object(sys, "path", [str(self.root), *sys.path]), patch.object(sys, "dont_write_bytecode", True):
            old = import_module("previous.srcs.training.runner")
            old_ds = import_module("previous.srcs.training.data").TrainingData(self.ds.path, PROFILE)
            reference = self.root / "reference"
            kwargs = dict(sensor_nn=True, joint=True, warmup=0, rounds=3, validate_every=1,
                          pretrain_updates=0, batch=2, threads=1)
            old.train(old_ds, reference, **kwargs)
        # 변경된 소스 지문만 고정해 저장 설정과 체크포인트의 나머지 필드를 통째로 비교한다.
        # 보정 NN 사전학습은 늘 교란 기록을 읽으므로, 교란 없는 자료에서 이전 결과와 같은지만 본다.
        with (patch.object(self.ds, "mag_disturbance_mask", return_value=np.zeros(self.ds.mag_samples, dtype=bool)),
              patch.object(runner, "code_sha256", return_value=old.code_sha256())):
            for name, options in (("default", {}), ("include", {KEY: "include"})):
                with self.subTest(option=name):
                    current = self.root / name
                    runner.train(self.ds, current, options=options, **kwargs)
                    self.assertEqual(sorted(p.name for p in current.iterdir()), sorted(p.name for p in reference.iterdir()))
                    for path in reference.iterdir():
                        output = current / path.name
                        if path.name in ("config.json", "pretrain_selected.pt", "resume.pt"):
                            compare_recorded_artifact(path, output, len(self.ds.ids("TEST")))
                        elif path.suffix in (".pt", ".jsonl", ".json"):
                            self.assertEqual(sha256_file(path), sha256_file(output), path.name)

    def _initial_sensor(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(53)
            return build_sensor(self.norm)

    def _gradients(self, inputs, labels, mask, gyro_scale=1.0):
        gain = build_gain(self.norm)
        sensor = self._initial_sensor()
        optimizers = gain_training.make_optimizers(gain, sensor)
        gradients = []

        def backward(optimizer, parameters, objective):
            # 센서 손실은 모든 경우에 같은 이득망에서 미분한다.
            objective.backward()
            gradients.append({k: p.grad.clone() for k, p in
                              (gain if optimizer is optimizers[0] else sensor).named_parameters()
                              if p.grad is not None})
            return 0., 1.

        with patch.object(gain_training, "_step", backward):
            _, records = gain_training.train_round(gain, sensor, optimizers, inputs, labels, None,
                                                   0, True, 0, (1., gyro_scale, 1., 1.), mag_nn="direction",
                                                   mag_disturbance_mask=mask)
        self.assertTrue(all(any(g.count_nonzero() for g in group.values()) for group in gradients))
        return gradients, records

    @torch.no_grad()
    def _expected_losses(self, inputs, labels, mask):
        gain = build_gain(self.norm)
        out = gain_training.sensor_outputs(self._initial_sensor(), inputs, return_hidden=False)
        _, q = gain(gain.initial_state(inputs["qinit"]), out.gyro, out.mag, inputs["BI"],
                    mag_dt_s=inputs["mag_dt_s"])
        q_dot = (q * labels["q"][:, 1:]).sum(-1).abs().clamp_max(1.)
        cosine = torch.nn.functional.cosine_similarity(out.mag, labels["mag"], dim=-1).clamp(-1., 1.)
        lv = out.log_variance
        mag = ((out.mag - labels["mag"]).square() * (-lv).exp() + lv + 1e-4 * lv.square()).mean(-1)
        terms = dict(att=(2 * q_dot.acos()).square(), lm=mag, ld=cosine.acos().square())
        return {k: v[~mask].sum().item() / int((~mask).sum()) for k, v in terms.items()}

    def test_masked_targets_and_gradients(self):
        inputs, labels = make_batch(self.ds, self.ds.ids("TRAIN")[:2], 60, 10)
        mask = torch.zeros(2, 10, dtype=torch.bool)
        mask[0, 1::2], mask[1, ::3] = True, True
        changed = {k: v.clone() for k, v in labels.items()}
        changed["mag"][mask] *= -3
        changed["q"][:, 1:][mask] = labels["q"][:, 1:][mask].roll(1, dims=-1)
        # 자세 표적 변경이 자이로 증분 손실을 통해 들어오는 경로를 끈다.
        include, plain = self._gradients(inputs, labels, None, gyro_scale=float("inf"))
        masked, records = self._gradients(inputs, labels, mask, gyro_scale=float("inf"))
        altered, altered_records = self._gradients(inputs, changed, mask, gyro_scale=float("inf"))
        compare_values(include[0], masked[0], "이득 기울기")
        self.assertTrue(any(not torch.equal(g, altered[0][key]) for key, g in masked[0].items()))
        compare_values(masked[1], altered[1], "교란 구간의 표적을 바꾼 센서 기울기")
        self.assertNotIn("excluded_mag_seconds", plain[1])
        self.assertNotIn("excluded_mag_seconds", records[0])
        self.assertEqual(records[1]["excluded_mag_seconds"], int(mask.sum()))
        for key, expected in self._expected_losses(inputs, labels, mask).items():
            self.assertAlmostEqual(records[1][key], expected, places=12, msg=key)
        for key in ("att", "lm", "ld"):
            self.assertEqual(records[1][key], altered_records[1][key])
        clean, _ = self._gradients(inputs, labels, torch.zeros_like(mask), gyro_scale=float("inf"))
        for before, after in zip(include, clean):
            self.assertEqual(before.keys(), after.keys())
            for key in before:
                torch.testing.assert_close(before[key], after[key], atol=1e-12, rtol=1e-12)

    def test_all_masked_keeps_gyro_loss(self):
        inputs, labels = make_batch(self.ds, self.ds.ids("TRAIN")[:2], 60, 10)
        _, plain = self._gradients(inputs, labels, None)
        _, rows = self._gradients(inputs, labels, torch.ones(2, 10, dtype=torch.bool))
        self.assertEqual(rows[0], plain[0])
        sensor = rows[1]
        self.assertEqual(sensor["excluded_mag_seconds"], 20)
        self.assertEqual([sensor[k] for k in ("att", "lm", "ld")], [0., 0., 0.])
        self.assertEqual(sensor["lg"], plain[1]["lg"])
        self.assertEqual(sensor["objective"], 0.1 * sensor["lg"])

    def test_all_masked_with_fixed_gyro(self):
        norm = fit_norm(self.ds, gyro_nn="affine")
        gain, sensor = build_gain(norm), build_sensor(norm)
        inputs, labels = make_batch(self.ds, self.ds.ids("TRAIN")[:2], 60, 10)
        self.assertEqual(list(sensor.gyro.parameters()), [])
        before = {key: value.clone() for key, value in sensor.state_dict().items()}
        _, rows = gain_training.train_round(gain, sensor, gain_training.make_optimizers(gain, sensor),
                                            inputs, labels, None, 0, True, 0, (1., 1., 1.),
                                            mag_disturbance_mask=torch.ones(2, 10, dtype=torch.bool))
        self.assertEqual(rows[1]["gradient_norm"], 0.)
        self.assertEqual(rows[1]["excluded_mag_seconds"], 20)
        for key, value in sensor.state_dict().items():
            compare_values(before[key], value, key)

    def test_joint_training_records_active_seconds(self):
        def seconds(i):
            selected = np.zeros(self.ds.window_s, dtype=bool)
            selected[70:72 + int(i)] = True
            return selected

        out = self.root / "exclude"
        with patch.object(self.ds, "mag_disturbance_mask", side_effect=seconds) as mask:
            runner.train(self.ds, out, sensor_nn=True, joint=True, warmup=1, rounds=2, validate_every=1,
                         pretrain_updates=1, batch=2, threads=1, options={KEY: "exclude"})
        rows = [json.loads(line) for line in (out / "training.jsonl").read_bytes().splitlines()]
        self.assertEqual([r["offset"] for r in rows], [60, 70])
        ids = rows[1]["ids"]
        # 앞선 호출은 보정 NN 사전학습의 것이고, 연계 학습 round는 마지막에 묶음 창을 한 번씩 읽는다.
        self.assertCountEqual([args[0] for args, _ in mask.call_args_list[-len(ids):]], ids)
        self.assertEqual(rows[1]["phases"][1]["excluded_mag_seconds"], sum(2 + i for i in ids))
        for row in rows:
            self.assertNotIn("excluded_mag_seconds", row["phases"][0])
        self.assertEqual(json.loads((out / "config.json").read_bytes())[KEY], "exclude")
        self.assertEqual(load_checkpoint(out / "best.pt")["options"][KEY], "exclude")


class DisturbanceRequests(unittest.TestCase):
    source = dict(kind="dataset", id="sample", label="합성 창", profiles=[PROFILE], window_s=80,
                  train_windows=4, validation_windows=2, test_windows=1)
    group = dict(name="교란", start="raw60", source_kind="dataset", source_id="sample", profile=PROFILE, request_id="2" * 32,
                 batch=2, threads=1, cache_mib=1, pretrain_updates=1, passes=1, rounds=2, validate_every=1,
                 methods=["c2", "c3", "c4", "c5", "c6", "c7"])

    def test_group_routes_and_labels(self):
        default = _group_plan(self.group, self.source)
        include = _group_plan(dict(self.group, **{KEY: "include"}), self.source)
        self.assertEqual(default["request_sha256"], include["request_sha256"])
        self.assertEqual(expand_group_payload(dict(self.group, **{KEY: ["include"]})), [self.group])
        expanded = expand_group_payload(dict(self.group, **{KEY: ["exclude", "include"]}))
        self.assertEqual([entry.get(KEY) for entry in expanded], [None, "exclude"])
        self.assertNotEqual(expanded[0]["request_id"], expanded[1]["request_id"])
        for start in ("raw60", "trusted60"):
            with self.subTest(start=start):
                excluded = _group_plan(dict(self.group, start=start, **{KEY: "exclude"}), self.source)
                for job in excluded["jobs"]:
                    joint = job["method"] in ("c6", "c7")
                    self.assertEqual(job["request"].get(KEY), "exclude" if joint else None)
                    self.assertEqual("자력계 교란 초 제외" in job["name"], joint)
                    if job["method"] in ("c4", "c5"):
                        self.assertEqual(job["request"]["start"], start)
                    elif joint:
                        self.assertEqual(job["request"]["start"], "raw60")
        without_joint = dict(self.group, methods=["c4", "c5"])
        self.assertEqual(expand_group_payload(dict(without_joint, **{KEY: ["include", "exclude"]})), [without_joint])
        inactive = _group_plan(dict(without_joint, **{KEY: "exclude"}), self.source)
        self.assertEqual(inactive["request_sha256"], _group_plan(without_joint, self.source)["request_sha256"])
        single = dict(self.group, mode="joint", features=False, warmup=0)
        self.assertNotIn(KEY, _settings(dict(single, **{KEY: "include"}), self.source))
        self.assertEqual(_settings(dict(single, **{KEY: "exclude"}), self.source)[KEY], "exclude")

    def test_http_rejects_exclude_for_other_modes(self):
        @contextmanager
        def source(store, *args, **kwargs):
            yield self.source, store.folder, {}

        class QuietHandler(Handler):
            def log_message(self, *args):
                pass

        with TemporaryDirectory(dir=ROOT / ".tmp") as temp, patch("stage2_web.stage9_jobs.training_source", source):
            store = SimpleNamespace(folder=Path(temp))
            store.training = TrainingJobs(store, Path(temp) / "runs", start=False)
            with HTTPServer(("127.0.0.1", 0), partial(QuietHandler, store=store)) as server:
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    for mode in ("raw", "frozen", "sensor"):
                        payload = dict(self.group, mode=mode, features=False, **{KEY: "exclude"})
                        request = Request(f"http://127.0.0.1:{server.server_port}/api/stage9/jobs",
                                          data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
                        with self.subTest(mode=mode), self.assertRaises(HTTPError) as error:
                            urlopen(request, timeout=10).close()
                        with error.exception as response:
                            self.assertEqual(response.code, 400)
                            self.assertIn("연계 학습", str(json.load(response)))
                    self.assertFalse(store.training.records)
                finally:
                    server.shutdown()
                    thread.join()

    def test_remote_specs(self):
        for row in json.loads((ROOT / "checks/fixtures/stage5_jobs.json").read_bytes()):
            spec = row["spec"]
            self.assertEqual(jobs.request_digest(jobs.validate_spec(spec)), row["request_sha256"])
            training = spec["params"]["training"]
            training[KEY] = "exclude"
            if spec["kind"] == "train_single":
                with self.assertRaises(ClusterError):
                    jobs.validate_spec(spec)
                training.update(mode="joint", pretrain_updates=1)
            else:
                spec["params"]["methods"] = ["c4", "c6", "c7"]
            self.assertEqual(jobs.validate_spec(spec), spec)
            for value in ("include", "invalid"):
                training[KEY] = value
                with self.subTest(kind=spec["kind"], value=value), self.assertRaises(ClusterError):
                    jobs.validate_spec(spec)
