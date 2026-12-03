"""합성 묶음에서 워커 요청, 읽기 전용 투영, 복원·평가와 재개를 확인한다."""

from argparse import Namespace
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from checks.compare_options_eval import main as evaluate
from checks.compare_options_fixture import PROFILE, _dataset, make_dataset, make_runtime
from checks.compare_options_report import make_report
from checks.compare_options_smoke import FEATURE_CASES, MODES, _eval_job, _train_job, smoke, write_report
from checks.compare_options_source import comparison_layout, evaluation_source
from srcs.datasets.metadata import sha256_file, write_json
from stage2_web.experiments import _OfflineSources
from stage2_web.stage9_sources import training_source


PROJECT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_bytes())


def snapshot(root):
    return {p.relative_to(root): (p.stat().st_size, p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}


class CompareOptionsIO(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        temp = PROJECT / ".tmp"
        temp.mkdir(exist_ok=True)
        self.scratch = TemporaryDirectory(dir=temp)
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name)
        self.runtime = self.root / "runtime"
        self.collection = make_runtime(self.runtime)

    def test_web_projection_read_only_and_remote_identity(self):
        before = snapshot(self.runtime)
        web = self.root / "web"
        web.mkdir()
        with training_source(_OfflineSources(self.runtime), "collection", self.collection, stage=web) as expected:
            summary, projection, roots = expected
            out = self.root / "local"
            data, member_roots, windows, source = evaluation_source(self.runtime, out, collection=self.collection)
            self.assertEqual((source, member_roots), (summary, roots))
            hashes = {}
            for name, key in (("manifest.json", "manifest_sha256"), ("split_lock.json", "split_sha256")):
                self.assertEqual((projection / name).read_bytes(), (data / name).read_bytes())
                hashes[key] = sha256_file(data / name)
        self.assertEqual({w["split"] for w in windows}, {"TRAIN", "VALID"})
        self.assertEqual(windows[-1]["intervals_s"], [[71, 103]])
        reduced = evaluation_source(self.runtime, self.root / "subset", collection=self.collection,
                                    smoke_subset=dict(train_windows=1, valid_windows=1))
        self.assertEqual([r["source_window_id"] for r in reduced[2]], [0, 1])
        self.assertEqual(reduced[2][-1]["intervals_s"], [[71, 103]])
        remote = dict(dataset=hashes, training_source=dict(source, id="asset:" + "a" * 64))
        self.assertEqual(evaluation_source(self.runtime, self.root / "remote", config=remote)[2], windows)
        remote["training_source"]["fingerprint"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "지문"):
            evaluation_source(self.runtime, self.root / "mismatch", config=remote, collection=self.collection)
        remote["training_source"]["kind"] = "other"
        with self.assertRaisesRegex(ValueError, "종류"):
            evaluation_source(self.runtime, self.root / "unknown", config=remote, collection=self.collection)
        self.assertEqual(before, snapshot(self.runtime))

    def test_relocated_sources_and_output_protection(self):
        fixture = evaluation_source(self.runtime, self.root / "before", collection=self.collection)
        generation = self.root / "generation"
        generation.mkdir()
        for name in ("jobs", "collections"):
            (self.runtime / name).rename(generation / name)
        config = self.root / "settings" / "storage.json"
        config.parent.mkdir()
        write_json(config, dict(format=1, active=dict(generation=str(generation), training=None, analysis=None),
                                pending={"generation": str(self.root / "unused")}))
        before = snapshot(generation)
        dataset = {key: sha256_file(fixture[0] / file) for file, key in
                   (("manifest.json", "manifest_sha256"), ("split_lock.json", "split_sha256"))}
        recorded = dict(dataset=dataset, training_source=dict(fixture[3], id="asset:" + "b" * 64))
        moved = evaluation_source(self.runtime, self.root / "after", config=recorded)
        self.assertEqual(moved[2:], fixture[2:])
        self.assertTrue(moved[1] and all(Path(path).is_relative_to(generation / "jobs") for path in moved[1].values()))
        output = generation / "jobs" / "output"
        with self.assertRaisesRegex(ValueError, "겹치지 않는"):
            evaluation_source(self.runtime, output, config=recorded)
        with self.assertRaisesRegex(ValueError, "겹치지 않는"):
            evaluate(Namespace(out=output, runtime=self.runtime, runs=[self.root / "missing"], dataset=None))
        self.assertFalse(output.exists())
        self.assertEqual(before, snapshot(generation))
        self.assertEqual(comparison_layout(self.root / "archive").jobs, self.root / "archive" / "jobs")

    def test_smoke_children_inherit_the_selected_storage(self):
        generation = self.root / "generation"
        generation.mkdir()
        for name in ("jobs", "collections"):
            (self.runtime / name).rename(generation / name)
        config = self.root / "settings" / "storage.json"
        config.parent.mkdir()
        write_json(config, dict(format=1, active=dict(generation=str(generation), training=None, analysis=None)))
        out = self.root / "smoke"
        environments = []
        def worker(folder, request, prepared, dependency, env):
            environments.append(env)
            folder.mkdir(parents=True)
            checkpoint = folder / "example.pt"
            checkpoint.write_bytes(b"example")
            return checkpoint, False
        def evaluate_job(folder, checkpoint, runtime, collection, nv, threads, env, windows_sha):
            environments.append(env)
            return dict(rms_deg=1., agreement_max_rad=0.), False

        with patch("checks.compare_options_smoke._train_job", side_effect=worker), \
                patch("checks.compare_options_smoke._eval_job", side_effect=evaluate_job), redirect_stdout(io.StringIO()):
            smoke(self.runtime, self.collection, PROFILE, out, modes=(("legacy", "legacy"),), valid_windows=2)
        self.assertEqual(len(environments), 4)
        config.write_bytes(b"invalid")
        command = ["-c", "import sys; from checks.compare_options_source import comparison_layout; "
                   "print(comparison_layout(sys.argv[1]).jobs)", str(self.runtime)]
        env = environments[0]
        self.assertTrue(all(item == env for item in environments))
        self.assertEqual(Path(env["ORBIT_STUDIO_STATE_DIR"]), out / ".tmp" / "state")
        result = subprocess.run([sys.executable, "-B", *command], cwd=PROJECT, env=env,
                                check=True, capture_output=True, encoding="utf8", timeout=45)
        self.assertEqual(Path(result.stdout.strip()), generation / "jobs")

    def test_fixed_split_and_missing_contact_metadata(self):
        path = make_dataset(self.root / "dataset")
        before = snapshot(path)
        hashes = {key: sha256_file(path / file) for key, file in
                  (("manifest_sha256", "manifest.json"), ("split_sha256", "split_lock.json"))}
        config = dict(dataset=hashes, training_source=dict(kind="dataset", id="fixture", **hashes))
        root, roots, windows, _ = evaluation_source(self.runtime, self.root / "fixed", config=config, dataset=path)
        self.assertEqual(root, path)
        self.assertIsNone(roots)
        self.assertTrue(all(not w["contact_recorded"] for w in windows))
        config["dataset"]["split_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            evaluation_source(self.runtime, self.root / "bad", config=config, dataset=path)
        self.assertEqual(before, snapshot(path))

    def test_collection_ref_cannot_relabel_held_out_window(self):
        name = self.runtime / "collections" / self.collection / "manifest.json"
        doc = read(name)
        member = doc["members"][0]
        original = self.runtime / "jobs" / member["id"] / "data" / "stage3" / "manifest.json"
        manifest = read(original)
        manifest["records"][0]["split"] = "TEST"
        write_json(original, manifest)
        member["manifest_sha256"] = sha256_file(original)
        write_json(name, doc)
        with self.assertRaisesRegex(ValueError, "TEST"):
            evaluation_source(self.runtime, self.root / "held-out", collection=self.collection)

    def test_all_worker_options_eval_and_resume(self):
        out = Path(os.environ.get("CALIB_SMOKE_OUT", self.root / "smoke")).resolve()
        if not out.is_relative_to(PROJECT / ".tmp"):
            self.fail("시험 출력은 worktree의 .tmp 안에 두세요.")
        # 보관용 결과를 지정한 경우 같은 폴더에 원본 묶음도 보존한다.
        if "CALIB_SMOKE_OUT" in os.environ:
            runtime = out.parent / "runtime"
            collections = list((runtime / "collections").glob("*/manifest.json"))
            collection = read(collections[0])["id"] if collections else make_runtime(runtime)
        else:
            runtime, collection = self.runtime, self.collection
        before = snapshot(runtime)
        args = (runtime, collection, PROFILE, out)
        kw = dict(train_windows=3, valid_windows=2, threads=1, parallel=1, pretrain_updates=2, rounds=2)
        report = smoke(*args, **kw)
        self.assertEqual(len(report["results"]), len(MODES))
        for row in report["results"]:
            with self.subTest(gyro=row["gyro_nn"], mag=row["mag_nn"]):
                expected = {k: row[k] for k in ("gyro_nn", "mag_nn") if row[k] != "legacy"}
                directory = out / f"{row['gyro_nn']}__{row['mag_nn']}"
                for kind in ("sensor", "split"):
                    job = directory / kind
                    checkpoint = job / "model" / ("best.pt" if kind == "split" else "pretrain_selected.pt")
                    req = read(job / "worker.json")["request"]
                    self.assertEqual({k: req[k] for k in ("gyro_nn", "mag_nn", "seed") if k in req}, expected)
                    cfg = read(job / "model" / "config.json")
                    self.assertEqual({k: cfg[k] for k in ("gyro_nn", "mag_nn") if k in cfg}, expected)
                    self.assertEqual(cfg["seed"], 11)
                    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
                    self.assertEqual(saved.get("options"), expected or None)
                    self.assertEqual(row["tasks"][kind]["state"], "complete")
                    measured = row["tasks"][f"eval_{kind}"]
                    self.assertEqual(measured["state"], "complete", measured)
                    self.assertLessEqual(measured["agreement_max_rad"], 1e-9)
        self.assertTrue(all(t["state"] == "complete" for r in report["results"] for t in r["tasks"].values()))
        models = {p: snapshot(p) for p in out.glob("*/*/model") if p.is_dir()}
        with redirect_stdout(io.StringIO()):
            again = smoke(*args, **kw)
        self.assertTrue(all(t["skipped"] for r in again["results"] for t in r["tasks"].values()))
        # 최초 경과 시간과 재개 확인을 함께 보존한다.
        write_report(out, dict(report, resume_skipped=True))
        common = self.root / "evaluated"
        runs = []
        for mode in (MODES[0], MODES[-1]):
            model = out / "__".join(mode) / "split" / "model"
            runs.append(model)
        remote = self.root / "imported"
        shutil.copytree(runs[-1], remote)
        cfg = read(remote / "config.json")
        cfg["training_source"]["id"] = "asset:" + "a" * 64
        write_json(remote / "config.json", cfg)
        remote_before = snapshot(remote)
        rc = evaluate(Namespace(out=common, runtime=runtime, runs=[runs[0], remote], collection=None, dataset=None,
                                max_windows=2, threads=1))
        self.assertEqual(rc, 0)
        groups = make_report(common, "gyro_nn=legacy, mag_nn=legacy")
        self.assertEqual(len(groups["groups"]), 1)
        self.assertFalse(groups["omitted"])
        self.assertGreaterEqual(max(len(v) for v in groups["groups"][0]["tables"].values()), 2)
        self.assertEqual(snapshot(remote), remote_before)
        for path, state in models.items():
            self.assertEqual(state, snapshot(path))
        self.assertEqual(before, snapshot(runtime))

    def test_incomplete_metadata_is_archived(self):
        prepared = evaluation_source(self.runtime, self.root / "projection", collection=self.collection)
        job = self.root / "sensor"
        model = job / "model"
        model.mkdir(parents=True)
        (job / "worker.json").write_bytes(b"{")
        (job / "result.json").write_bytes(b"{")
        ckpt = model / "pretrain_selected.pt"
        ckpt.write_bytes(b"unfinished")
        (model / "config.json").write_bytes(b"{")
        with patch("checks.compare_options_smoke._execute", side_effect=ValueError("retry")):
            with self.assertRaisesRegex(ValueError, "retry"):
                _train_job(job, {}, prepared, None, {})
            self.assertTrue(list(job.parent.glob(".sensor.incomplete-*/model/pretrain_selected.pt")))
            model.mkdir()
            ckpt.write_bytes(b"new")
            write_json(model / "config.json", {})
            output = self.root / "eval_sensor"
            marker = output / ("model-" + sha256_file(ckpt)[:12])
            marker.mkdir(parents=True)
            (marker / "result.json").write_bytes(b"{")
            (output / "verified.json").write_bytes(b"{")
            with self.assertRaisesRegex(ValueError, "retry"):
                _eval_job(output, ckpt, self.runtime, self.collection, 2, 1, {}, "windows")
            self.assertTrue(list(output.parent.glob(".eval_sensor.incomplete-*/verified.json")))

    def test_feature_suite_and_resume(self):
        out = Path(os.environ.get("FEATURE_SMOKE_OUT", self.root / "features")).resolve()
        if not out.is_relative_to(PROJECT / ".tmp"):
            self.fail("시험 출력은 worktree의 .tmp 안에 두세요.")
        runtime = out.parent / "feature-runtime"
        collections = list((runtime / "collections").glob("*/manifest.json"))
        if collections:
            collection = read(collections[0])["id"]
        else:
            def windows(path, duration, splits, rotating, first):
                count = 4 if first else 8
                return _dataset(path, duration, [splits[0]] * count, rotating, 30 if first else 0)
            with patch("checks.compare_options_fixture._dataset", side_effect=windows):
                collection = make_runtime(runtime, duration=90)
        args = (runtime, collection, PROFILE, out)
        report = smoke(*args, suite="features")
        self.assertEqual(report["valid_windows"], 4)
        self.assertEqual(len(report["results"]), 2 + len(FEATURE_CASES))
        sources = {}
        for row in report["results"]:
            tasks = row["tasks"]
            self.assertTrue(all(t["state"] == "complete" for t in tasks.values()), (row["case"], tasks))
            if "sensor" in tasks:
                sources[row["gyro_nn"]] = tasks["sensor"]["checkpoint_sha256"]
                continue
            base = out / row["case"]
            request = read(base / "split" / "worker.json")["request"]
            self.assertEqual(request["pretrained_sha256"], sources[row["gyro_nn"]])
            self.assertEqual(request["rounds"], 6)
            measured = tasks["eval_split"]
            if row["feature_control"] == "batch_roll":
                self.assertIsNone(measured["agreement_max_rad"])
                self.assertIn("batch_roll", measured["agreement_skip_reason"])
                result = read(next((base / "eval_split").glob("model-*/result.json")))
                with np.load(base / "eval_split" / ("model-" + result["checkpoint_sha256"][:12]) / "attitude.npz",
                             allow_pickle=False) as saved:
                    self.assertEqual(saved["partner_window_ids"].tolist(), result["partner_window_ids"])
                    self.assertEqual(result["partner_window_ids"], result["window_ids"][1:] + result["window_ids"][:1])
            else:
                self.assertLessEqual(measured["agreement_max_rad"], 1e-9)
        with redirect_stdout(io.StringIO()):
            again = smoke(*args, suite="features")
        self.assertTrue(all(t["skipped"] for row in again["results"] for t in row["tasks"].values()))
        write_report(out, dict(report, resume_skipped=True))
        table = (out / "smoke.tsv").read_text(encoding="utf-8")
        self.assertEqual(len(table.splitlines()), 1 + sum(len(row["tasks"]) for row in report["results"]))
        self.assertIn("해당 없음", table)

    def test_failed_sensor_only_blocks_dependent_split(self):
        out = self.root / "isolated"
        def worker(folder, request, prepared, dependency, env):
            if request.get("gyro_nn") == "affine":
                raise ValueError("합성 워커 실패")
            folder.mkdir(parents=True)
            checkpoint = folder / "example.pt"
            checkpoint.write_bytes(b"model")
            return checkpoint, False

        stats = dict(rms_deg=1., agreement_max_rad=0.)
        with patch("checks.compare_options_smoke._train_job", side_effect=worker), \
                patch("checks.compare_options_smoke._eval_job", return_value=(stats, False)), \
                redirect_stdout(io.StringIO()):
            result = smoke(self.runtime, self.collection, PROFILE, out, threads=1, valid_windows=2,
                           modes=(("affine", "legacy"), ("legacy", "legacy")))
        failed, done = result["results"]
        self.assertEqual(failed["tasks"]["sensor"]["state"], "failed")
        self.assertEqual(failed["tasks"]["split"]["state"], "blocked")
        self.assertTrue(all(task["state"] == "complete" for task in done["tasks"].values()))

