"""전체 검증 창 선택, 잠긴 TEST의 원격 제외, 실행 설정 기록을 확인한다."""

import json
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from checks.stage2_artifact_cases import dataset, json_file, test_context
from srcs.datasets.collection_split import fingerprint
from srcs.datasets.metadata import sha256_file
from srcs.datasets.split import archived_validation_indices, collection_validation_indices
from srcs.training.data import TrainingData
from srcs.training.options import validate_feature_options
from srcs.training.runner import _config
from stage2_web import stage9_jobs, stage9_sources
from stage2_web.cluster import artifact_scanners


def fixture(path, *, test_ids=(24,)):
    path.mkdir(parents=True, exist_ok=True)
    train, valid = [0], list(range(1, 24))
    lock = dict(train=train, valid=valid, test=list(test_ids), guard=[], window_s=80,
                validation_selection_ids=[valid[i] for i in archived_validation_indices([(False, len(valid))])])
    json_file(path / "split_lock.json", lock)
    rows = [dict(id=i, split=split) for split, ids in
            (("TRAIN", train), ("VAL", valid), ("TEST", test_ids)) for i in ids]
    profile = "common"
    manifest = dict(schema="bee-profile-data-v1", window_s=80, records=rows,
                    split_sha256=sha256_file(path / "split_lock.json"),
                    sensor_profiles={"gyro": [profile], "mag": [profile]},
                    profile_sigmas={profile: dict(gyro_rad_s=.001, mag_uT=.02)})
    json_file(path / "manifest.json", manifest)
    return lock, manifest, TrainingData(path, profile, cache_mib=0)


class TrainingPartitions(unittest.TestCase):
    def test_fixed_split_and_recorded_selection(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            lock, manifest, data = fixture(root)
            self.assertEqual(data.validation_ids, lock["valid"])
            self.assertEqual(len(data.validation_ids), 23)
            with self.assertRaisesRegex(PermissionError, "TEST"):
                data.window(lock["test"][0])
            options = validate_feature_options({"seed": 73}, features=False, joint=False)
            cfg = _config(data, 1, 1, options, features=False, record_web_options=False)
            self.assertEqual(cfg["run_settings"], dict(
                mag_nn="legacy", seed=73, validation_windows=23, test_windows=1,
                gyro_rad_s=.001, mag_uT=.02, gyro_source="데이터셋 profile_sigmas", mag_source="데이터셋 profile_sigmas"))
            base = [sha256_file(root / "manifest.json"), sha256_file(root / "split_lock.json")]
            with patch.object(stage9_sources, "open_dataset", return_value=nullcontext((root, manifest, {"label": "시험"}))):
                with stage9_sources.training_source(None, "dataset", "one") as (now, _, _):
                    self.assertEqual((now["validation_windows"], now["test_windows"]), (23, 1))
                    self.assertNotEqual(now["fingerprint"], fingerprint(base))
                with stage9_sources.training_source(None, "dataset", "one", evaluation_fingerprint=fingerprint(base)) as (old, _, _):
                    self.assertEqual((old["validation_windows"], old["fingerprint"]), (16, fingerprint(base)))

    def test_training_needs_test_and_unavailable_reason(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            lock, manifest, data = fixture(root, test_ids=())
            with self.assertRaisesRegex(ValueError, "TEST 창이 없어"):
                _config(data, 1, 1, validate_feature_options(None, features=False, joint=False), features=False, record_web_options=False)
            with patch.object(stage9_sources, "open_dataset", return_value=nullcontext((root, manifest, {"label": "시험"}))):
                with stage9_sources.training_source(None, "dataset", "one", describe=True) as (source, _, _):
                    self.assertIn("TEST 창이 없어", source["unavailable_reason"])
                    with self.assertRaisesRegex(ValueError, "TEST 창이 없어"):
                        stage9_jobs._settings({}, source)

    def test_all_members_and_recorded_history(self):
        sizes = [(False, 11), (True, 7), (False, 12)]
        now = collection_validation_indices(sizes)
        self.assertEqual(now, list(range(30)))
        collection = dict(id="묶음", preview_token="분할")
        self.assertNotEqual(stage9_sources.collection_identity(collection, now),
                            stage9_sources.collection_identity(collection, archived_validation_indices(sizes)))
        manager = SimpleNamespace(lock=RLock(), model_evaluations={}, records={"이전": dict(
            run_id="model", source={"validation_windows": 16}, status="done", result={})})
        doc = stage9_jobs.TrainingJobs.get(manager, "이전")
        self.assertIsNone(doc["run_settings"])
        self.assertEqual(doc["legacy_selection"], "16창 선택")
        self.assertNotIn("run_settings", manager.records["이전"])

    def test_imported_record_from_archived_config(self):
        from srcs.configs.paths import StorageLayout
        from stage2_web.training_curves import imported_curve_runs

        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            layout = StorageLayout(base / "runtime", base)
            folder = layout.runs / "cluster" / ("e" * 32)
            json_file(folder / "config.json", {"selected_validation_windows": 16})
            saved = (folder / "config.json").read_bytes()
            model = SimpleNamespace(label="이전 실행", training_source=None)
            with patch("stage2_web.stage9_checkpoints.inspect_checkpoint", return_value=model):
                result, = imported_curve_runs(SimpleNamespace(layout=layout))
            self.assertIsNone(result.get("run_settings"))
            self.assertEqual(result["legacy_selection"], "16창 선택")
            self.assertEqual((folder / "config.json").read_bytes(), saved)

    def test_standalone_final_checkpoint_evaluates_without_training(self):
        import torch
        from checks.compare_options_fixture import PROFILE, _dataset
        from checks.test_gracefo_test_evaluation import watch_opens
        from srcs.filters.split_gain import build_gain
        from stage2_web.heldout_evaluation import evaluate_standalone

        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            root, out = base / "data", base / "run"
            _dataset(root, 70, ("TRAIN", "VAL", "TEST"), rotating=True)
            manifest_path = root / "manifest.json"
            manifest = json.loads(manifest_path.read_bytes())
            manifest["sensor_profiles"] = {"gyro": [PROFILE], "mag": [PROFILE]}
            json_file(manifest_path, manifest)
            data = dict(profile=PROFILE, manifest_sha256=sha256_file(manifest_path),
                        split_sha256=sha256_file(root / "split_lock.json"))
            config = dict(dataset=data, rounds=1, window_s=70, features=False, sensor_nn=False, joint=False)
            json_file(out / "config.json", config)
            (out / "validation.jsonl").write_text('{"round":1,"eligible":true,"mean_rms_deg":0}\n', "utf-8")
            norm = dict(fieldscale=35., alpha=1.)
            gain = build_gain(norm, seed=11)
            torch.save(dict(norm=norm, gain=gain.state_dict(), sensor=None, round=1), out / "best.pt")
            with watch_opens(root / "windows/0002") as opens:
                json_file(manifest_path, dict(manifest, name="다른 자료"))
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    evaluate_standalone(root, out)
                self.assertFalse(opens)
                json_file(manifest_path, manifest)
                result = evaluate_standalone(root, out)
                self.assertTrue(opens)
            self.assertEqual((result["split"], result["state"], result["windows"]), ("TEST", "complete", 1))
            self.assertEqual(Path(result["result_path"]).parent.parent, out / "test-evaluations")
            self.assertEqual(json.loads((out / "test-evaluation.json").read_bytes()), result)
            opened = json.loads((out / "test-evaluations/openings.jsonl").read_text("utf-8"))
            self.assertEqual(opened["checkpoint_sha256"], sha256_file(out / "best.pt"))

    def test_cli_evaluates_only_after_completion(self):
        import io
        import sys
        from contextlib import ExitStack, redirect_stdout, redirect_stderr
        from srcs.training.__main__ import main

        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            json_file(out / "config.json", dict(threads=1, dataset=dict(profile="시험"), cache_mib=0))
            for command in ("train", "pretrain", "resume"):
                with self.subTest(command=command), ExitStack() as stack:
                    stack.enter_context(redirect_stdout(io.StringIO()))
                    stack.enter_context(redirect_stderr(io.StringIO()))
                    stack.enter_context(patch.object(sys, "argv", ["training", command, str(out), str(out)]))
                    stack.enter_context(patch("srcs.training.data.TrainingData"))
                    name = "resume_training" if command == "resume" else command
                    result = out / "pretrain_selected.pt" if command == "pretrain" else {
                        "rounds": 1, "best_round": 1, "best_rms_deg": .1}
                    order = []
                    def complete(*args, **kwargs):
                        order.append("선정")
                        return result
                    def evaluate(*args):
                        order.append("TEST")
                        return {}
                    stack.enter_context(patch("srcs.training.runner." + name, side_effect=complete))
                    finish = stack.enter_context(patch("stage2_web.heldout_evaluation.evaluate_standalone", side_effect=evaluate))
                    main()
                    finish.assert_called_once_with(out, out)
                    self.assertEqual(order, ["선정", "TEST"])

    def test_transfer_excludes_test_files_before_they_are_opened(self):
        with TemporaryDirectory() as tmp:
            ctx = test_context(Path(tmp))
            key = "ab" * 16
            root = dataset(ctx, key)
            lock = json.loads((root / "split_lock.json").read_bytes())
            lock.update(valid=[2], test=[3], guard=[1])
            json_file(root / "split_lock.json", lock)
            manifest = json.loads((root / "manifest.json").read_bytes())
            manifest.update(split_sha256=sha256_file(root / "split_lock.json"))
            heldout = json.loads(json.dumps(manifest["records"][2]).replace("windows/0002/", "windows/0003/"))
            heldout.update(id=3, split="TEST", start_s=240, end_s=320)
            manifest["records"].append(heldout)
            json_file(root / "manifest.json", manifest)
            item = artifact_scanners._dataset(ctx, key)
            files = json.loads((ctx.exports / "manifests" / (item["asset"]["asset_id"] + ".json")).read_bytes())["files"]
            self.assertFalse(any(row["path"].startswith("windows/0003/") for row in files))
            self.assertTrue(any(row["path"].startswith("windows/0002/") for row in files))
            self.assertEqual(item["summary"]["test_windows"], 1)
