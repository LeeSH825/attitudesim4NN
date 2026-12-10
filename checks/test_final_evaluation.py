"""선정 시점, 원본 PC에서의 자동 평가와 TEST 전수 개봉을 고정 자료에서 검사한다."""

from contextlib import closing
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from checks.batch_fixtures import isolated_layout
from checks.test_gracefo_test_evaluation import fixture, watch_opens
from srcs.datasets.metadata import sha256_file, write_json
from stage2_web import heldout_evaluation as heldout
from stage2_web.runs import RunStore


class FinalEvaluation(unittest.TestCase):
    def test_selected_checkpoint_required_before_opening(self):
        with isolated_layout() as layout:
            key = fixture(layout)
            root = layout.jobs / key / "data/stage3"
            with closing(RunStore(layout.runtime, start=False, layout=layout)) as store:
                manager = store.training
                model_id = "d" * 32
                manager.records[model_id] = dict(status="running")
                request = dict(run_id="web_stage9/" + model_id, checkpoint_sha256="a"*64,
                               dataset_id=key, manifest_sha256=sha256_file(root / "manifest.json"))
                with watch_opens(root / "windows/0004") as opens:
                    with self.assertRaisesRegex(ValueError, "체크포인트"):
                        heldout.evaluate(manager, request)
                    self.assertEqual(opens, [])
                    self.assertFalse((layout.runtime / "test-evaluations/openings.jsonl").exists())

    def test_raw_reference_audit_before_open_and_noise_choice(self):
        with isolated_layout() as layout:
            key = fixture(layout)
            root = layout.jobs / key / "data/stage3"
            manifest = json.loads((root / "manifest.json").read_bytes())
            profile, = manifest["profile_sigmas"]
            with closing(RunStore(layout.runtime, start=False, layout=layout)) as store:
                request = dict(method="raw_mekf", dataset_id=key, manifest_sha256=sha256_file(root / "manifest.json"),
                               start="direct", profile=profile)
                with watch_opens(root / "windows/0004") as opens:
                    with self.assertRaises(ValueError):
                        heldout.evaluate(store.training, request)
                    self.assertFalse(opens)
                    request["raw_noise"] = dict(mag=dict(mode="manual", value=.04), gyro=dict(mode="dataset"))
                    original = heldout._append_opening
                    def before_open(*args):
                        self.assertEqual(opens, [])
                        return original(*args)
                    with patch.object(heldout, "_append_opening", side_effect=before_open):
                        result = heldout.evaluate(store.training, request)
                    self.assertTrue(opens)
                self.assertEqual((result["state"], result["split"], result["window_ids"]), ("complete", "TEST", [4]))
                self.assertEqual(result["profile_sigmas"]["mag_uT"], .04)
                self.assertEqual(result["raw_noise"], request["raw_noise"])
                lines = (layout.runtime / "test-evaluations/openings.jsonl").read_text("utf-8").splitlines()
                self.assertEqual([json.loads(line)["id"] for line in lines], [result["id"]])

    def test_collection_evaluates_only_assigned_windows_even_on_unassigned_source(self):
        from srcs.datasets.collection_store import SCHEMA
        from checks.batch_fixtures import job
        from shutil import copytree

        with isolated_layout() as layout:
            key = fixture(layout)
            root = layout.jobs / key / "data/stage3"
            legacy = job(layout, "b" * 32)
            legacy_root = layout.jobs / legacy / "data/stage3"
            copytree(root, legacy_root)
            manifest = json.loads((legacy_root / "manifest.json").read_bytes())
            for row in manifest["records"]:
                row["split"] = "UNASSIGNED"
            manifest["schema"] = "bee-profile-data-v1"
            write_json(legacy_root / "manifest.json", manifest)
            profile, = manifest["profile_sigmas"]
            collection = "c" * 32
            directory = layout.collections / collection
            directory.mkdir(parents=True)
            members = []
            for dataset, path in ((key, root), (legacy, legacy_root)):
                row = json.loads((path / "manifest.json").read_bytes())["records"][-1]
                members.append(dict(id=dataset, split="TEST", epoch_utc=row["t0_utc"],
                               manifest_sha256=sha256_file(path / "manifest.json"),
                               protocol_sha256=sha256_file(path / "protocol.json"),
                               windows=[{k:row[k] for k in ("id", "start_s", "end_s")}]))
            write_json(directory / "manifest.json", dict(id=collection, name="시험 묶음",
                       schema=SCHEMA, members=members))
            with closing(RunStore(layout.runtime, start=False, layout=layout)) as store:
                request = dict(method="raw_mekf", source_kind="collection", source_id=collection,
                               manifest_sha256=sha256_file(directory / "manifest.json"), profile=profile, start="direct",
                               raw_noise=dict(gyro=dict(mode="dataset"), mag=dict(mode="dataset")))
                with watch_opens(legacy_root / "windows/0001") as unused:
                    result = heldout.evaluate(store.training, request)
                self.assertEqual(unused, [])
                self.assertEqual(result["windows"], 2)
                self.assertEqual([(m["dataset_id"], m["window_ids"]) for m in result["members"]],
                                 [(key, [4]), (legacy, [4])])
                for part in result["members"]:
                    self.assertTrue((Path(result["result_path"]).parent / part["directory"] / "attitude.npz").is_file())

    def test_training_node_without_original_waits_for_return(self):
        with isolated_layout() as layout:
            key = "d" * 32
            run = SimpleNamespace(id="web_stage9/" + key, checkpoint_sha256="2"*64,
                                  path=layout.runs / "web_stage9" / key / "best.pt")
            manager = SimpleNamespace(records={key: dict(cluster={"attempt_id": "고정"}, status="done")})
            with patch.object(heldout, "_trained", return_value=run), patch.object(heldout, "_origin",
                    side_effect=heldout._OriginalUnavailable("원본 없음")), patch.object(heldout, "_calculate") as calculate:
                status = heldout.evaluate_run(manager, run.id, run.checkpoint_sha256, automatic=True)
            self.assertEqual(status["state"], "awaiting_return")
            calculate.assert_not_called()

    def test_returned_checkpoint_uses_owner_queue_only(self):
        with isolated_layout() as layout:
            folder = layout.runs / "cluster" / ("e" * 32)
            folder.mkdir(parents=True)
            (folder / "config.json").write_text(json.dumps(dict(run_settings={"test_windows": 3})), "utf-8")
            run = SimpleNamespace(id="cluster/" + folder.name, checkpoint_sha256="1"*64, path=folder / "best.pt")
            manager = SimpleNamespace(pool=Mock())
            runtime = SimpleNamespace(training=manager)
            with patch.object(heldout, "_trained", return_value=run):
                with patch.object(heldout, "_origin", side_effect=ValueError("원본 없음")):
                    heldout.returned_model(runtime, run.id)
                    manager.pool.submit.assert_not_called()
                with patch.object(heldout, "_origin", return_value=("dataset", "원본", "f"*64)):
                    heldout.returned_model(runtime, run.id)
                    heldout.returned_model(runtime, run.id)
                manager.pool.submit.assert_called_once_with(heldout.evaluate_run, manager, run.id,
                                                            run.checkpoint_sha256, automatic=True)

    def test_sender_withholds_fixed_windows_and_registered_archive(self):
        from zipfile import ZipFile
        from stage2_web.cluster import artifact_scanners as scanners, provider
        from stage2_web.cluster.errors import ClusterError

        with isolated_layout() as layout:
            key = fixture(layout)
            directory = layout.jobs / key
            root = directory / "data/stage3"
            with closing(RunStore(layout.runtime, start=False, layout=layout)) as store:
                ctx = SimpleNamespace(store=store, state_root=layout.state)
                with watch_opens(root / "windows/0004") as opens:
                    self.assertTrue(scanners._generation_withheld(ctx, directory, key))
                    for kind, path, rel in (("dataset", root, "windows/0004/truth.npz"),
                                            ("generation", directory, "results.zip")):
                        with self.assertRaises(ClusterError):
                            provider._file_path(ctx, path, {"kind": kind, "local_id": key}, {"path": rel})
                    self.assertEqual(opens, [])
                with ZipFile(directory / "results.zip", "w") as archive:
                    archive.writestr("summary.json", "{}")
                self.assertFalse(scanners._generation_withheld(ctx, directory, key))

    def test_scenario_assigned_test_cannot_be_transferred_as_separate_asset(self):
        from stage2_web.cluster import artifact_scanners as scanners, provider
        from stage2_web.cluster.errors import ClusterError

        with isolated_layout() as layout:
            key = fixture(layout)
            directory = layout.jobs / key
            root = directory / "data/stage3"
            doc = json.loads((root / "manifest.json").read_bytes())
            for row in doc["records"]:
                row["split"] = "UNASSIGNED"
            write_json(root / "manifest.json", dict(doc, schema="bee-profile-data-v1", window_policy="scenario_group"))
            write_json(root / "split_lock.json", {"window_policy": "scenario_group", "test": []})
            with closing(RunStore(layout.runtime, start=False, layout=layout)) as store:
                ctx = SimpleNamespace(store=store, state_root=layout.state)
                self.assertFalse(scanners._generation_withheld(ctx, directory, key))
                collection = layout.collections / ("f" * 32)
                collection.mkdir(parents=True)
                member = dict(id=key, manifest_sha256=sha256_file(root / "manifest.json"), split="TEST")
                write_json(collection / "manifest.json", {"members": [member]})
                with watch_opens(root / "windows") as opens:
                    self.assertEqual(scanners._dataset(ctx, key)["reason"], "heldout_files")
                    self.assertTrue(scanners._generation_withheld(ctx, directory, key))
                    with self.assertRaises(ClusterError):
                        provider._file_path(ctx, root, {"kind":"dataset", "local_id":key},
                                            {"path":"windows/0001/truth.npz"})
                    self.assertEqual(opens, [])

    def test_cli_best_needs_last_validation_and_its_selected_round(self):
        with isolated_layout() as layout:
            model = layout.runs / "보호 시험"
            model.mkdir(parents=True)
            write_json(model / "config.json", {"rounds": 3})
            path = model / "validation.jsonl"
            first = dict(round=1, eligible=True, mean_rms_deg=2)
            path.write_bytes((json.dumps(first) + "\n").encode())
            with self.assertRaisesRegex(ValueError, "마지막 VALID"):
                heldout._require_final_selection(model, 1)
            with path.open("ab") as stream:
                stream.write((json.dumps(dict(first, round=3, mean_rms_deg=1)) + "\n").encode())
            with self.assertRaisesRegex(ValueError, "체크포인트"):
                heldout._require_final_selection(model, 1)
            heldout._require_final_selection(model, 3)
