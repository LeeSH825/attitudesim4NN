"""실측 필터 잡음과 그 출처를 저장하고 기존 v2 실행·전송 경로로 읽는다."""

from contextlib import ExitStack, nullcontext
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from checks.stage2_artifact_cases import test_context
from checks.test_gracefo_import import PROFILE, fixed_extract
from srcs.datasets import gracefo_import as importer
from srcs.datasets.metadata import sha256_file
from srcs.filters.mekf import sensor_variances
from srcs.sensors.profiles import GRACEFO_SATELLITES
from srcs.training.data import TrainingData
from stage2_web import filter_data, stage9_sources
from stage2_web.cluster import artifact_scanners, artifacts, training_spec
from stage2_web.cluster.cache_validation import verify_tree


NOISE_FILES = Path(__file__).resolve().parents[1] / "scripts" / "gracefo"
GYRO_SOURCE = "제조사 각도 랜덤워크 0.0016 °/√h, 8 Hz 표본당 σ · 조정 세션 추천 2026-12-09"
MAG_SOURCE = "TRAIN 역산(보정 후 잔차 세 축 RMS) · 조정 세션 추천 2026-12-09"


class GracefoNoise(unittest.TestCase):
    def test_noise_files_use_sample_sigmas(self):
        gyro = math.radians(.0016 / 60 * math.sqrt(8))
        for satellite, rms_nT in (("GF1", 58.34068384521848), ("GF2", 61.712792379363165)):
            with self.subTest(satellite=satellite):
                measured = json.loads((NOISE_FILES / f"filter_noise_{satellite}.json").read_bytes())
                self.assertEqual(importer._sigmas(measured), {
                    "gyro_rad_s": gyro, "mag_uT": rms_nT / math.sqrt(3) / 1000, "gyro_source": GYRO_SOURCE, "mag_source": MAG_SOURCE})

    def test_noise_source_is_required_and_preserved(self):
        values = {"gyro_rad_s": .001, "mag_uT": .05}
        sources = dict(gyro_source="자이로", mag_source="자력계")
        for noise in (values, dict(values, source="자료"), dict(values, gyro_source=None, mag_source="출처"),
                      dict(values, gyro_source="출처", mag_source="  "), dict(values, **sources, note="설명"),
                      {**values, **sources, "gyro_rad_s": True}):
            with self.subTest(noise=noise), self.assertRaisesRegex(ValueError, "잡음"):
                importer._sigmas(noise)
        v1 = {"schema": "bee-profile-data-v1", "profile_sigmas": {PROFILE: values}}
        self.assertEqual(list(stage9_sources._profiles(v1)[PROFILE].items()), list(values.items()))
        source = " 사용자가 지정한 출처 "
        self.assertEqual(importer._sigmas(dict(values, gyro_source=source, mag_source=source))["gyro_source"], source)
        self.assertEqual(importer._sigmas(None), {"gyro_rad_s": None, "mag_uT": None, "status": "미정"})

    def test_bundle_keeps_arrays_and_noise_consumers_agree(self):
        with TemporaryDirectory(dir=os.environ["TEMP"]) as temporary:
            root = Path(temporary)
            fixed_extract(root)
            entries = importer._source_records(root, "GF1")
            pending = importer._write_bundle(entries, root / "미정", "GF1", None)
            noise = json.loads((NOISE_FILES / "filter_noise_GF1.json").read_bytes())
            bundle = root / "승인"
            measured = importer._write_bundle(entries, bundle, "GF1", noise)
            self.assertEqual(measured["profile_sigmas"][PROFILE], noise)
            self.assertEqual({k: v for k, v in measured.items() if k != "profile_sigmas"},
                             {k: v for k, v in pending.items() if k != "profile_sigmas"})
            self.assertEqual(TrainingData(bundle, PROFILE).sigmas, noise)
            self.assertEqual(sensor_variances(noise), (noise["gyro_rad_s"]**2, noise["mag_uT"]**2))
            filter_data.validate_input_profiles(measured, PROFILE, PROFILE)
            sources = dict(measured, profile_sigmas={PROFILE: dict(noise, mag_source="독립 시험 기록")})
            same = stage9_sources._profiles(measured)
            other = stage9_sources._profiles(sources)
            self.assertEqual(stage9_sources.common_profile_sigmas(None, same), {PROFILE: noise})
            self.assertEqual(stage9_sources.common_profile_sigmas(same, same), {PROFILE: noise})
            numeric = {PROFILE: {k: noise[k] for k in ("gyro_rad_s", "mag_uT")}}
            for left, right in ((same, other), (other, same)):
                self.assertEqual(stage9_sources.common_profile_sigmas(left, right),
                                 {PROFILE: dict(numeric[PROFILE], gyro_source=noise["gyro_source"])})
            for left, right in ((numeric, same), (same, numeric)):
                self.assertEqual(stage9_sources.common_profile_sigmas(left, right), numeric)
            changed = {PROFILE: dict(noise, mag_uT=.2)}
            self.assertEqual(stage9_sources.common_profile_sigmas(same, changed), {})
            with self.assertRaisesRegex(ValueError, "필터 잡음"):
                TrainingData(root / "미정", PROFILE)
            with self.assertRaisesRegex(ValueError, "필터 잡음"):
                filter_data.validate_input_profiles(pending, PROFILE, PROFILE)
            with self.assertRaisesRegex(ValueError, "필터 잡음"):
                sensor_variances(pending["profile_sigmas"][PROFILE])

            ctx = test_context(root)
            key = "a" * 32
            with patch.object(artifact_scanners, "_dataset_location", return_value=(bundle, "승인", "project")):
                item = artifact_scanners._dataset(ctx, key)
            self.assertTrue(item["usable_for_training"], item.get("reason"))
            self.assertTrue(item["summary"]["gracefo_measured"])
            wire = json.loads((ctx.exports / "manifests" / (item["asset"]["asset_id"] + ".json")).read_bytes())
            provenance = bundle / "orbit_export" / "provenance.json"
            provenance.parent.mkdir()
            provenance.write_bytes((ctx.exports / "dataset" / key / "provenance.json").read_bytes())
            verify_tree(bundle, wire, None)

    def test_collection_projection_records_common_source(self):
        noise = json.loads((NOISE_FILES / "filter_noise_GF1.json").read_bytes())
        with TemporaryDirectory(dir=os.environ["TEMP"]) as temporary:
            root = Path(temporary)
            fixed_extract(root)
            entries = importer._source_records(root, "GF1")
            for case, second_source in enumerate((noise["mag_source"], "다른 출처")):
                members, datasets = [], {}
                for i, split in enumerate(("TRAIN", "VALID")):
                    key = f"{case}-{split}"
                    directory = root / key
                    sigmas = noise if split == "TRAIN" else dict(noise, mag_source=second_source)
                    manifest = importer._write_bundle(entries, directory, "GF1", sigmas)
                    row = manifest["records"][i]
                    members.append(dict(id=key, split=split, window_s=70,
                                        manifest_sha256=sha256_file(directory / "manifest.json"),
                                        windows=[{k: row[k] for k in ("id", "start_s", "end_s")}]))
                    datasets[key] = directory, manifest, {}
                collection = dict(name="시험 묶음", id="공통", version=1, preview_token="고정", members=members)
                stage = root / f"투영{case}"
                stage.mkdir()

                def open_member(store, key):
                    return nullcontext(datasets[key])

                with (self.subTest(source=second_source),
                      patch.object(stage9_sources, "read_collection", return_value=nullcontext(collection)),
                      patch.object(stage9_sources, "open_dataset", side_effect=open_member),
                      stage9_sources.training_source(None, "collection", "공통", stage=stage) as (_, folder, _)):
                    projected = json.loads((folder / "manifest.json").read_bytes())
                    expected = noise if second_source == noise["mag_source"] else {k: v for k, v in noise.items() if k != "mag_source"}
                    self.assertEqual(projected["profile_sigmas"], {PROFILE: expected})
                    self.assertEqual(projected["source_manifests"], {m["id"]: m["manifest_sha256"] for m in members})

    def test_all_validation_windows_in_local_and_remote_training(self):
        from srcs.datasets.collection_split import fingerprint
        from srcs.datasets.metadata import write_json
        from stage2_web import collections
        from stage2_web.valid_evaluation import _validation_ids

        with TemporaryDirectory(dir=os.environ["TEMP"]) as temporary, ExitStack() as stack:
            root = Path(temporary)
            fixed_extract(root)
            folder = root / "GF1"
            sample = json.loads((folder / "0002.json").read_bytes())
            valid_ids = list(range(2, 21))
            for i in valid_ids[1:]:
                doc = dict(sample, id=i, t0_gps=i * 70, start_s=i * 70, end_s=(i + 1) * 70)
                write_json(folder / f"{i:04d}.json", doc)
                (folder / f"{i:04d}.npz").write_bytes((folder / "0002.npz").read_bytes())
            report = json.loads((root / "extraction.json").read_bytes())
            report["windows"]["GF1"]["VAL"] = len(valid_ids)
            write_json(root / "extraction.json", report)
            dataset = root / "고정자료"
            noise = json.loads((NOISE_FILES / "filter_noise_GF1.json").read_bytes())
            manifest = importer._write_bundle(importer._source_records(root, "GF1"), dataset, "GF1", noise)
            # 예전에 축소한 선택 목록이 있어도 고정된 VAL 분할에서 다시 센다.
            lock = json.loads((dataset / "split_lock.json").read_bytes())
            lock["validation_selection_ids"] = valid_ids[:4]
            write_json(dataset / "split_lock.json", lock)
            manifest["split_sha256"] = sha256_file(dataset / "split_lock.json")
            write_json(dataset / "manifest.json", manifest)
            ds = TrainingData(dataset, PROFILE, cache_mib=0)
            self.assertEqual(ds.validation_ids, valid_ids)
            self.assertEqual(_validation_ids(ds, 1), valid_ids)
            stack.enter_context(patch.object(stage9_sources, "open_dataset", side_effect=lambda *_:
                                             nullcontext((dataset, manifest, {"label": "고정자료"}))))
            with stage9_sources.training_source(None, "dataset", "고정자료") as (single, _, _):
                self.assertEqual(single["validation_windows"], len(valid_ids))
            ctx = test_context(root)
            stack.enter_context(patch.object(artifact_scanners, "_dataset_location",
                                             return_value=(dataset, "고정자료", "project")))
            origin = artifact_scanners._dataset(ctx, "a" * 32)
            self.assertEqual(origin["summary"]["validation_windows"], len(valid_ids))
            self.assertEqual(origin["summary"]["fingerprint"], single["fingerprint"])
            members = []
            for split, key in (("TRAIN", "a" * 32), ("VALID", "b" * 32)):
                windows = [{k: row[k] for k in ("id", "start_s", "end_s")} for row in manifest["records"]
                           if row["split"] == ("VAL" if split == "VALID" else split)]
                members.append(dict(id=key, split=split, window_s=70, windows=windows,
                                    manifest_sha256=single["manifest_sha256"]))
            members.append(dict(id="d" * 32, split="TEST", windows=[dict(id=1)]))
            collection = dict(name="시험", id="c" * 32, version=1, preview_token="고정", members=members)
            stack.enter_context(patch.object(stage9_sources, "read_collection",
                                             side_effect=lambda *_: nullcontext(collection)))
            with stage9_sources.training_source(None, "collection", collection["id"], stage=root) as (local, projection, roots):
                projected = TrainingData(projection, PROFILE, cache_mib=0, member_roots=roots)
                self.assertEqual(projected.validation_ids, projected.ids("VALID"))
                self.assertEqual(len(projected.validation_ids), len(valid_ids))
                self.assertEqual(_validation_ids(projected, 2), projected.validation_ids)
                self.assertNotEqual(local["fingerprint"], fingerprint([collection["id"], collection["preview_token"]]))
            stack.enter_context(patch.object(collections, "get_collection", return_value=collection))
            publish = stack.enter_context(patch.object(artifact_scanners, "_simple_files"))
            stack.enter_context(patch.object(artifact_scanners, "_dataset_path", return_value=dataset))
            stack.enter_context(patch.object(artifact_scanners, "_dataset_observation", return_value=origin))
            remote = artifact_scanners._collection(ctx, collection["id"])[-1]
            self.assertTrue(remote["usable_for_training"])
            self.assertEqual(remote["summary"]["validation_windows"], len(valid_ids))
            self.assertEqual(remote["summary"]["fingerprint"], local["fingerprint"])
            self.assertEqual(set(publish.call_args.args[-1]), {"a" * 32, "b" * 32})
            self.assertEqual(remote["summary"]["test_windows"], 1)
            from checks.compare_options_source import _local_collection
            with patch("checks.compare_options_source.get_collection", return_value=collection):
                self.assertEqual(_local_collection(ctx.store, collection["id"], local["fingerprint"]), collection)
            historical = fingerprint([collection["id"], collection["preview_token"]])
            self.assertEqual(remote["summary"]["previous_selection_fingerprint"], historical)
            historical_stage = root / "이전모델"
            historical_stage.mkdir()
            with stage9_sources.training_source(None, "collection", collection["id"], stage=historical_stage,
                                                evaluation_fingerprint=historical) as (recorded, projection, roots):
                old = TrainingData(projection, PROFILE, cache_mib=0, member_roots=roots)
                self.assertEqual(recorded["fingerprint"], historical)
                self.assertEqual(len(json.loads((projection / "split_lock.json").read_bytes())["validation_selection_ids"]), 16)
                self.assertEqual(old.validation_ids, old.ids("VALID"))
                self.assertEqual(len(_validation_ids(old, 1)), len(valid_ids))

            from stage2_web.stage9_jobs import TrainingJobs
            from stage2_web.cluster.errors import ClusterError
            from stage2_web.cluster.training_exec import _check_model
            from types import SimpleNamespace

            stack.enter_context(patch("stage2_web.stage9_jobs.ThreadPoolExecutor.submit"))
            manager = TrainingJobs(ctx.store, root / "학습", start=False)
            stack.callback(manager.close)
            payload = dict(name="전체 VAL", methods=["c3"], start="raw60", source_kind="collection",
                           source_id=collection["id"], profile=PROFILE, threads=1, batch=1, passes=1,
                           rounds=1, cache_mib=0, validate_every=1, gyro_cnn_scale_deg_s=[.0002] * 3,
                           attitude_scale_deg=.2)
            group = manager.create_group(payload)
            response = manager.get_group(group["id"])
            self.assertEqual(response["source"]["validation_windows"], len(valid_ids))
            self.assertEqual(response["jobs"][0]["gracefo"]["satellite"], "GF1")
            self.assertEqual(response["jobs"][0]["source"]["validation_windows"], len(valid_ids))
            asset_source = dict(local, asset_id="고정")
            run = SimpleNamespace(kind="sensor", profile=PROFILE, options={}, gyro_nominal_hz=8,
                                  training_source=asset_source, validation_window_count=16)
            with self.assertRaises(ClusterError):
                _check_model(run, asset_source, projected, PROFILE, {})
            run.validation_window_count = len(valid_ids)
            _check_model(run, asset_source, projected, PROFILE, {})

    def test_validation_selection_keeps_archived_bee_identity(self):
        import numpy as np
        from srcs.datasets.collection_split import fingerprint
        from srcs.datasets.split import archived_validation_indices, collection_validation_indices

        selected = list(np.linspace(0, 22, 16, dtype=int))
        self.assertEqual(archived_validation_indices([(False, 11), (False, 12)]), selected)
        self.assertEqual(collection_validation_indices([(False, 11), (False, 12)]), list(range(23)))
        identity = dict(id="기존", preview_token="자료")
        self.assertEqual(fingerprint(stage9_sources.collection_identity(identity, selected)), fingerprint(["기존", "자료"]))
        mixed = collection_validation_indices([(False, 11), (True, 7), (False, 12)])
        self.assertEqual(mixed, list(range(30)))

    def test_new_experiment_choices_keep_fixed_models(self):
        from stage2_web.experiment_metrics import matrix_response

        def model(name, sensor=False, **settings):
            return dict(id=name, label=name, checkpoint_sha256="a" * 64, profile=PROFILE, sensor_nn=sensor,
                        kind="split", features=False, joint=False, options=settings)

        fixed = dict(gyro_nn="legacy_uncapped", mag_nn="legacy")
        good = [model("원시"), model("보정", True, **fixed),
                model("작은망", True, **fixed, mag_gate="mlp", mag_gate_training="frozen"),
                model("로그선형", True, **fixed, mag_gate="log_linear", mag_gate_training="frozen")]
        hidden = [dict(model("특징", True, **fixed), features=True), dict(model("연계", True, **fixed), joint=True),
                  model("방향", True, gyro_nn="legacy_uncapped", mag_nn="direction"),
                  model("제한", True, gyro_nn="affine_cnn"),
                  model("미세조정", True, **fixed, mag_gate="mlp", mag_gate_training="finetune")]
        params = dict(gyro_profile=PROFILE, mag_profile=PROFILE, include_stage9="true", split="TEST")
        with patch("stage2_web.experiment_metrics.filter_options",
                   return_value=dict(stage9_runs=good + hidden, stage9_warnings=[])):
            conditions = matrix_response(params)["conditions"]
        self.assertEqual({c["stage9"]["id"] for c in conditions if "stage9" in c}, {r["id"] for r in good})
        self.assertEqual({c["id"] for c in conditions if "stage9" not in c}, {"mekf-direct-raw", "mekf-raw60-raw"})

    def test_requested_comparison_sigma_and_recorded_window(self):
        from types import SimpleNamespace

        from checks.batch_fixtures import isolated_layout
        from checks.test_gracefo_import import TEST_FILTER_NOISE
        from stage2_web import experiments
        from stage2_web.experiment_metrics import matrix_response
        from stage2_web.filter_options import DEFAULT_GYRO_SIGMA_RAD_S, DEFAULT_MAG_SIGMA_UT

        with isolated_layout() as layout, ExitStack() as resources:
            root = layout.state.parent / "실측"
            fixed_extract(layout.state.parent, splits=("TRAIN", "TEST"))
            manifest = importer._write_bundle(importer._source_records(layout.state.parent, "GF1"), root, "GF1",
                                              TEST_FILTER_NOISE)
            row = manifest["records"][1]
            member = dict(id="실측", label="고정 자료", scenario_id="시험", window_s=70, split="TEST",
                          manifest_sha256=sha256_file(root / "manifest.json"), protocol_sha256=manifest["protocol_sha256"],
                          windows=[{k: row[k] for k in ("id", "start_s", "end_s")}])
            collection = dict(id="시험", name="시험 묶음", version=1, members=[member],
                              groups=[{"id": "그룹", "dataset_ids": ["실측"]}])
            layout.experiments.parent.mkdir(parents=True, exist_ok=True)
            manager = experiments.ExperimentManager(SimpleNamespace(folder=layout.runtime, layout=layout))
            resources.callback(manager.close)
            base = dict(name="잡음 비교", collection_id="시험", split="TEST", reference_id="mekf-direct-raw", workers=1)
            options = dict(gyro_profile=PROFILE, mag_profile=PROFILE)
            from stage2_web.evaluation_noise import train_rms
            ref = train_rms(root, manifest, PROFILE, PROFILE)
            self.assertAlmostEqual(ref["mag_uT"], .1)
            self.assertEqual(ref["gyro_rad_s"], 0)
            base["conditions"] = [c for c in matrix_response(dict(options, split="TEST"))["conditions"]
                                  if c["id"] == base["reference_id"]]
            with (patch.object(experiments, "get_collection", return_value=collection),
                  patch.object(experiments, "open_dataset", side_effect=lambda *_: nullcontext((root, manifest, {}))),
                  patch.object(manager, "_running", return_value=True)):
                with self.assertRaisesRegex(ValueError, "잡음을 각각"):
                    manager.preview(base)
                for choice in ("dataset", "manual"):
                    selection = dict(gyro=dict(mode=choice), mag=dict(mode=choice))
                    if choice == "manual":
                        selection["gyro"]["value"] = DEFAULT_GYRO_SIGMA_RAD_S
                        selection["mag"]["value"] = DEFAULT_MAG_SIGMA_UT
                    spec = manager.create(dict(base, raw_noise=selection))
                    from stage2_web.heldout_evaluation import _read_history
                    self.assertEqual(len(_read_history(manager.store, member["manifest_sha256"])), int(choice == "manual"))
                    manager._run(spec)
                    result, = manager.rows(spec["id"])
                    self.assertEqual(result["status"], "done", result.get("error"))
                    expected_mag = TEST_FILTER_NOISE["mag_uT"] if choice == "dataset" else DEFAULT_MAG_SIGMA_UT
                    expected_gyro = TEST_FILTER_NOISE["gyro_rad_s"] if choice == "dataset" else DEFAULT_GYRO_SIGMA_RAD_S
                    self.assertEqual(result["filter_sigmas"], dict(gyro_sigma_rad_s=expected_gyro, mag_sigma_uT=expected_mag))
                    self.assertEqual(result["filter_noise_source"]["mag_source"],
                                     TEST_FILTER_NOISE["mag_source"] if choice == "dataset" else "직접 입력")
                    self.assertEqual(spec["raw_noise"], selection)

    def test_replay_profile_names_in_remote_paths_and_requests(self):
        digest = "a" * 64
        source = dict(kind="dataset", origin_node_id="11111111-1111-4111-8111-111111111111", origin_local_id="fixture",
                      fingerprint=digest, manifest_sha256=digest, split_sha256=digest, gyro_nominal_hz=8)
        settings = dict(batch=1, threads=1, cache_mib=0, pretrain_updates=1)
        for profile in GRACEFO_SATELLITES:
            with self.subTest(profile=profile):
                path = f"windows/0001/{profile}.npz"
                self.assertEqual(artifacts.validate_path(path), path)
                for wrong in (f"{profile}.npz", path.replace("0001", "old"), path.replace(" · ", " / ")):
                    with self.assertRaises(artifacts.UnsupportedPath):
                        artifacts.validate_path(wrong)
                inputs = {"source": digest}
                single = dict(settings, mode="sensor", profile=profile, features=False)
                training_spec.validate("train_single", inputs, dict(name="요청", source=source, training=single))
                training_spec.validate("train_group", inputs, dict(name="요청", source=source, profile=profile,
                                                                  training=settings, methods=["c2"]))


if __name__ == "__main__":
    unittest.main()
