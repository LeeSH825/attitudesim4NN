"""실측 필터 잡음과 그 출처를 저장하고 기존 v2 실행·전송 경로로 읽는다."""

from contextlib import nullcontext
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
APPROVAL = "TRAIN 역산, 조정 세션 추천 → 사용자 승인 2026-12-09"


class GracefoNoise(unittest.TestCase):
    def test_approved_files_use_sample_sigmas(self):
        gyro = math.radians(.0016 / 60 * math.sqrt(8))
        for satellite, rms_nT in (("GF1", 58.34068384521848), ("GF2", 61.712792379363165)):
            with self.subTest(satellite=satellite):
                measured = json.loads((NOISE_FILES / f"filter_noise_{satellite}.json").read_bytes())
                self.assertEqual(importer._sigmas(measured), {
                    "gyro_rad_s": gyro, "mag_uT": rms_nT / math.sqrt(3) / 1000, "source": APPROVAL})

    def test_noise_source_is_required_and_preserved(self):
        values = {"gyro_rad_s": .001, "mag_uT": .05}
        for noise in (values, dict(values, source=None), dict(values, source="  "),
                      dict(values, source="자료", note="설명"), dict(values, source="자료", gyro_rad_s=True)):
            with self.subTest(noise=noise), self.assertRaisesRegex(ValueError, "잡음"):
                importer._sigmas(noise)
        v1 = {"schema": "bee-profile-data-v1", "profile_sigmas": {PROFILE: values}}
        self.assertEqual(list(stage9_sources._profiles(v1)[PROFILE].items()), list(values.items()))
        source = " 사용자가 지정한 출처 "
        self.assertEqual(importer._sigmas(dict(values, source=source))["source"], source)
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
            sources = dict(measured, profile_sigmas={PROFILE: dict(noise, source="독립 시험 기록")})
            same = stage9_sources._profiles(measured)
            other = stage9_sources._profiles(sources)
            self.assertEqual(stage9_sources.common_profile_sigmas(None, same), {PROFILE: noise})
            self.assertEqual(stage9_sources.common_profile_sigmas(same, same), {PROFILE: noise})
            numeric = {PROFILE: {k: noise[k] for k in ("gyro_rad_s", "mag_uT")}}
            for left, right in ((same, other), (other, same), (numeric, same), (same, numeric)):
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
            for case, second_source in enumerate((noise["source"], "다른 출처")):
                members, datasets = [], {}
                for i, split in enumerate(("TRAIN", "VALID")):
                    key = f"{case}-{split}"
                    directory = root / key
                    sigmas = noise if split == "TRAIN" else dict(noise, source=second_source)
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
                    expected = noise if second_source == noise["source"] else {k: noise[k] for k in ("gyro_rad_s", "mag_uT")}
                    self.assertEqual(projected["profile_sigmas"], {PROFILE: expected})
                    self.assertEqual(projected["source_manifests"], {m["id"]: m["manifest_sha256"] for m in members})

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
