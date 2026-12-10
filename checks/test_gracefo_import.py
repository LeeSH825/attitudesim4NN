"""실측과 같은 시각을 가진 고정 자료로 묶음의 발행, 잠금과 필터 입력을 검사한다."""

from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from srcs.datasets import gracefo_import as importer
from srcs.datasets.metadata import sha256_file, write_json
from srcs.datasets.windows import to_run_input
from srcs.filters.tracking import run_mekf_window
from srcs.training.data import TrainingData
from srcs.training.runner import train
from stage2_web import filter_data
from stage2_web.stage9_sources import observation_count


PROFILE = "GRACE-FO-GF1"
TEST_FILTER_NOISE = {"gyro_rad_s": 0.0001, "mag_uT": 0.2, "gyro_source": "자이로 고정 자료 시험용", "mag_source": "자력계 고정 자료 시험용"}
INITIAL = {"q0": np.array([1., 0., 0., 0.]), "b0": np.zeros(3), "P0": np.eye(6) * 1e-6}


def fixed_extract(root, *, width=70, satellite="GF1", splits=("TRAIN", "VAL")):
    folder = root / satellite
    folder.mkdir(parents=True)
    for i, split in enumerate(splits, 1):
        end = np.arange(-511, 8 * width + 1, dtype=float) / 8
        mag_t = np.arange(width) + .598
        starts = np.r_[-64., end[:-1]]
        gyro = np.zeros((len(end), 3))
        field = np.stack((np.sin(mag_t), np.cos(mag_t), np.full(width, 24.)), axis=1)
        nominal = INITIAL["q0"].copy()
        path = folder / f"{i:04d}.npz"
        np.savez(path, gyro_start_s=starts, gyro_t_s=end, gyro_arrival_s=end + .02,
                 gyro_raw_rad_s=gyro, mag_t_s=mag_t, mag_raw_uT=field + .1, B_I_uT=field,
                 r_I_m=np.ones((width, 3)), q_nominal_start_wxyz=nominal,
                 mag_torquer_current_mA=np.arange(6 * width, dtype=float).reshape(width, 6),
                 q_true_wxyz=np.tile(nominal, (width + 1, 1)), gyro_true_rad_s=gyro, mag_true_B_uT=field)
        utc = datetime(2019, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=i * width)
        record = dict(id=i, satellite=satellite, split=split, t0_gps=i * width,
                      start_s=i * width, end_s=(i + 1) * width, t0_utc=utc.isoformat(),
                      window_name=f"BOTH-{split}-01", satellite_window_name=f"{'C' if satellite == 'GF1' else 'D'}-{split}-BOTH-01",
                      npz_sha256=sha256_file(path), window_list_sha256="a" * 64, script_sha256={"fixture": "b" * 64},
                      packages={}, rules={},
                      field_model={"name": "시험용 자기장", "core_nmax": 20, "static_nmax": 110,
                                   "input_sha256": {"fixture": "c" * 64}})
        write_json(path.with_suffix(".json"), record)
    report = {key: record[key] for key in ("window_list_sha256", "field_model", "script_sha256", "packages", "rules")}
    write_json(root / "extraction.json", dict(report, rejected=[], windows={satellite: {k: splits.count(k) for k in splits}}))


def received_fixture(source, wire, provenance):
    """전송 목록에 있는 파일로 수신 폴더를 구성하고 고정 TEST가 제외됐는지 확인한다."""
    from shutil import copyfile

    received = source.with_name(source.name + "_수신")
    heldout = json.loads((source / "split_lock.json").read_bytes())["test"]
    for item in wire["files"]:
        name = item["path"]
        if any(name.startswith(f"windows/{i:04d}/") for i in heldout):
            raise AssertionError(f"TEST 창 파일이 전송 목록에 들어 있습니다: {name}")
        destination = received / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        copyfile(provenance if name == "orbit_export/provenance.json" else source / name, destination)
    return received


def reviewed_fixture(root, satellite, width=70):
    pairs = []
    for i, split in enumerate(("TRAIN", "VAL"), 1):
        start = i * width
        utc = (datetime(2019, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=start)).isoformat()
        times = dict(split=split, t0_gps=start, t1_gps=start + width)
        pair = dict(times, window_id=f"BOTH-{split}-01")
        for key in ("C", "D"):
            pair[key] = dict(times, window_id=f"{key}-{split}-BOTH-01", t0_utc=utc)
        pairs.append(pair)
    path = root / "검토_창.json"
    # 원본 목록의 순서와 관계없이 추출기는 GPS 시작 시각 순으로 번호를 부여한다.
    write_json(path, list(reversed(pairs)))
    digest = sha256_file(path)
    for record_path in [root / "extraction.json", *(root / satellite).glob("*.json")]:
        record = json.loads(record_path.read_bytes())
        write_json(record_path, dict(record, window_list_sha256=digest))
    return path


class GracefoImport(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        tmp = TemporaryDirectory(dir=os.environ["TEMP"])
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        fixed_extract(self.root)
        self.entries = importer._source_records(self.root, "GF1")

    def test_measured_roundtrip_and_training(self):
        source_root = self.root / "학습_입력"
        fixed_extract(source_root, splits=("TRAIN", "VAL", "TEST"))
        dest = self.root / "시험용_잡음_묶음"
        manifest = importer._write_bundle(importer._source_records(source_root, "GF1"), dest, "GF1", TEST_FILTER_NOISE)
        self.assertEqual(manifest["schema"], "bee-profile-data-v2")
        self.assertEqual(manifest["reference"]["label"], "기준(SCA1B)")
        self.assertEqual(manifest["mag_torquer_current_mA"], {
            "channels": ["1A", "2A", "3A", "1B", "2B", "3B"], "unit": "mA", "source": "MAG1B 새 관측 행"})
        self.assertEqual(manifest["profile_sigmas"][PROFILE], TEST_FILTER_NOISE)
        lock = json.loads((dest / "split_lock.json").read_bytes())
        self.assertEqual((lock["train"], lock["valid"], lock["validation_selection_ids"]), ([1], [2], [2]))
        self.assertEqual((lock["guard"], lock["test"]), ([], [3]))
        second = manifest["records"][1]
        self.assertEqual(datetime.fromisoformat(lock["epoch_utc"]) + timedelta(seconds=second["start_s"]),
                         datetime.fromisoformat(second["t0_utc"]))
        self.assertEqual((second["start_s"], second["end_s"], second["t0_gps"]), (70, 140, 140))
        for name in ("split", "protocol"):
            file = "split_lock.json" if name == "split" else "protocol.json"
            self.assertEqual(manifest[f"{name}_sha256"], sha256_file(dest / file))
        row = manifest["records"][0]
        for key in ("truth", "field"):
            self.assertEqual(sha256_file(dest / row[key]), row[f"{key}_sha256"])
        profile = row["profiles"][PROFILE]
        self.assertEqual(sha256_file(dest / profile["path"]), profile["sha256"])
        self.assertEqual(manifest["extraction_records_sha256"]["1"], sha256_file(source_root / "GF1/0001.json"))
        self.assertEqual(manifest["extraction_sha256"], sha256_file(source_root / "extraction.json"))
        ds = TrainingData(dest, PROFILE)
        data = ds.window(1)
        folder, _ = filter_data.prepare_window(dest, manifest, PROFILE, 1)
        run_input = to_run_input(folder, PROFILE)
        self.assertEqual(len(data["gyro_start_s"]), (70 + 64) * 8)
        with np.load(source_root / "GF1/0001.npz", allow_pickle=False) as source:
            for key in (*importer.PROFILE_KEYS, *importer.FIELD_KEYS):
                np.testing.assert_array_equal(data[key], source[key])
                np.testing.assert_array_equal(run_input[key], source[key])
            with np.load(folder / "field_reference.npz", allow_pickle=False) as field:
                np.testing.assert_array_equal(field["mag_torquer_current_mA"], source["mag_torquer_current_mA"])
            for name in ("truth.npz", f"{PROFILE}.npz"):
                with np.load(folder / name, allow_pickle=False) as archive:
                    self.assertNotIn("mag_torquer_current_mA", archive.files)
        result = run_mekf_window(run_input, ds.sigmas, initial=INITIAL)
        self.assertEqual(result["qhat_wxyz"].shape, (70, 4))
        run = train(ds, self.root / "시험용_학습", sensor_nn=True, pretrain_updates=0, rounds=1,
                    batch=1, threads=1, warmup=0, validate_every=1, options=dict(start="direct", gyro_cnn_scale_deg_s=[.0002] * 3, attitude_scale_deg=.2))
        self.assertEqual(run["rounds"], 1)

    def test_invalid_torquer_currents_are_rejected_on_import_and_read(self):
        dest = self.root / "시험용_전류"
        manifest = importer._write_bundle(self.entries, dest, "GF1", TEST_FILTER_NOISE)
        row = manifest["records"][0]
        doc, extracted_path, digest = self.entries[0]
        field_path = dest / row["field"]
        with np.load(extracted_path, allow_pickle=False) as archive:
            source = dict(archive)
        with np.load(field_path, allow_pickle=False) as archive:
            field = dict(archive)
        key = "mag_torquer_current_mA"
        for label, current in (("누락", None), ("행", source[key][1:]), ("열", source[key][:, :-1]),
                               ("유한성", np.full_like(source[key], np.nan))):
            with self.subTest(reason=label):
                for path, values in ((extracted_path, source), (field_path, field)):
                    arrays = values.copy()
                    if current is None:
                        del arrays[key]
                    else:
                        arrays[key] = current
                    np.savez(path, **arrays)
                target = self.root / label
                self.entries[0] = dict(doc, npz_sha256=sha256_file(extracted_path)), extracted_path, digest
                with self.assertRaisesRegex(ValueError, "토커 전류|배열"):
                    importer._write_bundle(self.entries, target, "GF1", TEST_FILTER_NOISE)
                self.assertFalse(target.exists())
                row["field_sha256"] = sha256_file(field_path)
                write_json(dest / "manifest.json", manifest)
                with self.assertRaisesRegex(ValueError, "토커 전류|mag_torquer_current_mA"):
                    to_run_input(field_path.parent, PROFILE)
                with self.assertRaisesRegex(ValueError, "토커 전류|mag_torquer_current_mA"):
                    TrainingData(dest, PROFILE, cache_mib=0).measurements(row["id"])

    def test_v1_fields_remain_readable_without_torquer_current(self):
        dest = self.root / "이전_묶음"
        manifest = importer._write_bundle(self.entries, dest, "GF1", TEST_FILTER_NOISE)
        row = manifest["records"][0]
        path = dest / row["field"]
        with np.load(path, allow_pickle=False) as archive:
            fields = {key: archive[key] for key in archive.files if key != "mag_torquer_current_mA"}
        np.savez(path, **fields)
        manifest.pop("mag_torquer_current_mA")
        manifest["schema"] = "bee-profile-data-v1"
        row["field_sha256"] = sha256_file(path)
        write_json(dest / "manifest.json", manifest)
        for data in (to_run_input(path.parent, PROFILE), TrainingData(dest, PROFILE).window(row["id"])):
            self.assertNotIn("mag_torquer_current_mA", data)
            np.testing.assert_array_equal(data["B_I_uT"], fields["B_I_uT"])

    def test_torquer_requirement_on_integer_grid_uses_bundle_schema(self):
        root = self.root / "정수_격자"
        folder = root / "windows/0001"
        folder.mkdir(parents=True)
        end = np.arange(1, 17, dtype=float) / 8
        mag_t = np.array([1., 2.])
        np.savez(folder / f"{PROFILE}.npz", gyro_t_s=end, mag_t_s=mag_t,
                 gyro_raw_rad_s=np.zeros((16, 3)), mag_raw_uT=np.zeros((2, 3)))
        np.savez(folder / "field_reference.npz", time_s=mag_t, B_I_uT=np.ones((2, 3)),
                 q_nominal_start_wxyz=INITIAL["q0"], r_I_m=np.ones((2, 3)))
        for schema in (None, "bee-profile-data-v1"):
            with self.subTest(schema=schema):
                if schema:
                    write_json(root / "manifest.json", {"schema": schema})
                self.assertNotIn("mag_torquer_current_mA", to_run_input(folder, PROFILE))
        write_json(root / "manifest.json", {"schema": "bee-profile-data-v2"})
        with self.assertRaisesRegex(ValueError, "토커 전류"):
            to_run_input(folder, PROFILE)

    def test_collection_reads_torquer_current_using_member_schema(self):
        root = self.root / "원본"
        manifest = importer._write_bundle(self.entries, root, "GF1", TEST_FILTER_NOISE)
        stage = self.root / "컬렉션"
        stage.mkdir()
        lock = (root / "split_lock.json").read_bytes()
        (stage / "split_lock.json").write_bytes(lock)
        rows = [dict(row, source_dataset="원본") for row in manifest["records"]]
        staged = {k: manifest[k] for k in ("window_s", "gyro_nominal_hz", "profile_sigmas", "split_sha256")}
        staged["records"] = rows
        write_json(stage / "manifest.json", staged)
        ds = TrainingData(stage, PROFILE, member_roots={"원본": root}, cache_mib=0)
        row = rows[0]
        path = root / row["field"]
        key = "mag_torquer_current_mA"
        with np.load(path, allow_pickle=False) as archive:
            fields = dict(archive)
        np.testing.assert_array_equal(ds.measurements(row["id"])[key], fields.pop(key))
        np.savez(path, **fields)
        row["field_sha256"] = sha256_file(path)
        write_json(stage / "manifest.json", staged)
        ds = TrainingData(stage, PROFILE, member_roots={"원본": root}, cache_mib=0)
        with self.assertRaisesRegex(ValueError, "토커 전류"):
            ds.measurements(row["id"])

    def test_unknown_noise_rejected_in_training_evaluation_and_mekf(self):
        dest = self.root / "미정"
        manifest = importer._write_bundle(self.entries, dest, "GF1", None)
        sigmas = manifest["profile_sigmas"][PROFILE]
        self.assertEqual(sigmas, dict(gyro_rad_s=None, mag_uT=None, status="미정"))
        with self.assertRaisesRegex(ValueError, "필터 잡음"):
            TrainingData(dest, PROFILE)
        with self.assertRaisesRegex(ValueError, "필터 잡음"):
            filter_data.prepare_window(dest, manifest, PROFILE, 1)
        data = to_run_input(dest / "windows/0001", PROFILE)
        with self.assertRaisesRegex(ValueError, "필터 잡음"):
            run_mekf_window(data, sigmas, initial=INITIAL)

    def test_locked_test_id_never_opens_a_file(self):
        # TEST에는 측정 파일을 만들지 않는다. 존재하지 않는 배열에 접근하기 전에 잠겨야 한다.
        dest = self.root / "시험용_분할"
        manifest = importer._write_bundle(self.entries, dest, "GF1", TEST_FILTER_NOISE)
        lock_file = dest / "split_lock.json"
        lock = json.loads(lock_file.read_bytes())
        lock["test"] = [3]
        write_json(lock_file, lock)
        manifest["split_sha256"] = sha256_file(lock_file)
        manifest["records"].append({"id": 3, "split": "TEST"})
        write_json(dest / "manifest.json", manifest)
        ds = TrainingData(dest, PROFILE)
        with patch("srcs.training.data._verified_arrays", side_effect=AssertionError("TEST 파일 접근")):
            for read in (ds.window, ds.measurements):
                with self.assertRaisesRegex(PermissionError, "TEST"):
                    read(3)
        with self.assertRaisesRegex(PermissionError, "TEST"):
            filter_data.prepare_window(dest, manifest, PROFILE, 3)
        with self.assertRaisesRegex(PermissionError, "TEST"):
            observation_count(dest, manifest, [3])
        from stage2_web import experiment_view

        member = dict(id="측정", split="VALID", windows=[{"id": 3}],
                      manifest_sha256=sha256_file(dest / "manifest.json"))
        experiment = dict(collection_id="묶음", split="VALID", gyro_profile=PROFILE, mag_profile=PROFILE)
        for read in (experiment_view.window_truth, experiment_view.window_gyro_reference,
                     experiment_view.window_mag_reference):
            with (patch.object(experiment_view, "get_collection", return_value={"members": [member]}),
                  patch.object(experiment_view, "open_dataset", return_value=nullcontext((dest, manifest, {}))),
                  patch.object(experiment_view, "verified_input_file", side_effect=AssertionError("TEST 파일 접근")),
                  self.assertRaisesRegex(PermissionError, "TEST")):
                read(None, experiment, "측정", 3)

    def test_reviewed_window_list_cli_matches_each_satellite(self):
        for satellite in ("GF1", "GF2"):
            with self.subTest(satellite=satellite):
                root = self.root / satellite / "고정_목록_시험"
                fixed_extract(root, width=80, satellite=satellite)
                path = reviewed_fixture(root, satellite, width=80)
                dest = root / "묶음"
                args = ["gracefo_import", str(root), str(dest), "--satellite", satellite,
                        "--window-list", str(path)]
                with patch("sys.argv", args):
                    importer.main()
                manifest = json.loads((dest / "manifest.json").read_bytes())
                self.assertEqual(manifest["window_list_sha256"], sha256_file(path))
                self.assertEqual(manifest["window_s"], 80)
                self.assertEqual([row["id"] for row in manifest["records"]], [1, 2])
                self.assertEqual(json.loads((dest / "split_lock.json").read_bytes())["valid"], [2])

    def test_reviewed_list_digest_and_each_extracted_window_must_match(self):
        path = reviewed_fixture(self.root, "GF1")
        dest = self.root / "발행_금지"
        original = path.read_bytes()
        with patch.object(importer, "_save_window", side_effect=AssertionError("배열 접근")):
            path.write_bytes(original + b" ")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                importer.import_gracefo(self.root, dest, "GF1", window_list=path)
            path.write_bytes(original)
            report_path = self.root / "extraction.json"
            report = json.loads(report_path.read_bytes())
            write_json(report_path, dict(report, window_list_sha256="e" * 64))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                importer.import_gracefo(self.root, dest, "GF1", window_list=path)
            write_json(report_path, report)
            rec = self.root / "GF1/0002.json"
            doc = json.loads(rec.read_bytes())
            for changes in (dict(split="TRAIN"), dict(window_name="다른 공통 창"),
                            dict(satellite_window_name="다른 위성 창"), dict(t0_utc="2019-02-01T00:00:00Z"),
                            dict(t0_gps=141, start_s=141, end_s=211), dict(end_s=211)):
                with self.subTest(changes=changes):
                    write_json(rec, dict(doc, **changes))
                    with self.assertRaises(ValueError):
                        importer.import_gracefo(self.root, dest, "GF1", window_list=path)
            rec.unlink()
            with self.assertRaisesRegex(ValueError, "개수"):
                importer.import_gracefo(self.root, dest, "GF1", window_list=path)
            write_json(rec.with_name("0003.json"), dict(doc, id=3))
            with self.assertRaisesRegex(ValueError, "번호"):
                importer.import_gracefo(self.root, dest, "GF1", window_list=path)
            self.assertFalse(dest.exists())

    def test_damaged_or_incomplete_input_is_not_published(self):
        dest = self.root / "미완성"
        doc, path, digest = self.entries[-1]
        self.entries[-1] = (dict(doc, npz_sha256="f" * 64), path, digest)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            importer._write_bundle(self.entries, dest, "GF1", TEST_FILTER_NOISE)
        self.assertFalse(dest.exists())

    def test_collection_cannot_reassign_measured_train_or_val(self):
        from stage2_web import stage9_sources

        root = self.root / "시험용_고정_분할"
        manifest = importer._write_bundle(self.entries, root, "GF1", TEST_FILTER_NOISE)
        for split, ids in (("TRAIN", [1, 2]), ("VALID", [2, 1])):
            member = dict(id="원본", split=split, windows=[{"id": i} for i in ids], window_s=70,
                          manifest_sha256=sha256_file(root / "manifest.json"))
            collection = dict(name="검증", id="묶음", version=1, preview_token="고정", members=[member])
            with (self.subTest(split=split),
                  patch.object(stage9_sources, "read_collection", return_value=nullcontext(collection)),
                  patch.object(stage9_sources, "open_dataset", return_value=nullcontext((root, manifest, {}))),
                  patch.object(np, "load", side_effect=AssertionError("창 파일 접근")),
                  self.assertRaisesRegex(ValueError, "고정 분할"),
                  stage9_sources.training_source(None, "collection", "묶음")):
                self.fail("다른 분할에 배정한 실측 창이 승인됐습니다.")

    def test_transfer_schema_and_remote_noise_reason(self):
        from checks.stage2_artifact_cases import test_context
        from stage2_web.cluster import artifact_scanners, training_spec
        from stage2_web.cluster.cache_validation import CacheValidationError, verify_tree

        root = self.root / "전송_미정"
        source = self.root / "원본"
        fixed_extract(source, splits=("TRAIN", "VAL", "TEST"))
        importer._write_bundle(importer._source_records(source, "GF1"), root, "GF1", None)
        ctx = test_context(self.root)
        key = "a" * 32
        with patch.object(artifact_scanners, "_dataset_location", return_value=(root, "시험 묶음", "project")):
            item = artifact_scanners._dataset(ctx, key)
        self.assertEqual(item["reason"], "filter_noise_pending")
        self.assertFalse(item["usable_for_training"])
        aid = item["asset"]["asset_id"]
        with patch.object(training_spec, "_asset", return_value=dict(aliases=[item], usable_for_training=False)):
            with self.assertRaisesRegex(ValueError, "필터 잡음"):
                training_spec.catalog_training_source(None, dict(kind="dataset", asset_id=aid))
        wire = json.loads((ctx.exports / "manifests" / f"{aid}.json").read_bytes())
        received = received_fixture(root, wire, ctx.exports / "dataset" / key / "provenance.json")
        self.assertEqual(wire["schema"], "bee-profile-data-v2")
        verify_tree(received, wire, None)
        with self.assertRaises(CacheValidationError) as error:
            verify_tree(received, dict(wire, schema="bee-profile-data-v1"), None)
        self.assertEqual(error.exception.reason, "protocol_error")


if __name__ == "__main__":
    unittest.main()
