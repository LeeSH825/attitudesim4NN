"""TRAIN·VAL 고정 창의 실측·합성 짝, 재현성과 기존 v2 읽기 경로를 확인한다."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from checks.test_gracefo_import import fixed_extract, received_fixture
from srcs.datasets.collection_split import fingerprint
from srcs.datasets.gracefo_import import _source_records, _write_bundle
from srcs.datasets.gracefo_synth import synthesize_gracefo
from srcs.datasets.metadata import sha256_file, write_json
from srcs.datasets.windows import to_run_input
from srcs.filters.tracking import run_mekf_window
from srcs.sensors.gracefo_replay import replay_window
from srcs.sensors.profiles import GRACEFO_SATELLITES, load_sensor_config
from srcs.training.data import TrainingData
from stage2_web.filter_data import prepare_window, recorded_start_metadata


NOISE_DIR = Path(__file__).resolve().parents[1] / "scripts/gracefo"
GF1, GF2 = (next(name for name, sat in GRACEFO_SATELLITES.items() if sat == expected)
            for expected in ("GF1", "GF2"))


class GracefoSynthesis(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory(dir=os.environ["TEMP"])
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.source = self.root / "실측"
        self.dest = self.root / "재생"
        fixed_extract(self.root)
        self.entries = _source_records(self.root, "GF1")
        self.noise = json.loads((NOISE_DIR / "filter_noise_GF1.json").read_bytes())
        self.parent = _write_bundle(self.entries, self.source, "GF1", self.noise)

    def build(self, name=GF1, *, dest=None, seed=11, realization=1, no_temperature_terms=False):
        return synthesize_gracefo(self.source, dest or self.dest, profile=name, seed=seed, realization=realization,
                                  no_temperature_terms=no_temperature_terms)

    def test_reference_bytes_times_and_window_realization(self):
        result = self.build()
        self.assertEqual(result["source_manifest_sha256"], sha256_file(self.source / "manifest.json"))
        self.assertEqual(result["source_parent_id"], self.parent["source_parent_id"])
        self.assertEqual(result["window_list_sha256"], self.parent["window_list_sha256"])
        self.assertEqual(result["profile_sha256"], fingerprint(result["profile"]))
        self.assertEqual(result["profile_sigmas"], {GF1: self.noise})
        self.assertEqual((result["satellite"], result["profile_name"], result["seed"], result["realization"]),
                         ("GF1", GF1, 11, 1))
        self.assertEqual(result["temperature_terms_status"], "해당 항 없음")
        self.assertFalse(result["no_temperature_terms"])
        self.assertEqual((self.source / "split_lock.json").read_bytes(), (self.dest / "split_lock.json").read_bytes())
        self.assertEqual(self.parent["split_sha256"], result["split_sha256"])
        for row, other in zip(result["records"], self.parent["records"], strict=True):
            for key in ("id", "split", "window_name", "satellite_window_name", "t0_gps", "t0_utc", "start_s", "end_s"):
                self.assertEqual(row[key], other[key])
            for key in ("field", "truth"):
                self.assertEqual((self.source / other[key]).read_bytes(), (self.dest / row[key]).read_bytes())
                self.assertEqual(row[key + "_sha256"], other[key + "_sha256"])
            output = self.dest / row["profiles"][GF1]["path"]
            self.assertEqual(sha256_file(output), row["profiles"][GF1]["sha256"])
            with (np.load(output, allow_pickle=False) as data,
                  np.load(self.source / other["profiles"]["GRACE-FO-GF1"]["path"], allow_pickle=False) as measured,
                  np.load(self.source / other["truth"], allow_pickle=False) as truth,
                  np.load(self.source / other["field"], allow_pickle=False) as field):
                for key in ("gyro_start_s", "gyro_t_s", "gyro_arrival_s", "mag_t_s"):
                    self.assertEqual((data[key].dtype, data[key].shape, data[key].tobytes()),
                                     (measured[key].dtype, measured[key].shape, measured[key].tobytes()))
                standalone = replay_window(result["profile"], measured, truth, field, seed=11, window_id=row["id"],
                                           realization=1, no_temperature_terms=False)
                for key in ("gyro_raw_rad_s", "mag_raw_uT"):
                    np.testing.assert_array_equal(data[key], standalone[key])
                    self.assertFalse(np.array_equal(data[key], measured[key]))
        again = self.build(dest=self.root / "같은_실현")
        self.assertEqual(again, result)
        for change in (dict(seed=12), dict(realization=2)):
            changed = self.build(dest=self.root / next(iter(change)), **change)
            self.assertNotEqual(changed["records"][0]["profiles"][GF1]["sha256"],
                                result["records"][0]["profiles"][GF1]["sha256"])

    def test_synthetic_uses_measured_reader_and_nominal_mekf(self):
        result = self.build()
        ds = TrainingData(self.dest, GF1)
        w = ds.window(ds.ids("TRAIN")[0])
        folder, _ = prepare_window(self.dest, result, GF1, 1)
        data = to_run_input(folder, GF1, start="nominal")
        np.testing.assert_array_equal(data["gyro_raw_rad_s"], w["gyro_raw_rad_s"])
        self.assertLess(w["gyro_start_s"][0], 0)
        self.assertTrue((w["gyro_arrival_s"] > w["gyro_t_s"]).all())
        np.testing.assert_array_equal(to_run_input(folder, GF1, start="reference_first")["q_reference_first_wxyz"],
                                      w["q_true_wxyz"][0])
        state = dict(attitude_std_deg=[.06, .02, .01], bias_rad_s=[.00001, 0., 0.],
                     bias_std_rad_s=.00001, qb_rad2_s3=0.)
        output = run_mekf_window(data, ds.sigmas, initial="nominal", initial_state=state)
        np.testing.assert_array_equal(output["initial"]["q0"], w["q_nominal_start_wxyz"])
        self.assertEqual(output["qhat_wxyz"].shape, (len(w["mag_t_s"]), 4))
        self.assertTrue(np.isfinite(output["qhat_wxyz"]).all())
        self.assertEqual(recorded_start_metadata([result]), {"recorded_starts": ["nominal", "reference_first"],
                                                            "gracefo_measured": False})

    def test_temperature_choice_and_other_profile_sigmas(self):
        for name in ("BNO086_RAW_REFERENCE", "MTI2_COMMON_SPEC"):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "온도"):
                    self.build(name)
                self.assertFalse(self.dest.exists())
                result = self.build(name, dest=self.root / name, no_temperature_terms=True)
                self.assertEqual(result["temperature_terms_status"], "적용")
                self.assertTrue(result["no_temperature_terms"])
                sensor = load_sensor_config()["profiles"][name]
                sigmas = result["profile_sigmas"][name]
                self.assertEqual(sigmas["gyro_rad_s"], np.deg2rad(sensor["gyro"]["noise_asd_deg_s_sqrt_hz"]) * 2)
                self.assertEqual(sigmas["mag_uT"], sensor["mag"]["noise_rms_uT"])
                self.assertEqual(sigmas["gyro_source"], "프로파일 백색 잡음(같은 구간 재생, 8 Hz)")
                self.assertEqual(sigmas["mag_source"], sigmas["gyro_source"])

    def test_remote_catalog_and_cache_read_full_profile_name(self):
        from checks.stage2_artifact_cases import test_context
        from stage2_web.cluster import artifact_scanners
        from stage2_web.cluster.cache_validation import verify_tree

        source = self.root / "전체 추출"
        fixed_extract(source, splits=("TRAIN", "VAL", "TEST"))
        self.source = self.root / "전체 원본"
        _write_bundle(_source_records(source, "GF1"), self.source, "GF1", self.noise)
        result = self.build()
        ctx = test_context(self.root)
        key = "b" * 32
        with patch.object(artifact_scanners, "_dataset_location", return_value=(self.dest, "같은 구간 합성", "project")):
            item = artifact_scanners._dataset(ctx, key)
        self.assertTrue(item["usable_for_training"], item.get("reason"))
        self.assertEqual(item["summary"]["profiles"], [GF1])
        self.assertFalse(item["summary"]["gracefo_measured"])
        wire = json.loads((ctx.exports / "manifests" / (item["asset"]["asset_id"] + ".json")).read_bytes())
        received = received_fixture(self.dest, wire, ctx.exports / "dataset" / key / "provenance.json")
        verify_tree(received, wire, None)
        self.assertIn(result["records"][0]["profiles"][GF1]["path"], [f["path"] for f in wire["files"]])

    def test_satellite_missing_noise_and_atomic_publication(self):
        with self.assertRaisesRegex(ValueError, "위성 번호"):
            self.build(GF2)
        unknown = dict(self.parent, profile_sigmas={"GRACE-FO-GF1": dict(gyro_rad_s=None, mag_uT=None, status="미정")})
        write_json(self.source / "manifest.json", unknown)
        for name in (GF1, "BNO086_RAW_REFERENCE"):
            with self.assertRaisesRegex(ValueError, "필터 잡음"):
                self.build(name, no_temperature_terms=True)
        write_json(self.source / "manifest.json", self.parent)
        field = self.source / self.parent["records"][-1]["field"]
        field.write_bytes(field.read_bytes() + b"!")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.build()
        self.assertFalse(self.dest.exists())

    def test_locked_selection_and_source_time_integrity(self):
        lock_path = self.source / "split_lock.json"
        lock = json.loads(lock_path.read_bytes())
        for invalid in (dict(lock, validation_selection_ids=lock["train"]), dict(lock, train=lock["train"] * 2)):
            write_json(lock_path, invalid)
            write_json(self.source / "manifest.json", dict(self.parent, split_sha256=sha256_file(lock_path)))
            with self.assertRaisesRegex(ValueError, "분할|VALID"):
                self.build()
            self.assertFalse(self.dest.exists())
        write_json(lock_path, lock)
        row = self.parent["records"][0]
        entry = row["profiles"]["GRACE-FO-GF1"]
        original = self.source / entry["path"]
        with np.load(original, allow_pickle=False) as obs:
            arrays = dict(obs)
        arrays["gyro_arrival_s"] = arrays["gyro_t_s"] - .01
        np.savez_compressed(original, **arrays)
        entry["sha256"] = sha256_file(original)
        write_json(self.source / "manifest.json", self.parent)
        with self.assertRaisesRegex(ValueError, "도착"):
            self.build()
        self.assertFalse(self.dest.exists())

    def test_other_satellite_from_cli(self):
        # 같은 TRAIN·VAL 고정 배열을 GF2 원본으로 포장한다.
        source = self.root / "GF2"
        source.mkdir()
        for doc, path, _ in self.entries:
            (source / path.name).write_bytes(path.read_bytes())
            write_json(source / path.with_suffix(".json").name, dict(doc, satellite="GF2"))
        extraction = self.root / "extraction.json"
        meta = json.loads(extraction.read_bytes())
        meta["windows"]["GF2"] = meta["windows"]["GF1"]
        write_json(extraction, meta)
        noise = json.loads((NOISE_DIR / "filter_noise_GF2.json").read_bytes())
        measured = self.root / "실측2"
        _write_bundle(_source_records(self.root, "GF2"), measured, "GF2", noise)
        proc = subprocess.run([sys.executable, "-B", "-m", "srcs.datasets.gracefo_synth", str(measured),
                               str(self.dest), "--profile", GF2, "--seed", "7", "--realization", "2"],
                              capture_output=True, text=True, encoding="utf8", errors="replace", timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        result = json.loads((self.dest / "manifest.json").read_bytes())
        self.assertEqual((result["profile"]["rng_id"], result["profile_sigmas"][GF2]), (702, noise))


if __name__ == "__main__":
    unittest.main()
