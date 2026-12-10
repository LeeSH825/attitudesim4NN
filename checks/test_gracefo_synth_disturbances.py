"""실측 시각 재생의 파일 호환성, 교란 기록, 미리보기와 자력계 배율 학습을 검사한다."""

from contextlib import closing
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from urllib.parse import urlencode
from zipfile import ZipFile

import numpy as np
import torch

from checks.batch_fixtures import isolated_layout, serve
from checks.stage0_runtime import BASE_COPIES
from checks.test_gracefo_import import TEST_FILTER_NOISE, fixed_extract
from checks.test_gracefo_jobs import PROFILE, inputs, wait_batch
from checks.test_gracefo_test_evaluation import fixture
from srcs.datasets.gracefo_import import _source_records, _write_bundle
from srcs.datasets.gracefo_synth import synthesize_gracefo
from srcs.datasets.metadata import sha256_file
from srcs.filters.mag_gate import read_mag_gate
from srcs.sensors.calibration import build_sensor
from srcs.training.data import TrainingData, fit_norm
from srcs.training.mag_gate_pretraining import disturbance_sizes, pretrain_gate
from stage2_web.disturbance_views import sensor_window
from stage2_web.filter_data import MeasuredTestLocked
from stage2_web.runs import RunStore, read_json


def magnetic_step(start, length):
    return dict(kind="bias_step", sensor="mag", profile=PROFILE, start_s=start, duration_s=length,
                magnitude=4, axis="x", unit="uT")


class DisturbedReplay(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=os.environ["TEMP"])
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "실측"
        self.dest = self.root / "합성"
        self.options = dict(profile=PROFILE, seed=17, realization=1, no_temperature_terms=False)

    def source_bundle(self, width=70):
        fixed_extract(self.root, width=width)
        return _write_bundle(_source_records(self.root, "GF1"), self.source, "GF1", TEST_FILTER_NOISE)

    def test_explicit_none_equals_base_bytes(self):
        self.source_bundle()
        base = BASE_COPIES / "base-7636ac0"
        if not base.is_dir():
            self.skipTest("7636ac0 기준 사본이 필요합니다.")
        original = self.root / "기준"
        subprocess.run([sys.executable, "-B", "-m", "srcs.datasets.gracefo_synth", str(self.source),
                        str(original), "--profile", PROFILE, "--seed", "17", "--realization", "1"],
                       cwd=base, check=True, timeout=90)
        manifest = synthesize_gracefo(self.source, self.dest, **self.options, disturbances="none")
        self.assertEqual(manifest.pop("disturbance_selection"), "none")
        expected = read_json(original / "manifest.json")
        for key in ("prepare_sha256", "generator_sha256", "generator_files_sha256"):
            manifest.pop(key)
            expected.pop(key)
        self.assertEqual(manifest, expected)
        paths = {p.relative_to(original) for p in original.rglob("*") if p.is_file()}
        self.assertEqual(paths, {p.relative_to(self.dest) for p in self.dest.rglob("*") if p.is_file()})
        for path in paths - {Path("manifest.json")}:
            self.assertEqual((original / path).read_bytes(), (self.dest / path).read_bytes(), str(path))

    def test_before_response_field_history_spike_mask_and_files(self):
        width = 5400
        self.source_bundle(width)
        cfg = dict(version=1, init_window="clear", field_injection="before_response", manual=[
            dict(kind="external_field", sensor="mag", profile=PROFILE, start_s=0, duration_s=62,
                 vector=[3., 4., 5.], unit="uT"),
            dict(kind="spike", sensor="gyro", profile=PROFILE, time_s=width - .2, length_samples=5,
                 magnitude=2, axis="z", unit="deg/s"),
            dict(kind="spike", sensor="gyro", profile=PROFILE, time_s=2 * width - .1, length_samples=8,
                 magnitude=1, axis="z", unit="deg/s")])
        clean = self.root / "깨끗한_창"
        synthesize_gracefo(self.source, clean, **self.options, disturbances="none")
        doc = synthesize_gracefo(self.source, self.dest, **self.options, disturbances=cfg)
        summary = doc["disturbances"]
        path = self.dest / summary["file"]
        self.assertEqual(sha256_file(path), summary["sha256"])
        history = read_json(path)
        self.assertEqual(summary["count"], 3)
        self.assertTrue(history["disturbances"][2]["clipped"])
        self.assertEqual(history["disturbances"][1]["masked_samples"], 3)
        for row in doc["records"]:
            profile = Path(row["profiles"][PROFILE]["path"])
            self.assertEqual(read_json(self.dest / profile.parent / "receipt.json"), row)
            entry = row["disturbance"]["files"][PROFILE]
            self.assertEqual(row["disturbance"]["ids"], history["windows"][str(row["id"])])
            self.assertEqual(sha256_file(self.dest / entry["path"]), entry["sha256"])
            with (np.load(self.dest / entry["path"]) as arrays, np.load(clean / profile) as baseline,
                  np.load(self.dest / profile) as obs):
                self.assertEqual(arrays["mag_disturbance_uT"].shape, (5400, 3))
                for kind, unit in (("mag", "uT"), ("gyro", "rad_s")):
                    raw = f"{kind}_raw_{unit}"
                    np.testing.assert_array_equal(arrays[f"{kind}_disturbance_{unit}"], obs[raw] - baseline[raw])
                delta = arrays["mag_disturbance_uT"]
                if row["id"] == 1:
                    np.testing.assert_array_equal(np.flatnonzero(np.any(delta, axis=1)), [60, 61])
                    matrix = np.asarray(doc["profile"]["mag"]["matrix_A"])
                    np.testing.assert_allclose(delta[60], matrix @ [3, 4, 5], atol=1e-12)
                else:
                    active = np.any(arrays["gyro_disturbance_ids"] == 2, axis=1)
                    np.testing.assert_array_equal(obs["gyro_t_s"][active], [-.125, 0.])
                    self.assertFalse(delta.any())

    def test_gate_pretraining_uses_replayed_disturbance_sizes(self):
        torch.set_num_threads(1)
        self.source_bundle()
        cfg = dict(version=1, init_window="allow", manual=[magnetic_step(63, 4), magnetic_step(133, 4)])
        synthesize_gracefo(self.source, self.dest, **self.options, disturbances=cfg)
        data = TrainingData(self.dest, PROFILE)
        sizes = disturbance_sizes(data)
        for window, size in zip((1, 2), sizes, strict=True):
            mask = np.zeros(70, dtype=bool)
            mask[63:67] = True
            np.testing.assert_array_equal(data.mag_disturbance_mask(window), mask)
            np.testing.assert_allclose(size[0], 4. * mask)
            np.testing.assert_array_equal(size[0], data.mag_disturbance_size(window))
        sensor = build_sensor(fit_norm(data, gyro_nn="legacy_uncapped"))
        path, digest = pretrain_gate(sensor, data, self.root, sizes, form="mlp", seed=17, start="nominal", batch=1)
        _, saved = read_mag_gate(path, "mlp", digest)
        self.assertEqual(saved["method"], "B")
        self.assertEqual(saved["train_counts"]["closed_seconds"], 4)
        self.assertEqual(saved["selection_counts"]["closed_seconds"], 4)

    def test_retry_old_batch_without_disturbance_choice(self):
        with isolated_layout() as layout:
            key = fixture(layout)
            with closing(RunStore(layout.runtime, start=False, layout=layout)) as store:
                batch = store.batches.create(dict(inputs(key), realizations=1), replay=True)["id"]
                old = store.batches.records[batch]
                del old["plan"]["disturbances"]
                store.batches._save(old)
                store.batches.transition(batch, "cancel")
            with closing(RunStore(layout.runtime, layout=layout)) as store:
                store.batches.transition(batch, "retry")
                result = wait_batch(store, batch)
                self.assertEqual(result["status"], "done", result.get("error"))
                run = layout.jobs / result["jobs"][0]["id"]
                self.assertNotIn("disturbances", read_json(run / "request.json"))
                root = run / "data/stage3"
                manifest = read_json(root / "manifest.json")
                self.assertNotIn("disturbance_selection", manifest)
                self.assertNotIn("disturbances", manifest)
                self.assertFalse((root / "disturbances.json").exists())

    def test_preview_and_queued_test_window_share_settings(self):
        with isolated_layout() as layout:
            key = fixture(layout)
            cfg = dict(version=1, init_window="allow", manual=[magnetic_step(61, 4), magnetic_step(271, 4)])
            payload = dict(inputs(key), realizations=1, disturbances=cfg)
            with closing(RunStore(layout.runtime, layout=layout)) as store, serve(store) as api:
                missing = {k: v for k, v in payload.items() if k != "disturbances"}
                status, error = api.request("POST", "/api/batches/gracefo-replay", missing)
                self.assertEqual(status, 400)
                self.assertIn("센서 교란 넣기에서 넣지 않음 또는 넣음을 고르세요", error["error"])
                status, preview = api.request("POST", "/api/disturbances/preview", {"replay": payload})
                self.assertEqual(status, 200, preview)
                self.assertEqual(preview["disturbance_counts"], [2])
                status, batch = api.request("POST", "/api/batches/gracefo-replay", payload)
                self.assertEqual(status, 202, batch)
                result = wait_batch(store, batch["id"])
                self.assertEqual(result["status"], "done", result.get("error"))
                plan = read_json(layout.batches / batch["id"] / "batch.json")["plan"]
                run = layout.jobs / result["jobs"][0]["id"]
                root = run / "data/stage3"
                doc = read_json(root / "manifest.json")
                for choice in (plan["disturbances"], read_json(run / "request.json")["disturbances"],
                               doc["disturbance_selection"]):
                    self.assertEqual(cfg, choice)
                saved = read_json(root / "disturbances.json")
                self.assertEqual(saved["window_starts_s"], {str(r["id"]): r["start_s"] for r in doc["records"]})
                self.assertEqual(read_json(run / "summary.json")["stage3"]["disturbances"]["windows"], 2)
                shown = preview["runs"][0]["disturbances"]
                for expected, actual in zip(shown, saved["disturbances"], strict=True):
                    for name in ("applied_intervals", "saved_samples", "samples"):
                        self.assertEqual(expected[name], actual[name])
                for row in doc["records"]:
                    self.assertEqual(bool(row["disturbance"]["files"]), row["split"] in ("TRAIN", "TEST"))
                test = next(r for r in doc["records"] if r["split"] == "TEST")
                with self.assertRaises(MeasuredTestLocked):
                    sensor_window(root, urlencode(dict(window=test["id"], profile=PROFILE)))
                later = sensor_window(root, urlencode(dict(window=2, profile=PROFILE)))
                self.assertAlmostEqual(later["channels"]["mag"]["t_s"][0], 70.598)
                with ZipFile(run / "results.zip") as archive:
                    self.assertIn("stage3/" + test["disturbance"]["files"][PROFILE]["path"], archive.namelist())


if __name__ == "__main__":
    unittest.main()
