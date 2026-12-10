"""센서 교란 자료를 생성하고 기존 묶음·학습·필터 실험과 결과 파일로 읽는다."""

import csv
from contextlib import closing
from http.client import HTTPConnection
from io import StringIO
import os
from time import monotonic, sleep
from unittest import TestCase
from unittest.mock import patch
from urllib.parse import urlencode
from zipfile import ZipFile

import numpy as np
import torch

from checks.batch_fixtures import document, isolated_layout, job, serve
from checks.stage2_artifact_cases import test_context as artifact_context
from checks.test_disturbance_identity import PROFILE, fixture
from srcs.filters.split_gain import build_gain
from srcs.sensors.calibration import build_sensor
from srcs.training.data import TrainingData
from stage2_web.cluster import artifacts
from stage2_web.filter_options import FILM_CHECKPOINT
from stage2_web.jobs import _archive_files
from stage2_web.runs import RunStore
from stage2_web.stage9_sources import training_source


def small_checkpoint(weights):
    norm = {"gmean": [0.] * 3, "gstd": [1.] * 3, "gyro_cap_rad_s": 0.1, "mmean": [0.] * 3,
            "mstd": [1.] * 3, "affine_C": np.eye(3).tolist(), "affine_d": [0.1, -0.25, 0.05], "fieldscale": 30.}
    folder = weights / "600s" / PROFILE
    folder.mkdir(parents=True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        sensor = build_sensor(norm)
        gain = build_gain(norm, context=True, initial_gain_scale=1.)
        torch.save({"norm": norm, "sensor": sensor.state_dict(), "gain": gain.state_dict()},
                   folder / (FILM_CHECKPOINT + ".pt"))


class DisturbedReaders(TestCase):
    def test_saved_models_on_disturbed_and_clean_windows(self):
        layout = self.enterContext(isolated_layout())
        weights = layout.runtime / "test-weights"
        self.enterContext(patch.dict(os.environ, {"BEE1012_WEIGHTS_DIR": str(weights)}))
        small_checkpoint(weights)
        keys = ("a" * 32, "b" * 32)
        settings = {"version": 1, "init_window": "allow", "manual": [
            {"kind": "bias_step", "sensor": "gyro", "profile": PROFILE, "unit": "deg/s",
             "axis": "x", "start_s": 0, "duration_s": None, "magnitude": 2.5}]}
        for key, disturbance in zip(keys, (None, settings)):
            job(layout, key)
            directory = layout.jobs / key
            root = directory / "data" / "stage3"
            fixture(root, False, "beacon", ("gyro", "mag"), disturbance, duration=420, width=70)
            document(directory / "request.json", {"orbit_source": "elements", "stage3": {"include_in_zip": True}})
            document(directory / "configuration.json", {"orbit_source": "elements", "spacecraft": {"model_tag": "sim"},
                                                         "attitude": {"model": "sun_pointing"}})
            data = root.parent
            document(data / "manifest.json", {"stage3": {"manifest": "stage3/manifest.json"}})
            with ZipFile(directory / "results.zip", "w") as archive:
                for source, name in _archive_files(data, data / "manifest.json", True):
                    archive.write(source, name)
        directory = layout.jobs / keys[1]
        with ZipFile(directory / "results.zip") as archive:
            for file in (directory / "data" / "stage3").rglob("disturbance*"):
                self.assertEqual(archive.read(file.relative_to(directory / "data").as_posix()), file.read_bytes())
        store = RunStore(layout.runtime, start=False, layout=layout)
        self.addCleanup(store.close)
        with training_source(store, "dataset", keys[1]) as (summary, root, _):
            dataset = TrainingData(root, PROFILE)
            self.assertGreater(summary["train_windows"], 0)
            window = dataset.window(dataset.ids("VALID")[0])
            self.assertIsNotNone(window)
        ctx = artifact_context(layout.runtime.parent)
        ctx.store = store
        generated = artifacts.scan_item(ctx, "generation", keys[1])
        dataset = next(item for item in generated if item["kind"] == "dataset")
        self.assertTrue(dataset["asset"] and dataset["asset"]["asset_id"], dataset.get("reason"))
        api = self.enterContext(serve(store))
        path = "/api/jobs/" + keys[1] + "/"
        status, record = api.request("GET", path + "disturbances.json")
        self.assertEqual(status, 200)
        affected_id = min(int(k) for k, ids in record["windows"].items() if ids)
        query = urlencode({"window": affected_id, "profile": PROFILE})
        status, graph = api.request("GET", path + "disturbance-window?" + query)
        self.assertEqual(status, 200, graph)
        self.assertEqual(set(graph["channels"]), {"gyro", "mag"})
        np.testing.assert_allclose(np.array(graph["channels"]["gyro"]["component"])[:, 0], 2.5)
        with closing(HTTPConnection("localhost", api.port, timeout=10)) as conn:
            conn.request("GET", path + "disturbances.csv")
            response = conn.getresponse()
            payload = response.read()
            self.assertEqual(response.status, 200)
            self.assertTrue(payload.startswith(b"\xef\xbb\xbf"))
            rows = list(csv.DictReader(StringIO(payload.decode("utf-8-sig"))))
            self.assertEqual(rows[0]["크기"], "2.5 °/s")
            self.assertEqual(int(rows[0]["저장 창 활성 표본 수 (교란 전체)"]),
                             record["disturbances"][0]["saved_samples"][PROFILE])
        store.experiments.start()
        query = urlencode({"gyro_profile": PROFILE, "mag_profile": PROFILE})
        status, matrix = api.request("GET", "/api/experiments/matrix?" + query)
        self.assertEqual(status, 200, matrix)
        names = ("mekf-direct-raw", "mekf-direct-both", "split_kalmannet-direct-both")
        chosen = {c["id"]: c for c in matrix["conditions"] if c["id"] in names}
        scores = []
        for key in keys:
            status, collection = api.request("POST", "/api/collections", {
                "name": "센서 비교", "dataset_ids": [key], "ratios": {"TRAIN": 0, "VALID": 0, "TEST": 100}})
            self.assertEqual(status, 201, collection)
            count = len(collection["members"][0]["windows"])
            self.assertGreaterEqual(count, 2)
            conditions = [chosen[n] for n in (names[:1] if key == keys[0] else names)]
            spec = {"collection_id": collection["id"], "split": "TEST", "raw_noise": dict(gyro=dict(mode="dataset"), mag=dict(mode="dataset")), "conditions": conditions,
                    "reference_id": names[0], "workers": 1}
            status, run = api.request("POST", "/api/experiments", spec)
            self.assertEqual(status, 202, run)
            path = "/api/experiments/" + run["id"]
            deadline = monotonic() + 180
            while run["status"] in ("queued", "running") and monotonic() < deadline:
                sleep(.1)
                status, run = api.request("GET", path)
                self.assertEqual(status, 200)
            self.assertEqual((run["status"], run["failed"]), ("done", 0), run.get("error"))
            status, result = api.request("GET", path + "/results")
            self.assertEqual(status, 200, result)
            self.assertEqual(result["common_windows"], count, result["rows"])
            self.assertEqual(len(result["rows"]), count * len(conditions))
            scores.append({row["window_id"]: row["metrics"]["common_rmse_deg"] for row in result["rows"]
                           if row["condition_id"] == names[0]})
        first = min(scores[0])
        self.assertGreater(abs(scores[1][first] - scores[0][first]), 1e-6)
        print(f"센서 비교 · 창 {first} 원시 MEKF RMSE {scores[0][first]:.6f}° → {scores[1][first]:.6f}°")
