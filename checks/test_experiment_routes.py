"""HTTP path from a saved collection to matched results, trace inspection and CSV."""

import csv
from contextlib import closing
from functools import partial
from http.server import ThreadingHTTPServer
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
from scipy.spatial.transform import Rotation

from stage2_web.collections import create_collection
from stage2_web.experiment_view import gyro_estimate_curves
from stage2_web.runs import RunStore
from stage2_web.server import Handler


class QuietHandler(Handler):
    def log_message(self, *args):
        pass


class ExperimentHttpTest(unittest.TestCase):
    def test_rpy_singularity_preserves_time_and_native_split_rate(self):
        q = np.sqrt(0.5)
        curves = gyro_estimate_curves({
            "time_s": np.array([1.]), "q_est_wxyz": np.array([[q, 0., q, 0.]]),
            "gyro_time_s": np.array([1.]), "rate_est_rad_s": np.array([[1., 2., 3.]]),
            "bias_time_s": np.empty(0), "bias_est_rad_s": np.empty((0, 3)),
        })
        self.assertEqual(curves["rpy"]["rate_est_rad_s"], [[None, None, None]])
        self.assertEqual(curves["rpy"]["gyro_time_s"], [1.])
        self.assertEqual(curves["rate_est_rad_s"], [[1., 2., 3.]])
        self.assertEqual(curves["rpy"]["bias_est_rad_s"], [])
        json.dumps(curves, allow_nan=False)

    def test_saved_experiment_round_trip(self):
        with TemporaryDirectory() as directory, closing(RunStore(Path(directory))) as store:
            collection = create_collection(store, {
                "name": "예제", "dataset_ids": ["sample-600s"],
                "ratios": {"TRAIN": 0, "VALID": 0, "TEST": 100},
            })
            with ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, store=store)) as server:
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    self.exercise(server.server_port, collection, store.experiments)
                finally:
                    server.shutdown()
                    thread.join()

    def exercise(self, port, collection, manager):
        base = f"http://127.0.0.1:{port}/api/experiments"

        def request(suffix="", payload=None, method=None):
            data = json.dumps(payload).encode() if payload is not None else None
            with urlopen(Request(base + suffix, data=data, method=method,
                                 headers={"Content-Type": "application/json"}), timeout=30) as response:
                if response.headers.get_content_type() == "text/csv":
                    return list(csv.DictReader(StringIO(response.read().decode("utf-8-sig"))))
                return json.load(response)

        profile = "MTI2_COMMON_SPEC"
        options = request("/matrix?" + urlencode(dict(gyro_profile=profile, mag_profile=profile)))
        limits = options["worker_limits"]
        matrix = options["conditions"]
        self.assertEqual(len(matrix), 25)
        raw = [item for item in matrix if item["id"] in ("mekf-direct-raw", "mekf-raw60-raw")]
        spec = {"name": "HTTP 비교", "collection_id": collection["id"], "split": "TEST",
                "raw_noise": {k: {"mode": "dataset"} for k in ("gyro", "mag")},
                "conditions": raw, "reference_id": raw[0]["id"]}
        preview = request("/preview", spec)
        calibrated = next(c for c in matrix if c["id"] == "mekf-calibrated60-both")
        calibrated_spec = {**spec, "conditions": [calibrated], "reference_id": calibrated["id"]}
        self.assertEqual(request("/preview", calibrated_spec)["common_start_s"], 60)
        invalid = {**raw[0], "config": {**raw[0]["config"], "initial": "calibrated60"}}
        for route in ("/preview", ""):
            with self.subTest(route=route), self.assertRaises(HTTPError) as rejected:
                request(route, {**spec, "conditions": [invalid]})
            self.assertEqual(rejected.exception.code, 400)
            self.assertIn("보정", json.load(rejected.exception)["error"])
        self.assertEqual(preview["workers"], limits["default_workers"])
        spec["workers"] = min(2, limits["max_workers"])
        with self.assertRaises(HTTPError) as invalid_workers:
            request("/preview", {**spec, "workers": limits["max_workers"] + 1})
        self.assertEqual(invalid_workers.exception.code, 400)
        self.assertEqual(preview["available_total"], 2 * len(collection["members"][0]["windows"]))
        self.assertEqual(preview["common_start_s"], 60)
        rid = "/" + request(payload=spec)["id"]
        deadline = monotonic() + 120
        while (record := request(rid))["status"] in ("queued", "running") and monotonic() < deadline:
            sleep(0.2)
        self.assertEqual(record["status"], "done", record.get("error"))
        self.assertEqual(record["workers"], spec["workers"])
        self.assertEqual(record["failed"], 0)
        report = request(rid + "/results")
        count = len(collection["members"][0]["windows"])
        self.assertEqual(report["common_windows"], count)
        self.assertEqual(len(report["rows"]), count * 2)
        row = report["rows"][0]
        self.assertTrue(all(item["metrics"]["common_samples"] == 540 for item in report["rows"]))
        query = {"dataset_id": row["dataset_id"], "window_id": row["window_id"]}
        truth = request(rid + "/truth?" + urlencode(query))
        self.assertEqual(truth["time_s"], list(range(601)))
        trace = request(rid + "/trace?" + urlencode({**query, "condition_id": row["condition_id"]}))
        self.assertEqual(trace["time_s"], list(range(1, 601)))
        self.assertEqual(np.shape(trace["estimate_rpy_deg"]), (600, 3))
        self.assertTrue(np.allclose(trace["truth_rpy_deg"], truth["truth_rpy_deg"][1:]))
        dots = np.einsum("ij,ij->i", trace["q_true_wxyz"], trace["q_est_wxyz"])
        self.assertTrue((dots >= -1e-14).all())
        self.assertAlmostEqual(np.sqrt(np.mean(np.square(trace["attitude_error_deg"][60:]))),
                               row["metrics"]["common_rmse_deg"])
        gyro = request(rid + "/gyro?" + urlencode(query))
        self.assertEqual(np.shape(gyro["gyro_true_rad_s"]), (6000, 3))
        np.testing.assert_array_equal(gyro["gyro_time_s"], np.arange(1, 6001) / 10)
        np.testing.assert_array_equal(gyro["rpy"]["gyro_time_s"], truth["time_s"][1:])
        # Pitch rate does not depend on yaw or pitch: test the body vector at t=120.0s, not 119.1s.
        def pitch_rate(vector, pose_rpy):
            roll = np.deg2rad(pose_rpy[0])
            return np.cos(roll) * vector[1] - np.sin(roll) * vector[2]
        for field in ("gyro_raw_rad_s", "gyro_true_rad_s"):
            self.assertAlmostEqual(gyro["rpy"][field][119][1],
                                   pitch_rate(gyro[field][1199], truth["truth_rpy_deg"][120]))
        magnetic = request(rid + "/mag?" + urlencode(query))
        self.assertEqual(magnetic["mag_time_s"], truth["time_s"][1:])
        self.assertEqual(np.shape(magnetic["mag_true_uT"]), (600, 3))
        reference_rotation = Rotation.from_quat(truth["q_true_wxyz"][120], scalar_first=True)
        np.testing.assert_allclose(magnetic["inertial"]["mag_true_uT"][119],
                                   reference_rotation.apply(magnetic["mag_true_uT"][119]))
        for condition in raw:
            link = rid + "/gyro?" + urlencode({**query, "condition_id": condition["id"]})
            estimate = request(link)
            skip = 60 if condition["config"]["initial"] == "raw60" else 0
            self.assertEqual(estimate["bias_time_s"], list(range(skip + 1, 601)))
            self.assertEqual(estimate["gyro_time_s"], gyro["gyro_time_s"])
            self.assertEqual(np.shape(estimate["rate_est_rad_s"]), (6000, 3))
            estimate_pose = request(rid + "/trace?" + urlencode({**query, "condition_id": condition["id"]}))
            pose = estimate_pose["estimate_rpy_deg"][119]
            self.assertEqual(estimate["rpy"]["gyro_time_s"], estimate_pose["time_s"])
            self.assertEqual(estimate["rpy"]["bias_time_s"], estimate["bias_time_s"])
            self.assertAlmostEqual(estimate["rpy"]["rate_est_rad_s"][119][1], pitch_rate(estimate["rate_est_rad_s"][1199], pose))
            self.assertAlmostEqual(estimate["rpy"]["bias_est_rad_s"][119 - skip][1], pitch_rate(estimate["bias_est_rad_s"][119 - skip], pose))
            # At each update the new posterior bias first applies to the NEXT gyro sample.
            i = 10 * (skip + 1)
            np.testing.assert_allclose(np.array(gyro["gyro_raw_rad_s"])[i] - estimate["rate_est_rad_s"][i],
                                       estimate["bias_est_rad_s"][0], atol=1e-14)
            if condition["id"] == row["condition_id"]:
                expected_gyro = estimate
                mag_query = rid + "/mag?" + urlencode({**query, "condition_id": condition["id"]})
                expected_mag = request(mag_query)
                self.assertEqual(expected_mag["mag_used_uT"], magnetic["mag_raw_uT"])
                self.assertEqual(expected_mag["correction_time_s"], [])
                self.assertEqual(expected_mag["mag_correction_uT"], [])
                rotation = Rotation.from_quat(estimate_pose["q_est_wxyz"][119], scalar_first=True)
                np.testing.assert_allclose(expected_mag["inertial"]["mag_used_uT"][119],
                                           rotation.apply(magnetic["mag_raw_uT"][119]))

        # Replace one newly generated trace with the original attitude-only NPZ format.
        # The GET endpoint must enrich the existing evaluation and preserve its quaternion series.
        key = (rid[1:], query["dataset_id"], query["window_id"], row["condition_id"])
        old = BytesIO()
        np.savez_compressed(old, **manager.trace(*key))
        with manager.lock, manager.db:
            manager.db.execute("""UPDATE evaluations SET trace=? WHERE cache_key=(
                SELECT cache_key FROM results WHERE experiment=? AND dataset=? AND window=? AND condition=?)""",
                               (old.getvalue(), *key))
        replay_link = rid + "/gyro?" + urlencode({**query, "condition_id": row["condition_id"]})
        restored = request(replay_link)
        self.assertEqual(restored, expected_gyro)
        with patch("stage2_web.experiments.EvaluationProcess", side_effect=AssertionError("unexpected replay")):
            self.assertEqual(request(mag_query), expected_mag)
        with np.load(BytesIO(old.getvalue()), allow_pickle=False) as saved_attitude:
            np.testing.assert_array_equal(manager.trace(*key)["q_est_wxyz"], saved_attitude["q_est_wxyz"])
        # An intermediate archive already has gyro diagnostics, but no magnetometer arrays.
        gyro_only = BytesIO()
        np.savez_compressed(gyro_only, **manager.trace(*key), **manager.gyro_trace(manager.get(key[0]), *key[1:]))
        with manager.lock, manager.db:
            manager.db.execute("""UPDATE evaluations SET trace=? WHERE cache_key=(
                SELECT cache_key FROM results WHERE experiment=? AND dataset=? AND window=? AND condition=?)""",
                               (gyro_only.getvalue(), *key))
        self.assertEqual(request(mag_query), expected_mag)
        self.assertEqual(request(replay_link), expected_gyro)
        reverse = "?reference_id=" + raw[1]["id"]
        alternate = request(rid + "/results" + reverse)
        self.assertAlmostEqual(report["summary"][1]["delta_deg"], -alternate["summary"][0]["delta_deg"])
        windows = request(rid + "/windows.csv")
        self.assertEqual(len(windows), count * 2)
        self.assertEqual(windows[0]["common_samples"], "540")
        scenarios = request(rid + "/scenarios.csv" + reverse)
        self.assertEqual({r["reference_id"] for r in scenarios}, {raw[1]["id"]})
        self.assertEqual({r["condition_id"] for r in scenarios}, {c["id"] for c in raw})
        with self.assertRaises(HTTPError) as error:
            request(rid + "/truth?" + urlencode({**query, "window_id": 9999}))
        self.assertEqual(error.exception.code, 400)
        self.assertEqual(request()["experiments"][0]["id"], rid[1:])
        self.assertEqual(request(rid, method="DELETE")["id"], rid[1:])
        self.assertEqual(request()["experiments"], [])
        with self.assertRaises(HTTPError) as error:
            request(rid + "/results")
        self.assertEqual(error.exception.code, 404)
