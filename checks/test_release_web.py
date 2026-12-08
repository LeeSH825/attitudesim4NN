"""Installed state paths and update scheduling through the local web server."""

from functools import partial
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from orbit_update.client import UpdateError
from stage2_web.release_updates import ReleaseUpdates
from stage2_web.server import Handler


class ReleaseWebTest(unittest.TestCase):
    def test_catalogs_and_training_live_in_shared_state(self):
        # A fresh interpreter exercises the import-time defaults, just like a restarted server.
        script = """
from srcs.configs.spacecraft import SPACECRAFT_CATALOG_PATH, add_spacecraft_profile, load_spacecraft_catalog
from srcs.configs.ground_stations import GROUND_STATION_CATALOG_PATH
from srcs.configs.paths import PROJECT_ROOT, STATE_ROOT, RUNTIME_DIR
from stage2_web.filter_data import PROJECT_DATASETS
from stage2_web.stage9_checkpoints import RUNS
assert RUNTIME_DIR == STATE_ROOT / "runtime"
assert RUNS == STATE_ROOT / "runs"
assert PROJECT_DATASETS["project-600s"] == STATE_ROOT / "data/sensor_600s"
assert SPACECRAFT_CATALOG_PATH == STATE_ROOT / "config/spacecraft.json"
assert GROUND_STATION_CATALOG_PATH == STATE_ROOT / "config/ground_stations.json"
catalog = load_spacecraft_catalog()
if not any(row["model_tag"] == "TEST-PERSIST" for row in catalog["spacecraft"]):
    add_spacecraft_profile({"model_tag": "TEST-PERSIST", "mass_kg": 1.0})
assert b"TEST-PERSIST" in SPACECRAFT_CATALOG_PATH.read_bytes()
assert b"TEST-PERSIST" not in (PROJECT_ROOT / "config/spacecraft.json").read_bytes()
"""
        with TemporaryDirectory() as temp:
            env = {**os.environ, "ORBIT_STUDIO_STATE_DIR": temp}
            for _ in range(2):
                subprocess.run([sys.executable, "-B", "-c", script], env=env, check=True)
            self.assertTrue((Path(temp) / "config/ground_stations.json").is_file())

    def test_released_spacecraft_join_a_catalog_seeded_earlier(self):
        # The catalog in the state folder was seeded by an earlier release and may hold the user's rows.
        script = """
import json, sys
from srcs.configs.spacecraft import SPACECRAFT_CATALOG_PATH, get_spacecraft_profile, load_spacecraft_catalog
from srcs.dynamics.inertia import inertia_tensor
from stage2_web.configuration import add_released_spacecraft, options
expected = json.loads(sys.argv[1])
before = SPACECRAFT_CATALOG_PATH.read_bytes()
assert add_released_spacecraft() == expected
catalog = load_spacecraft_catalog()
tags = [row["model_tag"] for row in catalog["spacecraft"]]
assert catalog["default_model_tag"] == "BEE1012", catalog["default_model_tag"]
assert len(tags) == len({t.casefold() for t in tags}), tags
if expected:
    assert tags[-1] == "GRACE-FO" and "MY-SAT" in tags, tags
    vehicle = get_spacecraft_profile("GRACE-FO")
    assert vehicle["mass_kg"] == 600.2
    assert inertia_tensor(vehicle, vehicle["mass_kg"]).diagonal().tolist() == [134.45, 515.95, 594.14]
else:
    assert SPACECRAFT_CATALOG_PATH.read_bytes() == before
    assert next(r for r in catalog["spacecraft"] if r["model_tag"] == "Grace-FO")["mass_kg"] == 1.5
assert add_released_spacecraft() == []
preset, = options()["orbit_element_presets"]
assert preset["id"] == "GRACE-FO" and preset["values"] == {"altitude_m": 490000, "eccentricity": 0.0, "inclination_deg": 89.0}
"""
        shipped = json.loads(Path(__file__).resolve().parents[1].joinpath("config/spacecraft.json").read_bytes())
        older = [row for row in shipped["spacecraft"] if row["model_tag"] != "GRACE-FO"]
        for own, expected in (({"model_tag": "MY-SAT", "mass_kg": 2.0}, ["GRACE-FO"]),
                              ({"model_tag": "Grace-FO", "mass_kg": 1.5}, [])):
            with self.subTest(own=own["model_tag"]), TemporaryDirectory() as temp:
                config = Path(temp) / "config"
                config.mkdir()
                config.joinpath("spacecraft.json").write_text(
                    json.dumps(dict(shipped, spacecraft=[*older, own])), encoding="utf-8")
                subprocess.run([sys.executable, "-B", "-c", script, json.dumps(expected)],
                               env={**os.environ, "ORBIT_STUDIO_STATE_DIR": temp}, check=True)

    def test_only_same_origin_can_queue_the_published_release(self):
        latest = {"current": "v1.0.0", "tag": "v1.0.1", "available": True}
        with TemporaryDirectory() as temp, patch("orbit_update.client.check", return_value=latest) as check:
            updates = ReleaseUpdates(temp)
            with ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, store=None, updates=updates)) as server:
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()

                def request(method, path, payload=None, origin=None):
                    headers = {"Content-Type": "application/json"}
                    if origin:
                        headers["Origin"] = origin
                    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                    try:
                        connection.request(method, "/api/updates" + path,
                                           body=json.dumps(payload) if payload is not None else None, headers=headers)
                        response = connection.getresponse()
                        return response.status, json.load(response)
                    finally:
                        connection.close()

                try:
                    origin = f"http://127.0.0.1:{server.server_port}"
                    self.assertTrue(request("GET", "")[1]["available"])
                    for bad_origin in (None, "https://example.org"):
                        self.assertEqual(request("POST", "/request", {"tag": latest["tag"]}, bad_origin)[0], 403)
                    self.assertEqual(request("POST", "/request", {"tag": "v100.0.0"}, origin)[0], 409)
                    self.assertEqual(request("POST", "/request", {"tag": latest["tag"], "repository": "other"}, origin)[0], 400)
                    marker = Path(temp) / "update-request.json"
                    self.assertFalse(marker.exists())
                    self.assertEqual(request("POST", "/request", {"tag": latest["tag"]}, origin)[0], 202)
                    self.assertEqual(json.loads(marker.read_bytes()), {"tag": latest["tag"]})
                    self.assertEqual(request("GET", "")[1]["pending"], latest["tag"])
                    check.assert_called_once()
                finally:
                    server.shutdown()
                    thread.join()

    def test_offline_status_and_source_checkout(self):
        with TemporaryDirectory() as temp, patch("orbit_update.client.check", side_effect=UpdateError("offline")) as check:
            self.assertEqual(ReleaseUpdates(None).status(), {"enabled": False})
            updates = ReleaseUpdates(temp)
            self.assertIn("error", updates.status())
            with self.assertRaises(ValueError):
                updates.request("v1.0.1")
            self.assertFalse((Path(temp) / "update-request.json").exists())
            check.assert_called_once()
