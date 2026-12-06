"""Exercise window-aligned bands and the disturbance archive for local and received datasets."""

from contextlib import closing, nullcontext
import csv
from hashlib import sha256
from http.client import HTTPConnection
from io import BytesIO, StringIO
import json
from types import SimpleNamespace
from unittest import TestCase
from zipfile import ZipFile

from checks.batch_fixtures import document, isolated_layout, job, serve
from checks.test_disturbance_browser import JOB, build_result
from stage2_web.collections import collection_display, create_collection, preview_collection
from stage2_web.disturbance_views import overlays_for_row, read_overlay_records
from stage2_web.runs import RunStore


class DisplayRecords(TestCase):
    def test_applied_samples_profiles_and_passes_share_the_window_clock(self):
        layout = self.enterContext(isolated_layout())
        root = layout.jobs / JOB / "data/stage3"
        build_result(layout)
        document(root.parent / "manifest.json", {
            "attitude": {"station_visibility": {"intervals_s": [[35, 72], [110, 158], [210, 225]]}}})
        manifest = json.loads((root / "manifest.json").read_bytes())
        records = read_overlay_records(None, JOB, manifest, root)
        row = dict(manifest["records"][0], start_s=70, end_s=120)
        result = overlays_for_row(records, row, dict(mag="test", gyro="other"))
        event, = result["disturbances"]
        self.assertEqual((event["start_s"], event["end_s"], event["sensor"], event["profile"]),
                         (1, 11, "mag", "test"))
        self.assertEqual(event["magnitude"], [2, 3, 4])
        self.assertEqual(result["passes"], [{"start_s": 0, "end_s": 2}, {"start_s": 40, "end_s": 50}])
        self.assertTrue(result["passes_known"])
        self.assertEqual(overlays_for_row(records, row, dict(mag="other", gyro="test"))["disturbances"], [])
        self.assertEqual(overlays_for_row(({}, []), dict(start_s=0, end_s=100), {}),
                         {"disturbances": [], "passes": [], "passes_known": True})

    def test_local_summary_and_missing_received_pass_record(self):
        layout = self.enterContext(isolated_layout())
        store = SimpleNamespace(jobs=layout.jobs)
        dataset = layout.jobs / JOB / "data/stage3"
        row = {"start_s": 60, "end_s": 120}
        def overlay(path):
            return overlays_for_row(read_overlay_records(store, JOB, {}, path), row, {})
        document(dataset.parent / "manifest.json", {"attitude": {}})
        document(layout.jobs / JOB / "summary.json", {"station_visibility": {"intervals_s": [[70, 80]]}})
        self.assertEqual(overlay(dataset), {"disturbances": [], "passes_known": True,
                                            "passes": [{"start_s": 10, "end_s": 20}]})
        document(dataset.parent / "manifest.json", {"attitude": {"station_visibility": {"intervals_s": []}}})
        self.assertEqual(overlay(dataset), {"disturbances": [], "passes_known": True, "passes": []})
        received = layout.runtime / "received"
        self.assertEqual(overlay(received), {"disturbances": [], "passes_known": False, "passes": []})

    def test_downloaded_archive_matches_receipts_for_local_and_received_data(self):
        layout = self.enterContext(isolated_layout())
        build_result(layout)
        clean = job(layout, "c" * 32, ready=True)
        store = RunStore(layout.runtime, start=False, layout=layout)
        self.addCleanup(store.close)
        root = layout.jobs / JOB / "data/stage3"
        manifest = json.loads((root / "manifest.json").read_bytes())
        digest = "e" * 64
        local = f"/api/jobs/{JOB}/disturbances.zip"
        remote = f"/api/datasets/{digest}/disturbances.zip"
        info = dict(id="asset:" + digest, label="수신본", source="cluster_cache", asset_id=digest, origin={})
        store.asset_resolver = SimpleNamespace(lease=lambda key, kind: nullcontext((root, info, {})))
        service = self.enterContext(serve(store))
        entry, = manifest["records"][0]["disturbance"]["files"].values()
        for url in (local, remote):
            with self.subTest(url=url), closing(HTTPConnection("localhost", service.port, timeout=10)) as con:
                con.request("GET", url)
                response = con.getresponse()
                self.assertEqual(response.status, 200)
                self.assertEqual(response.getheader("Content-Type"), "application/zip")
                with ZipFile(BytesIO(response.read())) as archive:
                    self.assertEqual(set(archive.namelist()), {
                        "disturbances.json", "disturbances.csv", "manifest-summary.json", entry["path"]})
                    self.assertEqual(sha256(archive.read("disturbances.json")).hexdigest(),
                                     manifest["disturbances"]["sha256"])
                    self.assertEqual(json.loads(archive.read("manifest-summary.json")), manifest["disturbances"])
                    self.assertEqual(sha256(archive.read(entry["path"])).hexdigest(), entry["sha256"])
                    csv_row, = csv.DictReader(StringIO(archive.read("disturbances.csv").decode("utf-8-sig")))
                    self.assertEqual((csv_row["프로파일"], csv_row["시작 (s)"]), ("test", "61.0"))
        status, _ = service.request("GET", f"/api/jobs/{clean}/disturbances.zip")
        self.assertEqual(status, 404)

    def test_split_and_source_badges_leave_the_saved_manifest_untouched(self):
        layout = self.enterContext(isolated_layout())
        build_result(layout)
        clean = job(layout, "c" * 32, ready=True)
        store = RunStore(layout.runtime, start=False, layout=layout)
        self.addCleanup(store.close)
        snapshot = {"members": [dict(id=JOB, split="VALID"), dict(id=clean, split="TEST")]}
        result = collection_display(store, snapshot)
        self.assertEqual(result["disturbance_windows_by_split"], {"VALID": 1})
        self.assertEqual(result["members"][0]["disturbance_windows"], 1)
        self.assertNotIn("disturbance_windows", result["members"][1])
        self.assertNotIn("disturbance_windows", snapshot["members"][0])
        request = {"name": "창수 확인", "dataset_ids": [JOB], "ratios": {"TRAIN": 0, "VALID": 100, "TEST": 0}}
        plain = preview_collection(store, request)
        displayed = preview_collection(store, request, display=True)
        self.assertEqual(displayed["preview_token"], plain["preview_token"])
        view = create_collection(store, dict(request, preview_token=displayed["preview_token"]), display=True)
        saved = json.loads((layout.collections / view["id"] / "manifest.json").read_bytes())
        self.assertEqual({key: saved[key] for key in plain}, plain)
        self.assertEqual(view["disturbance_windows"], 1)
        self.assertNotIn("disturbance_windows", saved)
