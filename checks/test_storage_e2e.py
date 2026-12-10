"""실제 서버가 자료를 만든 뒤 다시 시작해 옮긴 모든 결과를 열 수 있는지 검사한다."""

import csv
from hashlib import sha256
from http.client import HTTPConnection
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from urllib.parse import urlencode

from checks.stage0_runtime import LocalAPI, generation_payload, safe_state
from checks.stage6_test_paths import check_paths
from checks.test_stage1_cluster_e2e import Node, wait_for
from checks.test_stage2_inventory_e2e import instrument_node, isolate_caches, support_source


def download(node, path):
    client = HTTPConnection("127.0.0.1", node.port, timeout=120)
    try:
        client.request("GET", path)
        response = client.getresponse()
        if response.status != 200:
            raise AssertionError(f"다운로드 HTTP {response.status}")
        return response.read()
    finally:
        client.close()


def read_json(node, path):
    return json.loads(download(node, path))


class StorageLifecycle(unittest.TestCase):
    def test_move_generation_training_and_analysis_and_reopen_results(self):
        with TemporaryDirectory(dir=check_paths()) as tmp:
            base = safe_state(tmp)
            node = Node(base, 1, set())
            isolate_caches(node, support_source())
            instrument_node(node)
            node.extra_env["INVOCATION_ID"] = "a" * 32
            node.extra_env["NUMEXPR_NUM_THREADS"] = "1"
            try:
                node.start("off", port=0)
                self.exercise(base, node)
            finally:
                node.stop()

    def exercise(self, base, node):
        profile = "MTI2_COMMON_SPEC"
        api = LocalAPI(node.port)
        single = node.ok("/api/jobs", {"truth": {"gyro_rate_hz": 10, "mag_rate_hz": 1}, "duration_s": 2, "orbit_source": "elements", "name": "저장 위치 시험"})["id"]
        api.wait("/api/jobs/" + single)
        batch = node.ok("/api/batches", {"name": "학습 입력", "base_config": generation_payload(),
                        "duration_s": 80, "window_s": 80, "spacing_s": 86400, "count": 3, "replicas": 1,
                        "ratios": {"TRAIN": 34, "VALID": 33, "TEST": 33}})["id"]
        done = api.wait("/api/batches/" + batch)
        self.assertEqual(done["counts"]["done"], 3)
        collection = done["collection_id"]
        collection_path = "/api/collections/" + collection
        members = node.ok(collection_path)["members"]
        self.assertEqual({member["split"] for member in members}, {"TRAIN", "VALID", "TEST"})
        training = node.ok("/api/stage9/jobs", dict(name="짧은 학습", start="raw60", source_kind="collection", source_id=collection,
                           profile=profile, mode="raw", features=False, passes=1, batch=1, threads=1,
                           cache_mib=16, rounds=1, validate_every=1))["id"]
        run = api.wait("/api/stage9/jobs/" + training)["run_id"]
        sensors = urlencode(dict(gyro_profile=profile, mag_profile=profile))
        conditions = node.ok("/api/experiments/matrix?" + sensors)["conditions"]
        raw = next(row for row in conditions if row["id"] == "mekf-direct-raw")
        experiment = node.ok("/api/experiments", dict(name="저장 위치 시험", collection_id=collection,
                             split="TEST", workers=1, raw_noise={k: {"mode": "dataset"} for k in ("gyro", "mag")},
                             conditions=[raw], reference_id=raw["id"]))["id"]
        exp_path = "/api/experiments/" + experiment
        evaluated = api.wait(exp_path)
        self.assertEqual(evaluated["failed"], 0)
        run_list = read_json(node, "/api/filter/datasets")["options"]["stage9_runs"]
        selected = next(item for item in run_list if item["id"] == run)
        member = next(m for m in members if m["split"] == "VALID")
        filter_settings = "/api/filter/settings?" + urlencode(dict(
            dataset=member["id"], window=member["windows"][0]["id"], stage9_run=run,
            stage9_sha256=selected["checkpoint_sha256"]))
        read_paths = ["/api/jobs", "/api/jobs/" + single, "/api/batches", "/api/batches/" + batch,
                      "/api/collections", collection_path, "/api/stage9", "/api/stage9/jobs/" + training,
                      "/api/experiments", exp_path, exp_path + "/results", filter_settings]
        def final_test_complete():
            result = node.ok("/api/stage9/jobs/" + training).get("test_evaluation", {})
            self.assertNotEqual(result.get("state"), "failed", result)
            return result.get("state") == "complete"

        wait_for("저장 위치 변경 전 최종 TEST 완료", final_test_complete, 120)
        before = {path: read_json(node, path) for path in read_paths}
        self.assertTrue(before[filter_settings]["available"])
        self.assertTrue(before[exp_path + "/results"]["rows"])
        csv_path = collection_path + "/training-index.csv"
        def training_rows():
            return list(csv.DictReader(io.StringIO(download(node, csv_path).decode("utf-8-sig"))))
        rows = training_rows()
        self.assertEqual({row["path_root"] for row in rows}, {"runtime"})
        results_csv = download(node, exp_path + "/windows.csv")
        runtime = node.state / "runtime"
        zip_path = "/api/jobs/" + single + "/download"
        archive = sha256(download(node, zip_path)).digest()
        roots = {kind: str(safe_state(base / kind)) for kind in ("generation", "training", "analysis")}
        saved = node.ok("/api/storage", roots)
        self.assertEqual(saved["pending"], roots)
        code, _ = node.raw("/api/restart", {})
        self.assertEqual(code, 202)
        self.assertEqual(node.process.wait(timeout=90), 75)
        node.stop()
        node.start("off", port=0)
        current = node.ok("/api/storage")
        self.assertIsNone(current["pending"])
        self.assertEqual({kind: loc["path"] for kind, loc in current["locations"].items()}, roots)
        for path, expected in before.items():
            with self.subTest(path=path):
                self.assertEqual(read_json(node, path), expected)
        self.assertIn(selected, read_json(node, "/api/filter/datasets")["options"]["stage9_runs"])
        self.assertEqual(training_rows(), [dict(row, path_root="generation") for row in rows])
        for row in rows:
            for name in ("truth", "field"):
                file = Path(roots["generation"]) / row[name + "_npz"]
                self.assertEqual(sha256(file.read_bytes()).hexdigest(), row[name + "_sha256"])
        self.assertEqual(download(node, exp_path + "/windows.csv"), results_csv)
        self.assertEqual(sha256(download(node, zip_path)).digest(), archive)
        moved_zip = Path(roots["generation"]) / "jobs" / single / "results.zip"
        self.assertEqual(sha256(moved_zip.read_bytes()).digest(), archive)
        weight = Path(roots["training"]) / "runs" / run / selected["filename"]
        self.assertEqual(sha256(weight.read_bytes()).hexdigest(), selected["checkpoint_sha256"])
        self.assertTrue((Path(roots["analysis"]) / "experiments.sqlite3").is_file())
        for path in (runtime / "jobs", runtime / "batches", runtime / "collections", runtime / "stage9",
                     runtime / "experiments.sqlite3", node.state / "runs"):
            self.assertFalse(path.exists(), path.name)


if __name__ == "__main__":
    unittest.main()
