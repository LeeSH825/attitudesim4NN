"""전송 목록과 과학 기록 양쪽에서 교란 배열의 변경을 거부한다."""
import json
import shutil
import unittest

from checks.batch_fixtures import isolated_layout, job
from checks.stage2_artifact_cases import digest, test_context as scanner_context
from checks.test_disturbance_identity import fixture
from stage2_web.cluster import artifacts
from stage2_web.cluster.cache_validation import CacheValidationError, verify_tree


class DisturbanceAsset(unittest.TestCase):
    def test_tampered_component(self):
        layout = self.enterContext(isolated_layout())
        key = "a" * 32
        job(layout, key)
        ctx = scanner_context(layout.state)
        root = layout.jobs / key / "data" / "stage3"
        settings = {"version": 1, "init_window": "allow", "manual": [
            {"kind": "bias_step", "sensor": "gyro", "unit": "deg/s", "profile": "*", "axis": "x",
             "start_s": 0, "duration_s": None, "magnitude": 2.5}]}
        fixture(root, False, "scenario_group", ("gyro", "mag"), settings)

        def scan():
            return next(i for i in artifacts.scan_item(ctx, "generation", key) if i["kind"] == "dataset")

        asset = scan()["asset"]
        wire = json.loads((ctx.exports / "manifests" / (asset["asset_id"] + ".json")).read_bytes())
        cached = layout.state / "received"
        for row in wire["files"]:
            rel = row["path"]
            source = root / rel
            if rel == "orbit_export/provenance.json":
                source = ctx.exports / "dataset" / key / "provenance.json"
            target = cached / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        verify_tree(cached, wire, None)
        row = next(r for r in wire["files"] if "/disturbance_" in r["path"])
        component = cached / row["path"]
        # ZIP 로컬 헤더의 수정 시각 한 바이트. 배열과 압축 형식은 여전히 읽을 수 있다.
        with component.open("r+b") as stream:
            stream.seek(10)
            byte = stream.read(1)
            stream.seek(10)
            stream.write(bytes((byte[0] ^ 1,)))
        with self.assertRaises(CacheValidationError) as error:
            verify_tree(cached, wire, None)
        self.assertEqual(error.exception.reason, "hash_mismatch")

        row["sha256"] = digest(component)
        with self.assertRaises(CacheValidationError) as error:
            verify_tree(cached, wire, None)
        self.assertEqual(error.exception.reason, "source_mismatch")
        shutil.copyfile(component, root / row["path"])
        result = scan()
        self.assertEqual(result["reason"], "source_mismatch")
        self.assertIn(row["path"], result["files"])
