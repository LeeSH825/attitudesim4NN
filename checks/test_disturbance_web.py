"""로컬 미리보기와 원격 발행이 같은 생성 설정을 판정하는지 확인한다."""

from contextlib import closing
from http.client import HTTPConnection
import json
from unittest import TestCase

from checks.batch_fixtures import isolated_layout, serve
from stage2_web.cluster.submitter import InvalidGeneration, submit
from stage2_web.runs import RunStore


class LocalDisturbances(TestCase):
    def test_preview_and_local_submission(self):
        layout = self.enterContext(isolated_layout())
        store = RunStore(layout.runtime, start=False, layout=layout)
        self.addCleanup(store.close)
        api = self.enterContext(serve(store))
        settings = {"version": 1, "init_window": "clear", "manual": [
            {"kind": "bias_step", "sensor": "gyro", "profile": "*", "axis": "x", "unit": "deg/s",
             "start_s": 1, "duration_s": 5, "magnitude": 1}]}
        doc = {"orbit_source": "elements", "duration_s": 120,
               "stage3": {"enabled": True, "window_s": 120, "disturbances": settings}}
        batch = {"base_config": doc, "count": 2, "replicas": 2, "duration_s": 120, "window_s": 120,
                 "ratios": {"TRAIN": 100, "VALID": 0, "TEST": 0}}
        code, result = api.request("POST", "/api/disturbances/preview", {"batch": batch})
        self.assertEqual(code, 200, result)
        self.assertEqual([r["index"] for r in result["runs"]], [0, 3])
        self.assertEqual([r["seed"] for r in result["runs"]], [11, 14])
        self.assertEqual(result["disturbance_counts"], [1] * 4)
        self.assertTrue(result["warnings"])
        code, plan = api.request("POST", "/api/batches/preview", batch)
        self.assertEqual(code, 200, plan)
        self.assertEqual(plan["disturbance_counts"], result["disturbance_counts"])
        code, single = api.request("POST", "/api/disturbances/preview", {"config": doc})
        self.assertEqual(code, 200, single)
        self.assertEqual(single["runs"][0]["disturbances"][0]["applied_intervals"], [])
        event = single["runs"][0]["disturbances"][0]
        self.assertTrue(all(n == 0 for n in event["samples"].values()))
        self.assertTrue(all(n is None for n in event["affected"].values()))
        settings["init_window"] = "allow"
        code, allowed = api.request("POST", "/api/disturbances/preview", {"config": doc})
        self.assertEqual(code, 200)
        self.assertEqual(set(allowed["runs"][0]["disturbances"][0]["samples"].values()), {50})
        self.assertEqual(api.request("POST", "/api/jobs", doc)[0], 202)
        with closing(HTTPConnection("localhost", api.port, timeout=10)) as conn:
            conn.request("POST", "/api/disturbances/preview", json.dumps({"config": doc}),
                         {"Content-Type": "application/json", "Origin": "https://untrusted.invalid"})
            response = conn.getresponse()
            self.assertEqual(response.status, 403)
            self.assertIn("error", json.load(response))
        del settings["init_window"]
        for path, body in (("/api/disturbances/preview", {"config": doc}), ("/api/jobs", doc),
                           ("/api/batches/preview", batch)):
            with self.subTest(path=path):
                status, detail = api.request("POST", path, body)
                self.assertEqual(status, 400)
                self.assertIn("초기화 구간 정책", detail["error"])

    def test_publisher_refuses_both_remote_kinds(self):
        source = {"stage3": {"disturbances": {}}}
        for kind, params in (("generate", {"document": source}),
                             ("generate_batch", {"request": {"base_config": source}})):
            with self.subTest(kind=kind), self.assertRaisesRegex(InvalidGeneration, "이 PC에서 생성하세요"):
                submit(None, {"kind": kind, "params": params})
