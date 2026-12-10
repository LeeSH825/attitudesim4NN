"""로컬 미리보기와 원격 발행이 같은 생성 설정을 판정하는지 확인한다."""

from contextlib import closing
from http.client import HTTPConnection
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from uuid import uuid4

from checks.batch_fixtures import isolated_layout, serve
from stage2_web.batch_plan import build_batch_plan
from stage2_web.cluster import executors, jobs, submitter
from stage2_web.cluster.agent import AgentStore
from stage2_web.cluster.errors import ClusterError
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
        doc = {"truth": {"gyro_rate_hz": 10, "mag_rate_hz": 1}, "orbit_source": "elements", "duration_s": 120,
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
        self.assertEqual(event["saved_samples"], event["samples"])
        self.assertTrue(all(n is None for n in event["affected"].values()))
        settings["init_window"] = "allow"
        code, allowed = api.request("POST", "/api/disturbances/preview", {"config": doc})
        self.assertEqual(code, 200)
        self.assertEqual(set(allowed["runs"][0]["disturbances"][0]["samples"].values()), {50})
        self.assertEqual(set(allowed["runs"][0]["disturbances"][0]["saved_samples"].values()), {50})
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

    def test_publisher_and_node_use_the_same_configuration(self):
        def node():
            layout = self.enterContext(isolated_layout())
            store = RunStore(layout.runtime, start=False, layout=layout)
            self.addCleanup(store.close)
            return SimpleNamespace(store=store, agent=SimpleNamespace(
                store=AgentStore(store.folder / "cluster/agent.sqlite3")))

        issuer, runner = node(), node()
        sent = {}

        def accept(path, payload):
            self.assertEqual(path, "/v1/jobs")
            spec = dict(format=jobs.FORMAT, **{k: payload[k] for k in ("target_node_id", "kind", "inputs", "params")})
            sent[spec["kind"]] = jobs.validate_spec(spec)
            return dict(job_id=uuid4().hex, request_id=payload["request_id"], created=True,
                        request_sha256=jobs.request_digest(spec))

        issuer.agent.relay = accept
        settings = {"version": 1, "init_window": "allow", "manual": [
            dict(kind="bias_step", sensor="gyro", profile="*", axis="x", unit="deg/s",
                 start_s=1, duration_s=None, magnitude=3)]}
        doc = dict(duration_s=120, orbit_source="elements", truth=dict(gyro_rate_hz=10, mag_rate_hz=1),
                   stage3=dict(enabled=True, window_s=60,
                                                                        disturbances=settings))
        name = "센서 교란"
        target = str(uuid4())
        submitter.submit(issuer, dict(kind="generate", target_node_id=target, params=dict(name=name, document=doc)))
        spec = sent["generate"]
        attempt = dict(job_id=uuid4().hex, attempt_id=uuid4().hex, local_id=uuid4().hex, issuer_node_id=str(uuid4()),
                       request_sha256=jobs.request_digest(spec), spec=spec)
        with patch("stage2_web.cluster.capabilities._reference_data", return_value={"state": "ready"}):
            executors.prepare(runner, attempt)
        cfg = json.loads((runner.store.jobs / attempt["local_id"] / "configuration.json").read_bytes())
        self.assertEqual(jobs.request_digest(submitter.json_config(cfg)), spec["params"]["config_sha256"])
        self.assertEqual(cfg["stage3"]["disturbances"], spec["params"]["document"]["stage3"]["disturbances"])

        base = {**doc, "stage3": {**doc["stage3"], "window_s": 600}}
        request = dict(base_config=base, duration_s=120, window_s=60, sensor_seed=27, count=2,
                       ratios={"TRAIN": 100, "VALID": 0, "TEST": 0})
        submitter.submit(issuer, dict(kind="generate_batch", target_node_id=target,
                                      params=dict(name=name, request=request)))
        params = sent["generate_batch"]["params"]
        self.assertEqual(params["request"]["base_config"]["stage3"]["disturbances"], settings)
        plan = build_batch_plan(runner.store, {**params["request"], "name": name})
        self.assertEqual(plan["preview_token"], params["plan_token"])
        self.assertEqual(plan["disturbance_counts"], [1, 1])

    def test_large_disturbance_specs_obey_the_coordinator_limit(self):
        layout = self.enterContext(isolated_layout())
        store = RunStore(layout.runtime, start=False, layout=layout)
        self.addCleanup(store.close)
        manual = dict(kind="bias_step", sensor="gyro", profile="*", axis="x", unit="deg/s",
                      start_s=1, duration_s=2, magnitude=1.25)
        generator = dict(kind="bias_drift", sensor="gyro", profile="*", axis="random_direction", unit="deg/s/h",
                         duration_s=[1, 2], rate=[-1, 1], rate_per_hour=0.01, after="zero")
        settings = dict(version=1, init_window="allow", manual=[manual] * 1000, random=[generator] * 1000)
        doc = dict(orbit_source="elements", duration_s=120, truth=dict(gyro_rate_hz=10, mag_rate_hz=1),
                   stage3=dict(enabled=True, window_s=60,
                                                                        disturbances=settings))
        target = str(uuid4())
        spec = submitter._snapshot(SimpleNamespace(store=store), dict(kind="generate", target_node_id=target,
                                                                      params=dict(name="크기 시험", document=doc)))
        self.assertLess(len(jobs.canonical_bytes(spec)), jobs.MAX_SPEC)
        rows = spec["params"]["document"]["stage3"]["disturbances"]["manual"]
        rows *= 8
        self.assertGreater(len(jobs.canonical_bytes(spec)), jobs.MAX_SPEC)
        with self.assertRaises(ClusterError) as rejected:
            jobs.validate_spec(spec)
        self.assertEqual((rejected.exception.status, rejected.exception.reason), (413, "invalid_request"))
