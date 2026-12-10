"""Independent local web processes, real generation workers and durable delivery boundaries."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import HTTPConnection
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import tempfile
import time
import unittest
from urllib.parse import urlencode

import psutil

from checks.stage4_privacy import AuditedNode, inspect_live_jobs
from checks.stage0_runtime import generation_payload, safe_state
from checks.test_stage1_cluster_e2e import LOCAL, wait_for
from checks.test_stage2_inventory_e2e import canonical, completed, instrument_node, isolate_caches, logged_tail, support_source
from checks.test_stage3_transfer_e2e import meter


FAULTS = r"""
import json, os, pathlib, re, sys, time
def worker_and_link(event, args):
    if event == "subprocess.Popen":
        argv = args[1]
        words = argv if isinstance(argv, str) else " ".join(map(str, argv))
        match = re.search(r"-m\s+stage2_web\.runs\s+.*?([0-9a-f]{32})\"?\s*$", words)
        if match:
            with (root / "worker-starts").open("a", encoding="ascii") as trace:
                print(match[1], file=trace)
    if event == "socket.connect" and isinstance(args[1], tuple):
        block = root / "block-port"
        if block.is_file() and str(args[1][1]) == block.read_text(encoding="ascii"):
            raise ConnectionRefusedError("test coordinator link unavailable")
sys.addaudithook(worker_and_link)
def boundary(label, record):
    marker = root / ("crash-" + label)
    if marker.is_file():
        marker.unlink()
        (root / "observed-crash").write_text(json.dumps(record), encoding="ascii")
        os._exit(75)
if "stage2_web.server" in sys.orig_argv:
    (root / "server-pid").write_text(str(os.getpid()), encoding="ascii")
    from stage2_web.cluster.agent import Agent
    from stage2_web.cluster.execution import Execution
    from stage2_web.cluster.errors import ClusterError
    reserve = Execution.reserve
    def after_reserve(self, reply):
        value = reserve(self, reply)
        if reply["attempts"]:
            ids = {item["attempt_id"] for item in reply["attempts"]}
            candidate = next(r for r in self.rows() if r["attempt_id"] in ids)
            boundary("reserved", {k: candidate[k] for k in ("attempt_id", "fence", "local_id")})
        return value
    Execution.reserve = after_reserve
    relay = Agent.relay
    def limited_relay(self, path, body=None):
        if path.endswith("/events") and any(e["state"] == "succeeded" for e in body["events"]):
            boundary("completed", {"attempt_id": path.split("/")[3], "fence": body["fence"], "local_id": body["local_id"]})
        result = relay(self, path, body)
        drop = root / "drop-submission-reply"
        if path == "/v1/jobs" and body and drop.is_file():
            drop.unlink()
            (root / "committed-job").write_text(result["job_id"], encoding="ascii")
            raise ClusterError("coordinator_unreachable", 503)
        return result
    Agent.relay = limited_relay
    rename = pathlib.Path.rename
    def after_rename(self, target):
        result = rename(self, target)
        if self.parent.name.startswith(".submitting-") and result.parent == state / "runtime" / "jobs":
            record = json.loads((result / "job.json").read_bytes())
            if record.get("cluster"):
                boundary("registered", {"attempt_id": record["cluster"]["attempt_id"], "local_id": result.name})
        return result
    pathlib.Path.rename = after_rename
elif "stage2_web.runs" in sys.orig_argv:
    replace = pathlib.Path.replace
    def gated_progress(self, target):
        result = replace(self, target)
        hold = root / "hold-worker"
        if result.name == "progress.json" and hold.is_file() and json.loads(result.read_bytes())["progress"] > 0:
            deadline = time.monotonic() + 90
            while hold.is_file() and time.monotonic() < deadline:
                time.sleep(.05)
        return result
    pathlib.Path.replace = gated_progress
"""


def cleanup_tree(parent):
    for attempt in range(80):
        try:
            shutil.rmtree(safe_state(parent))
            return
        except OSError:
            if attempt == 79:
                raise
            time.sleep(.1)


class JobNode(AuditedNode):
    """Keep the PID and creation time of our actual server when Python uses a venv launcher."""
    def start(self, mode="on"):
        marker = self.root / "server-pid"
        marker.unlink(missing_ok=True)
        self.server_process = None
        try:
            super().start(mode)
        finally:
            if not self.units and self.process and self.process.poll() is None and marker.exists():
                server = psutil.Process(int(marker.read_text("ascii")))
                if server.pid != self.process.pid and self.process.pid not in {p.pid for p in server.parents()}:
                    raise AssertionError("시험이 띄운 서버의 부모 PID가 다릅니다.")
                self.server_process = server

    def stop(self, force=False):
        server = getattr(self, "server_process", None)
        if force and server and server.is_running():
            server.kill()
            server.wait(timeout=10)
        super().stop(force=force)
        self.server_process = None


def short_generation():
    baseline = generation_payload()
    return {"duration_s": 12, "epoch_utc_iso": baseline["epoch_utc_iso"], "orbit_source": "elements",
            "truth": baseline["truth"]}


def starts(node):
    trace = node.root / "worker-starts"
    return trace.read_text("ascii").splitlines() if trace.exists() else []


def upload_orbit(node):
    radius = 7000000
    omega = math.sqrt(3.986004418e14 / radius**3)
    rows = ["t_s,x_m,y_m,z_m,vx_m_s,vy_m_s,vz_m_s"]
    for t in range(121):
        cos, sin = math.cos(omega*t), math.sin(omega*t)
        rows.append(f"{t},{radius*cos},{radius*sin},0,{-radius*omega*sin},{radius*omega*cos},0")
    connection = HTTPConnection(LOCAL, node.port, timeout=10)
    try:
        connection.request("POST", "/api/uploads", ("\n".join(rows) + "\n").encode("ascii"), {"Content-Type": "text/csv"})
        response = connection.getresponse()
        if response.status not in (200, 201):
            raise AssertionError(f"시험 궤적 업로드 HTTP {response.status}")
        return json.load(response)["id"]
    finally:
        connection.close()


class RemoteGenerationCases(unittest.TestCase):
    def setUp(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        for name in ("ORBIT_STUDIO_CLUSTER_KEY_DIR", "ORBIT_STUDIO_CLUSTER_CACHE_DIR"):
            if name in os.environ:
                safe_state(os.environ[name])
        source = support_source()
        parent = Path(tempfile.mkdtemp(prefix="stage4-jobs-", dir=safe_state(os.environ["TEMP"])))
        self.addCleanup(cleanup_tree, parent)
        credentials = set()
        self.nodes = []
        self.nodes.extend(JobNode(parent, i, credentials, self.nodes) for i in (1, 2, 3))
        for node in self.nodes:
            self.addCleanup(node.inspect_state)
        self.first, self.second, self.third = self.nodes
        for node in self.nodes:
            self.addCleanup(node.stop, force=True)
            isolate_caches(node, source)
            instrument_node(node)
            with (node.temp / "sitecustomize.py").open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(FAULTS)
            node.extra_env.update(ORBIT_STUDIO_CLUSTER_RESCAN_S="3", ORBIT_STUDIO_CLUSTER_HEARTBEAT_S=".5",
                                  ORBIT_STUDIO_CLUSTER_CACHE_DIR=str(safe_state(node.cluster / "cache")))
        self.addCleanup(self.diagnostics)
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(JobNode.start, self.nodes))
        provider = {"advertise_host": LOCAL, "bind_host": LOCAL, "port": 0}
        net = self.first.ok("network", dict(provider, name="작업 시험", label="1번"))
        self.co_port = net["endpoint"].split(":")[-1]
        self.ids = {1: self.first.ok("status")["node_id"]}
        for node in (self.second, self.third):
            req = node.ok("join", dict(label=f"{node.number}번", endpoint=net["endpoint"],
                          ca_fingerprint=net["ca_fingerprint"], invite_code=self.first.invite()["invite_code"]))
            perms = ["read", "execute", "serve"] if node is self.second else ["read"]
            self.first.ok("approve", dict(enrollment_id=req["enrollment_id"], permissions=perms))
            self.ids[node.number] = wait_for("등록", lambda: node.ok("status").get("node_id"), 30)
        for node in (self.first, self.second):
            self.assertTrue(node.ok("provider", provider)["listening"])
        wait_for("세 노드 heartbeat", lambda: len([n for n in self.first.ok("nodes")["nodes"]
                                                   if n["state"] == "online"]) == 3, 30)

    def tearDown(self):
        inspect_live_jobs(self.nodes)

    def diagnostics(self):
        result = self._outcome.result
        if any(test is self for test, _ in result.errors + result.failures):
            for node in self.nodes:
                logged_tail(node)

    def body(self, document=None, number=2):
        return {"request_id": secrets.token_hex(16), "target_node_id": self.ids[number], "kind": "generate",
                "params": {"name": "원격 생성", "document": short_generation() if document is None else document}}

    def submit(self, body=None):
        code, doc = self.first.raw("jobs", body or self.body())
        self.assertEqual(code, 202, doc.get("reason"))
        return doc["job_id"]

    def finish(self, jid):
        def poll():
            record = self.first.ok("jobs/" + jid)
            if record["status"] in ("failed", "cancelled"):
                attempt, = record["attempts"]
                local = attempt["local_id"]
                if any(r["id"] == local for r in self.second.ok("/api/jobs")["jobs"]):
                    completed(self.second, "/api/jobs/" + local)
                self.fail(f"생성 {record['status']} ({attempt['reason']})")
            return record if record["status"] == "succeeded" else None
        return wait_for("원격 결과 발행", poll, 150)

    def check_success(self, jid):
        result = self.finish(jid)
        attempt, = result["attempts"]
        local = attempt["local_id"]
        self.assertEqual(starts(self.second).count(local), 1)
        matches = [r for r in self.second.ok("/api/jobs")["jobs"] if r.get("cluster", {}).get("job_id") == jid]
        self.assertEqual([r["id"] for r in matches], [local])
        directory = self.second.state / "runtime" / "jobs" / local
        self.assertTrue((directory / "summary.json").is_file() and (directory / "results.zip").is_file())
        self.assertEqual(result["result"]["local_id"], local)
        self.assertEqual(result["result"]["node_id"], self.ids[2])
        self.assertEqual(result["target_node_id"], self.ids[2])
        self.assertEqual(result["issuer_node_id"], self.ids[1])
        return result, directory

    def test_invalid_generation_preserves_local_validation_message(self):
        for change in ({"duration_s": 0}, {"spacecraft_profile": "없는-위성-프로파일"}):
            with self.subTest(field=next(iter(change))):
                doc = dict(short_generation(), **change)
                local_code, local = self.first.raw("/api/jobs", doc)
                remote_code, remote = self.first.raw("jobs", self.body(doc))
                self.assertEqual((local_code, remote_code, remote.get("reason")), (400, 400, "invalid_generation"))
                self.assertRegex(local["error"], "[가-힣]")
                self.assertEqual(remote["error"], local["error"])
        self.assertEqual(self.first.ok("execution")["submissions"], [])
        self.assertEqual(self.first.ok("jobs")["jobs"], [])

    def test_lost_submission_and_three_readers(self):
        document = generation_payload()
        document.update(duration_s=80, stage3=dict(document["stage3"], window_policy="scenario_group"))
        body = self.body(document)
        denied, doc = self.first.raw("jobs", body, csrf=False)
        self.assertEqual((denied, doc["reason"]), (403, "csrf_failed"))
        (self.first.root / "drop-submission-reply").touch()
        code, reply = self.first.raw("jobs", body)
        self.assertEqual((code, reply["reason"], reply["request_id"]), (503, "submission_unconfirmed", body["request_id"]))
        jid = self.submit(body)
        self.assertEqual((self.first.root / "committed-job").read_text("ascii"), jid)
        changed = {**body, "params": {**body["params"], "name": "수정"}}
        code, refusal = self.first.raw("jobs", changed)
        self.assertEqual((code, refusal["reason"]), (409, "request_conflict"))
        self.assertEqual(len(self.first.ok("jobs")["jobs"]), 1)
        result, _ = self.check_success(jid)
        local, assets = result["result"]["local_id"], result["result"]["assets"]
        self.assertTrue(assets["generation_result"])
        self.assertTrue(assets["dataset"])
        for node in self.nodes:
            self.assertEqual(self.first.ok("jobs/" + jid), node.ok("jobs/" + jid))
        for node in (self.first, self.third):
            self.assertEqual((starts(node), node.ok("/api/jobs")["jobs"]), ([], []))
        def catalog_result():
            return next((r for r in self.third.ok("catalog?limit=200")["histories"]
                         if r["local_run_id"] == local and r["origin_node_id"] == self.ids[2]), None)
        self.assertEqual(wait_for("결과 인벤토리", catalog_result, 45)["result_asset_id"], assets["generation_result"])
        states = list(dict.fromkeys(e["state"] for e in result["events"]))
        self.assertEqual(states, ["accepted", "preparing", "running", "publishing", "succeeded"])

    def test_external_upload_and_user_profiles(self):
        tag, station = "test-satellite", "test-station"
        for node, mass in ((self.first, 12), (self.second, 18)):
            node.ok("/api/spacecraft", {"model_tag": tag, "mass_kg": mass, "uniform_box_m": [.2, .2, .3]})
        self.first.ok("/api/ground-stations", {"station_id": station, "latitude_deg": 37.4, "longitude_deg": 127.2})
        upload = upload_orbit(self.first)
        document = dict(short_generation(), duration_s=120, orbit_source="external", upload_id=upload,
                        spacecraft_profile=tag, ground_station_profile=station)
        jid = self.submit(self.body(document))
        result, directory = self.check_success(jid)
        aid = result["spec"]["inputs"]["trajectory"]
        self.assertIn("input_transfer", [e.get("phase") for e in result["events"]])
        params = result["spec"]["params"]
        self.assertNotIn("upload_id", params["document"])
        request = json.loads((directory / "request.json").read_bytes())
        self.assertNotEqual(request["upload_id"], upload)
        source = (self.first.state / "runtime/uploads" / (upload + ".npy")).read_bytes()
        imported = (self.second.state / "runtime/uploads" / (request["upload_id"] + ".npy")).read_bytes()
        self.assertEqual(sha256(imported).digest(), sha256(source).digest())
        self.assertEqual(meter(self.first, "sent", asset=aid), len(source))
        self.assertEqual(meter(self.second, "received", asset=aid), len(source))
        self.assertTrue((self.second.temp / "secret-digests").read_text("ascii").split())
        cfg = json.loads((directory / "configuration.json").read_bytes())
        self.assertEqual(sha256(canonical(cfg)).hexdigest(), params["config_sha256"])
        self.assertEqual(cfg["spacecraft"]["mass_kg"], 12)
        self.assertEqual(params["document"]["attitude"]["ground_stations"][station]["latitude_deg"], 37.4)
        self.assertEqual(result["result"]["assets"]["trajectory"], aid)
        output_asset = result["result"]["assets"]["generation_result"]
        def published():
            return next((a for a in self.third.ok("catalog?kind=generation_result")["assets"]
                         if a["asset_id"] == output_asset), None)
        self.assertEqual(wait_for("출력 의존 자산", published, 45)["dependencies"]["trajectory"], aid)

    def test_remote_batch_generation(self):
        # Node 2 builds and runs the whole batch, then shares its collection as the job's result.
        request = dict(name="원격 묶음", base_config=generation_payload(), duration_s=80, window_s=80, count=3,
                       replicas=2, spacing_s=86400, ratios={"TRAIN": 34, "VALID": 33, "TEST": 33})
        preview = self.first.ok("/api/batches/preview", request)
        jid = self.submit({"request_id": secrets.token_hex(16), "target_node_id": self.ids[2], "kind": "generate_batch",
                           "params": {"name": request["name"],
                                      "request": {**request, "preview_token": preview["preview_token"]}}})

        def poll():
            record = self.first.ok("jobs/" + jid)
            if record["status"] in ("failed", "cancelled"):
                self.fail(f"묶음 {record['status']} ({record['attempts'][-1]['reason']})")
            return record if record["status"] == "succeeded" else None
        result = wait_for("원격 묶음 결과", poll, 420)
        params = result["spec"]["params"]
        self.assertEqual(params["total_runs"], 6)
        self.assertNotIn("preview_token", params["request"])
        local = result["result"]["local_id"]
        batch = self.second.ok("/api/batches/" + local)
        self.assertEqual((batch["status"], batch["counts"]["done"], batch["counts"]["total"]), ("done", 6, 6))
        # The token is computed from the request as sent (profiles resolved), and the node reached it.
        self.assertEqual(batch["plan"]["preview_token"], params["plan_token"])
        collection = self.second.ok("/api/collections/" + batch["collection_id"])
        self.assertEqual(len(collection["members"]), 6)
        aid = result["result"]["assets"]["collection"]
        states = list(dict.fromkeys(e["state"] for e in result["events"]))
        self.assertEqual(states, ["accepted", "preparing", "running", "publishing", "succeeded"])
        self.assertEqual(result["summary"]["batch"], {"total": 6, "done": 6, "failed": 0})
        # The issuer only previewed; nothing ran there.
        self.assertEqual((self.first.ok("/api/batches")["batches"], starts(self.first)), ([], []))
        listed = wait_for("공유된 묶음", lambda: next((a for a in self.third.ok("catalog?kind=collection")["assets"]
                                                    if a["asset_id"] == aid), None), 60)
        self.assertEqual(len(listed["dependencies"]), 4)
        # Node 1 imports the collection to compare filters on its own PC.
        def imported():
            reply = self.first.ok("import", {"asset_id": aid, "kind": "collection"})
            return reply if reply["state"] == "imported" else None
        reply = wait_for("묶음 가져오기", imported, 180)
        local = self.first.ok("/api/collections/" + reply["local_id"])
        self.assertTrue(all(m["id"].startswith("heldout-" if m["split"] == "TEST" else "asset:")
                            for m in local["members"]))
        self.assertEqual(sorted(m["split"] for m in local["members"]), sorted(m["split"] for m in collection["members"]))
        self.assertEqual(self.first.ok("import", {"asset_id": aid, "kind": "collection"})["local_id"], reply["local_id"])
        self.assertEqual([i["asset_id"] for i in self.first.ok("imports")["imports"]], [aid])
        profile = "MTI2_COMMON_SPEC"
        matrix = self.first.ok("/api/experiments/matrix?" + urlencode({"gyro_profile": profile, "mag_profile": profile}))
        raw = next(c for c in matrix["conditions"] if c["id"] == "mekf-direct-raw")
        preview = self.second.ok("/api/experiments/preview", {"collection_id": batch["collection_id"], "split": "TEST",
                                                              "raw_noise": {"gyro": {"mode": "dataset"}, "mag": {"mode": "dataset"}},
                                                              "conditions": [raw], "reference_id": raw["id"]})
        self.assertEqual((preview["available_total"], preview["total"]), (2, 2))
        # Trimming keeps the imported files, and removing them by hand is refused.
        code, refusal = self.first.raw("cache/remove", {"asset_id": next(iter(listed["dependencies"].values()))})
        self.assertEqual((code, refusal["reason"]), (409, "asset_imported"))

    def test_remote_batch_with_external_orbit_and_local_profiles(self):
        # The spacecraft and station tags exist only on the submitting PC, which sends their values.
        tag, station = "batch-satellite", "batch-station"
        self.first.ok("/api/spacecraft", {"model_tag": tag, "mass_kg": 12, "uniform_box_m": [.2, .2, .3]})
        self.first.ok("/api/ground-stations", {"station_id": station, "latitude_deg": 37.4, "longitude_deg": 127.2})
        upload = upload_orbit(self.first)
        base = dict(generation_payload(), duration_s=120, orbit_source="external", upload_id=upload,
                    spacecraft_profile=tag, ground_station_profile=station)
        request = dict(name="외부 궤적 묶음", base_config=base, duration_s=120, window_s=120, count=1, replicas=2,
                       start_utc=base["epoch_utc_iso"], ratios={"TRAIN": 100, "VALID": 0, "TEST": 0})
        preview = self.first.ok("/api/batches/preview", request)
        jid = self.submit({"request_id": secrets.token_hex(16), "target_node_id": self.ids[2], "kind": "generate_batch",
                           "params": {"name": request["name"],
                                      "request": {**request, "preview_token": preview["preview_token"]}}})

        def poll():
            record = self.first.ok("jobs/" + jid)
            if record["status"] in ("failed", "cancelled"):
                self.fail(f"묶음 {record['status']} ({record['attempts'][-1]['reason'] if record['attempts'] else record.get('wait_reason')})")
            return record if record["status"] == "succeeded" else None
        result = wait_for("외부 궤적 원격 묶음", poll, 420)
        shipped = result["spec"]["params"]["request"]["base_config"]
        self.assertFalse({"upload_id", "spacecraft_profile", "ground_station_profile"} & shipped.keys())
        self.assertEqual(shipped["spacecraft"]["mass_kg"], 12)
        self.assertIn(station, shipped["attitude"]["ground_stations"])
        self.assertIn("input_transfer", [e.get("phase") for e in result["events"]])
        batch = self.second.ok("/api/batches/" + result["result"]["local_id"])
        self.assertEqual((batch["status"], batch["counts"]["done"]), ("done", 2))
        member = batch["jobs"][0]["id"]
        cfg = json.loads((self.second.state / "runtime" / "jobs" / member / "configuration.json").read_bytes())
        self.assertEqual(cfg["spacecraft"]["mass_kg"], 12)

    def test_tle_history_differs_between_nodes(self):
        # The coordinator synced a history the executing node does not have.
        from checks.test_stage4_generation import write_synced_copy

        count = write_synced_copy(self.first.state / "data" / "tle" / "live")
        document = dict(short_generation(), orbit_source="tle",
                        tle={"selection": "on_tle_arrival", "history_id": "BEE1012"})
        result, directory = self.check_success(self.submit(self.body(document)))
        params = result["spec"]["params"]
        self.assertEqual(len(params["tle_history"]["pairs"]), count)
        self.assertNotIn("tle.invalid", json.dumps(result["spec"]))
        cfg = json.loads((directory / "configuration.json").read_bytes())
        self.assertEqual(cfg["tle"]["catalog_size"], count)
        cfg["tle"].pop("path")
        self.assertEqual(sha256(canonical(cfg)).hexdigest(), params["config_sha256"])

    def test_missing_reference_then_recovery(self):
        self.second.stop()
        cache = safe_state(self.second.root / "empty-support")
        cache.mkdir()
        ready = self.second.extra_env["BSK_SUPPORT_DATA_CACHE"]
        self.second.extra_env["BSK_SUPPORT_DATA_CACHE"] = str(cache)
        self.second.start()
        jid = self.submit()
        def failed():
            result = self.first.ok("jobs/" + jid)
            return result if result["status"] == "failed" else None
        result = wait_for("참조 자료 누락", failed, 40)
        self.assertEqual(result["attempts"][0]["reason"], "reference_data_missing")
        self.assertTrue(result["events"][-1]["summary"]["missing"])
        self.assertEqual((starts(self.second), self.second.ok("/api/jobs")["jobs"]), ([], []))
        self.second.stop()
        self.second.extra_env["BSK_SUPPORT_DATA_CACHE"] = ready
        self.second.start()
        self.check_success(self.submit())

    def test_restart_each_delivery_boundary(self):
        for point in ("reserved", "registered", "completed"):
            with self.subTest(boundary=point):
                marker = self.second.root / "observed-crash"
                marker.unlink(missing_ok=True)
                (self.second.root / ("crash-" + point)).touch()
                jid = self.submit()
                wait_for("시도 경계에서 실행 서버 종료", lambda: self.second.process.poll() is not None, 100)
                self.assertEqual(self.second.process.returncode, 75)
                observed = json.loads(marker.read_bytes())
                before, = self.first.ok("jobs/" + jid)["attempts"]
                self.second.stop(force=True)
                self.second.start()
                result, directory = self.check_success(jid)
                after, = result["attempts"]
                self.assertEqual((before["attempt_id"], before["fence"]), (after["attempt_id"], after["fence"]))
                for key, value in observed.items():
                    self.assertEqual(after[key], value)
                self.assertEqual(directory.name, observed["local_id"])
        self.assertEqual(len(starts(self.second)), 3)

    def test_partition_and_coordinator_shutdown(self):
        for outage in ("link", "coordinator"):
            with self.subTest(outage=outage):
                hold = self.second.root / "hold-worker"
                hold.touch()
                jid = self.submit()
                def running():
                    record = self.first.ok("jobs/" + jid)
                    if record["status"] == "running" and record["attempts"][0]["progress"] > 0:
                        return record["attempts"][0]
                attempt = wait_for("실제 생성 워커 진행", running, 45)
                if outage == "link":
                    (self.second.root / "block-port").write_text(self.co_port, encoding="ascii")
                    for node in (self.first, self.third):
                        wait_for("임대 만료", lambda: node.ok("jobs/" + jid)["status"] == "unknown", 20)
                else:
                    self.first.stop(force=True)
                hold.unlink()
                completed(self.second, "/api/jobs/" + attempt["local_id"])
                wait_for("로컬 outbox 보존", lambda: any(
                    r["job_id"] == jid and r["state"] == "succeeded" for r in self.second.ok("execution")["inbox"]), 40)
                if outage == "link":
                    (self.second.root / "block-port").unlink()
                else:
                    self.first.start()
                result, _ = self.check_success(jid)
                accepted, = result["attempts"]
                self.assertEqual((accepted["attempt_id"], accepted["fence"]), (attempt["attempt_id"], attempt["fence"]))
                seqs = [e["seq"] for e in result["events"]]
                self.assertEqual(seqs, list(range(1, len(seqs) + 1)))
                self.assertEqual(len([e for e in result["events"] if e["state"] == "succeeded"]), 1)

    def test_busy_permission_and_offline_local_start(self):
        hold = self.second.root / "hold-worker"
        hold.touch()
        local = self.second.ok("/api/jobs", short_generation())["id"]
        def busy():
            row = next(n for n in self.first.ok("nodes")["nodes"] if n["node_id"] == self.ids[2])
            return row["capabilities"]["slots"]["generate"]["used"] > 0
        wait_for("대상 로컬 작업", busy, 25)
        jid = self.submit()
        wait_for("대상 슬롯 대기", lambda: self.first.ok("jobs/" + jid)["wait_reason"] == "target_busy")
        self.assertFalse(self.first.ok("jobs/" + jid)["attempts"])
        hold.unlink()
        completed(self.second, "/api/jobs/" + local)
        self.check_success(jid)
        no_execute = self.submit(self.body(number=3))
        row = self.first.ok("jobs/" + no_execute)
        self.assertEqual((row["wait_reason"], row["attempts"]), ("target_not_permitted", []))
        self.assertEqual(self.first.ok("jobs/" + no_execute + "/cancel", {})["status"], "cancelled")
        self.second.stop()
        pending = self.submit()
        self.first.stop(force=True)
        self.second.start()
        local = self.second.ok("/api/jobs", short_generation())["id"]
        completed(self.second, "/api/jobs/" + local)
        self.assertFalse(any(r["job_id"] == pending for r in self.second.ok("execution")["inbox"]))
        self.first.start()
        self.check_success(pending)


if __name__ == "__main__":
    unittest.main()
