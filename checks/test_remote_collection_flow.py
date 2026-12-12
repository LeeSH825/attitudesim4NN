"""실제 두 앱에서 노드 데이터의 분할과 원본 등록을 확인한다."""
from contextlib import ExitStack
import json
import secrets
from time import monotonic, sleep
import unittest
from urllib.parse import quote

import numpy as np

from checks.cluster_harness import PROFILE
from checks.stage0_runtime import generation_payload, training_generation_payload
from checks.stage8_preview import LOOPBACK, preview
from checks.test_stage1_cluster_e2e import wait_for
from checks.test_stage2_inventory_e2e import completed


def until(read, timeout=240):
    end = monotonic() + timeout
    while monotonic() < end:
        value = read()
        if value:
            return value
        sleep(.4)
    raise AssertionError("시험 노드가 작업을 완료하지 못했습니다.")


class RemoteCollectionFlow(unittest.TestCase):
    def submit(self, kind, params, *, copy=None):
        body = dict(kind=kind, target_node_id=self.node, params=params, request_id=secrets.token_hex(16))
        if copy is not None:
            body["home_copy"] = copy
        start = monotonic()
        job_id = self.home.ok("jobs", body)["job_id"]

        def finished():
            job = self.home.ok("jobs/" + job_id)
            self.assertNotIn(job["status"], ("unknown","cancelled","failed"), (job.get("summary") or {}).get("error"))
            return job if job["status"] == "succeeded" else None

        job = until(finished)
        self.assertNotIn("home_copy", job["spec"])
        if kind == "collection":
            print(f"collection {params['action']} round_trip={monotonic() - start:.3f}s")
        return job

    def receive(self, job, automatic):
        path = "jobs/" + job["job_id"]
        self.assertIn("original_copy", job["result"]["assets"], job["result"].get("original_copy_reason"))
        if not automatic:
            self.assertEqual(job["home_copy"]["state"], "idle")
            self.home.ok(path + "/home-copy", {})

        def status():
            copy = self.home.ok(path)["home_copy"]
            self.assertNotEqual(copy["state"], "failed", copy.get("detail"))
            return copy if copy["state"] == "complete" else None
        copy = until(status)
        self.assertEqual(copy["requested"], automatic)
        count = len(self.home.ok("transfers")["requests"])
        self.home.ok(path + "/home-copy", {})
        self.assertEqual(until(status)["received_bytes"], 0)
        self.assertEqual(len(self.home.ok("transfers")["requests"]), count)

    def connect_pair(self, pair, stack):
        self.home = pair.nodes[1]
        self.worker = pair.add(stack, 2, mode="on")
        net = self.home.ok("network", dict(LOOPBACK, name="원본 시험", label="제출 PC"))
        entry = self.worker.ok("join", dict(label="생성 PC", endpoint=net["endpoint"],
            invite_code=self.home.invite()["invite_code"], ca_fingerprint=net["ca_fingerprint"]))
        self.home.ok("approve", dict(enrollment_id=entry["enrollment_id"], permissions=["read","submit","execute","serve"]))
        self.node = wait_for("등록", lambda: self.worker.ok("status").get("node_id"), 45)
        for app in (self.home,self.worker):
            app.ok("provider", LOOPBACK)
        until(lambda: any(n["node_id"] == self.node and "collection" in (n.get("capabilities") or {}).get("job_kinds", [])
                          for n in self.home.ok("nodes")["nodes"]))

    def test_generated_originals(self):
        with preview(empty=True, mode="on") as pair, ExitStack() as stack:
            self.connect_pair(pair, stack)
            for index, automatic in enumerate((True,False)):
                with self.subTest(generate=automatic):
                    document = training_generation_payload()
                    document["stage3"]["seed"] += index
                    job = self.submit("generate", dict(name="센서 원본",document=document), copy=automatic)
                    self.receive(job, automatic)
                    single = job["result"]["local_id"]
                    self.assertIn(single, {r["id"] for r in self.home.ok("/api/collections/sources")["sources"]})
                    self.assertFalse(self.home.ok("/api/jobs/" + single).get("download_url"))
                    self.same_shares(single,"generation",("dataset","test_windows"))
            for index, automatic in enumerate((False,True)):
                with self.subTest(generate_batch=automatic):
                    request = dict(name="배치 원본 " + str(index), base_config=generation_payload(),
                        duration_s=80, window_s=80, count=3, replicas=1, spacing_s=86400,
                        ratios=dict(TRAIN=34,VALID=33,TEST=33), sensor_seed=173+index)
                    request["preview_token"] = self.home.ok("/api/batches/preview",request)["preview_token"]
                    job = self.submit("generate_batch",dict(name=request["name"],request=request),copy=automatic)
                    self.receive(job,automatic)
                    batch = self.home.ok("/api/batches/" + job["result"]["local_id"])
                    self.assertEqual(batch["counts"]["done"],3)
                    grouped = [r for r in self.home.ok("/api/collections/sources")["sources"] if r.get("batch_id")==batch["id"]]
                    self.assertEqual(len(grouped),3)
                    self.same_shares(batch["collection_id"],"collection",("collection","test_windows"))
            self.remote_split(batch)
            self.train_and_compare("dataset", single)

    def test_imported_collection_local_test(self):
        with preview(empty=True, mode="on") as pair, ExitStack() as stack:
            self.connect_pair(pair, stack)
            request = dict(name="묶음 학습 원본", base_config=generation_payload(), duration_s=80, window_s=80,
                           count=3, replicas=1, spacing_s=86400, ratios=dict(TRAIN=34, VALID=33, TEST=33),
                           sensor_seed=175)
            request["preview_token"] = self.home.ok("/api/batches/preview", request)["preview_token"]
            job = self.submit("generate_batch", dict(name=request["name"], request=request), copy=True)
            path = "jobs/" + job["job_id"]

            def ready():
                status = self.home.ok(path)["home_copy"]
                self.assertNotEqual(status["state"], "failed", status.get("detail"))
                return status["state"] == "complete"

            until(ready)
            batch = self.home.ok("/api/batches/" + job["result"]["local_id"])
            source_id = batch["collection_id"]
            collection = self.home.ok("/api/collections/" + source_id)
            self.assertEqual({m["split"] for m in collection["members"]}, {"TRAIN", "VALID", "TEST"})
            catalog = self.home.ok("catalog?kind=original_copy&origin=" + self.node + "&limit=200")["assets"]
            sizes = {row["asset_id"]: row["bytes"] for row in catalog}
            original = job["result"]["assets"]["original_copy"]
            dependencies = next(row["dependencies"] for row in catalog if row["asset_id"] == original)
            self.assertEqual(set(dependencies), {m["id"] for m in collection["members"]})
            print(f"생성 묶음 사본 {sizes[original]} bytes, 실행 사본 {len(dependencies)}개 "
                  f"{sum(sizes[aid] for aid in dependencies.values())} bytes")
            self.train_and_compare("collection", source_id)

    def same_shares(self, local_id, scope, kinds):
        self.home.ok("shares", dict(selected=[dict(scope=scope,local_id=local_id)]))
        self.home.ok("rescan", {})
        def same(kind):
            for a in self.home.ok("catalog?kind=" + kind)["assets"]:
                origins = {x["origin_node_id"] for x in a["aliases"] if x["local_id"]==local_id}
                if len(origins) == 2 and self.node in origins:
                    return True
        for kind in kinds:
            until(lambda: same(kind), 90)

    def remote_split(self,batch):
        rows = self.submit("collection",dict(action="list"))["result"]["sources"]
        rows = [r for r in rows if r.get("batch_id")==batch["id"]]
        original = self.worker.ok("/api/collections/" + batch["collection_id"])
        self.assertEqual({r["id"] for r in rows},{m["id"] for m in original["members"]})
        members = [dict(origin_node_id=self.node,local_id=r["id"],manifest_sha256=r["manifest_sha256"],
                        split_sha256=r["split_sha256"]) for r in rows]
        options = {k:original[k] for k in ("ratios","seed","group_overlaps","split_order")}
        options["name"] = "노드 저장"
        params = dict(options,members=members)
        payload = dict(options,dataset_ids=[r["id"] for r in rows])
        local = self.worker.ok("/api/collections/preview",payload)
        remote = self.submit("collection", dict(params,action="preview"))["result"]["preview"]
        for key in ("counts","assignments","groups","preview_token","can_save"):
            self.assertEqual(local[key],remote[key],key)
        self.assertTrue(all("windows" not in r for r in remote["members"]))
        job = self.submit("collection", dict(params,action="create",preview_token=remote["preview_token"]),copy=False)
        self.receive(job, False)
        key = job["result"]["collection_id"]
        result = self.worker.ok("/api/collections/" + key)
        direct = self.worker.ok("/api/collections",dict(payload,preview_token=local["preview_token"]))
        self.assertTrue(result["remote"])
        self.assertEqual(result["assignments"],direct["assignments"])
        self.assertEqual(result["preview_token"],direct["preview_token"])
        self.assertEqual(self.home.ok("/api/collections/preview", payload)["assignments"],result["assignments"])
        self.assertEqual((self.home.state/"runtime/collections"/key/"manifest.json").read_bytes(),
                         (self.worker.state/"runtime/collections"/key/"manifest.json").read_bytes())
        self.same_shares(key,"collection",("collection","test_windows"))

    def train_and_compare(self, kind, source_id):
        req = dict(name="가져온 원본 학습", start="raw60", source_kind=kind, source_id=source_id, profile=PROFILE,
                   mode="raw",features=False,threads=1,batch=1,cache_mib=0,passes=1,rounds=1,validate_every=1)
        key = self.home.ok("/api/stage9/jobs",req)["id"]
        run = completed(self.home,"/api/stage9/jobs/" + key)
        def locally_evaluated(app, run_id):
            status = app.ok("/api/stage9/runs/" + quote(run_id,safe="") + "/test-evaluation")
            self.assertNotEqual(status.get("state"),"failed",status.get("error"))
            return status["id"] if status.get("state") == "complete" else None
        first = until(lambda: locally_evaluated(self.home, run["run_id"]))
        self.home.ok("shares",dict(selected=[dict(scope="training",local_id=key)]))
        self.home.ok("rescan",{})
        def shared():
            return next((a["asset_id"] for a in self.worker.ok("catalog?kind=training_result")["assets"]
                         if any(x["local_id"] == key for x in a["aliases"])),None)
        model = until(shared)
        def imported():
            record = self.worker.ok("import",dict(kind="training_result",asset_id=model))
            self.assertNotEqual(record["state"],"failed",record.get("reason"))
            return record["local_id"] if record["state"]=="imported" else None
        run_id = until(imported)
        second = until(lambda: locally_evaluated(self.worker, run_id))
        left = self.home.state/"runtime/test-evaluations"/first
        right = self.worker.state/"runtime/test-evaluations"/second
        results = [json.loads((folder / "result.json").read_bytes()) for folder in (left, right)]
        for result in results:
            self.assertEqual(result["source_kind"], kind)
            self.assertNotIn("received_at", result)
            self.assertGreater(result["windows"], 0)
        for field in ("checkpoint_sha256", "manifest_sha256", "member_manifests", "window_ids"):
            self.assertEqual(results[0][field], results[1][field], field)
        paths = {p.relative_to(left) for p in left.rglob("*.npz")}
        self.assertTrue(paths)
        self.assertEqual(paths,{p.relative_to(right) for p in right.rglob("*.npz")})
        for path in paths:
            with np.load(left/path,allow_pickle=False) as a, np.load(right/path,allow_pickle=False) as b:
                self.assertEqual(set(a),set(b))
                for name in a:
                    self.assertEqual((a[name].dtype,a[name].shape,a[name].tobytes()),
                                     (b[name].dtype,b[name].shape,b[name].tobytes()),name)
