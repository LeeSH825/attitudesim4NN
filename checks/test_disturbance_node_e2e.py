"""두 노드에서 교란 배치 결과를 전송하고 받은 묶음으로 학습한다."""
from contextlib import ExitStack, closing
from http.client import HTTPConnection
from io import BytesIO
import json
import os
import secrets
import unittest
from zipfile import ZipFile

import numpy as np

from checks.cluster_harness import BUDGET, PROFILE
from checks.stage0_runtime import generation_payload, safe_state
from checks.stage8_preview import LOOPBACK, preview
from checks.test_stage1_cluster_e2e import wait_for
from checks.test_stage3_transfer_e2e import source_url
from srcs.datasets.metadata import sha256_file


def read(path):
    return json.loads(path.read_bytes())


def submit(issuer, target, kind, params):
    accepted = issuer.ok("jobs", dict(request_id=secrets.token_hex(16), target_node_id=target,
                                     kind=kind, params=params))

    def finished():
        job = issuer.ok("jobs/" + accepted["job_id"])
        if job["status"] in ("failed", "cancelled", "unreconciled"):
            reason = next((a["reason"] for a in reversed(job["attempts"]) if a.get("reason")), "")
            raise AssertionError(f"{kind} {job['status']} {reason}")
        return job if job["status"] == "succeeded" else None

    return wait_for(kind, finished, 480)


def local_batch(node, request):
    batch = node.ok("/api/batches", request)

    def finished():
        result = node.ok("/api/batches/" + batch["id"])
        if result["status"] in ("failed", "cancelled"):
            raise AssertionError("대조용 로컬 배치 생성 실패")
        return result if result["status"] == "done" else None

    return wait_for("로컬 배치", finished, 300)


class DisturbanceNodeTests(unittest.TestCase):
    def test_mag_gate_pretraining(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        with preview(empty=True) as pair, ExitStack() as stack:
            origin = pair.nodes[1]
            target = pair.add(stack, 2)
            network = origin.ok("network", dict(LOOPBACK, name="배율 시험", label="제출 PC"))
            entry = target.ok("join", dict(label="학습 PC", endpoint=network["endpoint"],
                              invite_code=origin.invite()["invite_code"], ca_fingerprint=network["ca_fingerprint"]))
            origin.ok("approve", dict(enrollment_id=entry["enrollment_id"], permissions=["read", "execute", "serve"]))
            node_id = wait_for("학습 PC 등록", lambda: target.ok("status").get("node_id"), 45)
            for node in (origin, target):
                node.ok("provider", LOOPBACK)
            wait_for("학습 PC 연결", lambda: any(n["node_id"] == node_id and n["state"] == "online"
                     for n in origin.ok("nodes")["nodes"]), 60)
            base = generation_payload()
            base["stage3"]["disturbances"] = dict(
                version=1, init_window="allow",
                manual=[dict(kind="bias_step", sensor="mag", profile="*", unit="uT", axis="y",
                             magnitude=3, start_s=69, duration_s=None)])
            request = dict(name="배율 학습 자료", base_config=base, duration_s=310, window_s=310, count=3,
                           replicas=1, spacing_s=86400, ratios={"TRAIN": 34, "VALID": 33, "TEST": 33}, sensor_seed=173)
            collection = local_batch(origin, request)["collection_id"]
            origin.ok("shares", {"selected": [dict(scope="collection", local_id=collection)]})
            origin.ok("rescan", {})
            source = wait_for("묶음 광고", lambda: next((a["asset_id"] for a in origin.ok("catalog?kind=collection")["assets"]
                              if any(alias["local_id"] == collection for alias in a["aliases"])), None), 90)
            fixed = dict(mag_gate="log_linear", mag_gate_training="frozen")
            for name, options in (("배율 방법 B", fixed), ("믿을 초 60개 시작", dict(start="trusted60"))):
                with self.subTest(name=name):
                    params = dict(BUDGET, name=name, features=False, source=dict(kind="collection", asset_id=source),
                                  profile=PROFILE, mode="frozen")
                    params.update(options)
                    job = submit(origin, node_id, "train_single", params)
                    self.assertEqual(job["result"]["node_id"], node_id)
                    for key, value in options.items():
                        self.assertEqual(job["spec"]["params"]["training"][key], value)
                    self.check_gate_import(origin, job["result"]["run"]["result_asset_id"], params["start"])

    def check_gate_import(self, origin, model, start):
        body = dict(kind="training_result", asset_id=model)

        def imported():
            status, result = origin.raw("import", body, timeout=90)
            self.assertTrue(200 <= status < 300, result)
            self.assertNotEqual(result["state"], "failed", result)
            return result if result["state"] == "imported" else None

        run_id = wait_for("배율 학습 결과 받기", imported, 180)["local_id"]
        run = origin.state / "runs" / run_id
        config = read(run / "config.json")
        gate = "start_gate" if start == "trusted60" else "mag_gate"
        gate_file = run / (gate + "_pretrained.pt")
        curve_file = run / (gate + "_pretrain.jsonl")
        self.assertEqual(sha256_file(gate_file), config[gate + "_sha256"])
        rows = [json.loads(line) for line in curve_file.read_bytes().splitlines()]
        self.assertTrue(rows)
        if start == "trusted60":
            self.assertFalse(config["start_gate_shared"])
            self.assertEqual(config["start_gate_file"], gate_file.name)
            curve = read(run / "curve.json")["start_gate_pretrain"]
            self.assertEqual([row["selection_loss"] for row in curve], [row["selection_loss"] for row in rows])
        else:
            self.assertEqual(len(rows), config["mag_gate_source"]["cycles"])
            self.assertEqual(min(row["selection_loss"] for row in rows), config["mag_gate_source"]["selection_loss"])
        expected = {p: p.read_bytes() for p in (gate_file, curve_file, run / "curve.json")}
        for path in expected:
            path.unlink()
        status, repaired = origin.raw("import", dict(body, curve_only=True), timeout=90)
        self.assertEqual(status, 200, repaired)
        self.assertTrue(repaired["curve_available"])
        for path, content in expected.items():
            self.assertEqual(path.read_bytes(), content, path.name)

    def check_dataset(self, remote, cached, local, seed):
        manifest = read(cached / "manifest.json")
        summary = manifest["disturbances"]
        comparison = [summary["file"]]
        self.assertEqual(sha256_file(cached / summary["file"]), summary["sha256"])
        history = read(cached / summary["file"])
        self.assertEqual(history["seed"], seed)
        self.assertEqual(summary["count"], len(history["disturbances"]))
        self.assertEqual(summary["windows"], 1)
        self.assertTrue(any(e["source"] == "random" for e in history["disturbances"]))
        for row in manifest["records"]:
            ids = history["windows"][str(row["id"])]
            receipt = read(cached / "windows" / f"{row['id']:04d}" / "receipt.json")
            self.assertEqual(receipt["disturbance"], row["disturbance"])
            self.assertEqual(row["disturbance"]["ids"], ids)
            file = row["disturbance"]["files"][PROFILE]
            self.assertEqual(sha256_file(cached / file["path"]), file["sha256"])
            with np.load(cached / file["path"], allow_pickle=False) as arrays:
                seen = set()
                for sensor in ("mag", "gyro"):
                    seen.update(np.unique(arrays[sensor + "_disturbance_ids"]).tolist())
                self.assertEqual(sorted(seen - {0}), ids)
            comparison.append(file["path"])
        for name in comparison:
            expected = (local / name).read_bytes()
            self.assertTrue((remote / name).read_bytes() == expected, name)
            self.assertTrue((cached / name).read_bytes() == expected, name)

    def test_batch_import_and_training(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        with preview(empty=True) as pair, ExitStack() as stack:
            receiver = pair.nodes[1]
            producer = pair.add(stack, 2)
            network = receiver.ok("network", dict(LOOPBACK, name="교란 시험", label="학습 PC"))
            entry = producer.ok("join", dict(label="생성 PC", endpoint=network["endpoint"],
                                invite_code=receiver.invite()["invite_code"], ca_fingerprint=network["ca_fingerprint"]))
            receiver.ok("approve", dict(enrollment_id=entry["enrollment_id"],
                                        permissions=["read", "submit", "execute", "serve"]))
            producer_id = wait_for("생성 PC 등록", lambda: producer.ok("status").get("node_id"), 45)
            receiver_id = receiver.ok("status")["node_id"]
            for node in (receiver, producer):
                node.ok("provider", LOOPBACK)
            wait_for("두 노드 연결", lambda: sum(n["state"] == "online" for n in receiver.ok("nodes")["nodes"]) == 2, 60)

            base = generation_payload()
            base["stage3"]["disturbances"] = dict(
                version=1, init_window="allow",
                manual=[dict(kind="bias_step", sensor="mag", profile="*", unit="uT", axis="y",
                             magnitude=3, start_s=10, duration_s=None)],
                random=[dict(kind="bias_step", sensor="gyro", profile="*", unit="deg/s", axis="random_axis",
                             rate_per_hour=360, magnitude=[-0.2, 0.2], duration_s=[2, 10])])
            request = dict(name="교란 입력", base_config=base, duration_s=80, window_s=80, count=3,
                           replicas=1, spacing_s=86400, ratios={"TRAIN": 34, "VALID": 33, "TEST": 33}, sensor_seed=173)
            plan = receiver.ok("/api/batches/preview", request)
            job = submit(receiver, producer_id, "generate_batch", dict(
                name=request["name"], request=dict(request, preview_token=plan["preview_token"])))
            remote = producer.ok("/api/batches/" + job["result"]["local_id"])
            self.assertEqual(remote["counts"]["done"], 3)
            self.assertEqual(remote["plan"]["preview_token"], job["spec"]["params"]["plan_token"])
            asset = job["result"]["assets"]["collection"]
            listing = wait_for("묶음 광고", lambda: next((a for a in receiver.ok("catalog?kind=collection")["assets"]
                                                        if a["asset_id"] == asset), None), 90)

            def imported():
                result = receiver.ok("import", dict(asset_id=asset, kind="collection"))
                if result["state"] == "failed":
                    raise AssertionError("묶음 가져오기 실패")
                return result if result["state"] == "imported" else None

            local_id = wait_for("묶음 가져오기", imported, 180)["local_id"]
            collection = receiver.ok("/api/collections/" + local_id)
            dependencies = listing["dependencies"]
            self.assertEqual(collection["disturbance_windows_by_split"], {"TRAIN": 1, "VALID": 1})
            self.assertEqual({m["id"] for m in collection["members"] if m["split"] != "TEST"}, {"asset:" + d for d in dependencies.values()})
            source = producer.ok(source_url("collection", remote["collection_id"]))
            imported_source = receiver.ok(source_url("collection", local_id))
            self.assertEqual((imported_source["train_windows"], imported_source["validation_windows"]), (1, 1))
            projected = receiver.ok(source_url("collection", "asset:" + asset))
            for key in ("fingerprint", "train_windows", "validation_windows", "window_s", "profiles"):
                self.assertEqual(source[key], projected[key])
            self.assertEqual((projected["train_windows"], projected["validation_windows"]), (1, 1))

            training = submit(producer, receiver_id, "train_single", dict(
                BUDGET, name="교란 학습", source=dict(kind="collection", asset_id=asset),
                profile=PROFILE, mode="raw", features=False))
            self.assertEqual(training["result"]["node_id"], receiver_id)
            self.assertEqual(training["spec"]["inputs"]["source"], asset)

            replay = local_batch(receiver, request)
            self.assertEqual(replay["counts"]["done"], 3)
            cache = safe_state(receiver.ok("status")["cache_dir"]) / "objects"
            original = producer.ok("/api/collections/" + remote["collection_id"])
            split_by_job = {member["id"]: member["split"] for member in original["members"]}
            for index, (row, copy) in enumerate(zip(remote["jobs"], replay["jobs"], strict=True)):
                seed = request["sensor_seed"] + index
                self.assertEqual((row["sensor_seed"], copy["sensor_seed"]), (seed, seed))
                if row["id"] not in dependencies:
                    self.assertEqual(split_by_job[row["id"]], "TEST")
                    continue
                member_asset = dependencies[row["id"]]
                endpoint = "/api/datasets/" + member_asset
                summary = receiver.ok(endpoint + "/disturbance-summary")
                self.assertEqual(summary["disturbances"], read(cache / member_asset / "manifest.json")["disturbances"])
                self.assertEqual(receiver.ok(endpoint + "/disturbances.json"), read(cache / member_asset / "disturbances.json"))
                with closing(HTTPConnection("localhost", receiver.port, timeout=30)) as connection:
                    connection.request("GET", endpoint + "/disturbances.zip")
                    response = connection.getresponse()
                    self.assertEqual(response.status, 200)
                    with ZipFile(BytesIO(response.read())) as archive:
                        for name in archive.namelist():
                            if name == "disturbances.json" or name.endswith(".npz"):
                                self.assertEqual(archive.read(name), (cache / member_asset / name).read_bytes())
                        self.assertEqual(json.loads(archive.read("manifest-summary.json")), summary["disturbances"])
                self.check_dataset(producer.state / "runtime/jobs" / row["id"] / "data/stage3",
                                   cache / dependencies[row["id"]],
                                   receiver.state / "runtime/jobs" / copy["id"] / "data/stage3", seed)
