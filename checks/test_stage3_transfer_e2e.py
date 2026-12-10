"""Four independent web processes, real generated inputs and direct mTLS transfers."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from itertools import accumulate
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
import unittest

from checks.stage0_runtime import generation_payload, safe_state
from checks.test_stage1_cluster_e2e import LOCAL, Node, wait_for
from checks.test_stage2_inventory_e2e import (
    canonical, completed, dataset_oracle, instrument_node, isolate_caches, logged_tail, support_source,
)


PROFILES = ["MTI2_COMMON_SPEC", "BNO086_RAW_REFERENCE"]
RATIOS = {"TRAIN": 34, "VALID": 33, "TEST": 33}
PROVIDER = {"bind_host": LOCAL, "advertise_host": LOCAL, "port": 0}
# Store counts and digests only. In particular an interrupted child cannot leave a usable grant in TEMP.
GRANT_HEADER_AUDIT = r"""
import hashlib, http.client
stage3_header = http.client.HTTPConnection.putheader
def remember_digest(conn, name, *values):
    if str(name).lower() in ("x-orbit-grant", "x-orbit-grant-signature"):
        with (temp / "secret-digests").open("a", encoding="ascii") as report:
            for v in values:
                print(hashlib.sha256(v.encode("ascii") if isinstance(v,str) else v).hexdigest(), file=report)
    return stage3_header(conn, name, *values)
http.client.HTTPConnection.putheader = remember_digest
"""

AUDIT = r"""
import http.client, sys
stage3_read = http.client.HTTPResponse.read
def count_payload(response, *args, **kwargs):
    data = stage3_read(response, *args, **kwargs)
    if data and response.headers.get_content_type() == "application/octet-stream":
        with (temp / "payload-bytes").open("a", encoding="ascii") as report:
            print(len(data), file=report)
    return data
http.client.HTTPResponse.read = count_payload
""" + GRANT_HEADER_AUDIT + r"""
def blocked_link(event, args):
    if event == "socket.connect" and isinstance(args[1],tuple):
        marker = root / "blocked-port"
        if marker.is_file() and marker.read_text(encoding="ascii").strip() == str(args[1][1]):
            raise ConnectionRefusedError("test link unavailable")
sys.addaudithook(blocked_link)
"""

# Synchronize the process kill with a real partially transmitted file. Bytes already
# queued by the OS can still reach the receiver after the sending process is killed.
PROVIDER_GATE = r"""
import ssl, time
gate_marker = root / "pause-payload"
original_ssl_send = ssl.SSLSocket.send
def gate_payload(sock, data, *args, **kwargs):
    if sock.server_side:
        prefix = getattr(sock, "_test_payload_prefix", None)
        if prefix is not None:
            deadline = time.monotonic() + 25
            while prefix >= 16384 and gate_marker.is_file() and time.monotonic() < deadline:
                time.sleep(.02)
            written = original_ssl_send(sock, data, *args, **kwargs)
            sock._test_payload_prefix += written
            return written
        if bytes(data[:5]) == b"HTTP/" and b"Content-Type: application/octet-stream" in bytes(data):
            try:
                wanted = gate_marker.read_bytes()
            except FileNotFoundError:
                wanted = b""
            if wanted and b'ETag: "' + wanted + b'"\r\n' in bytes(data):
                sock._test_payload_prefix = 0
    return original_ssl_send(sock, data, *args, **kwargs)
ssl.SSLSocket.send = gate_payload
"""


def http_bytes(node):
    path = node.temp / "payload-bytes"
    return sum(map(int, path.read_text("ascii").split())) if path.is_file() else 0


def meter(node, direction, kind="payload", asset=None):
    return sum(row["bytes"] for row in node.ok("transfers")["metrics"]
               if row["direction"] == direction and row["kind"] == kind
               and (not asset or row["asset_id"] == asset))


def source_url(kind, key):
    return f"/api/stage9/source?kind={kind}&id={key}&include_pretrained=false"


def snapshot(node):
    return {path.relative_to(node.state) for root in (node.state / "runtime/jobs", node.state / "runtime/stage9",
            node.state / "runtime/collections", node.state / "data") for path in root.rglob("*")}


class ObservedNode(Node):
    def raw(self, action, data=None, csrf=True):
        status, result = super().raw(action, data, csrf)
        raw = canonical(result)
        for number in (1, 2, 3, 5):
            if number != self.number:
                other = str(self.root.parent / str(number))
                if any(s.encode() in raw for s in (other, other.replace("\\", "/"), other.replace("\\", "\\\\"))):
                    raise AssertionError("로컬 웹 응답에 다른 노드의 경로가 포함되었습니다.")
        if action not in ("session", "invite") and any(s.encode() in raw for s in self.secrets.copy()):
            raise AssertionError("로컬 웹 응답에 자격 증명이 포함되었습니다.")
        if b"orbit-studio-transfer-grant/1" in raw or any(
                field in raw for field in (b'"grant":', b'"signature":', b'"challenge":')):
            raise AssertionError("로컬 웹 응답에 전송권 또는 서명이 포함되었습니다.")
        return status, result


class Stage3TransferE2E(unittest.TestCase):
    @contextmanager
    def network(self, faults=False):
        for key in ("ORBIT_STUDIO_STATE_DIR", "ORBIT_STUDIO_CLUSTER_KEY_DIR", "ORBIT_STUDIO_CLUSTER_CACHE_DIR"):
            if key in os.environ or key == "ORBIT_STUDIO_STATE_DIR":
                safe_state(os.environ.get(key))
        parent = Path(tempfile.mkdtemp(prefix="stage3-e2e-", dir=safe_state(os.environ["TEMP"])))
        secrets = set()
        nodes = self.nodes = [ObservedNode(parent, n, secrets) for n in (1, 2, 3, 5)]
        self.first, self.second, self.third, self.fifth = nodes
        self.ids = {}
        try:
            for node in nodes:
                self.assertFalse((node.state / "runtime/jobs").exists())
                isolate_caches(node, support_source())
                instrument_node(node)
                node.extra_env.update(ORBIT_STUDIO_CLUSTER_RESCAN_S="3", ORBIT_STUDIO_CLUSTER_HEARTBEAT_S="1",
                                      ORBIT_STUDIO_CLUSTER_CACHE_DIR=str(safe_state(node.cluster / "cache")))
                if faults and node.number in (2, 5):
                    node.extra_env["ORBIT_STUDIO_CLUSTER_PROVIDER_RATE_BYTES_S"] = "98304"
                    with (node.temp / "sitecustomize.py").open("a", encoding="utf8", newline="\n") as f:
                        f.write(PROVIDER_GATE)
                if node.number in (1, 3):
                    with (node.temp / "sitecustomize.py").open("a", encoding="utf8", newline="\n") as f:
                        f.write(AUDIT)
            with ThreadPoolExecutor(3) as pool:
                list(pool.map(Node.start, (self.first, self.third, self.fifth)))
            self.settings = self.first.ok("network", dict(PROVIDER, name="전송 시험", label="1번"))
            self.enroll(self.third)
            self.enroll(self.fifth)
            for action, body in (("transfers", {"asset_id": "0" * 64}), ("cache/settings", {"cache_max_bytes": 0}),
                                 ("provider", PROVIDER), ("cache/remove", {"asset_id": "0" * 64})):
                code, refusal = self.third.raw(action, body, csrf=False)
                self.assertEqual((code, refusal.get("reason")), (403, "csrf_failed"))
            before = snapshot(self.third)
            yield
            self.assertEqual(snapshot(self.third), before)
            for node in nodes:
                node.stop()
            self.check_secrets(secrets)
        except BaseException:
            for node in nodes:
                logged_tail(node)
            raise
        finally:
            for node in nodes:
                node.stop(force=True)
            for attempt in range(50):
                try:
                    shutil.rmtree(safe_state(parent))
                    break
                except OSError:
                    if attempt == 49:
                        raise
                    time.sleep(.1)

    def enroll(self, node):
        req = node.ok("join", dict(label=f"{node.number}번", invite_code=self.first.invite()["invite_code"],
                      endpoint=self.settings["endpoint"], ca_fingerprint=self.settings["ca_fingerprint"]))
        perms = ["read"] if node is self.third else ["read", "serve"]
        self.first.ok("approve", dict(enrollment_id=req["enrollment_id"], permissions=perms))
        self.ids[node.number] = wait_for("승인", lambda: node.ok("status").get("node_id"), 25)
        if node is not self.third:
            self.assertTrue(node.ok("provider", PROVIDER)["listening"])

    def check_secrets(self, secrets):
        hashes = set()
        for node in self.nodes:
            path = node.temp / "secret-digests"
            if path.exists():
                hashes.update(path.read_text("ascii").split())
        self.assertTrue(hashes)
        for node in self.nodes:
            needles = {s.encode() for s in secrets} | {b"PRIVATE KEY-----", b"orbit-studio-transfer-grant/1"}
            for other in self.nodes:
                if other != node:
                    path = str(other.root)
                    needles.update(s.encode() for s in (path, path.replace("\\", "/"), path.replace("\\", "\\\\")))
            def inspect(data):
                self.assertFalse(any(token in data for token in needles), "비공개 값이나 다른 노드 경로 노출")
                for match in re.finditer(rb"[A-Za-z0-9+/_-]{80,1024}={0,2}", data):
                    self.assertNotIn(sha256(match.group()).hexdigest(), hashes, "전송권 헤더 노출")
            inspect(b"".join(node.logs))
            for path in node.state.rglob("*"):
                if path.is_file():
                    with path.open("rb") as stream:
                        tail = b""
                        for block in iter(lambda: stream.read(1 << 20), b""):
                            inspect(tail + block)
                            tail = block[-4096:]

    def generate(self):
        key = self.fifth.ok("/api/jobs", dict(generation_payload(), name="A"))["id"]
        completed(self.fifth, "/api/jobs/" + key)
        self.job = self.fifth.state / "runtime/jobs" / key
        lock = json.loads((self.job / "data/stage3/split_lock.json").read_bytes())
        self.assertEqual([lock[k] for k in ("train", "guard", "validation_selection_ids")],
                         [list(range(5)), [5], [6, 7]])
        return key

    def launch_replica(self, key):
        self.assertIsNone(self.second.process)
        destination = self.second.state / "runtime/jobs" / key
        shutil.copytree(self.job, destination)
        self.second.start()
        self.enroll(self.second)
        self.share(self.second, key)
        return destination

    def batch(self):
        base = generation_payload()
        config = base["stage3"]
        del config["sensors"]
        model = self.fifth.ok("/api/options")["choices"]["stage3_sensor_model"]
        model["profiles"] = {name: model["profiles"][name] for name in PROFILES}
        for profile in model["profiles"].values():
            for kind in ("gyro", "mag"):
                profile[kind]["use_temperature"] = False
        config.update(sensor_model=model, profiles=PROFILES)
        task = self.fifth.ok("/api/batches", dict(name="전체 입력", base_config=base, duration_s=80,
                             window_s=80, count=3, replicas=1, spacing_s=86400, ratios=RATIOS))
        result = completed(self.fifth, "/api/batches/" + task["id"])
        collection = self.fifth.ok("/api/collections/" + result["collection_id"])
        self.assertEqual([collection["counts"][s]["groups"] for s in RATIOS], [1, 1, 1])
        for member in collection["members"]:
            folder = self.fifth.state / "runtime/jobs" / member["id"] / "data/stage3"
            receipts = list(folder.glob("windows/*/receipt.json"))
            self.assertEqual(len(receipts), 1)
            self.assertEqual(set(json.loads(receipts[0].read_bytes())["profiles"]), set(PROFILES))
        return collection

    def share(self, node, key, collection=None):
        selected = [dict(scope="generation", local_id=key)]
        if collection:
            selected.append(dict(scope="collection", local_id=collection["id"]))
        node.ok("shares", {"selected": selected})
        node.ok("rescan", {})
        def listed():
            assets = self.first.ok("catalog?limit=200")["assets"]
            for local in [key] + ([collection["id"]] if collection else []):
                if not any(a["kind"] in ("dataset", "collection") and any(
                        alias["local_id"] == local and alias["origin_node_id"] == self.ids[node.number]
                        for alias in a["aliases"]) for a in assets):
                    return False
            return assets
        return wait_for("공유 목록 수렴", listed, 45)

    def post_asset(self, asset):
        code, req = self.third.raw("transfers", {"asset_id": asset})
        self.assertEqual(code, 202)
        return req

    def observe(self, req, condition, timeout=100):
        last = {}
        def probe():
            nonlocal last
            status = self.third.ok("transfers")
            r = next(r for r in status["requests"] if r["request_id"] == req["request_id"])
            t = next(t for t in status["transfers"] if t["asset_id"] == req["asset_id"])
            last = {k: t.get(k) for k in ("state", "reason", "last_error", "received_bytes", "total_bytes")}
            if r["state"] == "failed":
                self.fail("수신 실패 " + str(last))
            return (r, t) if condition(r, t) else None
        try:
            return wait_for("전송 상태", probe, timeout)
        except AssertionError as err:
            raise AssertionError(f"{err}, {last}") from None

    def finished(self, req):
        return self.observe(req, lambda r, t: r["state"] in ("verified", "local"))

    def test_complete_copy_and_local_inputs(self):
        with self.network():
            key = self.generate()
            collection = self.batch()
            self.share(self.fifth, key, collection)
            asset, _ = dataset_oracle(self.fifth, key)
            oracles = {}
            deps = {}
            for m in collection["members"]:
                if m["split"] == "TEST":
                    continue
                aid, wire = dataset_oracle(self.fifth, m["id"])
                deps[m["id"]] = aid
                oracles[aid] = json.loads(wire)["files"]
            content = (self.fifth.state / "runtime/collections" / collection["id"] / "manifest.json").read_bytes()
            files = [dict(path="manifest.json", bytes=len(content), sha256=sha256(content).hexdigest())]
            wire = canonical(dict(format="orbit-studio-asset/1", kind="collection", schema=collection["schema"],
                                  dependencies=deps, files=files))
            coll = sha256(wire).hexdigest()
            oracles[coll] = files
            total = sum(row["bytes"] for entries in oracles.values() for row in entries)
            with ThreadPoolExecutor(2) as pool:
                reqs = list(pool.map(self.post_asset, [coll, coll]))
            self.assertNotEqual(reqs[0]["request_id"], reqs[1]["request_id"])
            for req in reqs:
                result, _ = self.finished(req)
                self.assertEqual(set(result["assets"]), set(oracles))
            for count in (meter(self.fifth, "sent"), http_bytes(self.third), meter(self.third, "received")):
                self.assertEqual(count, total)
            self.assertEqual(meter(self.first, "received") + meter(self.first, "sent") + http_bytes(self.first), 0)
            self.assertGreater(meter(self.third, "received", "manifest"), 0)
            cache = safe_state(self.third.ok("status")["cache_dir"])
            self.assertNotIn("cache_dir", self.third.ok("cache"))
            for aid, entries in oracles.items():
                root = cache / "objects" / aid
                self.assertEqual({p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()},
                                 {r["path"] for r in entries})
                for row in entries:
                    self.assertEqual(sha256((root / row["path"]).read_bytes()).hexdigest(), row["sha256"])
            for aid in (coll, next(iter(deps.values()))):
                self.assertEqual(self.post_asset(aid)["state"], "local")
            self.assertEqual(meter(self.fifth, "sent"), total)
            self.assertEqual(meter(self.third, "received"), total)
            print(f"전체 사본 {len(oracles)}개 · 파일 본문 {total:,}바이트 · 조정자 0바이트 · 재사용 0바이트",
                  flush=True)
            self.finished(self.post_asset(asset))
            self.launch_replica(key)
            for kind, origin, aid in (("dataset", key, asset), ("collection", collection["id"], coll)):
                copy = self.third.ok(source_url(kind, "asset:" + aid))
                original = self.fifth.ok(source_url(kind, origin))
                self.assertEqual(copy["asset_id"], aid)
                for field in ("window_s", "train_windows", "validation_windows", "profiles", "fingerprint"):
                    self.assertEqual(copy[field], original[field])
                if kind == "dataset":
                    for field in ("manifest_sha256", "split_sha256"):
                        self.assertEqual(copy[field], original[field])
            from srcs.training.data import TrainingData
            import numpy as np
            left, right = [TrainingData(folder, PROFILES[0]) for folder in (
                self.job / "data/stage3", cache / "objects" / asset)]
            for split in ("TRAIN", "VAL", "TEST", "GUARD"):
                self.assertEqual(left.ids(split), right.ids(split))
            ref, got = left.window(0), right.window(0)
            self.assertEqual(set(ref), set(got))
            for name in ref:
                np.testing.assert_array_equal(ref[name], got[name])
            with self.assertRaises(PermissionError):
                right.window(5)
            for seed in (41, 73):
                def preview(node, ids):
                    return node.ok("/api/collections/preview", dict(dataset_ids=list(ids), seed=seed, ratios=RATIOS))
                original = preview(self.fifth, deps)
                copy = preview(self.third, ["asset:" + aid for aid in deps.values()])
                for name in ("warnings", "counts"):
                    self.assertEqual(copy[name], original[name])
                for rows in (copy, original):
                    rows["members"].sort(key=lambda m: m["scenario_id"])
                for m, n in zip(original["members"], copy["members"], strict=True):
                    for field in ("scenario_id", "satellite_id", "spacecraft", "epoch_utc", "end_utc", "split"):
                        self.assertEqual(m[field], n[field])
                self.assertEqual([(g["id"], g["split"]) for g in copy["groups"]],
                                 [(g["id"], g["split"]) for g in original["groups"]])

    def test_faults_with_real_transfers(self):
        for fault in ("space", "failover", "restart", "coordinator", "unreachable", "corrupt"):
            with self.subTest(fault=fault), self.network(faults=True):
                key = self.generate()
                self.share(self.fifth, key)
                asset, wire = dataset_oracle(self.fifth, key)
                files = json.loads(wire)["files"]
                sizes = [r["bytes"] for r in files]
                ends = set(accumulate(sizes))
                total = sum(sizes)
                index = max(range(len(files)), key=sizes.__getitem__)
                target = (sum(sizes[:index]), sizes[index], files[index]["sha256"])
                self.finished(self.post_asset(asset))
                destination = self.launch_replica(key)
                self.third.ok("cache/remove", {"asset_id": asset})
                self.assertEqual(self.third.raw(source_url("dataset", "asset:" + asset))[0], 404)
                self.fault(fault, asset, ends, total, destination, target)

    def fault(self, name, asset, ends, total, destination, target):
        third, fifth, second, first = self.third, self.fifth, self.second, self.first
        markers = []
        if name in ("failover", "restart"):
            self.assertGreater(target[1], 32 * 1024)
            for provider in (second, fifth):
                marker = provider.root / "pause-payload"
                marker.write_bytes(target[2].encode("ascii"))
                markers.append(marker)
        def release_payload():
            for marker in markers:
                marker.unlink(missing_ok=True)

        if name == "space":
            third.ok("cache/settings", {"cache_max_bytes": 1})
        if name == "unreachable":
            second.ok("provider", {"enabled": False})
            (third.root / "blocked-port").write_text(str(fifth.ok("provider")["port"]), encoding="ascii")
        if name == "corrupt":
            fifth.stop(force=True)
            path = next((destination / "data/stage3/windows").rglob("*.npz"))
            stat = path.stat()
            with path.open("r+b") as stream:
                byte = stream.read(1)[0]
                stream.seek(0)
                stream.write(bytes([byte ^ 1]))
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        before = http_bytes(third)
        rejects = []
        errors = []
        stop = threading.Event()
        running = threading.Lock()
        def watch():
            while not stop.is_set():
                try:
                    with running:
                        code, _ = third.raw(source_url("dataset", "asset:" + asset))
                        if code == 200:
                            if not any(x["asset_id"] == asset and x["state"] == "verified"
                                       for x in third.ok("cache")["items"]):
                                errors.append("검증 전 입력 공개")
                        elif code == 404:
                            rejects.append(1)
                        else:
                            errors.append("학습 입력 상태 " + str(code))
                except (OSError, ValueError) as exc:
                    errors.append(f"입력 조회 {type(exc).__name__} ({getattr(exc, 'winerror', None)})")
                except AssertionError as exc:
                    # ObservedNode and Node.ok use fixed diagnostics, never raw responses.
                    errors.append(str(exc))
                stop.wait(.07)
        monitor = threading.Thread(target=watch)
        monitor.start()
        try:
            req = self.post_asset(asset)
            if name in ("failover", "restart", "coordinator"):
                def inside_file(r, t):
                    offset = t["received_bytes"]
                    if t["state"] != "downloading":
                        return False
                    if markers:
                        return target[0] + 16384 <= offset < target[0] + target[1]
                    return 0 < offset < total and offset not in ends
                _, row = self.observe(req, inside_file)
                serving = second if row["provider_node_id"] == self.ids[2] else fifth
                if name == "failover":
                    serving.stop(force=True)
                    release_payload()
                if name == "restart":
                    with running:
                        third.stop(force=True)
                        downloaded = http_bytes(third)
                        release_payload()
                        third.start()
                if name == "coordinator":
                    first.stop(force=True)
                    self.observe(req, lambda r,t: t["reason"] in ("revocation_unknown", "coordinator_unreachable"))
                    count = http_bytes(third)
                    time.sleep(.8)
                    self.assertEqual(http_bytes(third), count)
                    first.start()
            elif name == "space":
                _, row = self.observe(req, lambda r,t: t["reason"] == "insufficient_space")
                self.assertEqual(row["required_bytes"], total)
                self.assertEqual(http_bytes(third), before)
                third.ok("cache/settings", {"cache_max_bytes": None})
            elif name == "unreachable":
                def both_online_while_blocked():
                    online = {n["node_id"] for n in first.ok("nodes")["nodes"] if n["state"] == "online"}
                    return {self.ids[3], self.ids[5]} <= online and any(
                        t["asset_id"] == asset and t["reason"] == "provider_unreachable"
                        and t["provider_node_id"] == self.ids[5] for t in third.ok("transfers")["transfers"])
                wait_for("heartbeat 정상 · 3→5 직접 접속만 차단", both_online_while_blocked, 30)
                (third.root / "blocked-port").unlink()
            else:
                self.observe(req, lambda r,t: t["last_error"] == "hash_mismatch")
                self.assertFalse(any(t["state"] == "verified" and t["asset_id"] == asset for t in third.ok("cache")["items"]))
                fifth.start()
            _, row = self.finished(req)
            if name == "restart":
                self.assertLess(http_bytes(third) - downloaded, total)
                self.assertGreater(row["resume_count"], 0)
            if name == "failover":
                self.assertGreater(row["provider_changes"], 0)
                alternate = fifth if serving is second else second
                self.assertGreater(alternate.ok("provider")["responses_206"], 0)
                serving.start()
            self.assertEqual(third.raw(source_url("dataset", "asset:" + asset))[0], 200)
        finally:
            release_payload()
            stop.set()
            monitor.join(10)
        self.assertTrue(rejects)
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
