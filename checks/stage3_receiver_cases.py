"""Exercise the receiving transport against an independently scripted mutual-TLS server."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import errno
import os
from pathlib import Path
import ssl
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

from checks.stage0_runtime import safe_state
from stage2_web.cluster import artifacts, db, ledger, pki
from stage2_web.cluster.agent import Agent
from stage2_web.cluster.cache import VerifiedCache
from stage2_web.cluster.errors import ClusterError
from stage2_web.cluster.grants import sign_grant
from stage2_web.cluster.transfer import TransferManager


def digest(data):
    return sha256(data).hexdigest()


class ScriptedProvider(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        server = self.server
        wants_range = self.headers.get("Range")
        index = self.path.rsplit("/", 1)[1]
        if index == "manifest":
            if getattr(server, "oversize_manifest", False):
                error = b'{"reason":"limit_exceeded"}'
                self.send_response(413)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(error)))
                self.end_headers()
                self.wfile.write(error)
                return
            data = server.manifest
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("ETag", '"' + digest(data) + '"')
            self.end_headers()
            self.wfile.write(data)
            return
        if gate := getattr(server, "payload_gate", None):
            arrived, proceed = gate
            arrived.set()
            if not proceed.wait(15):
                return
        data = server.files[int(index)]
        action = server.actions.pop(0) if server.actions else "normal"
        start = int(wants_range[6:-1]) if wants_range else 0
        tag = '"' + digest(data) + '"'
        server.seen.append((wants_range, self.headers.get("If-Range"), int(index)))
        if action == "416" or start and start >= len(data):
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{len(data)}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if action == "200":
            start = 0
        self.send_response(206 if start else 200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(data) - start))
        self.send_header("ETag", '"' + "b" * 64 + '"' if action == "etag" else tag)
        if start:
            first = 0 if action == "start" else start
            total = len(data) + int(action == "total")
            self.send_header("Content-Range", f"bytes {first}-{len(data)-1}/{total}")
        self.end_headers()
        payload = data[start:]
        if gate := getattr(server, "body_gate", None):
            gate.wait(10)
        if action == "extra":
            payload += b"!"
        if action == "short":
            payload = payload[:len(payload)//2]
        if action == "corrupt":
            payload = payload[:-1] + bytes([payload[-1] ^ 1])
        try:
            self.wfile.write(payload)
        except OSError:
            return
        server.sent += len(payload)


class ReceiverCases(unittest.TestCase):
    def setUp(self):
        safe_state(os.environ["ORBIT_STUDIO_STATE_DIR"])
        for var in ("ORBIT_STUDIO_CLUSTER_KEY_DIR", "ORBIT_STUDIO_CLUSTER_CACHE_DIR"):
            if var in os.environ:
                safe_state(os.environ[var])
        directory = tempfile.TemporaryDirectory(dir=os.environ["TEMP"])
        self.addCleanup(directory.cleanup)
        root = self.root = safe_state(directory.name)
        self.agent = Agent(root/"cluster", safe_state(root/"keys"), lambda: {})
        self.cache = VerifiedCache(SimpleNamespace(folder=root / "runtime"), self.agent, None, self.agent.keys,
                                   root=safe_state(root/"cache"))
        self.cache.start()
        self.rx = TransferManager(self.agent, self.cache, .2)
        self.addCleanup(self.rx.close)
        self.ca_key = pki.new_key()
        ca = pki.create_ca(self.ca_key, time.time())
        self.ca = pki.as_pem(ca)
        self.client_id = str(uuid.uuid4())
        self.network = dict(network_id=str(uuid.uuid4()), generation=1)
        client_key, client_cert = self._identity(self.client_id)
        self.agent.store.update(state="active", key_name=client_key, certificate=client_cert, ca_certificate=self.ca,
                                permissions=["read"], node_id=self.client_id, **self.network)
        self.server, self.provider = self._provider()
        scientific = ledger.canonical_json(dict(schema="bee-profile-data-v1", status="READY", records=[]))
        self._set_asset({"manifest.json": scientific, "test.bin": bytes(range(256)) * 512})
        with db.transaction(self.rx.path) as conn:
            conn.execute("INSERT INTO transfer_assets(asset_id,total_bytes) VALUES (?,?)",
                         (self.asset, self.item["bytes"]))

    def _identity(self, identifier):
        key, name = self.agent.create_key("node")
        certificate = pki.issue(pki.load_cert(self.ca), self.ca_key, key.public_key(),
                                identifier, "node", time.time())
        return name, pki.as_pem(certificate)

    def _provider(self):
        node = str(uuid.uuid4())
        name, pem = self._identity(node)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.verify_mode = ssl.CERT_REQUIRED
        context.load_verify_locations(cadata=self.ca)
        context.load_cert_chain(self.agent.cert_path(name, pem), self.agent.key_path(name))
        server = ThreadingHTTPServer(("127.0.0.1", 0), ScriptedProvider)
        server.socket = context.wrap_socket(server.socket, server_side=True)
        server.actions, server.seen, server.sent = [], [], 0
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .025}, daemon=True)
        thread.start()
        def stop():
            server.shutdown()
            server.server_close()
            thread.join()
        self.addCleanup(stop)
        return server, dict(node_id=node, endpoint=f"127.0.0.1:{server.server_port}",
                            certificate_sha256=[pki.cert_fingerprint(pem)])

    def _set_asset(self, payloads, dependencies=None):
        kind, schema = (("collection", "scenario-collection-v1") if dependencies else
                        ("dataset", "bee-profile-data-v1"))
        specs = [dict(path=k, bytes=len(v), sha256=digest(v)) for k,v in sorted(payloads.items())]
        self.server.files = [payloads[s["path"]] for s in specs]
        wire = self.server.manifest = artifacts.asset_manifest(kind, schema, specs, dependencies)
        self.asset = digest(wire)
        self.spec = specs[-1]
        self.item = dict(asset_id=self.asset, kind=kind, schema=schema,
                         dependencies=dependencies or {}, bytes=sum(len(x) for x in self.server.files),
                         files=len(specs), state="granted", provider=self.provider,
                         origin=dict(node_id=self.provider["node_id"],local_id="local",display_name="A"))
        grant, sig, _ = sign_grant(self.ca_key, self.network, self.item, self.provider["node_id"],
                                   self.client_id, time.time(), 300)
        self.item.update(grant=grant, signature=sig)

    def file(self, offset):
        path = self.cache.file_path(self.asset, 1)
        self.rx._file(self.item, 1, self.spec, path, offset)
        return path

    def partial(self, offset, corrupt=False):
        path = self.cache.file_path(self.asset, 1)
        path.write_bytes((b"x"*offset) if corrupt else self.server.files[1][:offset])
        self.rx._save(self.asset, 1, self.spec["sha256"], offset, False, self.provider["node_id"], 0)
        return path

    def reason(self, reason, operation, *args):
        with self.assertRaises(ClusterError) as caught:
            operation(*args)
        self.assertEqual(reason, caught.exception.reason)

    def test_truncated_response_resumes_strong_etag_and_exact_bytes(self):
        self.server.actions.append("short")
        self.reason("provider_unreachable", self.file, 0)
        path = self.cache.file_path(self.asset, 1)
        offset = path.stat().st_size
        self.assertGreater(offset, 0)
        self.assertLess(offset, self.spec["bytes"])
        with db.transaction(self.rx.path, write=False) as conn:
            saved = conn.execute("SELECT * FROM transfer_files WHERE file_index=1").fetchone()
            self.assertEqual((saved["completed"], saved["etag"]), (offset,self.spec["sha256"]))
        self.rx = TransferManager(self.agent, self.cache, .2)
        self.assertEqual(self.file(offset).read_bytes(), self.server.files[1])
        self.assertEqual(self.server.sent, self.spec["bytes"])
        self.assertEqual(self.server.seen[-1][:2], (f"bytes={offset}-", '"' + self.spec["sha256"] + '"'))
        state = self.rx.status()
        self.assertEqual(state["transfers"][0]["resume_count"], 1)
        self.assertEqual(sum(row["bytes"] for row in state["metrics"]), self.spec["bytes"])

    def test_invalid_206_headers_and_overrun_reset_and_new_full_response(self):
        for action in ("etag", "start", "total", "extra"):
            with self.subTest(action=action):
                path = self.partial(1234)
                self.server.actions.append(action)
                self.reason("protocol_error", self.file, 1234)
                self.assertEqual(path.stat().st_size, 0)
                self.assertEqual(self.file(0).read_bytes(), self.server.files[1])
                self.assertIsNone(self.server.seen[-1][0])

    def test_200_replaces_prefix_and_416_rechecks_content(self):
        path = self.partial(1234, corrupt=True)
        self.server.actions.append("200")
        self.assertEqual(self.file(1234).read_bytes(), self.server.files[1])
        length = self.spec["bytes"]
        for offset, corrupt, fetch in ((length, False, False), (length, True, True), (1234, False, True)):
            with self.subTest(offset=offset,corrupt=corrupt):
                self.partial(offset, corrupt)
                self.server.actions.append("416")
                before = self.server.sent
                self.file(offset)
                self.assertEqual(self.server.sent-before, length if fetch else 0)
                self.assertEqual(path.read_bytes(), self.server.files[1])

    def test_untrusted_peer_identity_rejected_before_grant_or_body(self):
        for field, changed in (("certificate_sha256", ["f"*64]), ("node_id", str(uuid.uuid4()))):
            with self.subTest(field=field), patch.dict(self.provider, {field:changed}):
                self.reason("protocol_error", self.file, 0)
                self.assertEqual(self.server.seen, [])
        self.assertEqual(self.file(0).read_bytes(), self.server.files[1])

    def _wait(self, request, state, timeout=10):
        deadline = time.monotonic()+timeout
        while time.monotonic()<deadline:
            result = self.rx.get_request(request)
            if result["state"] == state:
                return result
            time.sleep(.02)
        self.fail(f"{state} 대기 종료, 마지막 상태 {result['state']}/{result['reason']}")

    def _relay(self, path, body):
        self.assertEqual(path, "/v1/transfers")
        if body["local"]:
            return {"plan":[dict(self.item, state="local")], "witness":None}
        if body["exclude"]:
            return {"plan":[dict(self.item, state="waiting",reason="no_provider")], "witness":None}
        return {"plan":[self.item], "witness":None}

    def test_two_requests_share_download_wait_for_space_then_reuse_without_payload(self):
        with patch.object(self.agent, "relay", side_effect=self._relay), patch.object(self.agent.store, "accept_witness"):
            self.cache.settings(1)
            self.rx.start()
            try:
                with ThreadPoolExecutor(2) as pool:
                    a,b = list(pool.map(self.rx.request, [self.asset,self.asset]))
                self.assertNotEqual(a,b)
                self.assertEqual(self._wait(a,"waiting")["reason"],"insufficient_space")
                self.assertFalse(self.cache.is_local(self.asset))
                self.assertEqual(self.server.sent, 0)
                self.assertEqual(self.rx.status()["transfers"][0]["required_bytes"], self.item["bytes"])
                self.cache.settings(None)
                self.rx.wake()
                self._wait(a,"verified")
                self._wait(b,"verified")
                self.assertEqual(self._wait(self.rx.request(self.asset),"local")["assets"],[self.asset])
            finally:
                self.rx.close()
        self.assertEqual(self.server.sent,self.item["bytes"])
        records = self.rx.status()["metrics"]
        self.assertEqual({r["kind"]:r["bytes"] for r in records},
                         {"payload":self.item["bytes"],"manifest":len(self.server.manifest)})

    def test_corrupt_data_excludes_only_that_provider_and_is_never_published(self):
        self.server.actions.append("corrupt")
        with patch.object(self.agent, "relay", side_effect=self._relay), patch.object(self.agent.store,"accept_witness"):
            self.rx.start()
            try:
                request = self.rx.request(self.asset)
                self.assertEqual(self._wait(request,"waiting")["reason"],"hash_mismatch")
                self.assertFalse(self.cache.is_local(self.asset))
                self.assertEqual(self.rx._exclusions(), [dict(reason="hash_mismatch", asset_id=self.asset,
                                                           node_id=self.provider["node_id"])])
            finally:
                self.rx.close()

    def test_reservations_do_not_overlap_and_enospc_keeps_partial(self):
        self.cache.settings(100)
        self.rx._reserve(self.asset,60)
        self.reason("insufficient_space",self.rx._reserve,"f"*64,41)
        self.rx._reserve("f"*64,40)
        self.rx.reservations.clear()
        self.cache.settings(None)
        self.server.actions.append("short")
        self.reason("provider_unreachable", self.file, 0)
        path = self.cache.file_path(self.asset, 1)
        offset = path.stat().st_size
        with patch.object(os, "fsync", side_effect=OSError(errno.ENOSPC,"full")):
            with self.assertRaises(OSError) as caught:
                self.file(offset)
            self.assertEqual(self.rx._io_reason(caught.exception), "insufficient_space")
        self.assertGreaterEqual(path.stat().st_size, offset)
        self.assertFalse(self.cache.is_local(self.asset))
        self.assertEqual(self.file(offset).read_bytes(), self.server.files[1])

    def test_plan_and_manifest_limits_before_payload_and_positive_control(self):
        from stage2_web.cluster import cache_validation as limits

        for name, value in (("MAX_BYTES", 1), ("MAX_FILES", 1), ("MAX_FILE", 1), ("MAX_JSON", 1)):
            with self.subTest(limit=name), patch.object(limits, name, value):
                with self.assertRaises((ClusterError, limits.CacheValidationError)) as caught:
                    self.rx._download(self.item)
                self.assertEqual(caught.exception.reason, "limit_exceeded")
                self.assertEqual(self.server.sent,0)
                self.rx.reservations.clear()
        self.rx._download(self.item)
        self.assertTrue(self.cache.is_local(self.asset))

    def test_provider_manifest_limit_is_terminal_without_payload(self):
        self.server.oversize_manifest = True
        with patch.object(self.agent, "relay", side_effect=self._relay), patch.object(self.agent.store, "accept_witness"):
            self.rx.start()
            try:
                req = self.rx.request(self.asset)
                self.assertEqual(self._wait(req, "failed")["reason"], "limit_exceeded")
                self.assertEqual(self.rx._exclusions(), [])
                self.assertEqual(self.server.sent, 0)
            finally:
                self.rx.close()

    def test_collection_download_pins_local_members_until_publication(self):
        self.rx._download(self.item)
        member, member_id = self.item, "b" * 32
        member_sha = digest(self.server.files[0])
        manifest = dict(schema="scenario-collection-v1", id="c" * 32, members=[
            dict(id=member_id, manifest_sha256=member_sha, split="TRAIN")])
        self._set_asset({"manifest.json": ledger.canonical_json(manifest)}, {member_id: member["asset_id"]})
        def plan(path, body):
            self.assertIn(member["asset_id"], body["local"])
            root_state = "local" if self.asset in body["local"] else "granted"
            return {"plan": [dict(member, state="local"), dict(self.item, state=root_state)], "witness": None}
        arrived, proceed = self.server.payload_gate = threading.Event(), threading.Event()
        with patch.object(self.agent, "relay", side_effect=plan), patch.object(self.agent.store, "accept_witness"):
            self.rx.start()
            try:
                request = self.rx.request(self.asset)
                self.assertTrue(arrived.wait(8))
                second = self.rx.request(self.asset)
                self.assertEqual(self.rx.get_request(second)["state"], "preparing")
                self.reason("asset_in_use", self.cache.remove, member["asset_id"])
                self.assertFalse(self.cache.is_local(self.asset))
                proceed.set()
                self._wait(request, "verified")
                self._wait(second, "verified")
                self.assertEqual(self.rx.get_request(request)["assets"], [member["asset_id"], self.asset])
                self._wait(self.rx.request(self.asset), "local")
            finally:
                proceed.set()
                self.rx.close()
        self.assertTrue(self.cache.is_local(self.asset))
        self.cache.remove(member["asset_id"])

    def test_write_enospc_waits_with_durable_prefix_and_resumes_same_request(self):
        failure = threading.Event()
        failure.set()
        fsync = os.fsync
        def sometimes_full(fd):
            if failure.is_set() and os.fstat(fd).st_size > 16384:
                raise OSError(errno.ENOSPC, "full")
            return fsync(fd)

        with (patch.object(self.agent, "relay", side_effect=self._relay),
              patch.object(self.agent.store, "accept_witness"),
              patch.object(os, "fsync", side_effect=sometimes_full)):
            self.rx.start()
            try:
                request = self.rx.request(self.asset)
                self.assertEqual(self._wait(request, "waiting")["reason"], "insufficient_space")
                status = self.rx.status()["transfers"][0]
                self.assertGreater(status["required_bytes"], 0)
                self.assertGreater(status["received_bytes"], 0)
                self.assertGreater(self.cache.file_path(self.asset, 1).stat().st_size, 0)
                self.assertFalse(self.cache.is_local(self.asset))
                failure.clear()
                self.rx.wake()
                self._wait(request, "verified")
                self.assertTrue(any(row[0] for row in self.server.seen))
            finally:
                self.rx.close()

    def test_new_grant_and_alternate_tls_provider_resume_or_replace_corruption(self):
        alternate, endpoint = self._provider()
        alternate.files, alternate.manifest = self.server.files, self.server.manifest
        plan = dict(self.item, provider=endpoint)
        grant, sig, _ = sign_grant(self.ca_key, self.network, self.item, endpoint["node_id"],
                                   self.client_id, time.time(), 300)
        plan.update(grant=grant, signature=sig)
        observed = []
        def relay(path, body):
            if body["exclude"]:
                observed.extend((e["node_id"], e["reason"]) for e in body["exclude"])
            return {"plan": [plan if body["exclude"] else self.item], "witness": None}

        with patch.object(self.agent, "relay", side_effect=relay), patch.object(self.agent.store, "accept_witness"):
            self.rx.start()
            try:
                for action, reason in (("short", "provider_unreachable"), ("corrupt", "hash_mismatch")):
                    with self.subTest(action=action):
                        self.server.actions.extend(["normal", action])
                        before = self.server.sent + alternate.sent
                        result = self.rx.request(self.asset)
                        self._wait(result, "verified")
                        self.assertIn((self.provider["node_id"], reason), observed)
                        self.assertTrue(self.cache.is_local(self.asset))
                        if action == "short":
                            self.assertEqual(self.server.sent + alternate.sent - before, self.item["bytes"])
                            self.assertEqual(alternate.seen[-1][:2], (f"bytes={self.spec['bytes']//2}-",
                                                                     '"' + self.spec["sha256"] + '"'))
                        else:
                            self.assertIsNone(alternate.seen[-1][0])
                        self.cache.remove(self.asset)
            finally:
                self.rx.close()

    def test_large_local_library_sends_only_selected_dependencies(self):
        ids = [digest(str(i).encode()) for i in range(20000)]
        pages = [{"assets": [{"asset_id": self.asset, "dependencies": {"member": ids[12345]}}],
                  "next_cursor": None}]
        with (patch.object(self.cache, "candidate_ids", return_value=ids),
              patch.object(self.cache, "is_local", return_value=True) as verify,
              patch.object(self.agent, "relay", side_effect=pages) as catalog):
            known = {self.asset}
            self.assertEqual(self.rx._local_for_plan(self.asset, known), [ids[12345]])
            # One filtered query for this collection, not a walk over every collection page.
            catalog.assert_called_once_with(f"/v1/catalog?kind=collection&asset={self.asset}&limit=1")
            verify.assert_called_once_with(ids[12345])
            self.assertEqual(self.rx._local_for_plan(self.asset, known), [ids[12345]])
            self.assertEqual(catalog.call_count, 1)

    def test_close_interrupts_detached_tls_body_and_joins_before_storage_release(self):
        reading = threading.Event()
        self.server.body_gate = threading.Event()
        real_read = self.rx._read
        def observe(response, n):
            if response.headers.get_content_type() == "application/octet-stream":
                reading.set()
            return real_read(response, n)

        with (patch.object(self.rx, "_read", side_effect=observe),
              patch.object(self.agent, "relay", side_effect=self._relay),
              patch.object(self.agent.store, "accept_witness")):
            self.rx.start()
            try:
                req = self.rx.request(self.asset)
                self.assertTrue(reading.wait(8))
                started = time.monotonic()
                self.rx.close()
                self.assertLess(time.monotonic() - started, 3)
                self.assertFalse(any(thread.is_alive() for thread in self.rx.workers))
                self.assertFalse(self.cache.is_local(self.asset))
                before = self.rx.status()
                self.server.body_gate.set()
                self.assertEqual(before, self.rx.status())
                self.assertNotEqual(self.rx.get_request(req)["state"], "failed")
            finally:
                self.server.body_gate.set()
                self.rx.close()

    def test_close_cancels_tree_rehash_before_publish_and_restart_finishes(self):
        from contextlib import contextmanager

        reached = threading.Event()
        original = Path.open
        @contextmanager
        def slowed_open(path, *args, **kwargs):
            with original(path, *args, **kwargs) as stream:
                def slow_read(n):
                    reached.set()
                    time.sleep(.015)
                    return stream.read(min(n, 256))
                yield SimpleNamespace(read=slow_read)
        def open_file(path, *args, **kwargs):
            if path.name == "test.bin" and path.parent.name == "tree":
                return slowed_open(path, *args, **kwargs)
            return original(path, *args, **kwargs)

        with (patch.object(self.agent, "relay", side_effect=self._relay),
              patch.object(self.agent.store, "accept_witness")):
            self.rx.start()
            with patch.object(Path, "open", open_file):
                request = self.rx.request(self.asset)
                self.assertTrue(reached.wait(8))
                before = time.monotonic()
                self.rx.close()
                self.assertLess(time.monotonic() - before, 3)
            self.assertFalse(any(thread.is_alive() for thread in self.rx.workers))
            self.assertFalse(self.cache.is_local(self.asset))
            self.assertFalse((self.cache.root / "objects" / self.asset).exists())
            sent = self.server.sent
            self.rx = TransferManager(self.agent, self.cache, .2)
            self.rx.start()
            try:
                self._wait(request, "verified")
                self.assertEqual(self.server.sent, sent)
            finally:
                self.rx.close()
