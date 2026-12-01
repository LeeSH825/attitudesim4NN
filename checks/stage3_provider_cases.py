"""Loopback coordinator and provider with ephemeral keys and a real confirmed inventory item."""
import base64
from contextlib import closing, redirect_stderr, redirect_stdout
from hashlib import sha256
import http.client
import io
import json
import os
from pathlib import Path
import shutil
import socket
import ssl
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.x509.oid import ExtendedKeyUsageOID

from checks.stage0_runtime import safe_state
from checks import stage1_agent_cases
from stage2_web.cluster import artifacts, db, grants, ledger, pki, transport
from stage2_web.cluster.agent import Agent
from stage2_web.cluster.coordinator import Coordinator
from stage2_web.cluster.errors import ClusterError
from stage2_web.cluster.inventory import Inventory
from stage2_web.cluster.provider import Provider, _Handler, verified_origin
from stage2_web.cluster.transfer import TransferManager, read_metrics


class ProviderCases(unittest.TestCase):
    def setUp(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        for key in ("TEMP", "TMP", "TMPDIR", "ORBIT_STUDIO_CLUSTER_KEY_DIR", "ORBIT_STUDIO_CLUSTER_CACHE_DIR"):
            if os.environ.get(key):
                safe_state(os.environ[key])
        tmp = tempfile.TemporaryDirectory(dir=os.environ["TEMP"])
        self.addCleanup(tmp.cleanup)
        self.root = safe_state(tmp.name)
        self.now = time.time()
        self.agent = self.new_agent("server")
        self.co = Coordinator(self.root / "coordinator.sqlite3", pki.new_key(), lambda: self.now, .5)
        self.server_key, self.server_name = self.agent.create_key("server")
        key, name = self.agent.create_key("node")
        self.control = transport.Listener("127.0.0.1", 0)
        self.control_port = self.control.server_port
        self.endpoint = transport.endpoint_for("127.0.0.1", self.control_port)
        self.net = self.co.create("network", "127.0.0.1", "127.0.0.1", self.control_port,
                                  self.server_key, pki.make_csr(key), "source")
        self.start_control()
        self.addCleanup(self.stop_control)
        self.identity(self.agent, self.net, name)
        self.peer = self.register("recipient", ["read"])
        self.store = SimpleNamespace(folder=self.agent.folder.parent, jobs=self.agent.folder.parent / "jobs")
        self.inv = Inventory(self.agent, self.store, None, state_root=self.root)
        self.service = Provider(self.agent, self.inv, clock=lambda: self.now)
        self.addCleanup(self.service.close)
        self.config = {"bind_host": "127.0.0.1", "advertise_host": "127.0.0.1", "port": 0}
        self.assertTrue(self.service.configure(self.config)["listening"])
        self.agent.tick()
        self.key = uuid4().hex
        self.data = b'{"test":"payload"}'
        self.file = self.store.folder / "collections" / self.key / "manifest.json"
        self.file.parent.mkdir(parents=True)
        self.file.write_bytes(self.data)
        files = [{"path": "manifest.json", "bytes": len(self.data), "sha256": self.inv.hash_file(self.file)}]
        self.wire = artifacts.asset_manifest("collection", "scenario-collection-v1", files)
        self.aid = sha256(self.wire).hexdigest()
        target = self.inv.exports / "manifests" / (self.aid + ".json")
        target.parent.mkdir(parents=True)
        target.write_bytes(self.wire)
        self.item = {"asset": {"asset_id": self.aid, "kind": "collection"}, "kind": "collection",
                     "availability": "confirmed", "local_id": self.key, "display_name": "coincident"}
        with db.transaction(self.inv.path) as conn:
            conn.execute("INSERT INTO inventory_items VALUES(?,?,1,?,?)",
                         ("collection", self.key, self.aid, json.dumps(self.item)))
            conn.execute("INSERT INTO inventory_observations VALUES(?,?,?,?,?)",
                         ("collection", self.key, "collection", self.key, json.dumps(self.item)))
            conn.execute("INSERT INTO inventory_shares VALUES(?,?,1)", ("collection", self.key))
        self.seed_asset(self.aid, "collection", {})
        self.url = "/v1/assets/" + self.aid
        self.ticket = self.plan()[-1]

    def start_control(self):
        self.control.start(self.co, self.agent.cert_path(self.server_name, self.net["server_certificate"]),
                           self.agent.key_path(self.server_name), self.net["ca_certificate"])

    def stop_control(self):
        if self.control is not None:
            self.control.close()
            self.control = None

    def new_agent(self, label):
        return Agent(safe_state(self.root / label / "cluster"), safe_state(self.root / (label + "-keys")),
                     lambda: stage1_agent_cases.AgentCases._capabilities(None))

    def identity(self, agent, info, key_name):
        agent.store.update(role="agent", state="active", endpoint=self.endpoint, generation=self.net["generation"],
                           network_id=self.net["network_id"], ca_certificate=self.net["ca_certificate"],
                           key_name=key_name, node_id=info["node_id"], certificate=info["certificate"], label="test")

    def register(self, label, perms):
        agent = self.new_agent(label)
        key, name = agent.create_key("node")
        with db.transaction(self.co.path) as conn:
            info = self.co._register(conn, self.net, label, key.public_key(), perms)
        self.identity(agent, info, name)
        return agent

    def seed_asset(self, aid, kind, deps):
        schema = "scenario-collection-v1" if kind == "collection" else "bee-profile-data-v1"
        with db.transaction(self.co.path) as conn:
            conn.execute("INSERT INTO assets VALUES (?,?,?,?,?,?)", (aid, kind, schema, len(self.data), 1,
                                                                     json.dumps(deps)))
            conn.execute("INSERT INTO replicas VALUES(?,?,'confirmed',?,?,NULL)",
                         (aid, self.net["node_id"], self.now, self.now))
            key = self.key if aid == self.aid else uuid4().hex
            conn.execute("INSERT INTO aliases VALUES(?,?,?,1,?,'collection',?,?)",
                         (self.net["node_id"], kind, key, aid, json.dumps({"display_name": "coincident",
                                                                        "availability": "confirmed"}), self.now))

    def plan(self, aid=None, local=(), exclude=()):
        reply = self.peer.relay("/v1/transfers", {"protocol_version": 1, "asset_id": aid or self.aid,
                               "purpose": "input", "local": list(local), "exclude": list(exclude)})
        self.assertTrue("witness" in reply)
        return reply["plan"]

    def fetch(self, path=None, *, headers=None, agent=None, method="GET", key=None, cert=None):
        state = (agent or self.peer).store.read()
        name = key or state["key_name"]
        pem = cert or state["certificate"]
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.check_hostname = False
        ctx.load_verify_locations(cadata=self.net["ca_certificate"])
        a = agent or self.peer
        ctx.load_cert_chain(a.cert_path(name, pem), a.key_path(name))
        supplied = grants.grant_headers(self.ticket["grant"], self.ticket["signature"])
        supplied.update(headers or {})
        def sent():
            return sum(row["bytes"] for row in read_metrics(self.inv.path))
        before = sent()
        with closing(http.client.HTTPSConnection("127.0.0.1", self.service.listener.server_port,
                                                context=ctx, timeout=5)) as conn:
            conn.request(method, path or self.url + "/files/0", headers=supplied)
            response = conn.getresponse()
            data = response.read()
            metadata = bytes(response.headers)
            for private in (supplied["X-Orbit-Grant"], supplied["X-Orbit-Grant-Signature"], str(self.root)):
                encoded = private.encode()
                self.assertFalse(encoded in metadata or encoded in data, "비공개 값이 공급자 응답에 남았습니다.")
            kind = response.headers.get_content_type()
            if 200 <= response.status < 300 and data:
                # The client can finish reading Content-Length before the server commits its counter.
                deadline = time.monotonic() + 3
                while sent() < before + len(data) and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertEqual(sent(), before + len(data))
            return response.status, response.headers, data if kind == "application/octet-stream" else (
                json.loads(data)["reason"] if response.status >= 400 and data else data)

    def denied(self, reason, **kwargs):
        before = read_metrics(self.inv.path)
        status, _, value = self.fetch(**kwargs)
        self.assertGreaterEqual(status, 400)
        # A received octet-stream body would be bytes, even if it happened to spell the reason.
        self.assertTrue(value == reason, "공급자 거부 사유 또는 본문 종류가 기대와 다릅니다.")
        self.assertEqual(before, read_metrics(self.inv.path))

    def test_grant_bindings_recheck_and_witness(self):
        original = self.ticket["grant"]
        old_seq = self.agent.store.read()["witness"]["head"]["seq"]
        self.co.admin("invite", {})
        self.assertEqual(self.fetch()[2], self.data)
        self.assertGreater(self.agent.store.read()["witness"]["head"]["seq"], old_seq)
        self.assertEqual(self.fetch(self.url + "/manifest")[2], self.wire)
        self.agent.store.update(state="revoked")
        try:
            self.denied("provider_not_authorized")
        finally:
            self.agent.store.update(state="active")
        other = self.register("other", ["read"])
        self.denied("grant_mismatch", agent=other)
        self.denied("grant_mismatch", path="/v1/assets/" + "e" * 64 + "/files/0")
        self.denied("grant_mismatch", headers={"X-Orbit-Grant-Signature": base64.b64encode(os.urandom(32)).decode()})
        for update, reason in [({"provider_node_id": str(uuid4())}, "grant_mismatch"),
                               ({"generation": original["generation"]+1}, "grant_mismatch"),
                               ({"kind": "generation_result"}, "unsupported_kind"),
                               ({"expires_at": int(self.now)-1, "issued_at": int(self.now)-9}, "grant_expired"),
                               ({"grant_id": uuid4().hex}, "grant_unknown")]:
            changed = dict(original, **update)
            from cryptography.hazmat.primitives.asymmetric import ec
            sig = self.co.ca_key.sign(grants.PREFIX + ledger.canonical_json(changed), ec.ECDSA(hashes.SHA256()))
            self.denied(reason, headers=grants.grant_headers(changed, base64.b64encode(sig).decode()))
        for actor, permissions in ((self.agent, ["read"]), (self.peer, [])):
            nid = actor.store.read()["node_id"]
            self.co.admin("permissions", {"node_id": nid, "permissions": permissions})
            self.denied("provider_not_authorized" if actor is self.agent else "permission_denied")
            if actor is self.peer:
                with db.transaction(self.co.path, write=False) as conn:
                    count = conn.execute("SELECT COUNT(*) FROM transfer_grants").fetchone()[0]
                with self.assertRaises(ClusterError) as error:
                    self.plan(local=[self.aid])
                self.assertEqual((error.exception.reason, error.exception.status), ("permission_denied", 403))
                with db.transaction(self.co.path, write=False) as conn:
                    self.assertEqual(count, conn.execute("SELECT COUNT(*) FROM transfer_grants").fetchone()[0])
            self.co.admin("permissions", {"node_id": nid, "permissions": ["read", "serve"]})
            self.assertEqual(self.fetch()[2], self.data)
        alien_key, alien_name = other.create_key("node")
        alien_ca_key = pki.new_key()
        alien_ca = pki.create_ca(alien_ca_key, self.now)
        alien_cert = pki.issue(alien_ca, alien_ca_key, alien_key.public_key(), original["recipient_node_id"],
                               "node", self.now)
        with self.assertRaises((ssl.SSLError, ConnectionResetError, http.client.RemoteDisconnected)):
            self.fetch(agent=other, key=alien_name, cert=pki.as_pem(alien_cert))
        self.co.admin("revoke", {"node_id": original["recipient_node_id"]})
        self.denied("certificate_revoked")
        self.assertEqual(self.agent.store.read()["state"], "active")

    def test_coordinator_verifies_persisted_digest_generation_and_expiry(self):
        grant = self.ticket["grant"]
        body = {"protocol_version": 1, "grant_id": grant["grant_id"], "asset_id": self.aid,
                "grant_sha256": sha256(ledger.canonical_json(grant)).hexdigest(),
                "recipient_certificate_sha256": pki.cert_fingerprint(self.peer.store.read()["certificate"])}
        verify = lambda agent, fields: agent.relay("/v1/transfers/verify", dict(body, **fields))
        self.assertEqual(verify(self.agent, {})["state"], "valid")
        other = self.register("other-serve", ["serve"])
        for agent, fields, reason in (
                (self.agent, {"grant_sha256": "0"*64}, "grant_mismatch"),
                (self.agent, {"asset_id": "0"*64}, "grant_mismatch"),
                (other, {}, "grant_mismatch"),
                (self.agent, {"recipient_certificate_sha256": "0"*64}, "certificate_revoked")):
            with self.assertRaises(ClusterError) as error:
                verify(agent, fields)
            self.assertEqual((error.exception.status, error.exception.reason), (403, reason))
        self.now = grant["expires_at"]
        with self.assertRaises(ClusterError) as error:
            verify(self.agent, {})
        self.assertEqual(error.exception.reason, "grant_expired")
        self.now -= 1
        self.assertEqual(verify(self.agent, {})["state"], "valid")
        with db.transaction(self.co.path) as conn:
            conn.execute("UPDATE network SET generation=generation+1")
        with self.assertRaises(ClusterError) as error:
            verify(self.agent, {})
        self.assertEqual(error.exception.reason, "grant_mismatch")

    def test_coordinator_down_blocks_new_and_resumed_reads_then_recovers(self):
        self.stop_control()
        for headers in ({}, {"Range": "bytes=1-"}):
            self.denied("revocation_unknown", headers=headers)
        self.control = transport.Listener("127.0.0.1", self.control_port)
        self.start_control()
        self.assertEqual(self.fetch()[2], self.data)
        self.assertEqual(self.fetch(headers={"Range": "bytes=1-"})[2], self.data[1:])

    def test_signed_credentials_are_absent_from_logs_and_databases(self):
        cap = io.StringIO()
        credentials = grants.grant_headers(self.ticket["grant"], self.ticket["signature"])
        with redirect_stdout(cap), redirect_stderr(cap):
            self.assertEqual(self.fetch()[2], self.data)
            self.denied("unknown_asset", path=self.url + "/files/0?" + credentials["X-Orbit-Grant"])
        public = [cap.getvalue().encode()]
        for database in (self.inv.path, self.co.path, self.peer.store.path):
            public.extend(path.read_bytes() for path in database.parent.glob(database.name + "*"))
        sensitive = [v.encode() for v in credentials.values()]
        sensitive.append(ledger.canonical_json(self.ticket["grant"]))
        self.assertFalse(any(value in blob for blob in public for value in sensitive),
                         "서명된 전송권이 로그나 영속 상태에 남았습니다.")
        self.assertFalse(str(self.root) in cap.getvalue(), "공급자 요청 로그에 로컬 경로가 남았습니다.")

    def test_mismatch_with_unchanged_stat_forces_a_fresh_scan(self):
        st = self.file.stat()
        changed = bytes([self.data[0] ^ 1]) + self.data[1:]
        self.file.write_bytes(changed)
        os.utime(self.file, ns=(st.st_atime_ns, st.st_mtime_ns))
        self.assertEqual(self.fetch()[2], changed)
        deadline = time.monotonic() + 3
        while ("collection", self.key) not in self.inv.dirty and time.monotonic() < deadline:
            time.sleep(.02)
        self.assertIn(("collection", self.key), self.inv.dirty)
        self.assertIsNone(verified_origin(self.inv, self.aid))
        self.denied("asset_changed")
        self.assertEqual(self.inv.hash_file(self.file), sha256(changed).hexdigest())

    def test_ranges_source_changes_busy_and_visibility(self):
        etag = '"' + sha256(self.data).hexdigest() + '"'
        self.assertEqual(self.fetch(headers={"Range": "bytes=2-", "If-Range": etag})[::2], (206, self.data[2:]))
        self.assertEqual(self.fetch(headers={"Range": "bytes=2-", "If-Range": '"old"'})[::2], (200, self.data))
        self.assertEqual(self.fetch(headers={"Range": "bytes=2-3"})[::2], (200, self.data))
        status, headers, body = self.fetch(headers={"Range": "bytes=999-"})
        self.assertEqual((status, headers["Content-Range"], body), (416, f"bytes */{len(self.data)}", b""))
        for path in (self.url + "/files/00", self.url + "/files/1", self.url + "/files/0?q",
                     self.url + "/files/%30", self.url + "/../manifest"):
            self.denied("unknown_asset", path=path)
        self.denied("invalid_request", method="POST")
        self.assertIsNotNone(verified_origin(self.inv, self.aid))
        if os.name == "nt":
            with self.file.open("r+b"):
                self.denied("asset_busy")
        self.file.write_bytes(self.data + b"!")
        self.denied("asset_changed")
        self.assertIn(("collection", self.key), self.inv.dirty)
        self.assertIsNone(verified_origin(self.inv, self.aid))
        with db.transaction(self.inv.path) as conn:
            self.item["availability"] = "read_failed"
            conn.execute("UPDATE inventory_items SET item=?", (json.dumps(self.item),))
        self.denied("unknown_asset")
        self.file.write_bytes(self.data)
        self.inv.hash_file(self.file)
        self.item["availability"] = "confirmed"
        with db.transaction(self.inv.path) as conn:
            conn.execute("UPDATE inventory_items SET item=?", (json.dumps(self.item),))
        self.assertEqual(self.fetch()[2], self.data)
        self.inv.set_shares({"selected": []})
        self.denied("unknown_asset")

    def test_dependency_plan_order_candidates_and_unavailable(self):
        deps = [sha256(bytes([i])).hexdigest() for i in range(3)]
        for aid in deps:
            self.seed_asset(aid, "dataset", {})
        root = "b"*64
        self.seed_asset(root, "collection", dict(zip(("train", "valid", "test", "repeat"), [*deps, deps[0]])))
        rows = self.plan(root, local=[deps[0]])
        self.assertEqual([r["asset_id"] for r in rows], [*sorted(deps), root])
        local = next(r for r in rows if r["state"] == "local")
        self.assertNotIn("grant", local)
        with db.transaction(self.co.path) as conn:
            conn.execute("INSERT INTO aliases VALUES(?,?,?,1,?,'collection',?,?)",
                         (self.net["node_id"], "collection", "0"*32, self.aid,
                          json.dumps({"display_name": "stale", "availability": "read_failed"}), self.now))
        self.assertEqual(self.plan()[0]["origin"]["local_id"], self.key)
        self.assertEqual(self.plan("0"*64)[0]["reason"], "unknown_asset")
        self.seed_asset("1"*64, "generation_result", {})
        self.assertEqual(self.plan("1"*64)[0]["reason"], "unsupported_kind")
        target = self.register("fallback", ["serve"])
        target_id = target.store.read()["node_id"]
        peer_id = self.peer.store.read()["node_id"]
        self.co.admin("permissions", {"node_id": peer_id, "permissions": ["read", "serve"]})
        with db.transaction(self.co.path) as conn:
            conn.execute("UPDATE nodes SET last_seen=?,provider_endpoint=? WHERE node_id IN (?,?)",
                         (self.now, "127.0.0.1:12345", target_id, peer_id))
            for node_id, latest in ((target_id, self.now+2), (peer_id, self.now+4)):
                conn.execute("INSERT INTO replicas VALUES(?,?,'confirmed',?,?,NULL)",
                             (self.aid, node_id, latest, self.now))
        self.assertEqual(self.plan()[0]["provider"]["node_id"], target_id)
        exclude = [{"asset_id": self.aid, "node_id": target_id, "reason": "provider_unreachable"}]
        self.assertEqual(self.plan(exclude=exclude)[0]["provider"]["node_id"], self.net["node_id"])
        for assignment in ("last_seen=0", "revoked=1", "permissions='[]'", "provider_endpoint=NULL"):
            with db.transaction(self.co.path) as conn:
                conn.execute("UPDATE nodes SET " + assignment + " WHERE node_id=?", (target_id,))
            self.assertEqual(self.plan()[0]["provider"]["node_id"], self.net["node_id"])
            with db.transaction(self.co.path) as conn:
                conn.execute("UPDATE nodes SET last_seen=?,revoked=0,permissions='[\"serve\"]',"
                             "provider_endpoint='127.0.0.1:12345' WHERE node_id=?", (self.now, target_id))
        with db.transaction(self.co.path) as conn:
            conn.execute("UPDATE replicas SET verified_at=? WHERE node_id=?", (self.now, target_id))
        self.assertEqual(self.plan()[0]["provider"]["node_id"], self.net["node_id"])
        self.now += 2
        row = self.plan()[0]
        self.assertEqual((row["asset_id"], row["reason"]), (self.aid, "no_provider"))

    def shared_collections(self, count=1):
        from checks.stage3_cache_cases import scientific_files
        from stage2_web.runs import RunStore

        mid = uuid4().hex
        _, files = scientific_files(self.inv, mid)
        source = RunStore(self.store.folder)
        self.addCleanup(source.close)
        self.inv.store = source
        member = dict(id=mid, split="TEST", window_s=80, windows=[{"id": 0, "start_s": 0, "end_s": 80}],
                      manifest_sha256=sha256(files["manifest.json"]).hexdigest(),
                      split_sha256=sha256(files["split_lock.json"]).hexdigest())
        keys = [uuid4().hex for _ in range(count)]
        for cid in keys:
            collection = dict(schema="scenario-collection-v1", name="held version", id=cid, version=1,
                              preview_token="preview", members=[member])
            local_file = source.folder / "collections" / cid / "manifest.json"
            local_file.parent.mkdir(parents=True)
            local_file.write_bytes(ledger.canonical_json(collection))
        self.selected = {"selected": [{"scope": "collection", "local_id": key} for key in keys]}
        self.inv.set_shares(self.selected)
        self.inv.scan()
        self.inv._post_snapshot(lambda body: self.agent.relay("/v1/inventory", body))
        bundles = [self.inv.lookup_asset("collection", key) for key in keys]
        asset = self.inv.lookup_asset("dataset", mid)
        self.assertTrue(all(bundles) and asset)
        return bundles, asset, mid, files

    def start_receiver(self):
        from stage2_web.cluster.cache import VerifiedCache
        from stage2_web.runs import RunStore

        receiver = RunStore(safe_state(self.root / "receiver/runtime"))
        self.addCleanup(receiver.close)
        cache = VerifiedCache(receiver, self.peer, None, self.peer.keys)
        cache.start()
        self.addCleanup(cache.close)
        self.peer.tick()
        manager = TransferManager(self.peer, cache, .2)
        manager.start()
        self.addCleanup(manager.close)
        return manager

    def await_state(self, manager, request, state):
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            result = manager.get_request(request)
            if result["state"] == state:
                return result
            if result["state"] == "failed":
                self.fail("전송 실패 " + str(result["reason"]))
            time.sleep(.02)
        self.fail("전송 상태 시간 초과 " + state)

    def test_missing_member_waits_without_publishing_then_same_request_recovers(self):
        (bundle,), missing, mid, files = self.shared_collections()
        cid = self.selected["selected"][0]["local_id"]
        local_file = self.inv.store.folder / "collections" / cid / "manifest.json"
        with db.transaction(self.co.path) as conn:
            conn.execute("UPDATE replicas SET availability='read_failed' WHERE asset_id=?", (missing,))
        plan = self.plan(bundle)
        self.assertEqual([(r["asset_id"], r["state"], r["reason"]) for r in plan],
                         [(missing, "waiting", "no_provider"), (bundle, "granted", None)])
        self.assertNotIn("grant", plan[0])

        transfers = self.start_receiver()
        cache = transfers.cache
        request = transfers.request(bundle)
        waiting = self.await_state(transfers, request, "waiting")
        self.assertEqual((waiting["reason"], waiting["assets"]), ("no_provider", [missing, bundle]))
        rows = {row["asset_id"]: row for row in transfers.status()["transfers"]}
        self.assertEqual((rows[missing]["state"], rows[missing]["reason"]), ("waiting", "no_provider"))
        self.assertEqual((rows[bundle]["state"], rows[bundle]["member_id"]), ("waiting", missing))
        self.assertEqual(cache.status()["items"], [])
        self.assertEqual(list((cache.root / "objects").iterdir()), [])
        self.assertFalse(read_metrics(self.inv.path))
        with self.assertRaises(FileNotFoundError), cache.lease(bundle):
            pass

        with db.transaction(self.co.path) as conn:
            conn.execute("UPDATE replicas SET availability='confirmed' WHERE asset_id=?", (missing,))
        transfers.wake()
        self.assertEqual(self.await_state(transfers, request, "verified")["request_id"], request)
        with cache.lease(bundle, "collection") as (root, _, mapping):
            self.assertEqual(mapping, {mid: missing})
            self.assertEqual((root / "manifest.json").read_bytes(), local_file.read_bytes())
        with cache.lease(missing, "dataset") as (root, _, _):
            self.assertEqual((root / "split_lock.json").read_bytes(), files["split_lock.json"])

    def add_replica(self, member_key, asset):
        from stage2_web.runs import RunStore

        agent = self.register("replica", ["read", "serve"])
        folder = agent.folder.parent
        shutil.copytree(self.inv.store.jobs / member_key, folder / "jobs" / member_key)
        for row in self.selected["selected"]:
            key = row["local_id"]
            shutil.copytree(self.inv.store.folder / "collections" / key, folder / "collections" / key)
        store = RunStore(folder)
        self.addCleanup(store.close)
        inventory = Inventory(agent, store, None, state_root=folder)
        provider = Provider(agent, inventory, clock=lambda: self.now)
        self.addCleanup(provider.close)
        self.assertTrue(provider.configure(self.config)["listening"])
        agent.tick()
        inventory.set_shares(self.selected)
        inventory.scan()
        inventory._post_snapshot(lambda body: agent.relay("/v1/inventory", body))
        self.assertEqual(inventory.lookup_asset("dataset", member_key), asset)
        # The first grant must select the original source, regardless of scan order.
        with db.transaction(self.co.path) as conn:
            conn.execute("UPDATE replicas SET verified_at=0 WHERE node_id=?", (agent.store.read()["node_id"],))
        return provider

    def provider_authority_change(self, revoke=False, alternate=True):
        _, asset, mid, _ = self.shared_collections()
        replica = self.add_replica(mid, asset) if alternate else None
        first = self.net["node_id"]
        manager = self.start_receiver()
        checkpoint = threading.Event()
        save = manager._save

        def hold_checkpoint(aid, index, etag, offset, verified, peer, received):
            save(aid, index, etag, offset, verified, peer, received)
            if offset and not verified and not checkpoint.is_set():
                checkpoint.set()
                manager.stop.wait(10)

        # Stop at a durable prefix so both authorization decisions exercise the same Range.
        with patch.object(manager, "_save", side_effect=hold_checkpoint):
            request = manager.request(asset)
            try:
                self.assertTrue(checkpoint.wait(12))
            finally:
                manager.close()
        self.assertFalse(manager.cache.is_local(asset))
        resumed = TransferManager(self.peer, manager.cache, .2)
        self.addCleanup(resumed.close)
        serve, relay = _Handler._serve, self.peer.relay
        ranges, issued = [], []
        excluded = threading.Event()
        still_unavailable = threading.Event()
        def plan(path, body):
            answer = relay(path, body)
            if path == "/v1/transfers":
                row = answer["plan"][-1]
                if row["state"] == "granted":
                    issued.append((row["provider"]["node_id"], row["grant"]["grant_id"]))
                if {"asset_id": asset, "node_id": first, "reason": "provider_not_authorized"} in body["exclude"]:
                    excluded.set()
                elif excluded.is_set() and row["reason"] == "no_provider":
                    still_unavailable.set()
            return answer
        def change_before_verify(handler, aid, index):
            header = handler.headers.get("Range")
            service = handler.server.service
            if header and aid == asset:
                if not ranges and service is self.service:
                    if revoke:
                        # The source here is node 1, which an operator cannot revoke. Apply the
                        # same revocation directly to exercise a provider revoked mid-transfer.
                        with db.transaction(self.co.path) as conn:
                            self.co._revoke_node(conn, self.co._config(conn), first)
                    else:
                        self.co.admin("permissions", {"node_id": first, "permissions": ["read"]})
                ranges.append((service, header, handler.headers.get("If-Range")))
            return serve(handler, aid, index)

        with patch.object(_Handler, "_serve", change_before_verify), patch.object(self.peer, "relay", plan):
            resumed.start()
            try:
                self.assertTrue(excluded.wait(12), "공급자 거절을 받은 뒤 해당 노드를 제외해야 합니다.")
                self.assertEqual(self.service.status()["responses_206"], 0)
                state = self.agent.store.read()
                if revoke:
                    self.assertEqual((state["state"], state["reason"]), ("revoked", "certificate_revoked"))
                else:
                    self.assertEqual(state["state"], "active")
                if not alternate:
                    self.assertTrue(still_unavailable.wait(12), "제외 기한 뒤에도 권한 회복을 확인해야 합니다.")
                    waiting = self.await_state(resumed, request, "waiting")
                    self.assertEqual(waiting["reason"], "provider_not_authorized")
                    row = next(r for r in resumed.status()["transfers"] if r["asset_id"] == asset)
                    self.assertEqual((row["reason"], row["provider_node_id"]), (waiting["reason"], first))
                    self.co.admin("permissions", {"node_id": first, "permissions": ["read", "serve"]})
                self.await_state(resumed, request, "verified")
            finally:
                resumed.close()
        target = replica or self.service
        self.assertEqual([r[0] for r in ranges], [self.service, target])
        self.assertEqual(ranges[0][1:], ranges[1][1:])
        self.assertGreater(target.status()["responses_206"], 0)
        self.assertEqual(issued[0][0], first)
        self.assertEqual(issued[-1][0], target.agent.store.read()["node_id"])
        self.assertTrue(issued[0][1] != issued[-1][1], "복구에는 새 전송권이 필요합니다.")
        self.assertTrue(manager.cache.is_local(asset))

    def test_serve_loss_resumes_from_another_authorized_provider(self):
        self.provider_authority_change()

    def test_provider_revocation_resumes_from_another_authorized_provider(self):
        self.provider_authority_change(revoke=True)

    def test_only_provider_loses_serve_then_same_request_recovers(self):
        self.provider_authority_change(alternate=False)

    def recipient_authority_change(self, revoke):
        manager = self.start_receiver()
        recipient = self.peer.store.read()["node_id"]
        verify = self.agent.relay
        def change_after_grant(path, body):
            if path == "/v1/transfers/verify":
                if revoke:
                    self.co.admin("revoke", {"node_id": recipient})
                else:
                    self.co.admin("permissions", {"node_id": recipient, "permissions": []})
            return verify(path, body)
        with patch.object(self.agent, "relay", change_after_grant):
            request = manager.request(self.aid)
            result = self.await_state(manager, request, "failed")
        self.assertEqual(result["reason"], "certificate_revoked" if revoke else "permission_denied")
        self.assertEqual(manager._exclusions(), [])
        self.assertEqual(read_metrics(self.inv.path), [])
        self.assertEqual(read_metrics(manager.path), [])
        self.assertEqual(self.agent.store.read()["state"], "active")

    def test_recipient_loses_read_after_grant(self):
        self.recipient_authority_change(False)

    def test_recipient_revoked_after_grant(self):
        self.recipient_authority_change(True)

    def overlapping_roots(self, two_collections):
        bundles, dataset, _, files = self.shared_collections(2 if two_collections else 1)
        first = bundles[0]
        second = bundles[1] if two_collections else dataset
        sizes = {dataset: sum(map(len, files.values()))}
        for aid, row in zip(bundles, self.selected["selected"]):
            path = self.inv.store.folder / "collections" / row["local_id"] / "manifest.json"
            sizes[aid] = path.stat().st_size
        manager = self.start_receiver()
        send = _Handler._send_body
        arrived, duplicate, release = threading.Event(), threading.Event(), threading.Event()
        def hold_member(handler, stream, length, digest, kind, peer, aid):
            if aid == dataset and kind == "payload" and not release.is_set():
                if arrived.is_set():
                    duplicate.set()
                arrived.set()
                release.wait(15)
            return send(handler, stream, length, digest, kind, peer, aid)

        with patch.object(_Handler, "_send_body", hold_member):
            try:
                one = manager.request(first)
                self.assertTrue(arrived.wait(10))
                two = manager.request(second)
                # Keep the first TLS response open until the second worker either waits
                # for this member or actually opens a second response for it.
                deadline = time.monotonic() + 10
                while not duplicate.is_set():
                    result = manager.get_request(two)
                    if result["state"] == "waiting" and result["reason"] == "preparing":
                        break
                    self.assertLess(time.monotonic(), deadline, "두 번째 작업자가 공유 멤버에 도달하지 않았습니다.")
                    time.sleep(.01)
                release.set()
                self.assertEqual(self.await_state(manager, one, "verified")["assets"], [dataset, first])
                expected = [dataset, second] if two_collections else [dataset]
                self.assertEqual(self.await_state(manager, two, "verified")["assets"], expected)
            finally:
                release.set()
                manager.close()
        self.assertNotEqual(one, two)
        for path, direction in ((self.inv.path, "sent"), (manager.path, "received")):
            measured = {r["asset_id"]: r["bytes"] for r in read_metrics(path)
                        if r["kind"] == "payload" and r["direction"] == direction}
            self.assertEqual(measured, sizes)
        self.assertFalse(duplicate.is_set())

    def test_collection_and_member_share_one_download(self):
        self.overlapping_roots(False)

    def test_two_collections_share_one_member_download(self):
        self.overlapping_roots(True)

    def test_old_eku_renewal_and_restart_same_port(self):
        state = self.agent.store.read()
        original_cert = pki.load_cert(state["certificate"])
        self.assertEqual(set(original_cert.extensions.get_extension_for_class(x509.ExtendedKeyUsage).value),
                         {ExtendedKeyUsageOID.SERVER_AUTH, ExtendedKeyUsageOID.CLIENT_AUTH})
        builder = (x509.CertificateBuilder().subject_name(original_cert.subject)
                   .issuer_name(original_cert.issuer).public_key(original_cert.public_key())
                   .serial_number(x509.random_serial_number())
                   .not_valid_before(original_cert.not_valid_before_utc)
                   .not_valid_after(original_cert.not_valid_after_utc))
        for extension in original_cert.extensions:
            value = extension.value
            if isinstance(value, x509.ExtendedKeyUsage):
                value = x509.ExtendedKeyUsage([ExtendedKeyUsageOID.CLIENT_AUTH])
            builder = builder.add_extension(value, extension.critical)
        old_cert = builder.sign(self.co.ca_key, hashes.SHA256())
        pem = pki.as_pem(old_cert)
        with db.transaction(self.co.path) as conn:
            conn.execute("UPDATE certificates SET fingerprint=?,serial=?,certificate=? WHERE fingerprint=?",
                         (pki.cert_fingerprint(pem), format(old_cert.serial_number, "x"), pem,
                          pki.cert_fingerprint(state["certificate"])))
        self.agent.store.update(certificate=pem)
        port = self.service.listener.server_port
        self.service.close()
        self.service = Provider(self.agent, self.inv, clock=lambda: self.now)
        self.addCleanup(self.service.close)
        self.service.tick()
        self.assertEqual(self.service.status()["reason"], "provider_certificate_outdated")
        self.agent.renew()
        with closing(socket.socket()) as blocker:
            blocker.bind(("127.0.0.1", port))
            blocker.listen()
            self.service.tick()
            self.assertEqual(self.service.status()["reason"], "provider_unavailable")
        self.service.tick()
        self.assertEqual(self.service.listener.server_port, port)
