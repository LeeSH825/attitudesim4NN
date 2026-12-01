"""에이전트 증인의 영속성과 실제 TLS 연결에서의 노드 자격 대조."""

from contextlib import closing, contextmanager
from copy import deepcopy
import hashlib
import http.client
import os
from pathlib import Path
import socket
import sqlite3
import ssl
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import uuid

from checks.stage0_runtime import safe_state
from stage2_web.cluster import db, ledger, pki, transport
from stage2_web.cluster.agent import AGENT_MIGRATIONS, Agent, AgentStore
from stage2_web.cluster.coordinator import Coordinator
from stage2_web.cluster.errors import ClusterError
from stage2_web.cluster.config import ClusterSettings
from stage2_web.cluster.keys import ensure_key_dir
from stage2_web.cluster.runtime import Runtime


class AgentCases(unittest.TestCase):
    def setUp(self):
        safe_state(os.environ["ORBIT_STUDIO_STATE_DIR"])
        configured_keys = os.environ.get("ORBIT_STUDIO_CLUSTER_KEY_DIR")
        if configured_keys:
            safe_state(configured_keys)
        self.tmp = tempfile.TemporaryDirectory(dir=os.environ["TEMP"])
        self.addCleanup(self.tmp.cleanup)
        self.root = safe_state(Path(self.tmp.name))
        self.keys = safe_state(self.root / "keys")
        self.now = time.time()

    def _capabilities(self):
        return {
            "protocol_version": 1, "app_version": "test", "job_kinds": ["generate"],
            "slots": {"generate": {"total": 1, "used": 0}, "train": {"total": 1, "used": 0}},
            "evaluation": {"used": 0, "reserved": 0}, "cpu_count": 2, "cpu_percent": 0,
            "memory_available": 1024, "disk_free": 1024, "reference_data": {"state": "ready", "reason": ""},
        }

    def _runtime(self, start=True):
        rt = Runtime(ClusterSettings(True, self.keys, 0.2),
                     SimpleNamespace(folder=safe_state(self.root / "runtime")), None)
        rt.collect = self._capabilities
        if start:
            rt.start()
        else:
            # Use manual ticks while injecting failures between committed transactions.
            rt.agent = Agent(rt.folder, self.keys, self._capabilities)
        self.addCleanup(rt.close)
        return rt

    @staticmethod
    def _network(rt):
        return rt.action("network", {
            "name": "test", "bind_host": "127.0.0.1", "advertise_host": "127.0.0.1", "port": 0,
        })

    def test_restart_recovers_busy_port_but_never_replaces_missing_database(self):
        rt = self._runtime()
        cfg = self._network(rt)
        rt.close()
        host, port = transport.parse_endpoint(cfg["endpoint"])
        with closing(socket.socket()) as busy:
            if os.name == "posix":
                # Match the closed TLS listener's reuse policy while accepted sockets are in TIME_WAIT.
                busy.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            busy.bind((host, port))
            busy.listen()
            restarting = self._runtime()
            self.assertEqual(restarting.status()["reason"], "listener_unavailable")
            self.assertEqual(restarting.status()["endpoint"], cfg["endpoint"])
        deadline = time.monotonic() + 6
        while time.monotonic() < deadline and restarting.status()["reason"]:
            time.sleep(0.04)
        self.assertFalse(restarting.status()["reason"])
        self.assertEqual(restarting.status()["node_id"], cfg["node_id"])
        restarting.close()
        path = rt.folder / "coordinator.sqlite3"
        path.rename(rt.folder / "backup.sqlite3")
        incomplete = self._runtime()
        self.assertEqual(incomplete.status()["reason"], "cluster_state_incomplete")
        self.assertFalse(path.exists())

    def test_bootstrap_after_coordinator_commit_reuses_issued_self_identity(self):
        rt = self._runtime(start=False)
        with patch.object(Coordinator, "self_identity", side_effect=OSError):
            with self.assertRaises(OSError):
                self._network(rt)
        self.assertEqual(rt.agent.store.read()["state"], "initializing")
        path = rt.folder / "coordinator.sqlite3"
        before = ledger.read_ledger(path)
        rt.close()
        resumed = self._runtime()
        self.assertEqual(resumed.status()["role"], "coordinator")
        self.assertFalse(resumed.status()["reason"])
        self.assertEqual(ledger.read_ledger(path), before)

    def test_lost_pickup_and_renewal_responses_resume_same_registration_and_key(self):
        rt = self._runtime(start=False)
        rt.clock = lambda: self.now
        cfg = self._network(rt)
        folder = safe_state(self.root / "other" / "cluster")
        keys = safe_state(self.root / "other-keys")
        agent = Agent(folder, keys, self._capabilities)
        reply = agent.join({
            "endpoint": cfg["endpoint"], "ca_fingerprint": cfg["ca_fingerprint"],
            "invite_code": rt.action("invite", {})["invite_code"], "label": "retry",
        })
        rt.action("approve", {"enrollment_id": reply["enrollment_id"], "permissions": ["read"]})
        send = transport.request

        def drop_after_commit(path_to_drop):
            def send_then_lose(endpoint, path, *args, **kwargs):
                reply = send(endpoint, path, *args, **kwargs)
                if path == path_to_drop:
                    raise ClusterError("coordinator_unreachable", 503)
                return reply
            return patch.object(transport, "request", side_effect=send_then_lose)

        with drop_after_commit("/v1/enroll/certificate"), self.assertRaises(ClusterError):
            agent.tick()
        agent = Agent(folder, keys, self._capabilities)
        self.assertEqual(agent.store.read()["state"], "pending")
        agent.tick()
        old = agent.store.read()
        with drop_after_commit("/v1/renew"), self.assertRaises(ClusterError):
            agent.renew()
        staged_key = agent.store.read()["next_key_name"]
        agent = Agent(folder, keys, self._capabilities)
        self.now += 3 * rt.config.heartbeat_s + 1  # 정상 재시작의 세션 인수 시각.
        with drop_after_commit("/v1/heartbeat"), self.assertRaises(ClusterError):
            agent.tick()
        # The coordinator already activated the new key upon that heartbeat.
        self.assertTrue(agent.relay("/v1/nodes")["nodes"])
        agent = Agent(folder, keys, self._capabilities)
        self.now += 3 * rt.config.heartbeat_s + 1
        agent.tick()
        final = agent.store.read()
        self.assertEqual(final["node_id"], old["node_id"])
        self.assertEqual(final["key_name"], staged_key)
        self.assertNotEqual(final["certificate"], old["certificate"])
        self.assertFalse((keys / old["key_name"]).exists())
        with db.transaction(rt.coordinator.path, write=False) as conn:
            states = conn.execute("SELECT state,reason FROM certificates WHERE node_id=?", (old["node_id"],))
            self.assertCountEqual([tuple(row) for row in states], [("active", None), ("revoked", "superseded")])

    def test_agent_migration_and_newer_version_preserves_bytes(self):
        path = self.root / "agent.sqlite3"
        AgentStore(path)
        snapshot = path.read_bytes()
        AgentStore(path)
        self.assertEqual(hashlib.sha256(snapshot).digest(), hashlib.sha256(path.read_bytes()).digest())
        with closing(sqlite3.connect(path)) as conn:
            self.assertEqual(conn.execute("PRAGMA user_version").fetchone()[0], len(AGENT_MIGRATIONS))
            conn.execute("PRAGMA user_version=17")
        future = hashlib.sha256(path.read_bytes()).digest()
        with self.assertRaises(ValueError):
            AgentStore(path)
        self.assertEqual(future, hashlib.sha256(path.read_bytes()).digest())

    def test_agent_witness_is_verified_monotonic_and_persistent(self):
        path = self.root / "agent.sqlite3"
        store = AgentStore(path)
        ca_key = pki.new_key()
        ca = pki.as_pem(pki.create_ca(ca_key, self.now))
        network_id = str(uuid.uuid4())
        store.update(ca_certificate=ca, network_id=network_id, generation=1)
        newest = ledger.sign_head(ca_key, network_id, 1, 12, "ab" * 32, self.now)
        old = ledger.sign_head(ca_key, network_id, 1, 9, "cd" * 32, self.now)
        store.accept_witness(newest)
        store.accept_witness(old)
        self.assertEqual(store.read()["witness_warning"], "ledger_regressed")
        forged = deepcopy(newest)
        forged["head"]["seq"] += 1
        with self.assertRaises(ClusterError) as caught:
            store.accept_witness(forged)
        self.assertEqual(caught.exception.reason, "invalid_witness")
        reopened = AgentStore(path).read()
        self.assertEqual(reopened["reason"], "invalid_witness")
        self.assertDictEqual(reopened["witness"], newest)

    @contextmanager
    def _tls_server(self, agent, issuer_key, issuer_cert, san, client_ca, dispatch, port=0):
        key, name = agent.create_key("server")
        certificate = pki.issue(issuer_cert, issuer_key, key.public_key(), san, "server", self.now)
        server = transport.Listener("127.0.0.1", port)
        try:
            server.start(SimpleNamespace(dispatch=dispatch), agent.cert_path(name, pki.as_pem(certificate)),
                         agent.key_path(name), client_ca)
            yield transport.endpoint_for("127.0.0.1", server.server_port)
        finally:
            server.close()

    def test_client_verifies_pinned_ca_and_server_san_before_http(self):
        agent = Agent(self.root / "cluster", self.keys, self._capabilities)
        key_a, key_b = pki.new_key(), pki.new_key()
        ca_a, ca_b = pki.create_ca(key_a, self.now), pki.create_ca(key_b, self.now)
        pinned = pki.as_pem(ca_a)
        body = {"enrollment_id": "test"}
        for name, issuer, ca, san in (("control", key_a, ca_a, "127.0.0.1"),
                                      ("foreign_ca", key_b, ca_b, "127.0.0.1"),
                                      ("wrong_san", key_a, ca_a, "other.example.test")):
            received = Mock(return_value={"state": "pending"})
            with self.subTest(server=name), self._tls_server(agent, issuer, ca, san, pinned, received) as endpoint:
                if name == "control":
                    reply = transport.request(endpoint, "/v1/enroll/status", body, ca_certificate=pinned)
                    self.assertEqual(reply, {"state": "pending"})
                    received.assert_called_once_with("POST", "/v1/enroll/status", body, None)
                else:
                    with self.assertRaises(ClusterError) as error:
                        transport.request(endpoint, "/v1/enroll/status", body, ca_certificate=pinned)
                    self.assertEqual(error.exception.reason, "coordinator_untrusted")
                    self.assertEqual(received.call_count, 0)
        with self.assertRaises(ClusterError) as unreachable:
            transport.request(endpoint, "/v1/enroll/status", body, ca_certificate=pinned)
        self.assertEqual(unreachable.exception.reason, "coordinator_unreachable")

    def test_heartbeat_rejects_untrusted_coordinator_and_preserves_witness(self):
        rt = self._runtime(start=False)
        cfg = self._network(rt)
        agent = rt.agent
        agent.tick()
        before = agent.store.read()
        host, port = transport.parse_endpoint(cfg["endpoint"])
        received = Mock(wraps=rt.coordinator.dispatch)
        rt.close()
        other_key = pki.new_key()
        other_ca = pki.create_ca(other_key, self.now)
        # Trust A for client auth, so an agent that mistakenly trusts B reaches the real handler.
        with self._tls_server(agent, other_key, other_ca, host, before["ca_certificate"], received, port):
            with self.assertRaises(ClusterError) as error:
                agent.tick()
            self.assertEqual(error.exception.reason, "coordinator_untrusted")
            self.assertEqual(received.call_count, 0)
        after = agent.store.read()
        self.assertEqual(after["reason"], "coordinator_untrusted")
        self.assertEqual(after["witness"], before["witness"])

    def _check_revocation_notice(self, *, forged):
        rt = self._runtime(start=False)
        self._network(rt)
        rt.agent.tick()
        original = rt.agent.store.read()["witness"]
        details = {}
        if forged:
            witness = deepcopy(original)
            witness["head"]["seq"] += 1
            details["witness"] = witness
        rejection = ClusterError("certificate_revoked", 403, **details)
        with patch.object(rt.coordinator, "dispatch", side_effect=rejection) as received:
            with self.assertRaises(ClusterError) as error:
                rt.agent.tick()
            self.assertEqual(error.exception.reason, "certificate_revoked")
            after = AgentStore(rt.agent.store.path).read()
            self.assertEqual((after["state"], after["reason"]), ("revoked", "certificate_revoked"))
            self.assertEqual(after["witness"], original)
            self.assertEqual(after["witness_warning"], "invalid_witness")
            rt.agent.tick()
            self.assertEqual(received.call_count, 1)

    def test_revocation_without_witness(self):
        self._check_revocation_notice(forged=False)

    def test_revocation_with_forged_witness(self):
        self._check_revocation_notice(forged=True)

    def test_peer_registration_and_revocation_over_real_tls(self):
        agent = Agent(self.root / "cluster", self.keys, lambda: {})
        ensure_key_dir(self.keys)
        ca_key = pki.new_key()
        server_key, server_name = agent.create_key("server")
        node_key, node_name = agent.create_key("node")
        coordinator = Coordinator(agent.folder / "coordinator.sqlite3", ca_key, clock=lambda: self.now)
        listener = transport.Listener("127.0.0.1", 0)
        self.addCleanup(listener.close)
        cfg = coordinator.create("테스트", "127.0.0.1", "127.0.0.1", listener.server_port,
                                 server_key, pki.make_csr(node_key), "첫 노드")
        ca = cfg["ca_certificate"]
        server_cert = agent.cert_path(server_name, cfg["server_certificate"])
        listener.start(coordinator, server_cert, agent.key_path(server_name), ca)
        endpoint = transport.endpoint_for("127.0.0.1", listener.server_port)

        def get_nodes(key=None, certificate=None):
            filename = agent.cert_path(key, certificate) if key is not None else None
            return transport.request(endpoint, "/v1/nodes", ca_certificate=ca, certificate=filename,
                                     key=agent.key_path(key) if key else None)

        # An unfinished handshake must not hold the accept loop.
        with closing(socket.create_connection(("127.0.0.1", listener.server_port), timeout=3)):
            self.assertEqual(len(get_nodes(node_name, cfg["certificate"])["nodes"]), 1)
        with self.assertRaises(ClusterError) as missing:
            get_nodes()
        self.assertEqual(missing.exception.reason, "client_certificate_required")

        # Direct TLS client exposes the handshake failure with an independently issued chain.
        alien_key, alien_name = agent.create_key("node")
        alien_ca_key = pki.new_key()
        alien_ca = pki.create_ca(alien_ca_key, self.now)
        alien_cert = pki.issue(alien_ca, alien_ca_key, alien_key.public_key(), str(uuid.uuid4()),
                               "node", self.now)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.load_verify_locations(cadata=ca)
        ctx.load_cert_chain(agent.cert_path(alien_name, pki.as_pem(alien_cert)), agent.key_path(alien_name))
        with closing(http.client.HTTPSConnection("127.0.0.1", listener.server_port, context=ctx, timeout=3)) as conn:
            with self.assertRaises((ssl.SSLError, ConnectionResetError, http.client.RemoteDisconnected)):
                conn.request("GET", "/v1/nodes")
                conn.getresponse()

        different_id = str(uuid.uuid4())
        unknown = pki.issue(pki.load_cert(ca), ca_key, alien_key.public_key(), different_id, "node", self.now)
        pem = pki.as_pem(unknown)
        with self.assertRaises(ClusterError) as missing_record:
            get_nodes(alien_name, pem)
        self.assertEqual(missing_record.exception.reason, "certificate_unknown")

        # Register this exact fingerprint and serial against a different node from its SAN.
        with db.transaction(coordinator.path) as conn:
            conn.execute("""INSERT INTO certificates(fingerprint,serial,node_id,certificate,
                            public_key_sha256,state) VALUES(?,?,?,?,?,'next')""",
                         (pki.cert_fingerprint(pem), format(unknown.serial_number, "x"), cfg["node_id"],
                          pem, pki.public_key_fingerprint(alien_key.public_key())))
        with self.assertRaises(ClusterError) as mismatched:
            get_nodes(alien_name, pem)
        self.assertEqual(mismatched.exception.reason, "certificate_mismatch")

        # The coordinator's own node stays usable. A second node is the one revoked.
        with self.assertRaises(ClusterError) as own:
            coordinator.admin("revoke", {"node_id": cfg["node_id"]})
        self.assertEqual(own.exception.reason, "coordinator_node")
        self.assertEqual(len(get_nodes(node_name, cfg["certificate"])["nodes"]), 1)
        peer_key, peer_name = agent.create_key("node")
        with db.transaction(coordinator.path) as conn:
            peer = coordinator._register(conn, coordinator._config(conn), "둘째 노드", peer_key.public_key(), ["read"])
        self.assertEqual(len(get_nodes(peer_name, peer["certificate"])["nodes"]), 2)
        coordinator.admin("revoke", {"node_id": peer["node_id"]})
        with self.assertRaises(ClusterError) as revoked:
            get_nodes(peer_name, peer["certificate"])
        self.assertEqual(revoked.exception.reason, "certificate_revoked")
        witness = revoked.exception.details["witness"]
        self.assertTrue(ledger.verify_head(witness["head"], witness["signature"], ca, cfg["network_id"], 1))
