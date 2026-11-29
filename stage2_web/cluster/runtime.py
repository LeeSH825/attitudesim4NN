"""로컬 웹이 소유하는 분산 노드의 생성·참가 및 TLS 리스너/heartbeat 생명주기."""

from pathlib import Path
import threading
import time

from . import capabilities, pki, transport
from .inventory import Inventory
from .agent import Agent
from .cache import VerifiedCache
from .coordinator import Coordinator
from .errors import ClusterError
from .keys import PrivateAccessError
from .provider import Provider
from .transfer import TransferManager


class Runtime:
    def __init__(self, config, store, training, clock=time.time):
        self.config = config
        self.folder = Path(store.folder) / "cluster"
        self.keys = Path(config.key_dir)
        self.collect = lambda: capabilities.collect(store, training)
        self.clock = clock
        self.store = store
        self.training = training
        self.inventory = None
        self.cache = None
        self.transfers = None
        self.provider = None
        self.coordinator = None
        self.listener = None
        self.agent = None
        self.thread = None
        self.stop = threading.Event()
        self.wake = threading.Event()
        self.lock = threading.RLock()
        self.failure = None
        self.key_diagnostic = None

    def _reason(self, err, fallback):
        if isinstance(err, PrivateAccessError):
            self.key_diagnostic = str(err)
            return "insecure_key_permissions"
        return err.reason if isinstance(err, ClusterError) else fallback

    def start(self):
        try:
            agent_db = self.folder / "agent.sqlite3"
            coordinator_db = self.folder / "coordinator.sqlite3"
            if coordinator_db.exists() and not agent_db.is_file():
                raise ClusterError("cluster_state_incomplete", 503)
            self.agent = Agent(self.folder, self.keys, self.collect)
            state = self.agent.store.read()
            if coordinator_db.exists() and state["role"] != "coordinator":
                self.agent = None
                raise ClusterError("cluster_state_incomplete", 503)
            if state["role"] == "coordinator":
                self._resume_listener()
            if self.training is not None:
                self.inventory = Inventory(self.agent, self.store, self.training, clock=self.clock)
                self.inventory.start()
                self.store.inventory_hook = self.inventory.enqueue
                self.cache = VerifiedCache(self.store, self.agent, self.inventory, self.keys)
                self.cache.start()
                self.store.asset_resolver = self.cache
                self.transfers = TransferManager(self.agent, self.cache, self.config.heartbeat_s)
                self.transfers.start()
                self.provider = Provider(self.agent, self.inventory, clock=self.clock)
                self.provider.tick()
            self.thread = threading.Thread(target=self._run, name="cluster-heartbeat", daemon=True)
            self.thread.start()
        except Exception as err:
            self.failure = self._reason(err, "cluster_unavailable")

    def _resume_listener(self):
        with self.lock:
            if self.listener is not None:
                return
            state = self.agent.store.read()
            if state["role"] == "coordinator":
                try:
                    self._start_coordinator(state)
                except Exception as err:
                    self.failure = self._reason(err, "listener_unavailable")
                    # A busy saved port may become available after the local server starts.
                    # Never substitute a different port or an empty coordinator database.

    def _run(self):
        backoff = self.config.heartbeat_s
        while not self.stop.is_set():
            self.wake.clear()
            try:
                if self.listener is None:
                    self._resume_listener()
                if self.failure:
                    raise ClusterError(self.failure, 503)
                if self.provider:
                    self.provider.tick()
                self.agent.tick()
                backoff = self.config.heartbeat_s
            except Exception as err:
                reason = self._reason(err, "cluster_unavailable")
                try:
                    if self.agent.store.read().get("reason") != reason:
                        self.agent.store.update(reason=reason)
                except Exception:
                    self.failure = "cluster_unavailable"
                backoff = max(self.config.heartbeat_s, min(60, backoff * 2))
            if not self.stop.is_set():
                self.wake.wait(min(backoff, threading.TIMEOUT_MAX))

    def close(self):
        self.stop.set()
        self.wake.set()
        if self.thread is not None:
            self.thread.join()
        if self.provider:
            self.provider.close()
        if self.transfers:
            self.transfers.close()
        if self.cache:
            self.store.asset_resolver = None
            self.cache.close()
        if self.inventory is not None:
            self.store.inventory_hook = None
            self.inventory.close()
        with self.lock:
            if self.listener is not None:
                self.listener.close()
                self.listener = None

    def status(self):
        state = {}
        if self.agent is not None:
            try:
                state = self.agent.store.read()
            except Exception:
                self.failure = "cluster_unavailable"
        public = {key: state[key] for key in (
            "role", "state", "name", "label", "endpoint", "node_id", "permissions",
            "network_id", "generation", "ca_fingerprint", "public_key_sha256",
            "enrollment_id", "witness_warning",
        ) if key in state}
        reason = self.failure or state.get("reason")
        return {"enabled": True, "role": "unconfigured", **public, "state_dir": str(self.folder),
                "cache_dir": str(self.cache.root) if self.cache else None,
                "provider": self.provider.status() if self.provider else None,
                "key_dir": str(self.keys), "reason": reason,
                "key_diagnostic": self.key_diagnostic if reason == "insecure_key_permissions" else None,
                "error": str(ClusterError(reason)) if reason else None}

    def _network(self, body):
        if self.agent.store.read()["role"] != "unconfigured":
            raise ClusterError("already_configured", 409)
        if body.keys() - {"name", "label", "advertise_host", "bind_host", "port"}:
            raise ClusterError("invalid_request")
        name = body.get("name")
        label = body.get("label", name)
        if any(not isinstance(s, str) or not 1 <= len(s.strip()) <= 128 for s in (name, label)):
            raise ClusterError("invalid_request")
        advertised = transport.host_name(body.get("advertise_host"))
        bind = transport.host_name(body.get("bind_host"))
        port = body.get("port", 8443)
        transport.endpoint_for(advertised, port)
        try:
            listener = transport.Listener(bind, port)
        except OSError:
            raise ClusterError("listener_unavailable", 503) from None
        try:
            created = []
            try:
                for purpose in ("ca", "server", "node"):
                    _, key_name = self.agent.create_key(purpose)
                    created.append(key_name)
                # Record the three key names and actual port before the coordinator DB commit.
                # Restart can finish either half without issuing a second self identity.
                state = self.agent.store.update(role="coordinator", state="initializing",
                    name=name, label=label, advertise_host=advertised, bind_host=bind,
                    port=listener.server_port, endpoint=transport.endpoint_for(advertised, listener.server_port),
                    ca_key_name=created[0], server_key_name=created[1], key_name=created[2])
            except Exception:
                for key_name in created:
                    self.agent.key_path(key_name).unlink(missing_ok=True)
                raise
            self._start_coordinator(state, listener)
        except Exception as err:
            listener.close()
            self.failure = self._reason(err, "listener_unavailable")
            raise
        self.wake.set()
        return self.status()

    def _start_coordinator(self, state, listener=None):
        owned = listener is None
        if owned:
            listener = transport.Listener(state["bind_host"], state["port"])
        try:
            path = self.folder / "coordinator.sqlite3"
            if state["state"] != "initializing" and not path.is_file():
                raise ClusterError("cluster_state_incomplete", 503)
            coordinator = Coordinator(path, self.agent.load_key(state["ca_key_name"]),
                                      clock=self.clock, interval=self.config.heartbeat_s)
            network = coordinator.network()
            if not network:
                if state["state"] != "initializing":
                    raise ClusterError("cluster_state_incomplete", 503)
                key = self.agent.load_key(state["key_name"])
                network = coordinator.create(state["name"], state["advertise_host"],
                    state["bind_host"], listener.server_port,
                    self.agent.load_key(state["server_key_name"]),
                    pki.make_csr(key, state["label"]), state["label"])
            ca = pki.load_cert(network["ca_certificate"])
            if (pki.public_key_fingerprint(ca.public_key())
                    != pki.public_key_fingerprint(coordinator.ca_key.public_key())):
                raise ClusterError("cluster_state_incomplete", 503)
            if state["state"] == "initializing":
                identity = coordinator.self_identity()
                self.agent.validate_identity(identity, network["ca_certificate"], state["key_name"])
                state = self.agent.store.update(state="active", reason=None, **identity,
                    network_id=network["network_id"], generation=network["generation"],
                    ca_certificate=network["ca_certificate"], ca_fingerprint=network["ca_fingerprint"])
            if (state["network_id"], state["generation"], state["ca_fingerprint"]) != (
                network["network_id"], network["generation"], network["ca_fingerprint"]
            ):
                raise ClusterError("cluster_state_incomplete", 503)
            cert = self.agent.cert_path(state["server_key_name"], network["server_certificate"])
            listener.start(coordinator, cert, self.agent.key_path(state["server_key_name"]),
                           network["ca_certificate"])
            self.listener = listener
            self.coordinator = coordinator
            self.failure = None
            print(f"클러스터 HTTPS 주소 {state['endpoint']}", flush=True)
        except Exception:
            if owned:
                listener.close()
            raise

    def action(self, name, body):
        if self.agent is None:
            raise ClusterError("cluster_unavailable", 503)
        if name in {"network", "join"}:
            with self.lock:
                if name == "network":
                    return self._network(body)
                result = self.agent.join(body)
                self.failure = None
                self.wake.set()
                return result
        if name == "renew":
            if body:
                raise ClusterError("invalid_request")
            result = self.agent.renew()
            self.wake.set()
            return result
        if name in {"provider", "set_provider"} and self.provider:
            if name == "provider":
                return self.provider.status()
            result = self.provider.configure(body)
            self.wake.set()
            return result
        if name in {"cache", "cache/settings", "cache/remove"} and self.cache:
            if name == "cache":
                return {**self.cache.status(), "available_bytes": self.transfers.available()}
            key = "asset_id" if name == "cache/remove" else "cache_max_bytes"
            if set(body) != {key}:
                raise ClusterError("invalid_request")
            if name == "cache/remove":
                result = self.cache.remove(body[key])
            else:
                result = self.cache.settings(body[key])
            self.transfers.wake()
            return result
        if name in {"transfers", "request_transfer"} and self.transfers:
            if name == "transfers":
                return self.transfers.status()
            if set(body) != {"asset_id"}:
                raise ClusterError("invalid_request")
            return self.transfers.get_request(self.transfers.request(body["asset_id"]))
        if name == "jobs":
            return self.agent.relay("/v1/jobs", body)
        if name == "catalog":
            query = body["query"]
            if self.coordinator is not None:
                return self.coordinator.catalog(query)
            return self.agent.relay("/v1/catalog" + ("?" + query if query else ""))
        if name in {"shares", "set_shares", "inventory", "rescan"}:
            if self.inventory is None:
                raise ClusterError("cluster_unavailable", 503)
            if name == "set_shares":
                return self.inventory.set_shares(body)
            if body:
                raise ClusterError("invalid_request")
            if name == "shares":
                return self.inventory.shares()
            if name == "inventory":
                return self.inventory.status()
            self.inventory.rescan()
            return {"scheduled": True}
        if name == "nodes" and self.coordinator is None:
            return self.agent.relay("/v1/nodes")
        if name not in {"invite", "approve", "reject", "permissions", "revoke",
                        "invite_revoke", "enrollments", "nodes"}:
            raise ClusterError("not_found", 404)
        if self.coordinator is None:
            raise ClusterError("permission_denied", 403)
        return self.coordinator.admin("pending" if name == "enrollments" else name, body)
