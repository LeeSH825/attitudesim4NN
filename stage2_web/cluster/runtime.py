"""로컬 웹이 소유하는 분산 노드의 생성·참가 및 TLS 리스너/heartbeat 생명주기."""

from pathlib import Path
import re
from uuid import uuid4
import threading
import time

from . import capabilities, pki, transport
from .inventory import Inventory
from .agent import Agent
from .cache import VerifiedCache
from .coordinator import Coordinator
from .errors import ClusterError
from .execution import Execution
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
        self.identity_lock = threading.Lock()
        self.failure = None
        self.key_diagnostic = None
        self.execution = None
        self.clone = False
        self.awaiting_session = False
        self.startup = getattr(store, "startup", None)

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
            from .ownership import installation_binding
            self.agent.binding = lambda: installation_binding(self.store.folder)
            state = self.agent.store.read()
            if state["state"] == "active" or "installation_binding" in state:
                binding = self.agent.binding()
                if state.get("retiring_identity") or state.get("installation_binding", binding) != binding:
                    self.clone = True
                    return
                if "installation_binding" not in state or "key_directory_sha256" not in state:
                    self.agent.store.update(**self.agent.binding_fields())
            if coordinator_db.exists() and state["role"] != "coordinator":
                self.agent = None
                raise ClusterError("cluster_state_incomplete", 503)
            if state["role"] == "coordinator":
                self._resume_listener()
            self.awaiting_session = bool(state.get("binding_confirmation_pending"))
            if self.training is not None:
                self.execution = self.agent.execution = Execution(self)
                if not self.awaiting_session:
                    self._start_services()
            self.thread = threading.Thread(target=self._run, name="cluster-heartbeat", daemon=True)
            self.thread.start()
        except Exception as err:
            self.failure = self._reason(err, "cluster_unavailable")

    def _start_services(self):
        self.inventory = Inventory(self.agent, self.store, self.training, clock=self.clock)
        self.inventory.start()
        self.store.inventory_hook = self.inventory.enqueue
        cache = VerifiedCache(self.store, self.agent, self.inventory, self.keys)
        cache.start()
        self.training.restore_inputs(cache, self.execution.rows(active_only=True))
        self.cache = self.store.asset_resolver = cache
        self.transfers = TransferManager(self.agent, self.cache, self.config.heartbeat_s)
        self.transfers.start()
        self.provider = Provider(self.agent, self.inventory, clock=self.clock)
        self.provider.tick()
        self.execution.start()

    def _confirm_session(self, replies):
        if self.execution:
            self.execution.notices(replies)
            self.execution.verify_reservations()
            try:
                self._start_services()
            except Exception as err:
                self.failure = self._reason(err, "cluster_unavailable")
                raise
        self.agent.store.update(binding_confirmation_pending=False)
        self.awaiting_session = False
        if self.startup:
            with self.startup.lock:
                if self.startup.state == "open":
                    self.reconcile()
                    self.store.resume_cluster(self.registered_ids())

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
                replies = self.agent.tick()
                if self.awaiting_session:
                    with self.lock:
                        if not self.stop.is_set() and self.agent.store.read()["state"] == "active":
                            self._confirm_session(replies)
                if self.execution and self.execution_state() == "open":
                    state = self.agent.store.read()
                    if state["state"] == "active" and "execute" in state["permissions"]:
                        self.execution.notices(replies)
                        self.execution.flush()
                        self.execution.claim()
                        self.execution.flush()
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
        if self.execution:
            self.execution.close()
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

    def execution_state(self):
        if self.clone:
            return "clone_suspected"
        if self.awaiting_session and (not self.startup or self.startup.state == "open"):
            return "reconciling"
        return self.startup.state if self.startup else "open"

    def execution_status(self):
        info = self.startup.status() if self.startup else {}
        return {**info, "state": self.execution_state(), "binding_confirmation_pending": self.awaiting_session,
                **(self.execution.status() if self.execution else {"submissions": [], "inbox": []})}

    def registered_ids(self):
        if self.clone or self.awaiting_session or not self.execution:
            return set()
        return self.execution.registered_ids()

    def classify(self):
        if not self.clone and self.training is not None and self.execution is None:
            raise ClusterError("cluster_state_incomplete", 503)
        if self.execution:
            return self.execution.classify()
        return {}

    def reconcile(self):
        if self.execution and not self.clone and not self.awaiting_session:
            self.execution.reconcile()

    def _resolve_clone(self, name):
        from stage2_web.jobs import _publish_output
        from .keys import ensure_key_dir, read_secret, write_secret

        retiring_pending = False
        with self.lock:
            if name == "clone/rejoin" and self.awaiting_session:
                self.clone = True
                retiring_pending = True
                self.stop.set()
                self.wake.set()
        if retiring_pending:
            # Join outside the listener lock. No old session may race the identity archive.
            self.close()
            self.thread = self.execution = self.provider = self.transfers = self.cache = self.inventory = None
            self.coordinator = None
            self.failure = None
            self.awaiting_session = False
            self.stop.clear()
        with self.lock:
            if not self.clone:
                raise ClusterError("invalid_request", 409)
            state = self.agent.store.read()
            suffix = state.get("retiring_identity")
            if name == "clone/confirm-original":
                if suffix:
                    raise ClusterError("rejoin_in_progress", 409)
                self.agent.store.update(binding_confirmation_pending=True, **self.agent.binding_fields())
            else:
                # Keep the recovery destination stable across a crash between individual key moves.
                if not suffix:
                    suffix = uuid4().hex
                    self.agent.store.update(retiring_identity=suffix)
                if not re.fullmatch("[0-9a-f]{32}", suffix):
                    raise ClusterError("cluster_state_incomplete", 503)
                archived = ensure_key_dir(self.keys / ("retired-" + suffix))
                shared_keys = (state["installation_binding"]["machine_guid_sha256"] ==
                               self.agent.binding()["machine_guid_sha256"] and state.get("key_directory_sha256") in
                               (None, self.agent.key_directory_digest()))
                keys = {self.agent.key_path(state[field]) for field in
                        ("key_name", "next_key_name", "server_key_name", "ca_key_name") if state.get(field)}
                for key in keys:
                    destination = archived / key.name
                    if destination.is_file() or not key.is_file():
                        continue
                    if shared_keys:
                        # Another installation can still have this same private key open.
                        staged = archived / (uuid4().hex + ".tmp")
                        write_secret(staged, read_secret(key))
                        _publish_output(staged, destination)
                    else:
                        _publish_output(key, destination)
                _publish_output(self.folder, self.folder.with_name("cluster-retired-" + suffix))
            self.clone = False
            self.start()
            return self.status()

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
        execution = self.startup.status() if self.startup else {}
        reason = ("clone_suspected" if self.clone else None) or execution.get("reason") or self.failure or state.get("reason")
        return {"enabled": True, "role": "unconfigured", **public, "execution_state": self.execution_state(),
                "binding_confirmation_pending": self.awaiting_session, "state_dir": str(self.folder),
                "cache_dir": str(self.cache.root) if self.cache else None,
                "resources": self.store.resources.status() if getattr(self.store, "resources", None) else None,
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
                    **self.agent.binding_fields(), network_id=network["network_id"], generation=network["generation"],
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
        if name == "execution":
            return self.execution_status()
        if name in {"clone/rejoin", "clone/confirm-original"} and not body:
            with self.identity_lock:
                return self._resolve_clone(name)
        if name == "previous-workers/terminate" and self.startup:
            return self.startup.terminate(body)
        if self.clone:
            raise ClusterError("clone_suspected", 409)
        if self.awaiting_session:
            raise ClusterError("session_conflict", 409)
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
            from . import submitter
            state = self.agent.store.read()
            if state["state"] == "active" and "submit" not in state["permissions"]:
                raise ClusterError("permission_denied", 403)
            return submitter.submit(self, body)
        if name == "list_jobs":
            query = body["query"]
            return self.agent.relay("/v1/jobs" + ("?" + query if query else ""))
        if re.fullmatch(r"jobs/[0-9a-f]{32}(/cancel|/retry)?", name):
            return self.agent.relay("/v1/" + name, {"protocol_version": 1, **body} if name.count("/") == 2 else None)
        if re.fullmatch(r"submissions/[0-9a-f]{32}/resend", name) and not body:
            from . import submitter
            return submitter.resend(self, name.split("/")[1])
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
                        "invite_revoke", "enrollments", "nodes", "clear_session_warning"}:
            raise ClusterError("not_found", 404)
        if self.coordinator is None:
            raise ClusterError("permission_denied", 403)
        return self.coordinator.admin("pending" if name == "enrollments" else name, body)
