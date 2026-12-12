"""로컬 웹이 소유하는 분산 노드의 생성·참가 및 TLS 리스너/heartbeat 생명주기."""

from collections import deque
from contextlib import ExitStack, nullcontext
from pathlib import Path
import re
from uuid import uuid4
import threading
import time

from . import capabilities, db, operations, pki, transport
from .inventory import Inventory
from .membership import in_network
from .agent import Agent
from .cache import VerifiedCache
from .coordinator import Coordinator
from .errors import ClusterError
from .execution import ControlScopeChanged, Execution, control_round
from .keys import PrivateAccessError
from .provider import Provider
from .transfer import TransferManager


class Runtime:
    def __init__(self, config, store, training, clock=time.time):
        self.config = config
        self.folder = Path(store.folder) / "cluster"
        self.keys = Path(config.key_dir) if config.key_dir is not None else None
        self._member = False
        self._started = False
        self.collect = lambda: capabilities.collect(store, training, start=self.in_network())
        self.clock = clock
        self.store = store
        store.cluster_runtime = self
        self.training = training
        self.inventory = None
        self.cache = None
        self.transfers = None
        self.provider = None
        self.coordinator = None
        self.listener = None
        self.agent = None
        self.thread = None
        self.control_thread = None
        self.copy_thread = None
        self.control_ready = threading.Condition()
        self.control_rounds = deque()
        self.stop = threading.Event()
        self.wake = threading.Event()
        self.lock = threading.RLock()
        self.identity_lock = threading.Lock()
        self.failure = None
        self.service_error = None
        self.key_diagnostic = None
        self.reconnecting_listener = False
        self.execution = None
        self.clone = False
        self.awaiting_session = False
        self.startup = getattr(store, "startup", None)

    def _reason(self, err, fallback):
        if isinstance(err, PrivateAccessError):
            self.key_diagnostic = str(err)
            return "insecure_key_permissions"
        return err.reason if isinstance(err, ClusterError) else fallback

    def in_network(self):
        return self._member

    def require_network(self):
        if not self.in_network():
            raise ClusterError("network_required", 409)

    def start(self):
        if self._started:
            return
        self._started = True
        self._member = in_network(self.store.folder)
        if self.keys is None:
            return
        try:
            agent_db = self.folder / "agent.sqlite3"
            coordinator_db = self.folder / "coordinator.sqlite3"
            if coordinator_db.exists() and not agent_db.is_file():
                raise ClusterError("cluster_state_incomplete", 503)
            self.agent = Agent(self.folder, self.keys, self.collect)
            from .ownership import installation_binding
            self.agent.binding = lambda: installation_binding(self.store.folder)
            state = self.agent.store.read()
            if state.get("retiring_identity"):
                # An identity archive stopped midway, also before this PC had a binding. Finish it first.
                self.clone = True
                return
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
            if self.in_network():
                self._start_background()
        except Exception as err:
            self.failure = self._reason(err, "cluster_unavailable")

    def _start_background(self):
        if not self._started or self.thread is not None:
            return
        try:
            self._start_workers()
        except Exception as err:
            # Membership is durable. The heartbeat retries the same installation.
            self.service_error = self._reason(err, "cluster_unavailable")
        self.thread = threading.Thread(target=self._run, name="cluster-heartbeat", daemon=True)
        self.thread.start()

    def _start_workers(self):
        if self.execution:
            if not self.awaiting_session:
                self._start_services()
            if self.control_thread is None:
                self.control_rounds.clear()
                thread = threading.Thread(target=self._run_control, name="cluster-claims", daemon=True)
                thread.start()
                self.control_thread = thread
        self.service_error = None

    def _start_services(self):
        if self.inventory is not None:
            return
        # Register cleanup before each start so a later failure can be retried
        # without retaining a partial scanner, resolver, listener or worker pool.
        with ExitStack() as cleanup:
            inventory = Inventory(self.agent, self.store, self.training, clock=self.clock)
            cleanup.callback(inventory.close)
            inventory.start()
            self.store.inventory_hook = inventory.enqueue
            cleanup.callback(setattr, self.store, "inventory_hook", None)
            self.store.inventory_many_hook = inventory.withdraw_many
            cleanup.callback(setattr, self.store, "inventory_many_hook", None)
            self.store.inventory = inventory
            cleanup.callback(setattr, self.store, "inventory", None)
            cache = VerifiedCache(self.store, self.agent, inventory, self.keys)
            cleanup.callback(cache.close)
            cache.start()
            self.training.restore_inputs(cache, self.execution.rows(active_only=True))
            self.store.asset_resolver = cache
            cleanup.callback(setattr, self.store, "asset_resolver", None)
            transfers = TransferManager(self.agent, cache, self.config.heartbeat_s)
            cleanup.callback(transfers.close)
            transfers.start()
            provider = Provider(self.agent, inventory, clock=self.clock)
            cleanup.callback(provider.close)
            provider.tick()
            # Execution reads these references as soon as its thread runs.
            self.inventory, self.cache, self.transfers, self.provider = inventory, cache, transfers, provider
            try:
                self.execution.start()
            except Exception:
                self.inventory = self.cache = self.transfers = self.provider = None
                raise
            cleanup.pop_all()

    def _confirm_session(self, replies):
        if self.execution:
            self.execution.notices(replies)
            self.execution.verify_reservations()
            self._start_services()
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
                    self.reconnecting_listener = True
                    self.failure = self._reason(err, "listener_unavailable")
                    # A busy saved port may become available after the local server starts.
                    # Never substitute a different port or an empty coordinator database.

    def _schedule_control(self, replies):
        scope = self.agent.confirmed_execution
        if scope is None:
            return
        with self.control_ready:
            cycle = (scope, replies or [])
            # Consecutive identical notices require a single poll. Keep changed
            # cancellation, stale and reconciliation notices in their original order.
            if not self.control_rounds or self.control_rounds[-1] != cycle:
                self.control_rounds.append(cycle)
            self.control_ready.notify()

    def _run_control(self):
        while not self.stop.is_set():
            with self.control_ready:
                self.control_ready.wait_for(lambda: self.control_rounds or self.stop.is_set())
                if self.stop.is_set():
                    return
                batch = list(self.control_rounds)
                self.control_rounds.clear()
            try:
                current = self.agent.execution_scope(self.agent.store.read())
                if self.execution_state() != "open" or current is None:
                    continue
                with control_round(self.agent, current):
                    for scope, replies in batch:
                        if scope == current:
                            self.execution.notices(replies)
                    if batch[-1][0] == current and not self.stop.is_set():
                        self.execution.flush()
                        self.execution.claim()
                        self.execution.flush()
            except ControlScopeChanged:
                continue
            except Exception as err:
                self._record_error(err)

    def _record_error(self, err):
        reason = self._reason(err, "cluster_unavailable")
        try:
            if self.agent.store.read().get("reason") != reason:
                self.agent.store.update(reason=reason)
        except Exception:
            self.failure = "cluster_unavailable"

    def _run(self):
        # Keep the WAL open across heartbeats; every individual transaction
        # still commits before any network operation.
        with db.connection_scope(self.agent.store.path):
            self._heartbeat_loop()

    def _heartbeat_loop(self):
        backoff = self.config.heartbeat_s
        while not self.stop.is_set():
            started = time.monotonic()
            self.wake.clear()
            try:
                if self.listener is None:
                    self._resume_listener()
                if self.failure:
                    raise ClusterError(self.failure, 503)
                if self.service_error:
                    with self.lock:
                        self._start_workers()
                if self.provider:
                    self.provider.tick()
                if self.cache:
                    self.cache.trim()
                replies = self.agent.tick()
                self.reconnecting_listener = False
                if self.awaiting_session:
                    with self.lock:
                        if not self.stop.is_set() and self.agent.store.read()["state"] == "active":
                            self._confirm_session(replies)
                if self.execution and self.execution_state() == "open":
                    self._schedule_control(replies)
                if self.transfers and not self.clone and not self.awaiting_session:
                    from . import home_copy
                    home_copy.schedule(self)
                backoff = self.config.heartbeat_s
                delay = max(0, started + backoff - time.monotonic())
            except Exception as err:
                if isinstance(err, ClusterError) and err.reason == "enrollment_rejected":
                    # A fresh join can race this notification. Read the latest committed role.
                    with self.lock:
                        self._member = in_network(self.store.folder)
                self._record_error(err)
                backoff = max(self.config.heartbeat_s, min(60, backoff * 2))
                delay = backoff
            if not self.stop.is_set():
                self.wake.wait(min(delay, threading.TIMEOUT_MAX))

    def close(self):
        self.stop.set()
        self.wake.set()
        with self.control_ready:
            self.control_ready.notify_all()
        if self.thread is not None:
            self.thread.join()
        if self.control_thread is not None:
            self.control_thread.join()
        if self.copy_thread is not None:
            self.copy_thread.join()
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
            self.store.inventory_many_hook = None
            self.store.inventory = None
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
        if not self.clone and self.training is not None and self.execution is None and (
            self.keys is not None or self.in_network()
        ):
            raise ClusterError("cluster_state_incomplete", 503)
        if self.execution:
            return self.execution.classify()
        return {}

    def reconcile(self):
        if self.execution and not self.clone and not self.awaiting_session:
            self.execution.reconcile()

    def _stop_services(self):
        # Join outside the listener lock. No old session may race the identity archive.
        self.close()
        self.thread = self.control_thread = self.execution = None
        self.provider = self.transfers = self.cache = self.inventory = None
        self.coordinator = None
        self.failure = self.service_error = None
        self.reconnecting_listener = False
        self.awaiting_session = False
        self.stop.clear()

    def _leave(self, body):
        """Take this PC out of its network and start again as a PC in no network.

        Its identity and cluster state are archived as for a copied state folder
        (runtime/cluster-retired-<id> and cluster-keys/retired-<id>); nothing is deleted.
        """
        if (set(body) not in ({"confirm"}, {"confirm", "discard"}) or body["confirm"] is not True
                or body.get("discard", True) is not True):
            raise ClusterError("invalid_request")
        from . import imports
        with self.lock:
            state = self.agent.store.read()
            if state["role"] == "unconfigured":
                raise ClusterError("network_unconfigured", 409)
            # A revoked or rejected PC can no longer report; its leftovers need not finish.
            finishing = state["state"] not in ("revoked", "rejected")

            def blocked():
                if not finishing:
                    return None
                found = operations.leave_blockers(self.agent)
                if found["running"]:
                    return "leave_running"
                # Unreported results and transfers can wait forever for a coordinator that is gone.
                return "leave_busy" if found["pending"] and not body.get("discard") else None

            if reason := blocked():
                raise ClusterError(reason, 409)
            self.stop.set()
            self.wake.set()
        self._stop_services()
        with self.lock:
            try:
                if reason := blocked():
                    # Work arrived while the services stopped. Keep this network.
                    raise ClusterError(reason, 409)
                # Imported collections read their members from the cluster cache, which is archived.
                for row in imports.listing(self)["imports"]:
                    if row["kind"] == "collection":
                        imports.remove(self, {"asset_id": row["asset_id"]})
            except BaseException:
                self._started = False
                self.start()
                raise
            self.clone = True
        return self._resolve_clone("clone/rejoin", owned=True)

    def _resolve_clone(self, name, *, owned=False):
        """owned=True: this installation alone holds the keys, so they are moved, not copied."""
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
            self._stop_services()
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
                    self.agent.store.update(retiring_identity=suffix, **({"retiring_owned": True} if owned else {}))
                if not re.fullmatch("[0-9a-f]{32}", suffix):
                    raise ClusterError("cluster_state_incomplete", 503)
                # A leave that stopped midway is finished by clone/rejoin and still moves its own keys.
                owned = owned or state.get("retiring_owned") is True
                archived = ensure_key_dir(self.keys / ("retired-" + suffix))
                shared_keys = not owned and (
                    state.get("installation_binding", {}).get("machine_guid_sha256") ==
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
            self._started = False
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
            "enrollment_id", "witness_warning", "evaluation_version",
        ) if key in state}
        if state.get("role") != "coordinator":
            public.pop("endpoint", None)
        execution = self.startup.status() if self.startup else {}
        clone = "rejoin_in_progress" if state.get("retiring_identity") else "clone_suspected"
        reason = (clone if self.clone else None) or execution.get("reason") or self.failure or self.service_error or state.get("reason")
        if not reason and self.reconnecting_listener:
            reason = "coordinator_reconnecting"
        return {"enabled": True, "role": "unconfigured", **public, "execution_state": self.execution_state(),
                "network": self.in_network(), "protection_warning": execution.get("protection_warning"),
                "binding_confirmation_pending": self.awaiting_session, "state_dir": str(self.folder),
                "cache_dir": str(self.cache.root) if self.cache else None,
                "deployment": operations.local_status(self, state),
                **({"backups_dir": str(self.folder / "backups")} if self.coordinator else {}),
                "resources": self.store.resources.status() if getattr(self.store, "resources", None) else None,
                "provider": self.provider.status() if self.provider else None,
                "key_dir": str(self.keys) if self.keys is not None else None, "reason": reason,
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
                self._member = True
            except Exception:
                for key_name in created:
                    self.agent.key_path(key_name).unlink(missing_ok=True)
                raise
            self._start_coordinator(state, listener)
        except Exception as err:
            listener.close()
            self.failure = self._reason(err, "listener_unavailable")
            if self.in_network():
                self.reconnecting_listener = True
                self._start_background()
            raise

    def _start_coordinator(self, state, listener=None):
        owned = listener is None
        if owned:
            listener = transport.Listener(state["bind_host"], state["port"])
        try:
            path = self.folder / "coordinator.sqlite3"
            from .recovery import sync_identity
            state = sync_identity(self.agent, path, state)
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
            if (state["network_id"], state["ca_fingerprint"]) != (
                network["network_id"], network["ca_fingerprint"]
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
        if name not in {"network", "join", "rejoin", "execution", "previous-workers/terminate"}:
            self.require_network()
        if self.agent is None and name != "execution":
            raise ClusterError("cluster_unavailable", 503)
        if self.coordinator and name not in {"nodes", "enrollments", "revoke", "recovery", "recovery/resume",
                                           "recovery/reset", "backups", "leave"}:
            from . import db, recovery
            with db.transaction(self.coordinator.path, write=False) as conn:
                if recovery.is_recovering(conn):
                    raise ClusterError("coordinator_recovering", 503)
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
        if name == "leave":
            with self.identity_lock:
                return self._leave(body)
        if name == "drain":
            return operations.drain(self, body)
        if name == "renew-tls":
            return operations.renew_tls(self, body)
        if re.fullmatch(r"placement/trajectory/[0-9a-f]{32}", name) and self.inventory:
            from .artifact_scanners import trajectory_item
            try:
                asset = trajectory_item(self.inventory, name.rsplit("/", 1)[1])["asset"]
            except (ValueError, OSError):
                raise ClusterError("unknown_asset",404) from None
            return {k: asset[k] for k in ("asset_id","bytes","kind","dependencies")}
        if name in {"recovery", "backups", "backup", "recovery/resume", "recovery/reset", "recovery/resolve"}:
            from .recovery import local_action
            return local_action(self, name, body)
        if name in {"network", "join", "rejoin"}:
            # Serialize first enrollment with the last protection check before queues open.
            with self.lock:
                with self.startup.lock if self.startup else nullcontext():
                    if self.startup:
                        self.startup.require_protection()
                    if name == "network":
                        self._network(body)
                    else:
                        result = self.agent.join(body, rejoin=True) if name == "rejoin" else self.agent.join(body)
                        self._member = True
                self.failure = None
                self._start_background()
                self.wake.set()
                return self.status() if name == "network" else result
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
            if name == "cache/settings" and set(body) in ({"auto_cleanup"}, {"auto_cleanup","cache_max_bytes"}):
                if type(body["auto_cleanup"]) is not bool:
                    raise ClusterError("invalid_request")
                result = self.cache.settings(body.get("cache_max_bytes", self.agent.store.read().get("cache_max_bytes")), body["auto_cleanup"])
                self.transfers.wake()
                return result
            key = "asset_id" if name == "cache/remove" else "cache_max_bytes"
            if set(body) != {key}:
                raise ClusterError("invalid_request")
            if name == "cache/remove":
                result = self.cache.remove(body[key])
            else:
                result = self.cache.settings(body[key])
            self.transfers.wake()
            return result
        if name == "test_arrays" and self.transfers:
            from ..test_arrays import fetch_arrays
            return fetch_arrays(self, body)
        if name in {"import", "import/remove", "imports"} and self.transfers:
            from . import imports
            if name == "import/remove":
                return imports.remove(self, body)
            return imports.bring(self, body) if name == "import" else imports.listing(self)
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
        if re.fullmatch(r"jobs/[0-9a-f]{32}/home-copy", name):
            if body or self.transfers is None:
                raise ClusterError("invalid_request")
            from . import home_copy
            return home_copy.start(self, name.split("/")[1])
        if re.fullmatch(r"jobs/[0-9a-f]{32}(/cancel|/retry)?", name):
            if name.endswith("/cancel"):
                from .recovery import cancel
                return cancel(self, name.split("/")[1], body)
            if name.endswith("/retry"):
                with self.agent.lock:
                    operations.repin_for_retry(self.agent, [name.split("/")[1]])
                    return self.agent.relay("/v1/" + name, {"protocol_version": 1, **body})
            from . import home_copy
            return home_copy.annotate(self, self.agent.relay("/v1/" + name))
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
