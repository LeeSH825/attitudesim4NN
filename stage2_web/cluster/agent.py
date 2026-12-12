"""에이전트 신원, CSR 가입과 갱신, 서명된 보안 원장 증인의 영속 상태."""

from contextlib import contextmanager, nullcontext
import hashlib
import hmac
import os
import json
from pathlib import Path
import re
import threading
import time
import uuid

from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization

from . import db, ledger, pki, transport
from .errors import ClusterError
from . import operations, recovery, result_schema
from .execution import SCHEMA as EXECUTION_SCHEMA, check_control_scope
from .inventory import MIGRATION as INVENTORY_MIGRATION
from .cache import CACHE_SCHEMA
from .imports import SCHEMA as IMPORT_SCHEMA
from .home_copy import SCHEMA as HOME_COPY_SCHEMA
from .transfer import TRANSFER_SCHEMA
from .keys import ensure_key_dir, read_secret, write_secret


AGENT_MIGRATIONS = ("""
CREATE TABLE agent_state(id INTEGER PRIMARY KEY CHECK(id=1), document TEXT NOT NULL);
""", INVENTORY_MIGRATION, CACHE_SCHEMA + TRANSFER_SCHEMA, EXECUTION_SCHEMA,
    operations.AGENT_SCHEMA + result_schema.AGENT_SCHEMA + recovery.AGENT_SCHEMA, IMPORT_SCHEMA, HOME_COPY_SCHEMA)
INITIAL = {"role": "unconfigured", "state": "unconfigured", "permissions": []}


class AgentStore:
    def __init__(self, path):
        self.path = path
        db.migrate(path, AGENT_MIGRATIONS)
        with db.transaction(path) as conn:
            conn.execute("INSERT OR IGNORE INTO agent_state VALUES(1,?)", (json.dumps(INITIAL),))

    @staticmethod
    def _read(conn):
        return json.loads(conn.execute("SELECT document FROM agent_state WHERE id=1").fetchone()[0])

    @staticmethod
    def _save(conn, state):
        conn.execute("UPDATE agent_state SET document=? WHERE id=1",
                     (json.dumps(state, ensure_ascii=False, allow_nan=False),))

    def read(self):
        with db.transaction(self.path, write=False) as conn:
            return self._read(conn)

    def update(self, **fields):
        with db.transaction(self.path) as conn:
            state = self._read(conn)
            state.update(fields)
            self._save(conn, state)
            return state

    def accept_witness(self, witness, *, revocation=False):
        """Verify the pinned CA signature and durably retain only a higher sequence."""
        scope = self.read()
        new = witness.get("head") if isinstance(witness, dict) else None
        old = scope.get("witness", {}).get("head")
        if (isinstance(new, dict) and old is not None and new.get("seq") == old["seq"]
                and new.get("chain_sha256") == old["chain_sha256"]
                and set(witness) == {"head", "signature"}
                and ledger.verify_head(new, witness["signature"], scope["ca_certificate"],
                                       scope["network_id"], scope["generation"])):
            return
        with db.transaction(self.path) as conn:
            state = self._read(conn)
            valid = (isinstance(witness, dict) and set(witness) == {"head", "signature"}
                     and ledger.verify_head(witness["head"], witness["signature"], state["ca_certificate"],
                                            state["network_id"], state["generation"]))
            if valid:
                new = witness["head"]
                old = state.get("witness", {}).get("head")
                if old is None or new["seq"] > old["seq"]:
                    state.update(witness=witness, witness_warning=None)
                elif new["seq"] < old["seq"]:
                    state["witness_warning"] = "ledger_regressed"
                elif new["chain_sha256"] != old["chain_sha256"]:
                    state["witness_warning"] = "witness_conflict"
                else:
                    return
            elif revocation:
                state["witness_warning"] = "invalid_witness"
            else:
                state["reason"] = "invalid_witness"
            self._save(conn, state)
        if not valid and not revocation:
            raise ClusterError("invalid_witness")


class Agent:
    """Drive all node communication (including the coordinator's own node) over TLS."""

    def __init__(self, folder, key_dir, capabilities):
        self.folder = Path(folder)
        self.keys = Path(key_dir)
        self.store = AgentStore(self.folder / "agent.sqlite3")
        self.capabilities = capabilities
        self.execution = None
        self.session_id = uuid.uuid4().hex
        self.binding = None
        self.inventory = None
        self.provider = None
        self.verify_channel = transport.VerifyConnection()
        self.verify_lock = threading.RLock()
        self.active_views = 0
        self.next_recovery_probe = 0.0
        self.control_epoch = 0
        self.confirmed_execution = None
        self.lock = threading.RLock()

    @contextmanager
    def receiving_view(self):
        with self.lock:
            self.active_views += 1
        try:
            yield
        finally:
            with self.lock:
                self.active_views -= 1

    def key_path(self, name):
        if not isinstance(name, str) or not re.fullmatch(r"(?:node|ca|server)-[0-9a-f]{32}\.pem", name):
            raise ClusterError("invalid_identity", 500)
        return self.keys / name

    def create_key(self, prefix):
        ensure_key_dir(self.keys)
        key = pki.new_key()
        name = f"{prefix}-{uuid.uuid4().hex}.pem"
        write_secret(self.key_path(name), pki.private_pem(key))
        return key, name

    def load_key(self, name):
        return serialization.load_pem_private_key(read_secret(self.key_path(name)), password=None)

    def cert_path(self, key_name, pem):
        """The public certificate is recoverable from the committed agent/coordinator DB."""
        name = self.key_path(key_name).name
        target = self.folder / (name + ".crt")
        content = pem.encode("ascii")
        if not target.exists() or target.read_bytes() != content:
            staged = target.with_suffix(".new")
            staged.write_bytes(content)
            staged.replace(target)
        return target

    def join(self, body, *, rejoin=False):
        with self.lock:
            old = self.store.read()
            if rejoin and (old["role"] != "agent" or not old.get("node_id")):
                raise ClusterError("invalid_request", 409)
            if not rejoin and old["role"] != "unconfigured":
                raise ClusterError("already_configured", 409)
            if set(body) != {"endpoint", "ca_fingerprint", "label", "invite_code"}:
                raise ClusterError("invalid_request")
            endpoint = body.get("endpoint")
            transport.parse_endpoint(endpoint)
            expected = body.get("ca_fingerprint")
            label, code = body.get("label"), body.get("invite_code")
            if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
                raise ClusterError("invalid_request")
            if not isinstance(label, str) or not 1 <= len(label.strip()) <= 128 or not isinstance(code, str):
                raise ClusterError("invalid_request")
            ca = transport.request(endpoint, "/v1/ca").get("ca_certificate")
            try:
                received = pki.cert_fingerprint(ca)
            except (TypeError, ValueError, AttributeError):
                raise ClusterError("invalid_response", 502) from None
            if not hmac.compare_digest(expected.lower(), received):
                raise ClusterError("ca_fingerprint_mismatch", 403, ca_fingerprint=received)
            key, name = self.create_key("node")
            try:
                csr = pki.make_csr(key, label)
                result = transport.request(endpoint, "/v1/enroll", {
                    "invite_code": code, "csr": csr, "label": label,
                    **({"previous_node_id": old["node_id"]} if rejoin else {}),
                    "protocol_version": 1, "app_version": self.capabilities()["app_version"],
                }, ca_certificate=ca)
                changes = {}
                if rejoin:
                    history = list(old.get("witness_history", []))
                    if old.get("witness"):
                        history.append(old["witness"])
                    changes = dict(rejoining=True, witness_history=history, witness={}, witness_warning=None, certificate=None,
                                   permissions=[], next_key_name=None, next_certificate=None, next_csr=None)
                state = self.store.update(**changes, role="agent", state="pending", label=label, endpoint=endpoint,
                                          accepts_capabilities=[],
                                          key_name=name, ca_certificate=ca, ca_fingerprint=received,
                                          enrollment_id=result["enrollment_id"], public_key_sha256=
                                          pki.public_key_fingerprint(key.public_key()), reason=None)
            except Exception:
                self.key_path(name).unlink(missing_ok=True)
                raise
            return {field: state[field] for field in ("state", "enrollment_id", "public_key_sha256")}

    def validate_identity(self, result, ca, key_name):
        try:
            cert = x509.load_pem_x509_certificate(result["certificate"].encode("ascii"))
            issuer = x509.load_pem_x509_certificate(ca.encode("ascii"))
            cert.verify_directly_issued_by(issuer)
            public_key = self.load_key(key_name).public_key()
            san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
            if (pki.public_key_fingerprint(cert.public_key()) != pki.public_key_fingerprint(public_key)
                    or san.get_values_for_type(x509.UniformResourceIdentifier)
                    != ["urn:orbit-studio:node:" + result["node_id"]]):
                raise ValueError
        except (KeyError, TypeError, ValueError, InvalidSignature, x509.ExtensionNotFound):
            raise ClusterError("certificate_mismatch", 403) from None

    def _poll_enrollment(self, state):
        endpoint, ca = state["endpoint"], state["ca_certificate"]
        body = {"enrollment_id": state["enrollment_id"]}
        try:
            result = transport.request(endpoint, "/v1/enroll/status", body, ca_certificate=ca)
        except ClusterError as err:
            if err.reason == "enrollment_rejected":
                rejected = self.store.update(role="agent" if state.get("rejoining") else "unconfigured",
                                             state="rejected", key_name=None,
                                             retired_key=state["key_name"])
                self._remove_old_key(rejected)
            raise
        if result.get("state") == "pending":
            return
        if result.get("state") != "approved" or not isinstance(result.get("challenge"), str):
            raise ClusterError("invalid_response", 502)
        key = self.load_key(state["key_name"])
        result = transport.request(endpoint, "/v1/enroll/certificate", {
            **body, "challenge": result["challenge"],
            "signature": pki.sign_challenge(key, state["enrollment_id"], result["challenge"]),
        }, ca_certificate=ca)
        self.validate_identity(result, ca, state["key_name"])
        if result["ca_certificate"] != ca:
            raise ClusterError("certificate_mismatch", 403)
        with db.transaction(self.store.path) as conn:
            current = self.store._read(conn)
            if state.get("node_id") and state["node_id"] != result["node_id"]:
                # Approval as a new node leaves old evidence visible locally
                # without presenting it as the new issuer's or executor's work.
                current["retired_attempts"] = [r[0] for r in conn.execute("SELECT attempt_id FROM execution_inbox")]
                current["retired_submissions"] = [r[0] for r in conn.execute("SELECT request_id FROM submissions")]
                conn.execute("UPDATE execution_inbox SET state='stale' WHERE state NOT IN ('succeeded','failed','cancelled')")
            elif state.get("generation") is not None:
                conn.execute("UPDATE execution_outbox SET sent=0")
            current.update(node_id=result["node_id"], network_id=result["network_id"],
                           generation=result["generation"], certificate=result["certificate"],
                           state="active", reason=None, rejoining=False, **self.binding_fields())
            self.store._save(conn, current)

    def key_directory_digest(self):
        return hashlib.sha256(os.path.normcase(str(self.keys.resolve())).encode()).hexdigest()

    def binding_fields(self):
        if not self.binding:
            return {}
        return {"installation_binding": self.binding(), "key_directory_sha256": self.key_directory_digest()}

    def _credentials(self, state, path, use_next):
        name = state["next_key_name" if use_next else "key_name"]
        pem = state["next_certificate" if use_next else "certificate"]
        options = dict(ca_certificate=state["ca_certificate"], certificate=self.cert_path(name, pem),
                       key=self.key_path(name))
        if path == "/v1/transfers/verify":
            options.update(verify_channel=self.verify_channel, certificate_pem=pem)
        return options

    def execution_scope(self, state):
        if state["state"] == "active" and "execute" in state["permissions"]:
            return (state["network_id"], state["generation"], state["node_id"], self.control_epoch)
        return None

    @staticmethod
    def _identity(state):
        return (state.get("network_id"), state.get("generation"), state.get("node_id"), state["state"],
                state.get("ca_fingerprint"), state.get("next_certificate") or state.get("certificate"))

    def _check_reply_identity(self, state):
        current = self.store.read()
        check_control_scope(state=current)
        if self._identity(current) != self._identity(state):
            raise ClusterError("coordinator_reconnecting", 503)

    def _request(self, state, path, body=None, *, use_next=False, prepared=None):
        if body is not None and state.get("generation", 1) > 1 and (
            path in ("/v1/heartbeat", "/v1/claims") or path.endswith("/events")
        ):
            body = dict(body, generation=state["generation"])
        options = prepared or self._credentials(state, path, use_next)
        try:
            result = transport.request(state["endpoint"], path, body, **options)
        except ClusterError as err:
            with self.lock:
                if prepared is not None:
                    self._check_reply_identity(state)
                if ((err.reason == "certificate_revoked" and path != "/v1/transfers/verify")
                        or (path == "/v1/transfers/verify" and "witness" in err.details
                            and err.reason in ("provider_not_authorized", "certificate_revoked"))):
                    self.next_recovery_probe = time.monotonic() + 15
                    self.store.update(state="revoked", reason="certificate_revoked")
                    self.store.accept_witness(err.details.get("witness"), revocation=True)
                elif err.reason == "coordinator_untrusted" and state.get("reason") != err.reason:
                    self.store.update(reason=err.reason)
            raise
        if prepared is not None:
            with self.lock:
                self._check_reply_identity(state)
        return result

    def relay(self, path, body=None):
        with self.verify_lock if path == "/v1/transfers/verify" else nullcontext():
            with self.lock:
                state = self.store.read()
                check_control_scope(state=state)
                if path == "/v1/inventory" and isinstance(body, dict) and state.get("evaluation_version") != 1:
                    entries = body.get("items", body.get("events", ()))
                    if any(entry.get("item", entry).get("kind") == "evaluation" for entry in entries):
                        raise ClusterError("inventory_resync", 409)
                if not state.get("certificate"):
                    raise ClusterError("client_certificate_required", 403)
                options = self._credentials(state, path, bool(state.get("next_certificate")))
                options["connection"] = transport.client_connection(state["endpoint"], **options)
            return self._request(state, path, body, prepared=options)

    def renew(self):
        with self.lock:
            state = self.store.read()
            if not state.get("certificate") or state["state"] == "revoked":
                raise ClusterError("certificate_revoked" if state["state"] == "revoked"
                                   else "client_certificate_required", 403)
            if not state.get("next_key_name"):
                key, name = self.create_key("node")
                state = self.store.update(next_key_name=name, next_csr=pki.make_csr(key, state["label"]))
            self._heartbeat(state)
            return {"node_id": state["node_id"], "state": "active"}

    def _remove_old_key(self, state):
        name = state.get("retired_key")
        if name:
            self.key_path(name).unlink(missing_ok=True)
            self.store.update(retired_key=None)

    def _heartbeat(self, state):
        renewing = bool(state.get("next_key_name"))
        if renewing and not state.get("next_certificate"):
            try:
                result = self._request(state, "/v1/renew", {"csr": state["next_csr"]})
            except ClusterError as err:
                if err.reason == "coordinator_recovering":
                    self.control_epoch += 1
                    reply = self._request(state, "/v1/heartbeat", {"witness": state.get("witness")})
                    if reply.get("report_required"):
                        from .recovery import send_report
                        send_report(self, state)
                raise
            self.validate_identity(result, state["ca_certificate"], state["next_key_name"])
            if result["node_id"] != state["node_id"]:
                raise ClusterError("certificate_mismatch", 403)
            state = self.store.update(next_certificate=result["certificate"])
        report = operations.heartbeat(self, state) if state.get("operations_version") == 1 else None
        capabilities = self.capabilities()
        if "training" in capabilities and "training" not in state.get("accepts_capabilities", []):
            capabilities = dict(capabilities)
            del capabilities["training"]
        cursor_version = self.inventory.cursor_version() if self.inventory is not None else None
        heartbeat = {
            "protocol_version": 1, "app_version": capabilities["app_version"],
            **({"operations": report} if report else {}),
            "capabilities": capabilities, "witness": state.get("witness") or None,
            "session_id": self.session_id,
            **({"attempts": self.execution.active()} if self.execution else {}),
            **({"provider": self.provider.advertised()} if self.provider is not None else {}),
        }
        try:
            result = self._request(state, "/v1/heartbeat", heartbeat, use_next=renewing)
        except ClusterError as err:
            if (err.reason, err.status) != ("invalid_request", 400) or "training" not in capabilities:
                raise
            # A coordinator may have been restored to an older version since the last heartbeat.
            legacy = {key: value for key, value in capabilities.items() if key != "training"}
            result = self._request(state, "/v1/heartbeat", dict(heartbeat, capabilities=legacy), use_next=renewing)
            if "training" in (result.get("accepts_capabilities") or ()):
                raise
        if result.get("state") in ("recovering", "reconciling"):
            self.control_epoch += 1
            if result["report_required"]:
                from .recovery import send_report
                send_report(self, state, use_next=renewing)
            raise ClusterError("coordinator_recovering" if result["state"] == "recovering" else "unreconciled", 503)
        if result.get("state") == "generation_changed":
            witness = result.get("witness", {})
            head = witness.get("head", {})
            generation = head.get("generation")
            previous_seq = (state.get("witness") or {}).get("head", {}).get("seq", 0)
            if (not isinstance(generation, int) or generation <= state["generation"]
                    or not ledger.verify_head(head, witness.get("signature"), state["ca_certificate"],
                                              state["network_id"], generation)
                    or head["seq"] <= previous_seq):
                raise ClusterError("invalid_witness")
            history = list(state.get("witness_history", []))
            if state.get("witness"):
                history.append(state["witness"])
            with db.transaction(self.store.path) as conn:
                current = self.store._read(conn)
                current.update(witness_history=history, witness=witness, generation=generation)
                self.store._save(conn, current)
                conn.execute("UPDATE execution_outbox SET sent=0")
            raise ClusterError("unreconciled", 503)
        self.store.accept_witness(result.get("witness"))
        fields = {"state": "active", "permissions": result["permissions"], "reason": None}
        accepted = result.get("accepts_capabilities")
        fields["accepts_capabilities"] = accepted if isinstance(accepted, list) else []
        fields.update(operations_version=result.get("operations_version"), admin_drain=result.get("admin_drain",False),
                      coordinator_schema=result.get("coordinator_schema"), tls_expires_at=result.get("tls_expires_at"))
        version = result.get("evaluation_version")
        fields["evaluation_version"] = version if type(version) is int else None
        if report and report["pins"]:
            fields["input_check_cursor"] = report["pins"][-1]
            operations.release_inputs(self, report["pins"], result.get("release_inputs", []))
            operations.repin_for_retry(self, set(report["pins"]).intersection(result.get("repin_inputs", [])))
        if renewing:
            new_fp = pki.public_key_fingerprint(pki.load_cert(state["next_certificate"]).public_key())
            fields.update(key_name=state["next_key_name"], certificate=state["next_certificate"],
                          public_key_sha256=new_fp,
                          next_key_name=None, next_certificate=None, next_csr=None,
                          retired_key=state["key_name"])
        # Reading the committed document is enough for an unchanged heartbeat. Changes
        # still merge into the latest document under the normal write transaction.
        current = self.store.read()
        if any(key not in current or current[key] != value for key, value in fields.items()):
            current = self.store.update(**fields)
        self._remove_old_key(current)
        if self.inventory is not None:
            if current.get("evaluation_version") != state.get("evaluation_version"):
                self.inventory.evaluation_version_changed()
            self.inventory.observe_cursor(result.get("inventory_cursor"), fields["permissions"], cursor_version)
        self.confirmed_execution = self.execution_scope(current)
        return result.get("attempts", [])

    def tick(self):
        with self.lock:
            self.confirmed_execution = None
            state = self.store.read()
            self._remove_old_key(state)
            if state["state"] == "pending":
                self._poll_enrollment(state)
                state = self.store.read()
            if state["state"] == "revoked" and state.get("certificate"):
                # A CA-signed revocation witness remains evidence after an older database is restored.
                if time.monotonic() < self.next_recovery_probe:
                    return []
                self.next_recovery_probe = time.monotonic() + 15
                try:
                    result = self._request(state, "/v1/heartbeat", {"witness": state.get("witness") or None})
                except ClusterError as err:
                    if err.reason != "certificate_revoked":
                        raise
                    return []
                if result.get("state") == "recovering" and result.get("report_required"):
                    from .recovery import send_report
                    send_report(self, state)
                return []
            if state["state"] == "active":
                return self._heartbeat(state)
            return []
