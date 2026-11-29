"""에이전트 신원, CSR 가입과 갱신, 서명된 보안 원장 증인의 영속 상태."""

import hashlib
import hmac
import os
import json
from pathlib import Path
import re
import threading
import uuid

from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization

from . import db, ledger, pki, transport
from .errors import ClusterError
from .execution import SCHEMA as EXECUTION_SCHEMA
from .inventory import MIGRATION as INVENTORY_MIGRATION
from .cache import CACHE_SCHEMA
from .transfer import TRANSFER_SCHEMA
from .keys import ensure_key_dir, read_secret, write_secret


AGENT_MIGRATIONS = ("""
CREATE TABLE agent_state(id INTEGER PRIMARY KEY CHECK(id=1), document TEXT NOT NULL);
""", INVENTORY_MIGRATION, CACHE_SCHEMA + TRANSFER_SCHEMA, EXECUTION_SCHEMA)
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
        self.lock = threading.RLock()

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

    def join(self, body):
        with self.lock:
            if self.store.read()["role"] != "unconfigured":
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
                    "protocol_version": 1, "app_version": self.capabilities()["app_version"],
                }, ca_certificate=ca)
                state = self.store.update(role="agent", state="pending", label=label, endpoint=endpoint,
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
                rejected = self.store.update(role="unconfigured", state="rejected", key_name=None,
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
        self.store.update(node_id=result["node_id"], network_id=result["network_id"],
                          generation=result["generation"], certificate=result["certificate"],
                          state="active", reason=None, **self.binding_fields())

    def key_directory_digest(self):
        return hashlib.sha256(os.path.normcase(str(self.keys.resolve())).encode()).hexdigest()

    def binding_fields(self):
        if not self.binding:
            return {}
        return {"installation_binding": self.binding(), "key_directory_sha256": self.key_directory_digest()}

    def _request(self, state, path, body=None, *, use_next=False):
        name = state["next_key_name" if use_next else "key_name"]
        pem = state["next_certificate" if use_next else "certificate"]
        try:
            return transport.request(state["endpoint"], path, body, ca_certificate=state["ca_certificate"],
                                     certificate=self.cert_path(name, pem), key=self.key_path(name),
                                     **({"verify_channel": self.verify_channel, "certificate_pem": pem}
                                        if path == "/v1/transfers/verify" else {}))
        except ClusterError as err:
            if ((err.reason == "certificate_revoked" and path != "/v1/transfers/verify")
                    or (path == "/v1/transfers/verify" and "witness" in err.details
                        and err.reason in ("provider_not_authorized", "certificate_revoked"))):
                self.store.update(state="revoked", reason="certificate_revoked")
                self.store.accept_witness(err.details.get("witness"), revocation=True)
            elif err.reason == "coordinator_untrusted" and state.get("reason") != err.reason:
                self.store.update(reason=err.reason)
            raise

    def relay(self, path, body=None):
        with self.lock:
            state = self.store.read()
            if not state.get("certificate"):
                raise ClusterError("client_certificate_required", 403)
            return self._request(state, path, body, use_next=bool(state.get("next_certificate")))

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
            result = self._request(state, "/v1/renew", {"csr": state["next_csr"]})
            self.validate_identity(result, state["ca_certificate"], state["next_key_name"])
            if result["node_id"] != state["node_id"]:
                raise ClusterError("certificate_mismatch", 403)
            state = self.store.update(next_certificate=result["certificate"])
        capabilities = self.capabilities()
        result = self._request(state, "/v1/heartbeat", {
            "protocol_version": 1, "app_version": capabilities["app_version"],
            "capabilities": capabilities, "witness": state.get("witness"),
            "session_id": self.session_id,
            **({"attempts": self.execution.active()} if self.execution else {}),
            **({"provider": self.provider.advertised()} if self.provider is not None else {}),
        }, use_next=renewing)
        self.store.accept_witness(result.get("witness"))
        fields = {"state": "active", "permissions": result["permissions"], "reason": None}
        if renewing:
            new_fp = pki.public_key_fingerprint(pki.load_cert(state["next_certificate"]).public_key())
            fields.update(key_name=state["next_key_name"], certificate=state["next_certificate"],
                          public_key_sha256=new_fp,
                          next_key_name=None, next_certificate=None, next_csr=None,
                          retired_key=state["key_name"])
        self._remove_old_key(self.store.update(**fields))
        if self.inventory is not None:
            self.inventory.observe_cursor(result.get("inventory_cursor"), fields["permissions"])
        return result.get("attempts", [])

    def tick(self):
        with self.lock:
            state = self.store.read()
            self._remove_old_key(state)
            if state["state"] == "pending":
                self._poll_enrollment(state)
                state = self.store.read()
            if state["state"] == "active":
                return self._heartbeat(state)
            return []
