"""Canonical, short-lived authorizations for a single network, peer pair and asset."""
import base64
import binascii
import hashlib
import json
import re
import secrets
from uuid import UUID

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec

from . import ledger, pki
from .artifacts import SCHEMAS, is_digest
from .errors import ClusterError


FORMAT = "orbit-studio-transfer-grant/1"
PREFIX = FORMAT.encode("ascii") + b"\n"
KINDS = ("dataset", "collection", "test_windows", "trajectory", "training_result", "evaluation_result",
         "test_evaluation_result", "test_evaluation_arrays", "original_copy")
VIEW_KINDS = ("generation_result", "training_result", "training_curve", "evaluation_result",
              "test_evaluation_result", "test_evaluation_arrays")
PURPOSE_KINDS = {"input": KINDS, "view": VIEW_KINDS}
FIELDS = {"asset_id", "expires_at", "format", "generation", "grant_id", "issued_at", "kind",
          "network_id", "provider_node_id", "purpose", "recipient_node_id"}


def node_id(value):
    try:
        return isinstance(value, str) and str(UUID(value)) == value
    except ValueError:
        return False


def sign_grant(key, config, asset, provider, recipient, now, ttl, purpose="input"):
    now = int(now)
    document = {"asset_id": asset["asset_id"], "expires_at": now + ttl, "format": FORMAT,
                "generation": config["generation"], "grant_id": secrets.token_hex(16),
                "issued_at": now, "kind": asset["kind"], "network_id": config["network_id"],
                "provider_node_id": provider, "purpose": purpose, "recipient_node_id": recipient}
    data = ledger.canonical_json(document)
    signature = key.sign(PREFIX + data, ec.ECDSA(hashes.SHA256()))
    return document, base64.b64encode(signature).decode("ascii"), hashlib.sha256(data).hexdigest()


def grant_headers(grant, signature):
    return {"X-Orbit-Grant": base64.urlsafe_b64encode(ledger.canonical_json(grant)).decode("ascii"),
            "X-Orbit-Grant-Signature": signature}


def header_bytes(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,4096}={0,2}", value):
        raise ClusterError("grant_mismatch", 403)
    try:
        return base64.b64decode(value + "=" * (-len(value) % 4), altchars=b"-_", validate=True)
    except (ValueError, binascii.Error):
        raise ClusterError("grant_mismatch", 403) from None


def verify_grant(data, signature, ca_certificate):
    try:
        if not isinstance(signature, str) or len(signature) > 256 or len(data) > 3072:
            raise ValueError
        pki.load_cert(ca_certificate).public_key().verify(
            base64.b64decode(signature, validate=True), PREFIX + data, ec.ECDSA(hashes.SHA256()))
        doc = json.loads(data)
        if (not isinstance(doc, dict) or set(doc) != FIELDS or ledger.canonical_json(doc) != data
                or doc["format"] != FORMAT or doc["purpose"] not in PURPOSE_KINDS
                or not is_digest(doc["asset_id"]) or doc["kind"] not in SCHEMAS
                or not re.fullmatch("[0-9a-f]{32}", doc["grant_id"])
                or not all(node_id(doc[key]) for key in ("network_id", "provider_node_id", "recipient_node_id"))
                or any(type(doc[key]) is not int for key in ("generation", "issued_at", "expires_at"))
                or doc["generation"] < 1 or doc["expires_at"] <= doc["issued_at"]):
            raise ValueError
        if doc["kind"] not in PURPOSE_KINDS[doc["purpose"]]:
            raise ClusterError("unsupported_kind", 403)
        return doc
    except (TypeError, ValueError, InvalidSignature, RecursionError):
        raise ClusterError("grant_mismatch", 403) from None
