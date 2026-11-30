"""Narrow error diagnostics shared by the Stage 6 browser driver and its local test servers."""
from hashlib import sha256
import json
import re


SUPPLY = frozenset(("provider_offline", "no_replica", "provider_not_authorized", "provider_unreachable",
                    "hash_mismatch", "protocol_error"))
REASONS = SUPPLY | {"result_unavailable", "permission_denied", "coordinator_unreachable", "coordinator_recovering",
                    "session_required", "invalid_request", "internal_error", "certificate_revoked"}
DOWNLOAD_ERRORS = "browser-download-errors.jsonl"


def error_codes(data):
    """Keep only fixed public codes, even if an exception contains an address or a token."""
    if not isinstance(data, dict):
        return {}
    return {k: data[k] if isinstance(data[k], str) and data[k] in allowed else "unknown"
            for k, allowed in (("reason", REASONS), ("supply_reason", SUPPLY)) if k in data}


def retryable(status, codes):
    return (status == 409 and codes.get("reason") == "result_unavailable"
            and codes.get("supply_reason") in ("provider_offline", "no_replica"))


def request_digest(path):
    return sha256(path.encode("ascii")).hexdigest()


def observe_native_download_errors(temp):
    """Chromium handles download links outside the page network session, even when the server replies JSON."""
    from stage2_web.cluster import web

    original = web.dispatch

    def dispatch(handler, cluster, name):
        if handler.command != "GET" or not re.fullmatch(r"jobs/[0-9a-f]{32}/result/(?:[0-9a-f]{32}/)?(?:model|download)", name):
            return original(handler, cluster, name)
        send = handler._json
        def send_json(status, data, **kwargs):
            if status >= 400:
                row = dict(target=request_digest(handler.path), status=status, **error_codes(data))
                with (temp / DOWNLOAD_ERRORS).open("a", encoding="ascii", newline="\n") as stream:
                    stream.write(json.dumps(row) + "\n")
            return send(status, data, **kwargs)
        handler._json = send_json
        try:
            return original(handler, cluster, name)
        finally:
            del handler._json

    web.dispatch = dispatch
