"""노드 사이의 TLS 연결, 요청 크기 제한 및 고정 경로의 JSON 통신."""

from contextlib import ExitStack
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import os
import re
import socket
import ssl
import threading
import time
from urllib.parse import urlsplit

from .errors import ClusterError
from .keys import read_secret


ROUTES = {
    ("GET", "/v1/ca"), ("POST", "/v1/enroll"), ("POST", "/v1/enroll/status"),
    ("POST", "/v1/enroll/certificate"), ("POST", "/v1/renew"),
    ("GET", "/v1/nodes"), ("POST", "/v1/jobs"), ("POST", "/v1/heartbeat"),
    ("GET", "/v1/catalog"), ("POST", "/v1/inventory"),
    ("POST", "/v1/recovery/report"),
    ("POST", "/v1/transfers"), ("POST", "/v1/transfers/verify"),
    ("GET", "/v1/jobs/{id}/result"), ("GET", "/v1/jobs"), ("GET", "/v1/jobs/{id}"), ("POST", "/v1/claims"),
    ("POST", "/v1/jobs/{id}/cancel"), ("POST", "/v1/jobs/{id}/retry"),
    ("POST", "/v1/attempts/{id}/events"),
}
MAX_BODY = 65536
MAX_INVENTORY_BODY = 1024 * 1024
# Each route gets only what it needs: an inventory post may carry one item of a 20,000-member
# collection (inventory.MAX_COLLECTION_ITEM), and a plan request lists the assets held locally.
# Bodies are read before revocation is checked, so the rest keep their earlier limits.
BODY_LIMITS = {"/v1/inventory": 17 << 20, "/v1/transfers": 4 << 20, "/v1/recovery/report": 2 * MAX_INVENTORY_BODY}
# A transfer plan holds one signed grant per asset, about 1 KB each (catalog.MAX_GRAPH_ASSETS).
RESPONSE_LIMITS = {"/v1/transfers": 32 << 20, "/v1/catalog": 16 << 20, "/v1/jobs/{id}": 16 << 20,
                   "/v1/jobs/{id}/result": 16 << 20, "/v1/claims": 16 << 20}
LARGE_REQUESTS = {"/v1/inventory", "/v1/transfers", "/v1/jobs", "/v1/attempts/{id}/events", "/v1/recovery/report"}
TIMEOUT = 5


def _body_limit(route):
    # A maximum-size v1 job spec also fits inside a single receipt envelope.
    if route in BODY_LIMITS:
        return BODY_LIMITS[route]
    return MAX_INVENTORY_BODY if route in LARGE_REQUESTS else MAX_BODY


def route_template(method, path):
    if "{" in path or "}" in path:
        return None
    template = re.sub(r"^(/v1/(?:jobs|attempts))/[0-9a-f]{32}(?=/|$)", r"\1/{id}", path)
    return template if (method, template) in ROUTES else None


def _inventory_object(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("duplicate field")
    return value


def host_name(value):
    """Return a single IP address or DNS name suitable for the certificate SAN."""
    if not isinstance(value, str) or not value or not value.isascii() or len(value) > 253:
        raise ClusterError("invalid_request")
    try:
        return str(ipaddress.ip_address(value))
    except ValueError:
        if not all(re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?", part)
                   for part in value.split(".")):
            raise ClusterError("invalid_request") from None
        return value.lower()


def endpoint_for(host, port):
    if type(port) is not int or not 0 <= port <= 65535:
        raise ClusterError("invalid_request")
    host = host_name(host)
    return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"


def parse_endpoint(value):
    if not isinstance(value, str) or not value or len(value) > 270 or not value.isascii():
        raise ClusterError("invalid_request")
    try:
        parts = urlsplit("//" + value)
        host, port = host_name(parts.hostname), parts.port
        if not port or endpoint_for(host, port).lower() != value.lower():
            raise ValueError
    except ValueError:
        raise ClusterError("invalid_request") from None
    return host, port


def _client_context(ca_certificate, certificate, key):
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    if ca_certificate is None:
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
    else:
        context.load_verify_locations(cadata=ca_certificate)
    if certificate is not None:
        read_secret(key)
        context.load_cert_chain(certificate, key)
    return context


class VerifyConnection:
    """One serialized control channel, bound to the loaded certificate generation."""

    def __init__(self):
        self.identity = self.connection = None
        self.last_used = 0

    def acquire(self, host, port, ca, certificate, key, certificate_pem):
        identity = (host, port, ca, certificate, key, certificate_pem)
        if identity != self.identity:
            if self.connection:
                self.connection.close()
            context = _client_context(ca, certificate, key)
            self.connection = http.client.HTTPSConnection(host, port, context=context, timeout=TIMEOUT)
            self.identity = identity
        elif time.monotonic() - self.last_used > 1:
            self.connection.close()
        return self.connection

    def close(self):
        if self.connection is not None:
            self.connection.close()
        self.identity = self.connection = None


def client_connection(endpoint, *, ca_certificate=None, certificate=None, key=None, verify_channel=None,
                      certificate_pem=None):
    """Load the credential now. The socket connects when the caller sends the request."""
    host, port = parse_endpoint(endpoint)
    if verify_channel is not None:
        return verify_channel.acquire(host, port, ca_certificate, certificate, key, certificate_pem)
    return http.client.HTTPSConnection(host, port, context=_client_context(ca_certificate, certificate, key),
                                       timeout=TIMEOUT)


def request(endpoint, path, body=None, *, ca_certificate=None, certificate=None, key=None, verify_channel=None,
            certificate_pem=None, connection=None):
    """Use only the enrolled CA. Unauthenticated TLS is limited to fetching its public PEM."""
    method = "GET" if body is None else "POST"
    route, separator, _ = path.partition("?")
    route = route_template(method, route)
    if (route is None or separator and (method != "GET" or route not in ("/v1/jobs", "/v1/catalog"))
            or ca_certificate is None and path != "/v1/ca"):
        raise ClusterError("invalid_request")
    if verify_channel is not None and path != "/v1/transfers/verify":
        raise ClusterError("invalid_request")
    if connection is None:
        connection = client_connection(endpoint, ca_certificate=ca_certificate, certificate=certificate,
                                       key=key, verify_channel=verify_channel, certificate_pem=certificate_pem)
    keep = False
    try:
        if body is not None and route in LARGE_REQUESTS:
            wire = json.dumps(body, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
        else:
            wire = None if body is None else json.dumps(body, allow_nan=False).encode()
        if wire and len(wire) > _body_limit(route):
            raise ClusterError("invalid_request", 413)
        connection.request(method, path, wire, {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.headers.get_content_type() != "application/json":
            raise ClusterError("invalid_response", 502)
        response_limit = RESPONSE_LIMITS.get(route, 4 << 20)
        wire = response.read(response_limit + 1)
        if len(wire) > response_limit:
            raise ClusterError("invalid_response", 502)
        try:
            data = json.loads(wire)
        except (UnicodeError, ValueError, RecursionError):
            raise ClusterError("invalid_response", 502) from None
        if not isinstance(data, dict):
            raise ClusterError("invalid_response", 502)
        success = 202 if (method, route) == ("POST", "/v1/jobs") else 200
        if response.status != success:
            reason = data.get("reason")
            if not isinstance(reason, str) or not re.fullmatch("[a-z_]{1,64}", reason):
                raise ClusterError("invalid_response", 502)
            details = {"witness": data["witness"]} if "witness" in data else {}
            if reason == "inventory_resync" and isinstance(data.get("detail"), str):
                details["detail"] = data["detail"]
            if reason == "event_gap" and type(data.get("expected_seq")) is int:
                details["expected_seq"] = data["expected_seq"]
            raise ClusterError(reason, response.status, **details)
        keep = verify_channel is not None and not response.will_close
        return data
    except ssl.SSLCertVerificationError:
        raise ClusterError("coordinator_untrusted", 502) from None
    except (OSError, http.client.HTTPException):
        raise ClusterError("coordinator_unreachable", 503) from None
    finally:
        if keep:
            verify_channel.last_used = time.monotonic()
        else:
            connection.close()


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def handle(self):
        with ExitStack() as self.lifetime:
            self.verify_database_open = False
            super().handle()
    def send_error(self, code, message=None, explain=None):
        # Parser failures must never echo arbitrary request lines or methods.
        wire = json.dumps(ClusterError("invalid_request").payload(), ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(wire)))
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(wire)

    def log_message(self, *args):
        # BaseHTTPRequestHandler includes the untrusted request target in its default log.
        pass

    def log_request(self, code="-", size="-"):
        method = self.command if self.command in {"GET", "POST"} else "OTHER"
        route = self.path.partition("?")[0]
        path = route_template(method, route) or "/unknown"
        print(f"cluster {method} {path} {code}", flush=True)

    def handle_one_request(self):
        self.path = ""
        super().handle_one_request()

    def _serve(self):
        try:
            peer = self.connection.getpeercert(binary_form=True)
            if not peer and (self.command, self.path) not in {
                ("GET", "/v1/ca"), ("POST", "/v1/enroll"), ("POST", "/v1/enroll/status"),
                ("POST", "/v1/enroll/certificate"),
            }:
                raise ClusterError("client_certificate_required", 401)
            body = {}
            if self.command == "POST":
                if (self.headers.get_content_type() != "application/json"
                        or self.headers.get("Transfer-Encoding")
                        or len(self.headers.get_all("Content-Length", [])) != 1):
                    raise ClusterError("invalid_request")
                length = self.headers["Content-Length"]
                if not length.isascii() or not length.isdigit() or len(length) > 8:
                    raise ClusterError("invalid_request")
                route = route_template(self.command, self.path)
                large = route in LARGE_REQUESTS
                limit = _body_limit(route)
                if not 0 < int(length) <= limit:
                    raise ClusterError("invalid_request", 413)
                try:
                    packet = self.rfile.read(int(length))
                    body = (json.loads(packet, object_pairs_hook=_inventory_object)
                            if large else json.loads(packet))
                except (UnicodeError, ValueError, RecursionError):
                    raise ClusterError("invalid_request") from None
                if not isinstance(body, dict):
                    raise ClusterError("invalid_request")
            coordinator = self.server.coordinator
            if (self.path == "/v1/transfers/verify" and not self.verify_database_open
                    and getattr(coordinator, "path", None) is not None):
                from . import db
                self.lifetime.enter_context(db.connection_scope(coordinator.path))
                self.verify_database_open = True
            data = coordinator.dispatch(self.command, self.path, body, peer)
            code = 202 if (self.command, self.path) == ("POST", "/v1/jobs") else 200
        except ClusterError as err:
            code = err.status
            data = {"reason": err.reason, "error": str(err), **err.details}
        except Exception:
            code = 500
            data = {"reason": "internal_error", "error": "조정자 요청 처리에 실패했습니다."}
        wire = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(code)
        self.requests_served = getattr(self, "requests_served", 0) + 1
        if self.path != "/v1/transfers/verify" or code != 200 or self.requests_served >= 256:
            self.close_connection = True
        if self.close_connection:
            self.send_header("Connection", "close")
        else:
            self.connection.settimeout(2)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(wire)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(wire)

    do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = do_HEAD = do_OPTIONS = _serve


class Listener(ThreadingHTTPServer):
    """Bind a raw socket first. Each worker negotiates its own bounded TLS handshake."""

    # On Windows SO_REUSEADDR allows a second live server to bind to the same port.
    allow_reuse_address = os.name != "nt"
    daemon_threads = False
    block_on_close = True

    def __init__(self, host, port):
        self.address_family = socket.AF_INET6 if ":" in host else socket.AF_INET
        super().__init__((host, port), _Handler)
        self.thread = None
        self.wal_reader = None

    def set_identity(self, certificate, key, ca_certificate):
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        read_secret(key)
        context.load_cert_chain(certificate, key)
        context.load_verify_locations(cadata=ca_certificate)
        context.verify_mode = ssl.CERT_OPTIONAL
        self.context = context

    def start(self, coordinator, certificate, key, ca_certificate):
        self.set_identity(certificate, key, ca_certificate)
        self.coordinator = coordinator
        if getattr(coordinator, "path", None) is not None:
            from . import db
            # Keep the WAL open between short requests. No read transaction remains
            # open, so writers and checkpoints can advance while the listener runs.
            self.wal_reader = db.read_only(coordinator.path, check_same_thread=False)
            self.wal_reader.execute("SELECT count(*) FROM sqlite_schema").fetchone()
        self.thread = threading.Thread(target=self.serve_forever, args=(0.1,),
                                       name="cluster-coordinator", daemon=True)
        self.thread.start()

    def process_request_thread(self, request_socket, client_address):
        try:
            request_socket.settimeout(10)
            with self.context.wrap_socket(request_socket, server_side=True) as connection:
                self.finish_request(connection, client_address)
        except (OSError, ValueError):
            pass
        finally:
            request_socket.close()

    def close(self):
        if self.thread is not None:
            self.shutdown()
            self.thread.join()
        try:
            self.server_close()
        finally:
            if self.wal_reader is not None:
                self.wal_reader.close()
                self.wal_reader = None
