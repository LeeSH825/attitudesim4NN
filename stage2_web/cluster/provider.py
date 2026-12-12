"""Authenticated direct downloads of confirmed, content-addressed inventory assets."""
from contextlib import ExitStack, contextmanager, nullcontext
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
import re
import socket
import ssl
import stat
import sys
import threading
import time

from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.x509.oid import ExtendedKeyUsageOID

from . import db, grants, pki, transport
from .artifacts import ORIGINAL_COLLECTION, ORIGINAL_RUN, TEST_COLLECTION, is_digest, read_asset_manifest
from .errors import ClusterError
from .keys import read_secret


ROUTE = re.compile(r"/v1/assets/([0-9a-f]{64})/(manifest|files/(0|[1-9][0-9]{0,9}))")
CHUNK = 64 * 1024


def _plain(inventory, path):
    if path.parent == path:
        raise ValueError("unsupported_path")
    _, top = inventory._named_root(path)
    if not path.is_relative_to(top):
        raise ValueError("unsupported_path")
    for current in (path, *path.parents):
        attrs = current.lstat()
        if (stat.S_ISLNK(attrs.st_mode)
                or getattr(attrs, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise ClusterError("asset_changed", 409)
        if current == top:
            return path
    raise ValueError("unsupported_path")


def _item(inventory, aid):
    if not is_digest(aid):
        raise ClusterError("unknown_asset", 404)
    with db.transaction(inventory.path, write=False) as conn:
        rows = conn.execute("SELECT item FROM inventory_items WHERE last_asset_id=? AND item IS NOT NULL "
                            "ORDER BY local_id", (aid,))
        for row in rows:
            item = json.loads(row[0])
            if item["availability"] == "confirmed" and (item.get("asset") or {}).get("asset_id") == aid:
                if item["asset"]["kind"] not in grants.KINDS + grants.VIEW_KINDS:
                    raise ClusterError("unsupported_kind", 403)
                return item
    raise ClusterError("unknown_asset", 404)


def _source(inventory, item, aid, service=None):
    from .artifact_scanners import _dataset_path
    from .cache_validation import MAX_MANIFEST
    key = item["local_id"]
    if (item["kind"] in {"trajectory", "collection", "generation", "training_curve", "evaluation", "test_evaluation",
                        "test_arrays", "original_copy"} and not re.fullmatch("[0-9a-f]{32}", key)):
        raise ClusterError("unknown_asset", 404)
    root = (_dataset_path(inventory, key) if item["kind"] == "dataset" else
            inventory.layout.collections / key)
    if item["kind"] == "trajectory":
        root = inventory.store.uploads
    elif item["kind"] == "generation" or (item["kind"] == "original_copy" and item["asset"]["schema"] == ORIGINAL_RUN):
        root = inventory.store.jobs / key
    elif item["kind"] == "training_curve":
        root = inventory.exports / "training_curve" / key
    elif item["kind"] == "evaluation":
        stored = inventory.training.folder / key / "evaluation"
        root = stored if stored.is_dir() else inventory.training.output / key / "evaluation"
    elif item["kind"] in ("test_evaluation", "test_arrays"):
        from ..heldout_evaluation import _directory
        root = _directory(inventory.store) / key
    elif item["kind"] == "test_windows" and item["asset"]["schema"] != TEST_COLLECTION:
        root = _dataset_path(inventory, key)
    elif item["kind"] == "training":
        from .artifacts import model_run_id
        root = inventory.layout.runs / model_run_id(item)
    path = _plain(inventory, inventory.exports / "manifests" / (aid + ".json"))
    def read_manifest():
        with _pinned(path) as stream:
            size = os.fstat(stream.fileno()).st_size
            if size > MAX_MANIFEST:
                raise ClusterError("limit_exceeded", 413)
            wire = stream.read(size + 1)
        if len(wire) != size:
            raise ClusterError("asset_changed", 409)
        return wire, read_asset_manifest(wire, expected_asset_id=aid)

    if service is None:
        data, doc = read_manifest()
    else:
        # Reuse only canonical bytes already matched to this exact digest. A large dataset
        # has thousands of file requests, each still checks current sharing and authorization.
        st = path.stat()
        signature = (aid, st.st_ino, st.st_mtime_ns, st.st_size)
        with service.manifest_lock:
            if service.last_manifest is None or service.last_manifest[0] != signature:
                data, doc = read_manifest()
                service.last_manifest = (signature, data, doc)
            else:
                _, data, doc = service.last_manifest
    expected_kind = {"training": "training_result", "generation": "generation_result",
                     "evaluation": "evaluation_result", "test_evaluation": "test_evaluation_result",
                     "test_arrays": "test_evaluation_arrays"}.get(item["kind"], item["kind"])
    if doc["kind"] != expected_kind or doc["kind"] != item["asset"]["kind"]:
        raise ClusterError("unknown_asset", 404)
    return root, data, doc


def _rescan(inventory, item):
    # A member may have been shared solely through a collection. Re-scan that owner.
    with db.transaction(inventory.path, write=False) as conn:
        owners = conn.execute("SELECT scope,owner FROM inventory_observations WHERE kind=? AND local_id=?",
                              (item["kind"], item["local_id"])).fetchall()
    for row in owners:
        inventory.enqueue(*row)


def _file_path(inventory, root, item, row):
    from .artifact_scanners import _dataset_path, _generation_withheld, _heldout_path, _heldout_policy

    if item["kind"] == "dataset":
        whole, ids, paths = _heldout_policy(inventory, root, item["local_id"])
        if whole or _heldout_path(row["path"], ids, paths):
            raise ClusterError("asset_changed", 409)
    if item["kind"] == "generation" and row["path"] == "results.zip":
        if _generation_withheld(inventory, root, item["local_id"]):
            raise ClusterError("asset_changed", 409)
    path = root / row["path"]
    if item["kind"] == "original_copy" and item["asset"]["schema"] == ORIGINAL_COLLECTION and row["path"] == "batch.json":
        path = inventory.exports / "original_copy" / item["local_id"] / "batch.json"
    if item["kind"] == "test_windows" and item["asset"]["schema"] == TEST_COLLECTION:
        if row["path"] == "collection.json":
            path = root / "manifest.json"
        else:
            prefix, member, name = row["path"].split("/", 2)
            if prefix != "members":
                raise ClusterError("unsupported_path", 400)
            path = _dataset_path(inventory, member) / name
    if item["kind"] == "trajectory":
        if row["path"] != "trajectory.npy":
            raise ClusterError("unsupported_path", 400)
        path = root / (item["local_id"] + ".npy")
    if row["path"] == "orbit_export/provenance.json" and item["kind"] == "dataset":
        path = inventory.exports / "dataset" / item["local_id"] / "provenance.json"
    return _plain(inventory, path)


def _matches(inventory, conn, path, st, row):
    record = conn.execute("SELECT bytes,mtime_ns,ino,digest FROM inventory_hashes WHERE path=?",
                          (inventory._key(path),)).fetchone()
    return (stat.S_ISREG(st.st_mode) and st.st_size == row["bytes"] and record is not None
            and tuple(record) == (st.st_size, st.st_mtime_ns, str(st.st_ino), row["sha256"]))


def _source_lease(store, item):
    local_id = item["local_id"]
    windows = item["kind"] == "test_windows"
    if (item["kind"] == "collection" or (windows and item["asset"]["schema"] == TEST_COLLECTION)
            or (item["kind"] == "original_copy" and item["asset"]["schema"] == ORIGINAL_COLLECTION)):
        from ..collections import collection_lease
        return collection_lease(store, local_id)
    if (item["kind"] in ("dataset", "generation", "original_copy") or windows) and re.fullmatch("[a-f0-9]{32}", local_id):
        return store.read_record(local_id)
    return nullcontext()


def verified_origin(inventory, asset_id, *, leases=None):
    """Verify under the same lease the cache keeps until its consumer releases the files."""
    from ..collections import CollectionConflictError
    from .cache_validation import check_running

    try:
        item = _item(inventory, asset_id)
        with ExitStack() as readers:
            readers.enter_context(_source_lease(inventory.store, item))
            root, _, doc = _source(inventory, item, asset_id)
            with db.transaction(inventory.path, write=False) as conn:
                for row in doc["files"]:
                    check_running()
                    path = _file_path(inventory, root, item, row)
                    if not _matches(inventory, conn, path, path.stat(), row):
                        return None
            if doc["kind"] == "training_result":
                from .artifacts import model_run_id
                from .cache_validation import model_origin
                item = {**item, "kind": doc["kind"], "origin": model_origin(doc, {
                    "run_id": model_run_id(item), "node_id": inventory.agent.store.read()["node_id"]})}
            if leases is not None:
                leases.enter_context(readers.pop_all())
            return root, {**item, "kind": doc["kind"], "dependencies": doc["dependencies"]}
    except CollectionConflictError:
        raise
    except (OSError, KeyError, ClusterError, ValueError):
        return None


@contextmanager
def _pinned(path):
    if os.name != "nt":
        fd = None
        try:
            before = os.lstat(path)
            # O_NONBLOCK keeps a replacement FIFO from stalling before fstat.
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK)
            opened, after = os.fstat(fd), os.lstat(path)
            if (not all(stat.S_ISREG(s.st_mode) for s in (before, opened, after))
                    or not os.path.samestat(before, opened) or not os.path.samestat(opened, after)):
                raise ClusterError("asset_changed", 409)
            if sys.platform == "linux" and os.readlink(f"/proc/self/fd/{fd}") != str(path):
                raise ClusterError("asset_changed", 409)
            stream = os.fdopen(fd, "rb")
            fd = None  # stream owns the descriptor from here.
        except (OSError, ValueError):
            raise ClusterError("asset_changed", 409) from None
        finally:
            if fd is not None:
                os.close(fd)
        with stream:
            yield stream
        return
    import ctypes
    from ctypes import wintypes
    import msvcrt
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    handle = create(str(path), 0x80000000, 1, None, 3, 0x08000000, None)
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        kernel.CloseHandle(wintypes.HANDLE(handle))
        raise
    with os.fdopen(fd, "rb") as stream:
        final_name = kernel.GetFinalPathNameByHandleW
        final_name.argtypes = [wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD]
        final_name.restype = wintypes.DWORD
        buffer = ctypes.create_unicode_buffer(32768)
        size = final_name(handle, buffer, len(buffer), 0)
        if not 0 < size < len(buffer):
            raise ClusterError("asset_changed", 409)
        prefix = "\\\\?\\"
        actual = buffer.value.removeprefix(prefix)
        if actual.startswith("UNC\\"):
            actual = "\\\\" + actual[4:]
        if os.path.normcase(actual) != os.path.normcase(str(path)):
            raise ClusterError("asset_changed", 409)
        yield stream


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def log_request(self, code="-", size="-"):
        # No path, peer-supplied method, request line or headers enter the log.
        print(f"cluster provider /v1/assets {code}", flush=True)

    def send_error(self, code, message=None, explain=None):
        self._error(ClusterError("invalid_request", code))

    def _error(self, err):
        data = json.dumps({"reason": err.reason}, separators=(",", ":")).encode()
        self.send_response(err.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        if err.status == 503:
            self.send_header("Retry-After", "1")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def do_GET(self):
        self.started = False
        try:
            # BaseHTTPRequestHandler normalizes leading double slashes in self.path.
            target = self.requestline.split()[1]
            route = ROUTE.fullmatch(target)
            if route is None:
                raise ClusterError("unknown_asset", 404)
            with db.connection_scope(self.server.service.inventory.path):
                self._serve(route.group(1), route.group(3))
        except ClusterError as err:
            if not self.started:
                self._error(err)
        except (OSError, ValueError):
            if not self.started:
                self._error(ClusterError("asset_busy", 503))
        except Exception:
            if not self.started:
                self._error(ClusterError("internal_error", 500))

    def _serve(self, aid, index):
        service = self.server.service
        agent = service.agent
        state = agent.store.read()
        if state["state"] != "active":
            raise ClusterError("provider_not_authorized", 403)
        headers = [self.headers.get_all(name, ()) for name in ("X-Orbit-Grant", "X-Orbit-Grant-Signature")]
        if any(len(values) != 1 for values in headers):
            raise ClusterError("grant_mismatch", 403)
        data = grants.header_bytes(headers[0][0])
        grant = grants.verify_grant(data, headers[1][0], state["ca_certificate"])
        cert = x509.load_der_x509_certificate(self.connection.getpeercert(binary_form=True))
        peer = grant["recipient_node_id"]
        if (state["network_id"] != grant["network_id"] or state["generation"] != grant["generation"]
                or aid != grant["asset_id"] or state["node_id"] != grant["provider_node_id"]
                or not pki.matches_node(cert, peer)):
            raise ClusterError("grant_mismatch", 403)
        if service.clock() >= grant["expires_at"]:
            raise ClusterError("grant_expired", 403)
        inventory = service.inventory
        item = _item(inventory, aid)
        if grant["kind"] != item["asset"]["kind"]:
            raise ClusterError("grant_mismatch", 403)
        self.metric_kind = "view" if grant["purpose"] == "view" else None
        try:
            with _source_lease(inventory.store, item):
                root, wire, manifest = _source(inventory, item, aid, service)
                if index is not None and int(index) >= len(manifest["files"]):
                    raise ClusterError("unknown_asset", 404)
                try:
                    with agent.verify_lock:
                        if self.server.stop.is_set():
                            raise ClusterError("provider_unavailable", 503)
                        result = agent.relay("/v1/transfers/verify", {
                            "protocol_version": 1, "grant_id": grant["grant_id"],
                            "grant_sha256": hashlib.sha256(data).hexdigest(), "asset_id": aid,
                            "recipient_certificate_sha256": cert.fingerprint(hashes.SHA256()).hex()})
                    if result.get("state") != "valid" or result.get("expires_at") != grant["expires_at"]:
                        raise ClusterError("invalid_response", 502)
                    agent.store.accept_witness(result.get("witness"))
                except ClusterError as err:
                    if err.status != 403:
                        raise ClusterError("revocation_unknown", 503) from None
                    raise
                if index is None:
                    self._send_body(io.BytesIO(wire), len(wire), aid, "manifest", peer, aid)
                    return
                row = manifest["files"][int(index)]
                path = _file_path(inventory, root, item, row)
                with _pinned(path) as stream:
                    _plain(inventory, path)
                    with db.transaction(inventory.path, write=False) as conn:
                        if not _matches(inventory, conn, path, os.fstat(stream.fileno()), row):
                            raise ClusterError("asset_changed", 409)
                    try:
                        self._send_body(stream, row["bytes"], row["sha256"], "payload", peer, aid)
                    except ClusterError as err:
                        if err.reason == "asset_changed":
                            # The sender observed the wrong bytes despite matching stat data.
                            # A rescan must read this file again instead of trusting the same cache hit.
                            with db.transaction(inventory.path) as conn:
                                conn.execute("DELETE FROM inventory_hashes WHERE path=? AND digest=?",
                                             (inventory._key(path), row["sha256"]))
                        raise
        except PermissionError:
            raise ClusterError("asset_busy", 503) from None
        except (ValueError, FileNotFoundError, KeyError):
            _rescan(inventory, item)
            raise ClusterError("asset_changed", 409) from None
        except ClusterError as err:
            if err.reason == "asset_changed":
                _rescan(inventory, item)
            raise

    def _send_body(self, stream, length, digest, kind, peer, aid):
        from .transfer import record_bytes
        handler = self.server
        etag = '"' + digest + '"'
        start, code = 0, 200
        if kind == "payload" and len(self.headers.get_all("Range", ())) == 1:
            match = re.fullmatch(r"bytes=([0-9]+)-", self.headers["Range"])
            if match and self.headers.get("If-Range", etag) == etag:
                digits = match[1].lstrip("0") or "0"
                start = length if len(digits) > len(str(length)) else int(digits)
                if start >= length:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{length}")
                    self.send_header("ETag", etag)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                code = 206
                stream.seek(start)
        self.send_response(code)
        self.send_header("Content-Type", "application/octet-stream" if kind == "payload" else "application/json")
        self.send_header("Content-Length", str(length - start))
        self.send_header("ETag", etag)
        if kind == "payload":
            self.send_header("Accept-Ranges", "bytes")
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{length - 1}/{length}")
            with handler.service.stats_lock:
                handler.service.partial_responses += 1
        self.end_headers()
        self.started = True
        hashed = hashlib.sha256() if kind == "payload" and code == 200 else None
        total = pending = 0
        try:
            while total < length - start:
                chunk = stream.read(min(handler.chunk_size, length - start - total))
                if not chunk:
                    raise ClusterError("asset_changed", 409)
                if not handler.allow_send(len(chunk)):
                    return
                view = memoryview(chunk)
                while view:
                    written = self.connection.send(view)
                    if not written:
                        raise ConnectionResetError
                    pending += written
                    total += written
                    view = view[written:]
                if hashed is not None:
                    hashed.update(chunk)
                if pending >= 4 * 1024**2:
                    with handler.service.stats_lock:
                        record_bytes(handler.service.inventory.path, "sent", self.metric_kind or kind, peer, aid, pending)
                    pending = 0
            if hashed is not None and hashed.hexdigest() != digest:
                print("cluster provider asset_changed", flush=True)
                raise ClusterError("asset_changed", 409)
        finally:
            if pending:
                with handler.service.stats_lock:
                    record_bytes(handler.service.inventory.path, "sent", self.metric_kind or kind, peer, aid, pending)


class _Listener(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"
    daemon_threads = False
    block_on_close = True

    def __init__(self, service, config, state):
        self.service = service
        self.address_family = socket.AF_INET6 if ":" in config["bind_host"] else socket.AF_INET
        self.slots = threading.BoundedSemaphore(8)
        self.connection_lock = threading.Lock()
        self.active_connections = 0
        self.stop = threading.Event()
        self.rate_lock = threading.Lock()
        self.next_send = time.monotonic()
        self.rate = int(os.environ.get("ORBIT_STUDIO_CLUSTER_PROVIDER_RATE_BYTES_S", "0"))
        if self.rate < 0:
            raise ValueError
        self.chunk_size = min(CHUNK, max(1, self.rate // 8)) if self.rate else CHUNK
        self.context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self.context.minimum_version = ssl.TLSVersion.TLSv1_2
        self.context.verify_mode = ssl.CERT_REQUIRED
        self.context.load_verify_locations(cadata=state["ca_certificate"])
        key = service.agent.key_path(state["key_name"])
        with service.agent.lock:
            read_secret(key)
            self.context.load_cert_chain(service.agent.cert_path(state["key_name"], state["certificate"]), key)
        super().__init__((config["bind_host"], config["port"]), _Handler)
        self.thread = threading.Thread(target=self.serve_forever, args=(0.1,), daemon=True,
                                       name="cluster-provider")

    def allow_send(self, count):
        if not self.rate:
            return not self.stop.is_set()
        with self.rate_lock:
            now = time.monotonic()
            self.next_send = max(now, self.next_send) + count / self.rate
            delay = self.next_send - now
        return not self.stop.wait(delay)

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            with self.connection_lock:
                self.active_connections += 1
            super().process_request(request, client_address)
        except BaseException:
            with self.connection_lock:
                self.active_connections -= 1
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            request.settimeout(5)
            with self.context.wrap_socket(request, server_side=True) as tls:
                self.finish_request(tls, client_address)
        except (ValueError, OSError):
            pass
        finally:
            request.close()
            with self.connection_lock:
                self.active_connections -= 1
            self.slots.release()

    def close(self):
        self.stop.set()
        self.shutdown()
        self.thread.join()
        self.server_close()


class Provider:
    """Persist the operator's chosen port and expose only the currently listening endpoint."""
    def __init__(self, agent, inventory, clock=time.time):
        self.agent = agent
        self.inventory = inventory
        self.clock = clock
        self.lock = threading.RLock()
        self.stats_lock = threading.Lock()
        self.manifest_lock = threading.Lock()
        self.last_manifest = None
        self.partial_responses = 0
        self.listener = None
        self.identity = None
        self.endpoint = None
        self.reason = None
        self.closed = False
        self.agent.provider = self

    def advertised(self):
        endpoint = self.endpoint
        return {"endpoint": endpoint} if endpoint else None

    def configure(self, body):
        if body == {"enabled": False} and type(body.get("enabled")) is bool:
            config = None
        elif (isinstance(body, dict) and {"advertise_host", "bind_host"} <= body.keys()
              <= {"advertise_host", "bind_host", "port"}):
            config = {k: transport.host_name(body[k]) for k in ("advertise_host", "bind_host")}
            config["port"] = body.get("port", 8444)
            transport.endpoint_for(config["advertise_host"], config["port"])
        else:
            raise ClusterError("invalid_request")
        with self.lock:
            self.agent.store.update(provider_config=config)
            self.tick()
            return self.status()

    def _close_listener(self):
        self.endpoint = None
        if self.listener:
            self.listener.close()
            self.listener = None
        self.identity = None

    def tick(self):
        with self.lock:
            if self.closed:
                return
            state = self.agent.store.read()
            config = state.get("provider_config")
            identity = (config, state.get("key_name"))
            if not config or state["state"] != "active" or state.get("reason") == "coordinator_untrusted":
                self._close_listener()
                self.reason = "provider_unavailable" if config else None
                return
            if self.listener and self.identity == identity:
                return
            self._close_listener()
            try:
                cert = pki.load_cert(state["certificate"])
                try:
                    eku = cert.extensions.get_extension_for_class(x509.ExtendedKeyUsage).value
                except x509.ExtensionNotFound:
                    eku = ()
                if ExtendedKeyUsageOID.SERVER_AUTH not in eku:
                    self.reason = "provider_certificate_outdated"
                    return
                listener = _Listener(self, config, state)
                try:
                    config = dict(config, port=listener.server_port)
                    if state["provider_config"] != config:
                        self.agent.store.update(provider_config=config)
                    listener.thread.start()
                except BaseException:
                    listener.server_close()
                    raise
                self.listener = listener
                self.identity = (config, state["key_name"])
                self.endpoint = transport.endpoint_for(config["advertise_host"], config["port"])
                self.reason = None
            except (OSError, ValueError, ClusterError):
                self.reason = "provider_unavailable"

    def connections(self):
        listener = self.listener
        if listener:
            with listener.connection_lock:
                return listener.active_connections
        return 0

    def status(self):
        state = self.agent.store.read()
        config = state.get("provider_config")
        return {**(config or {}), "enabled": bool(config), "listening": bool(self.endpoint),
                "endpoint": self.endpoint, "reason": self.reason, "responses_206": self.partial_responses}

    def close(self):
        with self.lock:
            self.closed = True
            self._close_listener()
            self.agent.provider = None
            with self.agent.verify_lock:
                self.agent.verify_channel.close()
