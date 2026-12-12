"""Authenticated, resumable whole-asset downloads and durable per-request progress."""

from contextlib import ExitStack, contextmanager
from concurrent.futures import ThreadPoolExecutor, wait
import errno
import hashlib
import http.client
import json
import os
import select
import socket
import ssl
import threading
import time
import uuid

from . import artifacts, db, transport
from .cache_validation import TransferInterrupted, cancel_on_stop, check_running, file_digest as _hash_file
from .errors import ClusterError
from .grants import KINDS, grant_headers, sign_grant, verify_grant


WORKERS = 2
FILE_WORKERS = 4
PARALLEL_FILE_THRESHOLD = 32
MAX_PLAN_ASSETS = 20_001  # catalog.MAX_GRAPH_ASSETS: a collection and its member datasets
# Above this many verified local assets, a plan request lists only the ones the input needs.
NARROW_LOCAL = 4096
BLOCK = 16 * 1024
CHECKPOINT = 4 * 1024 * 1024
TERMINAL = ("verified", "local", "failed")
EXCLUDABLE = {"provider_unreachable", "hash_mismatch", "protocol_error", "provider_not_authorized"}
TRANSFER_SCHEMA = """
CREATE TABLE transfer_requests (
    request_id TEXT PRIMARY KEY, asset_id TEXT NOT NULL, state TEXT NOT NULL,
    reason TEXT, created_at INTEGER NOT NULL);
CREATE INDEX transfer_pending ON transfer_requests(asset_id,state);
CREATE TABLE transfer_assets (
    asset_id TEXT PRIMARY KEY, kind TEXT, state TEXT NOT NULL DEFAULT 'queued',
    reason TEXT, provider_node_id TEXT, received_bytes INTEGER NOT NULL DEFAULT 0,
    total_bytes INTEGER NOT NULL DEFAULT 0, resume_count INTEGER NOT NULL DEFAULT 0,
    provider_changes INTEGER NOT NULL DEFAULT 0, last_error TEXT, member_id TEXT,
    required_bytes INTEGER, available_bytes INTEGER, publish_ready INTEGER NOT NULL DEFAULT 0);
CREATE TABLE transfer_members (
    request_id TEXT REFERENCES transfer_requests, asset_id TEXT NOT NULL, position INTEGER NOT NULL,
    PRIMARY KEY(request_id,asset_id));
CREATE TABLE transfer_files (
    asset_id TEXT NOT NULL REFERENCES transfer_assets, file_index INTEGER NOT NULL,
    etag TEXT NOT NULL, completed INTEGER NOT NULL, verified INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY(asset_id,file_index));
CREATE TABLE transfer_metrics (
    direction TEXT NOT NULL, kind TEXT NOT NULL, peer_node_id TEXT NOT NULL,
    asset_id TEXT NOT NULL, bytes INTEGER NOT NULL,
    PRIMARY KEY(direction,kind,peer_node_id,asset_id));
"""


def record_bytes(path, direction, kind, peer_node_id, asset_id, count):
    if count:
        with db.transaction(path) as conn:
            conn.execute("""INSERT INTO transfer_metrics VALUES (?,?,?,?,?)
                ON CONFLICT(direction,kind,peer_node_id,asset_id)
                DO UPDATE SET bytes=bytes+excluded.bytes""",
                         (direction, kind, peer_node_id, asset_id, count))


def _metrics(conn, by_asset):
    if by_asset:
        query = "SELECT * FROM transfer_metrics ORDER BY direction,kind,peer_node_id,asset_id"
    else:
        query = """SELECT direction,kind,peer_node_id,SUM(bytes) AS bytes FROM transfer_metrics
            GROUP BY direction,kind,peer_node_id ORDER BY direction,kind,peer_node_id"""
    return [dict(row) for row in conn.execute(query)]


def read_metrics(path, *, by_asset=True):
    with db.transaction(path, write=False) as conn:
        return _metrics(conn, by_asset)


def _response_error(response):
    # Control JSON is never retained or counted. Only known reason codes leave this connection.
    reason = None
    if response.headers.get_content_type() == "application/json":
        try:
            wire = response.read(65537)
            if len(wire) <= 65536:
                reason = json.loads(wire).get("reason")
        except (ValueError, TypeError, AttributeError, RecursionError):
            pass
    if reason in ("revocation_unknown", "grant_expired", "permission_denied", "provider_not_authorized",
                  "asset_busy", "limit_exceeded",
                  "certificate_revoked", "asset_changed", "grant_unknown", "grant_mismatch"):
        return ClusterError(reason, response.status)
    return ClusterError("protocol_error", 502)


def _length(response):
    values = response.headers.get_all("Content-Length")
    if (response.headers.get("Transfer-Encoding") or not values or len(values) != 1
            or not values[0].isascii() or not values[0].isdigit() or len(values[0]) > 19):
        raise ClusterError("protocol_error", 502)
    return int(values[0])


class _DownloadSocket(ssl.SSLSocket):
    """Keep HTTPResponse's buffered reads interruptible, including Windows SSL sockets."""

    def recv_into(self, buffer, nbytes=None, flags=0):
        deadline = time.monotonic() + transport.TIMEOUT
        while True:
            check_running()
            try:
                return super().recv_into(buffer, nbytes, flags)
            except ssl.SSLWantReadError:
                readers, writers = [self], []
            except ssl.SSLWantWriteError:
                readers, writers = [], [self]
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            select.select(readers, writers, [], min(.2, remaining))


class TransferManager:
    """Requests are durable; grants, live connections, exclusions and reservations are process-local."""

    def __init__(self, agent, cache, heartbeat_s):
        self.agent = agent
        self.path = agent.store.path
        self.cache = cache
        self.interval = min(30, max(.2, heartbeat_s))
        self.condition = threading.Condition()
        self.stop = threading.Event()
        self.callers = 0
        self.workers = []
        self.running = set()
        self.downloading = set()
        self.reservations = cache.transfer_reservations
        self.failures = {}
        self.retry_at = {}
        self.backoff = {}
        self.sockets = set()
        self.progress_lock = threading.Lock()
        self.client_identity = self.client_context = None
        self.files = ThreadPoolExecutor(max_workers=FILE_WORKERS, thread_name_prefix="cluster-input-file")

    @property
    def closed(self):
        return self.stop.is_set()

    def start(self):
        with self.condition:
            for index in range(WORKERS):
                thread = threading.Thread(target=self._worker, name=f"cluster-transfer-{index}", daemon=True)
                thread.start()
                self.workers.append(thread)

    def wake(self):
        with self.condition:
            self.retry_at.clear()
            self.condition.notify_all()

    def close(self):
        with self.condition:
            self.stop.set()
            sockets = list(self.sockets)
            self.condition.notify_all()
        for sock in sockets:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        # Owners may release storage as soon as this method returns. Join through the
        # final fsync and lease cleanup; abandoning a live thread would race a restart.
        for worker in self.workers:
            worker.join()
        self.files.shutdown(wait=True)
        with self.condition:
            self.condition.wait_for(lambda: not self.callers)
        with self.cache.lock:
            self.reservations.clear()

    def request(self, asset_id, purpose="input"):
        if not artifacts.is_digest(asset_id) or purpose != "input":
            raise ClusterError("invalid_request")
        with self.condition:
            if self.closed:
                raise ClusterError("interrupted", 503)
            self.callers += 1
        try:
            with cancel_on_stop(self.stop):
                return self._request(asset_id)
        except TransferInterrupted:
            raise ClusterError("interrupted", 503) from None
        finally:
            with self.condition:
                self.callers -= 1
                self.condition.notify_all()

    def _request(self, asset_id):
        try:
            with self.cache.lease(asset_id) as (_, info, dependencies):
                if info.get("kind") not in KINDS:
                    raise ClusterError("unsupported_kind", 403)
                # The coordinator rechecks current read permission. The local lease also pins
                # each member, so this plan needs no member grants or provider connections.
                local = {asset_id, *dependencies.values()}
                if info["kind"] == "test_evaluation_arrays":
                    summary = dependencies["test_evaluation_result"]
                    with self.cache.lease(summary, "test_evaluation_result", members=False) as (_, _, models):
                        local.update(models.values())
                plan = self._plan(asset_id, sorted(local), [])
                return self._add_request(asset_id, plan)
        except FileNotFoundError:
            return self._add_request(asset_id, None)

    def _add_request(self, asset_id, local_plan):
        request_id = uuid.uuid4().hex
        with self.condition, db.transaction(self.path) as conn:
            check_running()
            state = "local" if local_plan is not None else "queued"
            if local_plan is None and asset_id in self.running:
                state = "preparing"
            conn.execute("INSERT INTO transfer_requests VALUES (?,?,?,NULL,?)",
                         (request_id, asset_id, state, int(time.time())))
            conn.execute("INSERT OR IGNORE INTO transfer_assets(asset_id,state) VALUES (?,?)",
                         (asset_id, state))
            conn.execute("INSERT INTO transfer_members VALUES (?,?,0)", (request_id, asset_id))
            if local_plan is None:
                # A second caller can arrive after the first has received the dependency plan.
                conn.execute("""INSERT OR IGNORE INTO transfer_members
                    SELECT ?,m.asset_id,m.position FROM transfer_members m JOIN transfer_requests r
                    USING(request_id) WHERE r.asset_id=? AND r.state NOT IN ('verified','local','failed')""",
                             (request_id, asset_id))
                self.retry_at.pop(asset_id, None)
            else:
                for position, item in enumerate(local_plan):
                    key, size = item["asset_id"], item.get("bytes") or 0
                    conn.execute("""INSERT INTO transfer_assets(asset_id,kind,state,total_bytes,received_bytes)
                        VALUES (?,?,'local',?,?) ON CONFLICT(asset_id) DO UPDATE SET
                        state='local',reason=NULL,kind=excluded.kind,total_bytes=excluded.total_bytes,
                        received_bytes=excluded.received_bytes""", (key, item.get("kind"), size, size))
                    conn.execute("""INSERT INTO transfer_members VALUES (?,?,?)
                        ON CONFLICT(request_id,asset_id) DO UPDATE SET position=excluded.position""",
                                 (request_id, key, position))
            self.condition.notify_all()
        return request_id

    def get_request(self, request_id):
        with db.transaction(self.path, write=False) as conn:
            row = conn.execute("SELECT * FROM transfer_requests WHERE request_id=?", (request_id,)).fetchone()
            if row is None:
                raise ClusterError("not_found", 404)
            return dict(row, assets=[r[0] for r in conn.execute(
                "SELECT asset_id FROM transfer_members WHERE request_id=? ORDER BY position", (request_id,))])

    def status(self):
        with db.transaction(self.path, write=False) as conn:
            requests = [dict(r, assets=[]) for r in conn.execute(
                "SELECT * FROM transfer_requests ORDER BY rowid DESC")]
            by_id = {r["request_id"]: r for r in requests}
            for row in conn.execute("SELECT * FROM transfer_members ORDER BY position"):
                by_id[row["request_id"]]["assets"].append(row["asset_id"])
            transfers = [dict(row) for row in conn.execute("""SELECT asset_id,kind,state,reason,
                provider_node_id,received_bytes,total_bytes,resume_count,provider_changes,last_error,
                member_id,required_bytes,available_bytes FROM transfer_assets ORDER BY rowid DESC""")]
            return {"requests": requests, "transfers": transfers, "metrics": _metrics(conn, True),
                    "metric_totals": _metrics(conn, False)}

    def _worker(self):
        while True:
            with self.condition:
                if self.closed:
                    return
                with db.transaction(self.path, write=False) as conn:
                    roots = [r[0] for r in conn.execute("""SELECT asset_id FROM transfer_requests
                        WHERE state NOT IN ('verified','local','failed') GROUP BY asset_id ORDER BY min(rowid)""")]
                now = time.monotonic()
                root = next((a for a in roots if a not in self.running and self.retry_at.get(a, 0) <= now), None)
                if root is None:
                    delays = [self.retry_at.get(a, now) - now for a in roots if a not in self.running]
                    self.condition.wait(max(.05, min(delays)) if delays else None)
                    continue
                self.running.add(root)
            try:
                with cancel_on_stop(self.stop):
                    self._prepare(root)
            except Exception as error:
                if self.closed:
                    return
                reason = getattr(error, "reason", "transfer_failed")
                if isinstance(error, OSError):
                    reason = self._io_reason(error)
                failed = reason in {"permission_denied", "certificate_revoked", "limit_exceeded",
                                    "split_mismatch", "transfer_failed"}
                self._mark(root, "failed" if failed else "waiting", reason)
                self._finish(root, "failed" if failed else "waiting", reason)
            finally:
                with self.condition:
                    self.running.discard(root)
                    self.condition.notify_all()

    @staticmethod
    def _io_reason(error):
        if error.errno == errno.ENOSPC or getattr(error, "winerror", None) == 112:
            return "insufficient_space"
        return "cache_busy"

    def _finish(self, root, state, reason=None, immediate=False):
        with self.condition, db.transaction(self.path) as conn:
            conn.execute("""UPDATE transfer_requests SET state=?,reason=? WHERE asset_id=?
                AND state NOT IN ('verified','local','failed')""", (state, reason, root))
            if state == "waiting":
                delay = self.backoff.get(root, self.interval)
                self.retry_at[root] = time.monotonic() + (0 if immediate else delay)
                self.backoff[root] = min(30, delay * 2)
            else:
                self.retry_at.pop(root, None)
                self.backoff.pop(root, None)

    def _mark(self, asset, state, reason=None, **fields):
        fields.update(state=state, reason=reason)
        if reason:
            fields["last_error"] = reason
        with db.transaction(self.path) as conn:
            conn.execute("UPDATE transfer_assets SET " + ",".join(key + "=?" for key in fields)
                         + " WHERE asset_id=?", (*fields.values(), asset))

    def _plan(self, root, local, exclude, purpose="input"):
        reply = self.agent.relay("/v1/transfers", dict(protocol_version=1, asset_id=root,
                               purpose=purpose, local=local, exclude=exclude))
        self.agent.store.accept_witness(reply.get("witness"))
        plan = reply.get("plan")
        if not isinstance(plan, list) or not 1 <= len(plan) <= MAX_PLAN_ASSETS:
            raise ClusterError("invalid_response", 502)
        seen = set()
        for item in plan:
            if (not isinstance(item, dict) or not artifacts.is_digest(item.get("asset_id"))
                    or item["asset_id"] in seen or item.get("state") not in ("local", "granted", "waiting")
                    or not isinstance(item.get("dependencies"), dict)):
                raise ClusterError("invalid_response", 502)
            if purpose == "input" and item.get("kind") in ("collection", "original_copy", *artifacts.EVALUATION_RESULTS) and any(
                    not artifacts.is_digest(dep) or dep not in seen for dep in item["dependencies"].values()):
                raise ClusterError("invalid_response", 502)
            seen.add(item["asset_id"])
        if plan[-1]["asset_id"] != root:
            raise ClusterError("invalid_response", 502)
        return plan

    def _exclusions(self):
        now = time.monotonic()
        with self.condition:
            for key in list(self.failures):
                if self.failures[key][1] <= now:
                    del self.failures[key]
            return [dict(asset_id=a, node_id=n, reason=value[0]) for (a,n),value in self.failures.items()]

    def _local_for_plan(self, root, known):
        candidates = set(self.cache.candidate_ids())
        if len(candidates) > NARROW_LOCAL:
            # Existing mappings are immutable for this hash. On its first request only,
            # use catalog metadata to narrow a large local library to the selected input.
            if len(known) == 1:
                # Ask for this one collection; a dataset or model root finds none and needs only itself.
                page = self.agent.relay(f"/v1/catalog?kind=collection&asset={root}&limit=1")
                if not page["assets"]:
                    page = self.agent.relay(f"/v1/catalog?kind=original_copy&asset={root}&limit=1")
                if not page["assets"] and self.agent.store.read().get("evaluation_version") == 1:
                    for kind in artifacts.EVALUATION_RESULTS:
                        page = self.agent.relay(f"/v1/catalog?kind={kind}&asset={root}&limit=1")
                        if page["assets"]:
                            break
                match = next((a for a in page["assets"] if a["asset_id"] == root), None)
                if match is not None:
                    known.update(match["dependencies"].values())
                    if match.get("kind") == "test_evaluation_arrays":
                        summary = match["dependencies"]["test_evaluation_result"]
                        page = self.agent.relay(f"/v1/catalog?kind=test_evaluation_result&asset={summary}&limit=1")
                        known.update(dep for item in page["assets"] if item["asset_id"] == summary
                                     for dep in item["dependencies"].values())
                    if len(known) > MAX_PLAN_ASSETS:
                        raise ClusterError("limit_exceeded")
            candidates.intersection_update(known)
        return sorted(key for key in candidates if self.cache.is_local(key))

    def _prepare(self, root):
        with db.transaction(self.path, write=False) as conn:
            known = {row[0] for row in conn.execute("""SELECT DISTINCT m.asset_id FROM transfer_members m
                JOIN transfer_requests r USING(request_id) WHERE r.asset_id=?""", (root,))}
        local = self._local_for_plan(root, known)
        excluded = [e for e in self._exclusions() if e["asset_id"] in known][-MAX_PLAN_ASSETS:]
        check_running()
        plan = self._plan(root, local, excluded)
        with self.condition, db.transaction(self.path) as conn:
            conn.execute("""UPDATE transfer_requests SET state='preparing',reason=NULL WHERE asset_id=?
                AND state NOT IN ('verified','local','failed')""", (root,))
            for pos, item in enumerate(plan):
                asset = item["asset_id"]
                conn.execute("""INSERT INTO transfer_assets(asset_id,kind,total_bytes) VALUES (?,?,?)
                    ON CONFLICT(asset_id) DO UPDATE SET kind=excluded.kind,total_bytes=excluded.total_bytes""",
                             (asset, item.get("kind"), item.get("bytes") or 0))
                conn.execute("""INSERT INTO transfer_members(request_id,asset_id,position)
                    SELECT request_id,?,? FROM transfer_requests WHERE asset_id=?
                    AND state NOT IN ('verified','local','failed')
                    ON CONFLICT(request_id,asset_id) DO UPDATE SET position=excluded.position""",
                             (asset,pos,root))
        for item in plan:
            if item["state"] == "waiting":
                reason = item.get("reason") or "no_provider"
                prior = next((e for e in reversed(excluded) if e["asset_id"] == item["asset_id"]), None)
                fields = {}
                if reason == "no_provider" and prior:
                    reason = prior["reason"]
                    fields["provider_node_id"] = prior["node_id"]
                elif reason == "no_provider":
                    # Permission changes also remove the replica from the coordinator's
                    # candidate set. Keep explaining that wait after the exclusion expires.
                    with db.transaction(self.path, write=False) as conn:
                        previous = conn.execute("SELECT reason FROM transfer_assets WHERE asset_id=?",
                                                (item["asset_id"],)).fetchone()
                    if previous and previous["reason"] == "provider_not_authorized":
                        reason = previous["reason"]
                self._mark(item["asset_id"], "waiting", reason, **fields)

        with ExitStack() as leases:
            self._execute_plan(root, plan, leases)

    def _pin(self, leases, asset):
        try:
            leases.enter_context(self.cache.lease(asset))
            return True
        except FileNotFoundError:
            return False

    def _execute_plan(self, root, plan, leases):
        # Capture all existing inputs before spending time on any missing member. Acquired
        # leases outlive each file download and the collection's final verification.
        pinned = {item["asset_id"] for item in plan if self._pin(leases, item["asset_id"])}
        for item in plan:
            if self.closed:
                return
            asset = item["asset_id"]
            if asset in pinned:
                if item["state"] == "local":
                    self._mark(asset, "local")
                continue
            if item["state"] != "granted":
                with db.transaction(self.path, write=False) as conn:
                    reason = conn.execute("SELECT reason FROM transfer_assets WHERE asset_id=?", (asset,)).fetchone()[0]
                self._blocked(root, asset, reason or "no_provider")
                return
            with self.condition:
                if asset in self.downloading:
                    self._finish(root, "waiting", "preparing")
                    return
                self.downloading.add(asset)
            try:
                if self._pin(leases, asset):
                    continue
                with db.connection_scope(self.path):
                    self._download(item)
                if not self._pin(leases, asset):
                    self._blocked(root, asset, "missing_dependency")
                    return
                with self.condition:
                    self.backoff.pop(root, None)
                    for key in [k for k in self.failures if k[0] == asset]:
                        del self.failures[key]
            except Exception as error:
                if self.closed:
                    return
                from .cache_validation import CacheValidationError
                reason = getattr(error, "reason", "transfer_failed")
                if isinstance(error, OSError):
                    reason = self._io_reason(error)
                failed = (isinstance(error, CacheValidationError) or
                          reason in {"limit_exceeded", "permission_denied", "certificate_revoked", "transfer_failed"})
                fields = dict(getattr(error, "details", {}))
                if reason == "insufficient_space" and "required_bytes" not in fields:
                    with db.transaction(self.path, write=False) as conn:
                        row = conn.execute("""SELECT total_bytes-received_bytes FROM transfer_assets
                            WHERE asset_id=?""", (asset,)).fetchone()
                    fields.update(required_bytes=max(0, row[0]),
                                  available_bytes=self.available(item["kind"], exclude=asset))
                member = getattr(error, "member_id", None)
                if member:
                    fields["member_id"] = member
                if reason in EXCLUDABLE:
                    node = item["provider"]["node_id"]
                    ttl = (max(3, self.interval * 4)
                           if reason in ("provider_unreachable", "provider_not_authorized") else 60)
                    with self.condition:
                        self.failures.pop((asset, node), None)
                        self.failures[(asset, node)] = reason, time.monotonic() + min(60, ttl)
                self._mark(asset, "failed" if failed else "waiting", reason, **fields)
                self._blocked(root, asset, reason, failed, immediate=reason in EXCLUDABLE)
                return
            finally:
                self.cache.release_space(asset)
                with self.condition:
                    self.downloading.discard(asset)
                    self.condition.notify_all()
        self._finish(root, "verified")

    def _blocked(self, root, asset, reason, failed=False, immediate=False):
        state = "failed" if failed else "waiting"
        if asset != root:
            self._mark(root, state, reason, member_id=asset)
        self._finish(root, state, reason, immediate)

    @contextmanager
    def _response(self, item, suffix, headers=None):
        from cryptography import x509
        from . import pki

        peer = item["provider"]
        host, port = transport.parse_endpoint(peer["endpoint"])
        with self.agent.lock:
            state = self.agent.store.read()
            name = state.get("next_key_name") if state.get("next_certificate") else state["key_name"]
            pem = state.get("next_certificate") or state["certificate"]
            identity = state["ca_certificate"], name, pem
            if self.client_identity != identity:
                context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
                context.sslsocket_class = _DownloadSocket
                context.check_hostname = False
                context.minimum_version = ssl.TLSVersion.TLSv1_2
                context.load_verify_locations(cadata=state["ca_certificate"])
                context.load_cert_chain(self.agent.cert_path(name, pem), self.agent.key_path(name))
                self.client_context, self.client_identity = context, identity
            context = self.client_context
        connection = http.client.HTTPSConnection(host, port, context=context, timeout=transport.TIMEOUT)
        sock = None
        try:
            try:
                check_running()
                connection.connect()
                sock = connection.sock
                with self.condition:
                    check_running()
                    # For Connection: close, getresponse() transfers socket ownership
                    # to HTTPResponse and immediately sets connection.sock to None.
                    self.sockets.add(sock)
                der = sock.getpeercert(binary_form=True)
                cert = x509.load_der_x509_certificate(der)
                if (not pki.matches_node(cert, peer["node_id"])
                        or hashlib.sha256(der).hexdigest() not in peer["certificate_sha256"]):
                    raise ClusterError("protocol_error", 502)
                request_headers = grant_headers(item["grant"], item["signature"])
                request_headers.update({"Connection": "close", **(headers or {})})
                connection.request("GET", "/v1/assets/" + item["asset_id"] + "/" + suffix, headers=request_headers)
                sock.setblocking(False)
                response = connection.getresponse()
            except (ValueError, x509.ExtensionNotFound, ssl.SSLCertVerificationError):
                raise ClusterError("protocol_error", 502) from None
            except (OSError, http.client.HTTPException):
                raise ClusterError("provider_unreachable", 503) from None
            with response:
                yield response
        finally:
            connection.close()
            with self.condition:
                self.sockets.discard(sock)

    @staticmethod
    def _read(response, n):
        try:
            return response.read(n)
        except (OSError, http.client.HTTPException):
            raise ClusterError("provider_unreachable", 503) from None

    def _manifest(self, item):
        from .cache_validation import CacheValidationError, MAX_MANIFEST, check_limits

        asset = item["asset_id"]
        with self._response(item, "manifest") as response:
            if response.status != 200:
                raise _response_error(response)
            size = _length(response)
            if size > MAX_MANIFEST:
                raise ClusterError("limit_exceeded")
            if response.headers.get_content_type() != "application/json" or response.headers.get("ETag") != f'"{asset}"':
                raise ClusterError("protocol_error", 502)
            response.length = None  # Connection: close lets us detect bytes beyond the declared length.
            wire = self._read(response, size + 1)
            metric = "view" if item.get("grant", {}).get("purpose") == "view" else "manifest"
            record_bytes(self.path, "received", metric, item["provider"]["node_id"], asset, len(wire))
            try:
                if len(wire) != size:
                    raise ValueError
                manifest = artifacts.read_asset_manifest(wire, expected_asset_id=asset)
                if (any(manifest[k] != item[k] for k in ("kind", "schema", "dependencies"))
                        or len(manifest["files"]) != item["files"]
                        or sum(f["bytes"] for f in manifest["files"]) != item["bytes"]):
                    raise ValueError
            except (ValueError, TypeError, KeyError):
                if (item["kind"] in ("test_evaluation_result", "test_evaluation_arrays", "original_copy")
                        and hashlib.sha256(wire).hexdigest() == asset):
                    # Every replica of this content address has the same invalid manifest.
                    raise CacheValidationError("protocol_error") from None
                raise ClusterError("protocol_error", 502) from None
            check_limits(manifest)
            return wire, manifest

    def _reserve(self, asset, required, kind="dataset"):
        self.cache.reserve_space(asset, required, kind)

    def available(self, kind=None, *, exclude=None):
        return self.cache.transfer_available(kind, exclude=exclude)

    def _download(self, item):
        from .cache_validation import MAX_BYTES, MAX_FILES

        asset, node = item["asset_id"], item["provider"]["node_id"]
        if item["files"] > MAX_FILES or item["bytes"] > MAX_BYTES:
            raise ClusterError("limit_exceeded")
        with db.transaction(self.path) as conn:
            row = conn.execute("SELECT * FROM transfer_assets WHERE asset_id=?", (asset,)).fetchone()
            if row["state"] in ("verified", "local"):
                conn.execute("DELETE FROM transfer_files WHERE asset_id=?", (asset,))
                conn.execute("UPDATE transfer_assets SET publish_ready=0,received_bytes=0 WHERE asset_id=?", (asset,))
            conn.execute("""UPDATE transfer_assets SET provider_changes=provider_changes+?,
                provider_node_id=?,state='preparing',reason=NULL,member_id=NULL WHERE asset_id=?""",
                         (int(row["provider_node_id"] not in (None,node)),node,asset))
            progress = conn.execute("SELECT COALESCE(sum(completed),0) FROM transfer_files WHERE asset_id=?",
                                    (asset,)).fetchone()[0]
            ready = conn.execute("SELECT publish_ready FROM transfer_assets WHERE asset_id=?", (asset,)).fetchone()[0]
        self._reserve(asset, max(0, item["bytes"] - progress), item["kind"])
        wire, manifest = self._manifest(item)
        if not ready:
            with db.transaction(self.path, write=False) as conn:
                progress = {r["file_index"]: r for r in conn.execute(
                    "SELECT * FROM transfer_files WHERE asset_id=?", (asset,))}
            files = []
            for i, spec in enumerate(manifest["files"]):
                path = self.cache.file_path(asset, i, item["kind"])
                prev = progress.get(i)
                offset = 0
                if prev and prev["etag"] == spec["sha256"] and path.is_file():
                    offset = min(prev["completed"], path.stat().st_size, spec["bytes"])
                done = bool(prev and prev["verified"] and offset == spec["bytes"] and path.is_file())
                files.append((i, spec, path, offset, done))
            self._reserve(asset, sum(s["bytes"] - offset for _,s,_,offset,_ in files), item["kind"])
            self._mark(asset, "downloading", received_bytes=sum(r[3] for r in files),
                       available_bytes=None, required_bytes=None)
            self._download_files(item, [entry[:4] for entry in files if not entry[4]])
            with db.transaction(self.path) as conn:
                conn.execute("UPDATE transfer_assets SET publish_ready=1 WHERE asset_id=?", (asset,))
        self._mark(asset, "verifying")
        self.cache.publish(asset, wire, item["origin"])
        with db.transaction(self.path) as conn:
            conn.execute("""UPDATE transfer_assets SET state='verified',reason=NULL,publish_ready=0,
                received_bytes=total_bytes,required_bytes=NULL,available_bytes=NULL WHERE asset_id=?""", (asset,))
            conn.execute("DELETE FROM transfer_files WHERE asset_id=?", (asset,))

    def _download_files(self, item, pending):
        # Keep a single request in flight for small assets. All larger transfers
        # share four slots, including simultaneous downloads with a common provider.
        if len(pending) < PARALLEL_FILE_THRESHOLD:
            for entry in pending:
                check_running()
                self._file(item, *entry)
            return
        # Validate the first file response before opening the other streams.
        self._file(item, *pending[0])
        entries = iter(pending[1:])
        lock = threading.Lock()
        stopped = threading.Event()

        def receive():
            with cancel_on_stop(self.stop), db.connection_scope(self.path):
                while not stopped.is_set():
                    check_running()
                    with lock:
                        entry = next(entries, None)
                    if entry is None:
                        return
                    try:
                        self._file(item, *entry)
                    except BaseException:
                        stopped.set()
                        raise

        workers = [self.files.submit(receive) for _ in range(FILE_WORKERS)]
        # Quiesce every file before reporting a provider failure or retrying.
        wait(workers)
        for worker in workers:
            worker.result()

    def _save(self, asset, index, etag, offset, verified, peer, received):
        with self.progress_lock, db.transaction(self.path) as conn:
            prev = conn.execute("SELECT completed FROM transfer_files WHERE asset_id=? AND file_index=?",
                                (asset,index)).fetchone()
            conn.execute("""INSERT INTO transfer_files VALUES (?,?,?,?,?) ON CONFLICT(asset_id,file_index)
                DO UPDATE SET completed=excluded.completed,etag=excluded.etag,verified=excluded.verified""",
                         (asset, index, etag, offset, int(verified)))
            conn.execute("UPDATE transfer_assets SET received_bytes=received_bytes+? WHERE asset_id=?",
                         (offset - (prev[0] if prev else 0), asset))
            if received:
                conn.execute("""INSERT INTO transfer_metrics VALUES ('received','payload',?,?,?)
                    ON CONFLICT(direction,kind,peer_node_id,asset_id) DO UPDATE SET bytes=bytes+excluded.bytes""",
                             (peer,asset,received))

    def _file(self, item, index, spec, path, offset, *, checkpoint=None):
        size, digest = spec["bytes"], spec["sha256"]
        tag = f'"{digest}"'
        try:
            self._receive_file(item, index, path, offset, size, digest, tag, checkpoint)
        except ClusterError as error:
            if error.reason == "hash_mismatch":
                path.unlink(missing_ok=True)
            raise

    def _receive_file(self, item, index, path, offset, size, digest, tag, report=None):
        asset, node = item["asset_id"], item["provider"]["node_id"]
        received = 0
        with path.open("r+b" if path.exists() else "w+b", buffering=0) as output:
            output.truncate(offset)
            output.seek(offset)
            def checkpoint(verified=False):
                nonlocal received
                output.flush()
                os.fsync(output.fileno())
                if report is None:
                    self._save(asset,index,digest,output.tell(),verified,node,received)
                else:
                    report(output.tell(), received)
                received = 0
            def reset():
                output.seek(0)
                output.truncate()
                checkpoint()
            try:
                headers = {"Range": f"bytes={offset}-", "If-Range": tag} if offset else {}
                with self._response(item, f"files/{index}", headers) as response:
                    if response.status == 416 and offset:
                        if (offset == size and response.headers.get("Content-Range") == f"bytes */{size}"
                                and _hash_file(path) == digest):
                            checkpoint(verified=True)
                            return
                        reset()
                    elif response.status in (200,206):
                        if (response.status == 206 and
                                (not offset or response.headers.get("Content-Range") != f"bytes {offset}-{size-1}/{size}")):
                            reset()
                            raise ClusterError("protocol_error", 502)
                        if response.status == 200:
                            if offset:
                                reset()
                            offset = 0
                        if (response.headers.get_content_type() != "application/octet-stream"
                                or response.headers.get("ETag") != tag or _length(response) != size-offset):
                            reset()
                            raise ClusterError("protocol_error", 502)
                        if offset and report is None:
                            with db.transaction(self.path) as conn:
                                conn.execute("UPDATE transfer_assets SET resume_count=resume_count+1 WHERE asset_id=?",
                                             (asset,))
                        response.length = None
                        until_checkpoint = time.monotonic() + .25
                        persisted = offset
                        while output.tell() < size:
                            if self.closed:
                                raise ClusterError("interrupted", 503)
                            block = self._read(response, min(BLOCK, size-output.tell()))
                            if not block:
                                raise ClusterError("provider_unreachable", 503)
                            received += len(block)
                            if output.write(block) != len(block):
                                raise OSError(errno.ENOSPC, "short write")
                            if (output.tell()-persisted >= CHECKPOINT or time.monotonic() >= until_checkpoint
                                    or (not persisted and output.tell() < size)):
                                checkpoint()
                                persisted = output.tell()
                                until_checkpoint = time.monotonic() + .25
                        extra = self._read(response, 1)
                        if extra:
                            received += len(extra)
                            reset()
                            raise ClusterError("protocol_error", 502)
                        if _hash_file(path) != digest:
                            reset()
                            raise ClusterError("hash_mismatch", 409)
                        checkpoint(verified=True)
                        return
                    else:
                        raise _response_error(response)
            finally:
                if received or output.tell() != offset and output.tell() < size:
                    try:
                        checkpoint()
                    finally:
                        if received:
                            record_bytes(self.path, "received", "payload", node, asset, received)
        # A 416 for a truncated or corrupt partial file requires a new full request.
        self._receive_file(item, index, path, 0, size, digest, tag)
