"""실행 노드의 영구 수령 커서, 시도 예약 및 순서가 있는 보고 원장."""

from contextlib import contextmanager
from contextvars import ContextVar
import json
import sqlite3
import threading
import time
from uuid import uuid4

from ..training_readiness import node_readiness
from . import db
from .errors import ClusterError

SCHEMA = """
CREATE TABLE execution_inbox(
 attempt_id TEXT PRIMARY KEY, job_id TEXT NOT NULL, number INTEGER NOT NULL,
 fence INTEGER NOT NULL, local_id TEXT NOT NULL UNIQUE, issuer_node_id TEXT NOT NULL,
 kind TEXT NOT NULL, spec BLOB NOT NULL, request_sha256 TEXT NOT NULL, upload_id TEXT,
 transfer_request_id TEXT, state TEXT NOT NULL, phase TEXT, reason TEXT, cancel_requested INTEGER NOT NULL DEFAULT 0,
 created_at REAL NOT NULL, updated_at REAL NOT NULL);
CREATE TABLE execution_outbox(
 attempt_id TEXT NOT NULL REFERENCES execution_inbox, event_seq INTEGER NOT NULL,
 payload TEXT NOT NULL, sent INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(attempt_id,event_seq));
CREATE TABLE execution_cursor(id INTEGER PRIMARY KEY CHECK(id=1), delivery_seq INTEGER NOT NULL,
 session_id TEXT);
INSERT INTO execution_cursor VALUES(1,0,NULL);
CREATE TABLE submissions(request_id TEXT PRIMARY KEY, body_sha256 TEXT NOT NULL, spec BLOB NOT NULL,
 request_sha256 TEXT NOT NULL, target_node_id TEXT NOT NULL, kind TEXT NOT NULL, job_id TEXT,
 state TEXT NOT NULL, created_at REAL NOT NULL, updated_at REAL NOT NULL);
CREATE TABLE job_inputs(job_id TEXT NOT NULL,asset_id TEXT NOT NULL,kind TEXT NOT NULL,
 local_id TEXT NOT NULL,PRIMARY KEY(job_id,asset_id));
"""

FINISHED = {"succeeded", "failed", "cancelled", "stale"}
_control = ContextVar("cluster_execution_round", default=None)


class ControlScopeChanged(Exception):
    """An earlier heartbeat's execution round can no longer change this journal."""


@contextmanager
def control_round(agent, scope):
    token = _control.set((agent, scope))
    try:
        yield
    finally:
        _control.reset(token)


def check_control_scope(*, state=None, conn=None):
    guard = _control.get()
    if guard is not None:
        agent, expected = guard
        current = state if state is not None else agent.store._read(conn)
        if agent.execution_scope(current) != expected:
            raise ControlScopeChanged


def _temporary_storage_error(error):
    if isinstance(error, PermissionError):
        return getattr(error, "winerror", None) in (5, 32, 33)
    if isinstance(error, sqlite3.OperationalError):
        code = getattr(error, "sqlite_errorcode", 0) & 0xff
        return code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED) or str(error).lower() in (
            "database is locked", "database table is locked", "database is busy", "database schema is locked")
    return False


class Execution:
    def __init__(self, runtime):
        self.runtime = runtime
        self.path = runtime.agent.store.path
        self.session_id = runtime.agent.session_id
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.thread = None
        self.initial_journal = None
        self.storage_errors = {}
        with db.transaction(self.path) as conn:
            conn.execute("UPDATE execution_cursor SET session_id=?", (self.session_id,))

    def rows(self, *, active_only=False):
        with db.transaction(self.path, write=False) as conn:
            query = "SELECT * FROM execution_inbox"
            if active_only:
                query += """ WHERE state NOT IN ('succeeded','failed','cancelled','stale') AND attempt_id NOT IN
                    (SELECT value FROM json_each((SELECT document FROM agent_state),'$.recovery_holds'))"""
            rows = [dict(row) for row in conn.execute(query + " ORDER BY created_at")]
        for row in rows:
            row["spec"] = json.loads(row["spec"])
        return rows

    def registered_ids(self):
        with db.transaction(self.path, write=False) as conn:
            return {row[0] for row in conn.execute("SELECT local_id FROM execution_inbox WHERE state "
                        "NOT IN ('succeeded','failed','cancelled','stale') AND attempt_id NOT IN "
                        "(SELECT value FROM json_each((SELECT document FROM agent_state),'$.recovery_holds'))")}

    def active(self):
        with db.transaction(self.path, write=False) as conn:
            return [dict(row) for row in conn.execute("""
                SELECT attempt_id,fence FROM execution_inbox i WHERE state!='stale' AND
                (state NOT IN ('succeeded','cancelled','failed') OR EXISTS
                (SELECT 1 FROM execution_outbox o WHERE o.attempt_id=i.attempt_id AND sent=0))
                ORDER BY created_at""")]

    def classify(self):
        with db.transaction(self.path, write=False) as conn:
            states = dict(conn.execute("SELECT state,COUNT(*) FROM execution_inbox GROUP BY state"))
            pending = conn.execute("SELECT COUNT(*) FROM execution_outbox WHERE sent=0").fetchone()[0]
        self.initial_journal = {"inbox_by_state": states, "pending_events": pending}
        return self.initial_journal

    def status(self):
        with db.transaction(self.path, write=False) as conn:
            inbox = [dict(r) for r in conn.execute("""SELECT job_id,attempt_id,number,fence,
                local_id,state,phase,reason,updated_at FROM execution_inbox ORDER BY created_at DESC""")]
            receipts = [dict(r) for r in conn.execute("""SELECT request_id,request_sha256,
                target_node_id,kind,job_id,state,updated_at FROM submissions ORDER BY created_at DESC""")]
        return {"inbox": inbox, "submissions": receipts, "initial_journal": self.initial_journal}

    def _append(self, conn, key, state, local_state=None, **fields):
        previous = conn.execute("SELECT event_seq,payload FROM execution_outbox WHERE attempt_id=? "
                                "ORDER BY event_seq DESC LIMIT 1", (key,)).fetchone()
        event = {"state": state, **{k: v for k, v in fields.items() if v is not None}}
        if previous:
            old = json.loads(previous["payload"])
            old.pop("seq")
            if old == event:
                return
        seq = previous["event_seq"] + 1 if previous else 1
        event["seq"] = seq
        conn.execute("INSERT INTO execution_outbox(attempt_id,event_seq,payload) VALUES(?,?,?)",
                     (key, seq, json.dumps(event, ensure_ascii=False, allow_nan=False)))
        conn.execute("UPDATE execution_inbox SET state=?, phase=?, reason=?, updated_at=? WHERE attempt_id=?",
                     (local_state or state, fields.get("phase"), fields.get("reason"), time.time(), key))

    def event(self, attempt, state, **fields):
        with db.transaction(self.path) as conn:
            key = attempt["attempt_id"]
            current = conn.execute("SELECT state FROM execution_inbox WHERE attempt_id=?", (key,)).fetchone()
            if current[0] not in FINISHED:
                self._append(conn, key, state, **fields)
        if state in FINISHED:
            self.storage_errors.pop(key, None)
            if attempt["kind"] == "collection":
                self.runtime.wake.set()

    @contextmanager
    def _control_transaction(self):
        # Generation adoption resets the outbox in this same SQLite database.
        # Fence response/commit races in the transaction that applies the reply.
        with db.transaction(self.path) as conn:
            check_control_scope(conn=conn)
            yield conn

    def reserve(self, response):
        """같은 트랜잭션에 시도별 로컬 ID, 첫 이벤트, 수령 커서를 기록한다."""
        with self._control_transaction() as conn:
            for item in response["attempts"]:
                key = item["attempt_id"]
                existing = conn.execute("SELECT fence,request_sha256 FROM execution_inbox WHERE attempt_id=?",
                                        (key,)).fetchone()
                if existing:
                    if tuple(existing) != (item["fence"], item["request_sha256"]):
                        raise ClusterError("invalid_response", 502)
                else:
                    spec = item["spec"]
                    inputs = spec.get("inputs") if isinstance(spec, dict) else None
                    external = isinstance(inputs, dict) and "trajectory" in inputs
                    now = time.time()
                    conn.execute("""INSERT INTO execution_inbox(attempt_id,job_id,number,fence,
                        local_id,issuer_node_id,kind,spec,request_sha256,upload_id,state,created_at,updated_at)
                        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (key, item["job_id"], item["number"], item["fence"], uuid4().hex,
                         item["issuer_node_id"], item["kind"], json.dumps(spec, ensure_ascii=False),
                         item["request_sha256"], uuid4().hex if external else None,
                         "reserved", now, now))
                    self._append(conn, key, "accepted", local_state="reserved")
                if item["cancel_requested"]:
                    conn.execute("UPDATE execution_inbox SET cancel_requested=1 WHERE attempt_id=?", (key,))
            conn.execute("UPDATE execution_cursor SET delivery_seq=MAX(delivery_seq,?)", (response["cursor"],))
            self._notices(conn, response["cancels"], response["stale"])

    @staticmethod
    def _notices(conn, cancels, stale):
        conn.executemany("UPDATE execution_inbox SET cancel_requested=1 WHERE attempt_id=?", [(k,) for k in cancels])
        conn.executemany("UPDATE execution_inbox SET state='stale' WHERE attempt_id=?", [(k,) for k in stale])

    def notices(self, replies):
        if replies:
            resumed = set()
            with self.lock, self._control_transaction() as conn:
                held = {r[0] for r in conn.execute("SELECT value FROM json_each((SELECT document FROM agent_state),'$.recovery_holds')")}
                pending = held.difference(r["attempt_id"] for r in replies)
                pending.update(r["attempt_id"] for r in replies if r["state"] == "unreconciled")
                if held != pending:
                    validated = [r["attempt_id"] for r in replies
                                 if r["attempt_id"] in held and r["state"] in ("ok", "cancel_requested")]
                    resumed = {r[0] for r in conn.execute("SELECT local_id FROM execution_inbox WHERE attempt_id IN "
                        "(SELECT value FROM json_each(?))", (json.dumps(validated),))}
                    conn.execute("UPDATE agent_state SET document=json_set(document,'$.recovery_holds',json(?))",
                                 (json.dumps(sorted(pending)),))
                self._notices(conn, [r["attempt_id"] for r in replies if r["state"] == "cancel_requested"],
                              [r["attempt_id"] for r in replies if r["state"] in ("stale", "unknown_attempt")])
            if resumed:
                self.runtime.store.resume_cluster(resumed)

    def claim(self):
        with db.transaction(self.path, write=False) as conn:
            cursor = conn.execute("SELECT delivery_seq FROM execution_cursor").fetchone()[0]
        active = self.active()
        busy = self.runtime.store.generation_busy()
        from .resources import TRAINING_OVERHEAD_MIB
        training = getattr(self.runtime, "training", None)
        readiness = node_readiness(self.runtime.store, training)
        ledger = getattr(self.runtime.store, "resources", None)
        free_train = (readiness["state"] != "unavailable" and training is not None and ledger is not None
                      and not training.training_busy() and ledger.available(1, TRAINING_OVERHEAD_MIB))
        draining = self.runtime.agent.store.read().get("local_drain", False)
        response = self.runtime.agent.relay("/v1/claims", dict(protocol_version=1, session_id=self.session_id,
            cursor=cursor, active=active, free={"generate": int(not busy and not draining), "train": int(free_train and not draining)}))
        if response["attempts"] or response["stale"] or response["cancels"] or response["cursor"] > cursor:
            with self.lock:
                self.reserve(response)

    def _send(self, row, events):
        return self.runtime.agent.relay(f"/v1/attempts/{row['attempt_id']}/events", dict(protocol_version=1,
            session_id=self.session_id, fence=row["fence"], local_id=row["local_id"], events=events))

    def verify_reservations(self):
        """A moved installation must not restart an older copy of a centrally finished reservation."""
        for row in self.rows(active_only=True):
            key = row["attempt_id"]
            with db.transaction(self.path, write=False) as conn:
                first = conn.execute("SELECT payload FROM execution_outbox WHERE attempt_id=? AND event_seq=1",
                                     (key,)).fetchone()
                local_seq = conn.execute("SELECT MAX(event_seq) FROM execution_outbox WHERE attempt_id=?", (key,)).fetchone()[0]
            if first is None:
                raise ClusterError("cluster_state_incomplete", 503)
            try:
                confirmed = self._send(row, [json.loads(first[0])])
            except ClusterError as err:
                if err.reason not in ("unknown_attempt","stale_fence","attempt_terminal","local_id_mismatch","event_conflict"):
                    raise
                stale = True
            else:
                stale = confirmed["last_seq"] > local_seq or confirmed["job_status"] in FINISHED
            if stale:
                self.notices([{"attempt_id":key,"state":"stale"}])

    def flush(self):
        """DB 접근을 끝낸 뒤 TLS로 보낸다. 로컬 워커의 진행은 연결에 의존하지 않는다."""
        with db.transaction(self.path, write=False) as conn:
            pending = conn.execute("""SELECT DISTINCT i.attempt_id,i.fence,i.local_id FROM
                execution_inbox i JOIN execution_outbox o USING(attempt_id) WHERE i.state!='stale' AND o.sent=0
                AND i.attempt_id NOT IN (SELECT value FROM json_each((SELECT document FROM agent_state),'$.recovery_holds'))""").fetchall()
        for row in pending:
            key = row["attempt_id"]
            with db.transaction(self.path, write=False) as conn:
                batch = [json.loads(r[0]) for r in conn.execute("SELECT payload FROM execution_outbox "
                    "WHERE attempt_id=? AND sent=0 ORDER BY event_seq LIMIT 8", (key,))]
            if not batch:
                continue
            try:
                result = self._send(row, batch)
            except ClusterError as err:
                if err.reason == "unreconciled":
                    continue
                if err.reason == "event_gap":
                    expected = err.details["expected_seq"]
                    with self._control_transaction() as conn:
                        conn.execute("UPDATE execution_outbox SET sent=(event_seq<?) WHERE attempt_id=?", (expected, key))
                elif err.reason in ("stale_fence", "attempt_terminal"):
                    self.notices([{"attempt_id": key, "state": "stale"}])
                else:
                    raise
                continue
            with self._control_transaction() as conn:
                conn.execute("UPDATE execution_outbox SET sent=1 WHERE attempt_id=? AND event_seq<=?",
                             (key, min(result["last_seq"], batch[-1]["seq"])))
                if result["cancel_requested"]:
                    self._notices(conn, [key], [])

    def advance(self, row):
        from . import executors
        from .artifact_scanners import _public_error

        if row["kind"] == "collection":
            from .collection_exec import advance
            if row["state"] == "reserved":
                with db.transaction(self.path, write=False) as conn:
                    sent = conn.execute("SELECT sent FROM execution_outbox WHERE attempt_id=? AND event_seq=1",
                                        (row["attempt_id"],)).fetchone()[0]
                if not sent:
                    return
            advance(self, row)
            return

        store, prepare, publish = executors.for_kind(self.runtime, row["kind"])
        local_id = row["local_id"]
        record = store.find_cluster(local_id)
        if record is not None:
            cluster = record.get("cluster") or {}
            if (cluster.get("attempt_id"), cluster.get("request_sha256")) != (row["attempt_id"], row["request_sha256"]):
                raise ClusterError("local_id_mismatch")
        from .jobs import TRAINING
        training = row["kind"] in TRAINING
        batch = row["kind"] == "generate_batch"
        if row["cancel_requested"]:
            if record is None or (not training and not batch and store.cancel_queued(local_id)):
                self.event(row, "cancelled")
                return
            if batch and store.cancel(local_id):
                record = store.find_cluster(local_id)
            if training and record["status"] in ("queued", "running", "cancelled"):
                if not store.cancel_cluster(local_id):
                    return
                record = store.find_cluster(local_id)
        if record is None:
            if row["state"] == "reserved":
                with db.transaction(self.path, write=False) as conn:
                    if not conn.execute("SELECT sent FROM execution_outbox WHERE attempt_id=? AND event_seq=1",
                                        (row["attempt_id"],)).fetchone()[0]:
                        return
                self.event(row, "preparing", phase="input_check")
            elif row["state"] not in ("preparing",):
                raise ClusterError("local_record_missing")
            pending = prepare(self.runtime, row)
            if pending is not None:
                self.event(row, "preparing", **pending)
            else:
                self.event(row, "preparing", phase="local_queue", local_state="registered")
            return
        if row["state"] in ("reserved", "preparing"):
            self.event(row, "preparing", phase="local_queue", local_state="registered")
        if training:
            self._advance_training(row, record, publish)
            return
        if batch:
            self._advance_batch(row, record, publish)
            return
        status = record["status"]
        if status == "queued":
            ledger = getattr(store, "resources", None)
            waiting = ledger.waiting_for(local_id) if ledger else None
            if waiting:
                self.event(row, "preparing", phase="local_queue", local_state="registered",
                           reason="resource_wait", summary=waiting)
        elif status == "failed":
            if record.get("cancelled"):
                self.event(row, "cancelled")
            else:
                reason = record.get("reason") or ("interrupted" if record.get("interrupted") else "generation_failed")
                self.event(row, "failed", reason=reason, summary={"error": _public_error(record.get("error"))})
        elif status == "running":
            if row["state"] != "running" or time.time() - row["updated_at"] >= 1:
                detail = store.get(local_id, summary=False)
                self.event(row, "running", stage=detail["stage"], progress=detail["progress"])
        elif status == "done":
            if row["state"] != "publishing":
                if row["state"] != "running":
                    self.event(row, "running", stage="done", progress=100)
                self.event(row, "publishing")
                return
            result = publish(self.runtime, row)
            if result is not None:
                self.event(row, "succeeded", **result)

    def _advance_batch(self, row, record, publish):
        from .artifact_scanners import _public_error
        from .executors import batch_counts

        status = record["status"]
        summary = {"batch": batch_counts(record)}
        if status in ("running", "paused"):
            # Report changed counts at most every few seconds; identical events are not resent.
            if row["state"] != "running" or time.time() - row["updated_at"] >= 5:
                counts = summary["batch"]
                self.event(row, "running", stage="paused" if status == "paused" else "generating",
                           progress=round(100 * counts["done"] / max(1, counts["total"]), 3), summary=summary)
        elif status == "failed":
            self.event(row, "failed", reason="generation_failed",
                       summary={**summary, "error": _public_error(record.get("error"))})
        elif status == "cancelled":
            self.event(row, "cancelled", summary=summary)
        elif status == "done":
            if row["state"] != "publishing":
                if row["state"] != "running":
                    self.event(row, "running", stage="done", progress=100, summary=summary)
                self.event(row, "publishing")
                return
            result = publish(self.runtime, row)
            if result is not None:
                self.event(row, "succeeded", **result)

    def _advance_training(self, row, record, publish):
        from .training_exec import progress

        status = record["status"]
        children = record.get("jobs", [record])
        if status == "queued":
            ledger = self.runtime.store.resources
            waiting = next((info for child in children if (info := ledger.waiting_for(child["id"]))), None)
            reason, summary = None, None
            if waiting:
                reason, summary = "resource_wait", waiting
            else:
                preceding = self.runtime.training.queue_predecessor(record["id"])
                if preceding is not None:
                    reason, summary = "training_queue", {"preceding_local_id": preceding}
            self.event(row, "preparing", phase="local_queue", local_state="registered", reason=reason, summary=summary)
        elif status == "running":
            if row["state"] != "running" or time.time() - row["updated_at"] >= 1:
                self.event(row, "running", summary=progress(record))
        elif status in ("done", "failed", "cancelled"):
            if not self.runtime.training.settled(record["id"]):
                return
            if row["state"] != "publishing":
                if status == "done" and row["state"] != "running":
                    self.event(row, "running", summary=progress(record))
                self.event(row, "publishing")
                return
            outcome = publish(self.runtime, row)
            if outcome is not None:
                reason = None
                if status == "failed":
                    reason = ("resource_exceeds_budget" if any(c.get("reason") == "resource_exceeds_budget"
                                                               for c in children) else "training_failed")
                self.event(row, "succeeded" if status == "done" else status, reason=reason, **outcome)

    def reconcile(self):
        with self.lock:
            for row in self.rows(active_only=True):
                try:
                    self.advance(row)
                except ClusterError as err:
                    summary = err.details or ({"error": str(err)} if row["kind"] == "collection" else None)
                    self.event(row, "failed", reason=err.reason, summary=summary)
                except (ValueError, OSError, KeyError, sqlite3.OperationalError) as err:
                    transient = _temporary_storage_error(err)
                    key = row["attempt_id"]
                    now = time.monotonic()
                    elapsed, last = self.storage_errors.get(key, (0, None))
                    elapsed += now - last if last is not None else 0
                    if transient and elapsed < 60:
                        self.storage_errors[key] = elapsed, now
                        continue
                    self.event(row, "failed", reason="local_storage_error")
                    self.storage_errors.pop(key, None)
                else:
                    key = row["attempt_id"]
                    if key in self.storage_errors:
                        elapsed, last = self.storage_errors[key]
                        self.storage_errors[key] = elapsed + (time.monotonic() - last if last is not None else 0), None

    def start(self):
        def observe():
            while not self.stop.wait(.25):
                if self.runtime.execution_state() == "open":
                    try:
                        self.reconcile()
                    except (sqlite3.OperationalError, OSError):
                        # Another SQLite writer or a file reader can briefly hold the journal.
                        self.stop.wait(1)
        thread = threading.Thread(target=observe, name="cluster-execution", daemon=True)
        thread.start()
        self.thread = thread

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join()
