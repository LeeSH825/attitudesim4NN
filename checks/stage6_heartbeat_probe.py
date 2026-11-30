"""Opt-in measurements inside loopback test servers. Frames contain only source locations."""
from functools import wraps
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
import threading
from time import monotonic


def install(folder, number):
    from checks.stage0_runtime import safe_state
    from stage2_web.cluster import agent, cache, coordinator, db, execution, operations, provider, runtime

    output = safe_state(folder)
    output.mkdir(parents=True, exist_ok=True)
    stream = (output / f"node-{number}-{os.getpid()}.jsonl").open("x", encoding="utf8", buffering=1)
    writer = threading.Lock()
    local = threading.local()
    observation = {"sent": None, "thread": None, "closed": False}
    arrivals = {}
    source_name = re.compile(r"[a-zA-Z0-9_.<>-]+\Z")

    def record(event, at=None, **fields):
        row = dict(event=event, t=monotonic() if at is None else at, **fields)
        line = json.dumps(row, separators=(",", ":")) + "\n"
        with writer:
            stream.write(line)

    def snapshot(now, gap, event):
        stacks = {}
        for ident, frame in sys._current_frames().items():
            entries = []
            while frame is not None:
                filename = os.path.basename(frame.f_code.co_filename)
                name = frame.f_code.co_name
                entries.append(f"{filename if source_name.fullmatch(filename) else 'python'}:{frame.f_lineno} "
                               f"{name if source_name.fullmatch(name) else 'function'}")
                frame = frame.f_back
            stacks[str(ident)] = entries
        record(event, now, gap=gap, heartbeat_thread=observation["thread"], stacks=stacks)

    def monitor():
        sampled = 0
        while not observation["closed"]:
            threading.Event().wait(.10)
            now, sent = monotonic(), observation["sent"]
            if sent is not None and now - sent > 1 and now - sampled > .5 and not observation["closed"]:
                snapshot(now, now - sent, "gap_frames")
                sampled = now

    def tag(node_id):
        return sha256(node_id.encode("ascii")).hexdigest()[:16]

    def bind(cls, name, wrapper):
        original = getattr(cls, name)
        setattr(cls, name, wraps(original)(wrapper(original)))

    def tick(original):
        def measured(self):
            observation["thread"] = threading.get_ident()
            local.tick = True
            started = monotonic()
            record("tick_start", started)
            try:
                return original(self)
            finally:
                local.tick = False
                record("tick_end", duration=monotonic() - started)
        return measured

    class MeasuredLock:
        def __init__(self, lock):
            self.lock = lock

        def acquire(self, *args, **kwargs):
            before = monotonic()
            result = self.lock.acquire(*args, **kwargs)
            if getattr(local, "tick", False):
                record("tick_lock", duration=monotonic() - before)
            return result

        def release(self):
            self.lock.release()

        def __enter__(self):
            return self.acquire()

        def __exit__(self, *args):
            self.release()

    def init(original):
        def measured(self, *args, **kwargs):
            original(self, *args, **kwargs)
            self.lock = MeasuredLock(self.lock)
            self.capabilities = phase("capabilities")(self.capabilities)
        return measured

    def phase(name):
        def wrap(original):
            @wraps(original)
            def measured(*args, **kwargs):
                started = monotonic()
                try:
                    return original(*args, **kwargs)
                finally:
                    record(name, started, duration=monotonic() - started)
            return measured
        return wrap

    def request(original):
        def measured(self, state, path, *args, **kwargs):
            if path != "/v1/heartbeat":
                result = original(self, state, path, *args, **kwargs)
                if path.endswith("/events") and args:
                    for event in args[0].get("events", ()):
                        if event.get("state") == "succeeded":
                            record("job_completed", peer=tag(state["node_id"]))
                return result
            started = monotonic()
            previous = observation["sent"]
            if previous is not None and started - previous > 1:
                snapshot(started, started - previous, "send_gap_frames")
            observation["sent"] = started
            record("send", started, peer=tag(state["node_id"]), gap=started-previous if previous else None)
            try:
                return original(self, state, path, *args, **kwargs)
            finally:
                record("send_end", duration=monotonic() - started)
        return measured

    def dispatch(original):
        def measured(self, method, path, body, peer_der):
            if (method, path) != ("POST", "/v1/heartbeat"):
                return original(self, method, path, body, peer_der)
            local.db_wait = 0.
            local.peer = None
            started = monotonic()
            try:
                return original(self, method, path, body, peer_der)
            finally:
                record("coord_dispatch", started, duration=monotonic()-started,
                       db_wait=local.db_wait, peer=local.peer)
                del local.db_wait
        return measured

    def received(original):
        def measured(self, conn, cfg, node, cert, body):
            local.peer = tag(node["node_id"])
            result = original(self, conn, cfg, node, cert, body)
            # The authenticated heartbeat has updated last_seen in this transaction.
            now = monotonic()
            previous = arrivals.get(local.peer)
            arrivals[local.peer] = now
            record("coord_seen", now, peer=local.peer, gap=now-previous if previous else None)
            return result
        return measured

    class TimedBegin:
        def __init__(self, conn):
            self.conn = conn

        def __getattr__(self, key):
            return getattr(self.conn, key)

        def execute(self, sql, *args):
            if sql not in ("BEGIN IMMEDIATE", "BEGIN"):
                return self.conn.execute(sql, *args)
            started = monotonic()
            try:
                return self.conn.execute(sql, *args)
            finally:
                local.db_wait += monotonic() - started

    def connection(original):
        def measured(*args, **kwargs):
            conn = original(*args, **kwargs)
            return TimedBegin(conn) if hasattr(local, "db_wait") else conn
        return measured

    def close(original):
        def measured(*args, **kwargs):
            observation["closed"] = True
            return original(*args, **kwargs)
        return measured

    bind(agent.Agent, "__init__", init)
    bind(agent.Agent, "tick", tick)
    bind(agent.Agent, "_request", request)
    bind(agent.Agent, "_heartbeat", phase("agent_heartbeat"))
    bind(coordinator.Coordinator, "dispatch", dispatch)
    bind(coordinator.Coordinator, "_heartbeat", received)
    bind(db, "_connection", connection)
    for obj, names in ((execution.Execution, ("flush", "claim", "notices")),
                       (provider.Provider, ("tick",)), (cache.VerifiedCache, ("trim",)),
                       (operations, ("heartbeat",))):
        for name in names:
            bind(obj, name, phase(f"{obj.__name__.split('.')[-1]}.{name}"))
    bind(runtime.Runtime, "close", close)
    threading.Thread(target=monitor, name="heartbeat-test-observer", daemon=True).start()
