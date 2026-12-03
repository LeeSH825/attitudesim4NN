"""Small on-disk batch records and readable sensor manifests for service and HTTP tests."""
from contextlib import contextmanager
from functools import partial
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread

from checks.stage0_runtime import LocalAPI, safe_state
from checks.test_batch_scale import _plan, run_id
from srcs.configs.paths import storage_layout


@contextmanager
def isolated_layout():
    safe_state(os.environ["ORBIT_STUDIO_STATE_DIR"])
    with TemporaryDirectory(dir=os.environ["TEMP"]) as directory:
        state = safe_state(Path(directory) / "state")
        yield storage_layout(state / "runtime", state=state)


def document(path, value):
    safe_state(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def job(layout, key, *, batch=None, created="2026-11-01T00:00:00+00:00", name=None, ready=False):
    row = {"id": key, "name": name or key, "status": "done", "stage": "done", "progress": 100,
           "created_at": created, "epoch_utc_iso": created, "duration_s": 120}
    if batch:
        row["batch_id"] = batch
    base = layout.jobs / key
    document(base / "job.json", row)
    document(base / "summary.json", {"attitude_preview": {}})
    if ready:
        root = base / "data" / "stage3"
        document(root / "split_lock.json", {"physical_parent_id": key, "train": [0], "validation_selection_ids": [1]})
        document(root / "manifest.json", {
            "status": "READY", "schema": "bee-profile-data-v1", "duration_s": 120, "window_s": 60,
            "profile_sigmas": {"MTI2_COMMON_SPEC": {}}, "source_parent_id": key,
            "records": [{"id": 0, "start_s": 0, "end_s": 60, "split": "TRAIN"},
                        {"id": 1, "start_s": 60, "end_s": 120, "split": "VALID"}]})
    return key


def batch(layout, key, total, *, created="2026-11-01T00:00:00Z", ready=False, **overrides):
    plan = dict(_plan(total), duration_s=120, window_s=60)
    record = {"id": key, "name": "일괄 " + key[:4], "created_at": created, "plan": plan, "next": total,
              "status": "done", "error": None, "collection_id": None, "attempts": {}, "active": None,
              "failed": [], "redo": [], **overrides}
    document(layout.batches / key / "batch.json", record)
    for i in range(total):
        member = record.get("ids", {}).get(str(i)) or run_id(key, i, record["attempts"].get(str(i), 0))
        job(layout, member, batch=key, ready=ready, name=f"{record['name']} · {i + 1:03d}-01")
    return record


@contextmanager
def serve(store):
    from stage2_web.server import Handler

    class QuietHandler(Handler):
        def log_message(self, *_):
            pass

    class TestServer(ThreadingHTTPServer):
        # Closing waits for requests still in progress (a browser may leave a long source listing
        # running), so no handler holds a file open while the temporary folder is removed.
        daemon_threads = False

        def handle_error(self, request, client_address):
            print("시험 요청 처리 오류", type(sys.exception()).__name__, file=sys.stderr)

    with TestServer(("127.0.0.1", 0), partial(QuietHandler, store=store)) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.03})
        thread.start()
        try:
            yield LocalAPI(server.server_port)
        finally:
            server.shutdown()
            thread.join()
