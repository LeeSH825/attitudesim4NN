"""Time the first list requests against the same fixture and the pinned release checkout."""
from contextlib import closing
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from unittest import TestCase


def measure(layout, baseline=False):
    from checks.batch_fixtures import serve
    from stage2_web.runs import RunStore

    store = RunStore(layout.runtime, start=False, layout=layout)
    try:
        with serve(store) as api:
            # Both copies list the same files, and the one measured first would otherwise pay for
            # reading them cold (on Windows also the antivirus scan of the new files). Read the
            # sources once, untimed, so both are measured with the same cache.
            with closing(HTTPConnection("127.0.0.1", api.port, timeout=120)) as conn:
                conn.request("GET", "/api/collections/sources")
                warmed = conn.getresponse()
                assert warmed.status == 200, warmed.status
                warmed.read()
            paths = (["jobs?limit=200"] if baseline else ["history?limit=200", "batches"]) + ["collections/sources"]
            if not baseline:
                paths.append("collections")
            elapsed = {}
            for path in paths:
                # A request of a few milliseconds is at the mercy of one scheduler or collector
                # pause, so take the best of three for the short lists, in both copies alike.
                timings = []
                for _ in range(1 if path == "collections/sources" else 3):
                    start = perf_counter()
                    # The release's cold source listing can exceed the default client's 30 s timeout.
                    # Finish timing it even then. The assertions below still enforce the current limits.
                    with closing(HTTPConnection("127.0.0.1", api.port, timeout=120)) as conn:
                        conn.request("GET", "/api/" + path)
                        response = conn.getresponse()
                        code, body = response.status, json.load(response)
                    timings.append(perf_counter() - start)
                elapsed[path] = min(timings)
                assert code == 200, (path, code)
                if path == "collections/sources":
                    assert len(body["sources"]) == 950, len(body["sources"])
                elif path.startswith("history"):
                    assert body["total"] == len(body["entries"]) == 53
                elif path == "batches":
                    assert len(body["batches"]) == 3
                elif path.startswith("jobs"):
                    assert body["total"] == 950 and len(body["jobs"]) == 200
                else:
                    assert len(body["collections"]) == 3
            return elapsed
    finally:
        store.close()


class HistoryScale(TestCase):
    def test_first_requests_versus_release(self):
        from checks.batch_fixtures import batch, document, isolated_layout, job
        from checks.stage0_runtime import PROJECT
        from srcs.datasets.collection_store import SCHEMA

        layout = self.enterContext(isolated_layout())
        for i in range(3):
            key = f"{i + 1:032x}"
            version = f"{i + 4:032x}"
            row = batch(layout, key, 300, ready=True, collection_id=version)
            document(layout.collections / version / "manifest.json", {
                "schema": SCHEMA, "id": version, "source_batch_id": key, "name": row["name"],
                "version": 1, "created_at": row["created_at"], "counts": {}, "members": []})
        for i in range(50):
            job(layout, f"{100 + i:032x}", ready=True)

        current = measure(layout)
        baseline = PROJECT / ".tmp" / "base-584ecf2"
        self.assertTrue((baseline / "stage2_web/server.py").is_file(), "비교용 기준 사본이 필요합니다.")
        # Import the release's app and original test utilities from its own cwd.
        # The two new fixture/measurement modules are shared between interpreters.
        script = """import checks, json, sys
from pathlib import Path
checks.__path__ = [str(Path.cwd() / 'checks'), sys.argv[1]]
from srcs.configs.paths import storage_layout
from stage2_web import server
assert Path(server.__file__).parent.parent == Path.cwd()
from checks.test_batch_scale_history import measure
print(json.dumps(measure(storage_layout(sys.argv[2], state=sys.argv[3]), baseline=True)))
"""
        result = subprocess.run([sys.executable, "-B", "-c", script, str(PROJECT / "checks"),
                                 str(layout.runtime), str(layout.state)], cwd=baseline, capture_output=True,
                                encoding="utf-8", timeout=120, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        if result.returncode:
            self.fail("기준 사본 측정 실패 · " + result.stderr.strip().splitlines()[-1])
        previous = json.loads(result.stdout)
        print("BENCH " + json.dumps({"baseline_s": previous, "current_s": current}, sort_keys=True))
        # Short loopback requests are scheduler-sensitive. Allow 50 ms of fixed
        # noise and 20% for varying disk load. Each screen also has an absolute cap.
        history = current["history?limit=200"]
        sources = current["collections/sources"] + current["collections"] + current["batches"]
        self.assertLess(history, min(1.5, 0.05 + 1.20 * previous["jobs?limit=200"]))
        self.assertLess(sources, min(30.0, 0.05 + 1.20 * previous["collections/sources"]))
        self.assertLess(current["batches"] + current["collections"], 1.5)
