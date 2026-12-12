"""실행 중인 배치가 생성 슬롯을 점유한 동안 두 앱 사이에서 분할을 미리 본다."""
from contextlib import ExitStack
import os
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
from time import monotonic
import unittest

from checks.batch_fixtures import batch
from checks.stage0_runtime import generation_payload, safe_state
from checks.stage8_preview import LOOPBACK
from checks.test_remote_collection_flow import until
from checks.test_remote_collections import settings
from checks.test_stage1_cluster_e2e import Node
from checks.test_stage2_inventory_e2e import instrument_node, isolate_caches, support_source
from srcs.configs.paths import storage_layout


HOLD_MEMBER = """
if "stage2_web.runs" in sys.orig_argv and (root / "hold-member").exists():
    (root / "member-started").touch()
    deadline = time.monotonic() + 120
    while (root / "hold-member").exists() and time.monotonic() < deadline:
        time.sleep(.05)
"""

# Read the allocation in the same transaction that reserved the preview attempt.
OBSERVE_CLAIM = """
if "stage2_web.server" in sys.orig_argv:
    from stage2_web.cluster import jobs
    claim = jobs.claim
    def observe_claim(conn, node, body, now, interval):
        reply = claim(conn, node, body, now, interval)
        if any(a["kind"] == "collection" and a["spec"]["params"]["action"] == "preview" for a in reply["attempts"]):
            used = [jobs._busy(conn, node["node_id"], slot) for slot in ("generate", "train")]
            (root / "preview-slots").write_text(str([body["free"]["generate"], *used]), encoding="ascii")
        return reply
    jobs.claim = observe_claim
"""


class BusyBatchPreview(unittest.TestCase):
    def test_preview_finishes_with_active_batch(self):
        with TemporaryDirectory(dir=safe_state(os.environ["TEMP"])) as temp, ExitStack() as stack:
            home, worker = [Node(Path(temp), index, set()) for index in (1, 2)]
            fixture = "f" * 32
            batch(storage_layout(worker.state / "runtime", state=worker.state), fixture, 3, ready=True)
            source = support_source()
            for app, hook in ((home, OBSERVE_CLAIM), (worker, HOLD_MEMBER)):
                isolate_caches(app, source)
                instrument_node(app)
                app.extra_env.update(OMP_NUM_THREADS="2", ORBIT_STUDIO_CLUSTER_CACHE_DIR=str(app.cluster / "cache"))
                with (app.temp / "sitecustomize.py").open("a", encoding="utf8") as setup:
                    setup.write(hook)
                stack.callback(app.stop)
                app.start("on", port=0, direct_python=True, separate_console_group=True)
            net = home.ok("network", dict(LOOPBACK, name="분할 시험", label="제출 PC"))
            entry = worker.ok("join", dict(label="생성 PC", endpoint=net["endpoint"],
                              invite_code=home.invite()["invite_code"], ca_fingerprint=net["ca_fingerprint"]))
            home.ok("approve", dict(enrollment_id=entry["enrollment_id"], permissions=["read", "execute", "serve"]))
            node = until(lambda: worker.ok("status").get("node_id"), 45)
            worker.ok("provider", LOOPBACK)
            until(lambda: any(r["node_id"] == node and "collection" in (r.get("capabilities") or {}).get("job_kinds", ())
                              for r in home.ok("nodes")["nodes"]), 45)

            def submit(kind, params):
                return home.ok("jobs", dict(kind=kind, target_node_id=node, request_id=secrets.token_hex(16),
                                            params=params))["job_id"]

            def status(jid, wanted):
                record = home.ok("jobs/" + jid)
                self.assertNotIn(record["status"], ("failed", "unknown", "cancelled"),
                                 (record.get("summary") or {}).get("error"))
                return record if record["status"] == wanted else None

            sources = [r for r in worker.ok("/api/collections/sources")["sources"] if r.get("batch_id") == fixture]
            self.assertEqual(len(sources), 3)
            params = settings(sources, node=node)
            local = worker.ok("/api/collections/preview", dict(params, dataset_ids=[r["id"] for r in sources]))
            gate = worker.root / "hold-member"
            gate.touch()
            try:
                request = dict(base_config=generation_payload(), duration_s=80, window_s=80, count=3, replicas=1,
                               spacing_s=86400, ratios=dict(TRAIN=34, VALID=33, TEST=33))
                active = submit("generate_batch", dict(name="실행 중인 배치", request=request))
                until(lambda: (worker.root / "member-started").exists() and status(active, "running"), 75)
                start = monotonic()
                preview = submit("collection", params)
                result = until(lambda: status(preview, "succeeded"), 40)
                self.assertEqual(result["result"]["preview"]["preview_token"], local["preview_token"])
                self.assertEqual(result["result"]["preview"]["assignments"], local["assignments"])
                self.assertEqual(home.ok("jobs/" + active)["status"], "running")
                self.assertEqual((home.root / "preview-slots").read_text(encoding="ascii"), "[0, 1, 0]")
                print(f"busy batch preview round trip {monotonic() - start:.3f}s")
                home.ok("jobs/" + active + "/cancel", {})
            finally:
                gate.unlink(missing_ok=True)
