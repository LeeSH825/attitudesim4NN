"""Exercise service ownership with real local managers and test-owned systemd user units."""
import json
import os
from pathlib import Path
import sys
import time
import unittest

import psutil

from checks import test_stage4_ownership_e2e as stage4
from checks.stage0_runtime import generation_payload
from checks.stage7_test_units import require_user_manager, systemctl
from checks.test_stage1_cluster_e2e import wait_for
from checks.test_stage2_inventory_e2e import completed


def members(cgroup):
    try:
        return (Path("/sys/fs/cgroup") / cgroup.lstrip("/") / "cgroup.procs").read_text().split()
    except FileNotFoundError:
        return []


def worker_starts(node):
    trace = node.root / "starts"
    if not trace.exists():
        return []
    return [entry for line in trace.read_text(encoding="utf8").splitlines()
            if (entry := json.loads(line)).startswith("stage2_web.")]


@unittest.skipUnless(sys.platform == "linux", "실제 Linux systemd 사용자 서비스와 cgroup v2가 필요합니다.")
class LinuxOwnership(unittest.TestCase):
    node = stage4.OwnershipProcessesTest.node
    wait_open = staticmethod(stage4.OwnershipProcessesTest.wait_open)
    tearDown = stage4.OwnershipProcessesTest.tearDown
    cleanup = stage4.OwnershipProcessesTest.cleanup
    test_previous_worker_compared_again_after_exit = stage4.OwnershipProcessesTest.test_previous_worker_compared_again_after_exit

    def setUp(self):
        require_user_manager()
        stage4.OwnershipProcessesTest.setUp(self)

    def kill_server(self, node, *, protected=True):
        server = psutil.Process(node.server_pid())
        if protected:
            self.assertEqual(server.pid, node.units.main_pid())
        else:
            self.assertEqual((server.pid, server.ppid()), (node.process.pid, os.getpid()))
        children = server.children(recursive=True)
        if not protected:
            worker, grandchild = json.loads((node.root / "runs.pid").read_bytes())
            self.assertTrue({worker, grandchild} <= {p.pid for p in children})
        self.leftovers.extend(children)
        server.kill()
        # Observe systemd's response to the main process death before any test cleanup.
        node.process.wait(timeout=10)
        if not protected:
            node.stop(force=True)
        return children

    def test_server_death_blocks_all_queues_and_recovery(self):
        node = self.node(1)
        node.start()
        self.wait_open(node)
        node.ok("network", dict(name="소유권 시험", bind_host="127.0.0.1", advertise_host="127.0.0.1", port=0))
        protection = node.ok("execution")["job_object"]
        self.assertEqual((protection["mechanism"], protection["kill_mode"], protection["unit"]),
                         ("systemd_user_service", "control-group", node.units.current))
        self.assertEqual(protection["control_group"], "비공개")
        pid = node.server_pid()
        self.assertEqual(protection["main_pid"], pid)
        self.assertEqual(node.units.main_pid(), pid)
        line, = Path(f"/proc/{pid}/cgroup").read_text().splitlines()
        self.assertTrue(line.startswith("0::/user.slice/") and line.endswith("/" + node.units.current))
        cgroup = line.removeprefix("0::")
        self.assertIn(str(pid), members(cgroup))

        base = generation_payload()
        inputs = []
        for day in (10, 11, 12):
            doc = dict(base, duration_s=80, epoch_utc_iso=f"2026-10-{day}T02:03:38Z",
                       stage3=dict(base["stage3"], window_policy="scenario_group"))
            key = node.ok("/api/jobs", doc)["id"]
            completed(node, "/api/jobs/" + key)
            inputs.append(key)
        collection = node.ok("/api/collections", dict(name="복구 시험", dataset_ids=inputs,
                             ratios={"TRAIN": 34, "VALID": 33, "TEST": 33}))["id"]
        profile = "MTI2_COMMON_SPEC"
        matrix = node.ok(f"/api/experiments/matrix?gyro_profile={profile}&mag_profile={profile}")["conditions"]
        condition = next(row for row in matrix if row["id"] == "mekf-direct-raw")
        requests = {
            "/api/jobs": {"truth": {"gyro_rate_hz": 10, "mag_rate_hz": 1}, "duration_s": 2, "orbit_source": "elements"},
            "/api/stage9/jobs": dict(start="raw60", source_kind="collection", source_id=collection, profile=profile, batch=1,
                                     passes=1, threads=1, cache_mib=16, rounds=1, validate_every=1,
                                     mode="raw", features=False),
            "/api/experiments": dict(collection_id=collection, split="TEST", conditions=[condition],
                                     raw_noise={k: {"mode": "dataset"} for k in ("gyro", "mag")},
                                     reference_id=condition["id"], workers=1),
        }
        hold = node.root / "hold-workers"
        hold.touch()
        active, queued = [{path: node.ok(path, doc)["id"] for path, doc in requests.items()} for _ in range(2)]
        files = [node.root / (kind + ".pid") for kind in ("runs", "stage9_worker", "experiment_worker")]
        wait_for("실제 워커와 손자", lambda: all(p.exists() and p.stat().st_size for p in files), 60)
        descendants = psutil.Process(node.server_pid()).children(recursive=True)
        for path in files:
            for pid in json.loads(path.read_text()):
                self.assertIn(pid, {p.pid for p in descendants})
                self.assertEqual(Path(f"/proc/{pid}/cgroup").read_text().splitlines(), ["0::" + cgroup])

        deadline = time.monotonic() + 10
        children = self.kill_server(node)
        _, alive = psutil.wait_procs(children, timeout=max(0, deadline - time.monotonic()))
        self.assertEqual(alive, [])
        self.assertEqual(members(cgroup), [])
        before = stage4.sizes(node.state)
        time.sleep(3)
        self.assertEqual(before, stage4.sizes(node.state))
        node.stop(force=True)
        hold.unlink()

        records = list((node.state / "runtime").glob("*/**/job.json"))
        records.append(node.state / "runtime" / "experiments.sqlite3")
        before = {p: p.read_bytes() for p in records}
        counted = worker_starts(node)
        node.start(outside_unit=True)
        state = node.ok("execution")
        self.assertEqual((state["state"], state["reason"]), ("blocked", "service_unit_unavailable"))
        for path in (*requests, "/api/batches", "/api/stage9/groups"):
            self.assertEqual(node.raw(path, {})[0], 503)
        time.sleep(5)
        self.assertEqual(before, {p: p.read_bytes() for p in records})
        self.assertEqual(worker_starts(node), counted)
        self.assertEqual(psutil.Process(node.server_pid()).children(recursive=True), [])
        node.stop()

        node.start()
        self.wait_open(node)
        self.assertEqual(list(node.ok("execution")["steps"]), ["job_object", "storage_lock", "run_store",
                         "reconcile", "previous_workers", "final_reconcile", "queues_open"])
        self.assertTrue(node.ok("/api/jobs/" + active["/api/jobs"])["interrupted"])
        for route in ("/api/stage9/jobs", "/api/experiments"):
            self.assertEqual(node.ok(route + "/" + active[route])["status"], "failed")
        for route, key in queued.items():
            completed(node, route + "/" + key)
        new_starts = worker_starts(node)[len(counted):]
        self.assertEqual(len(new_starts), 3)
        self.assertIn("stage2_web.runs " + queued["/api/jobs"], new_starts)
        self.assertIn("stage2_web.stage9_worker " + queued["/api/stage9/jobs"], new_starts)
        self.assertEqual(sum(entry.startswith("stage2_web.experiment_worker ") for entry in new_starts), 1)

    def test_bad_kill_mode_and_wrapper_main_pid_close_queues(self):
        node = self.node(1)
        node.start()
        self.wait_open(node)
        node.ok("network", dict(name="소유권 시험", bind_host="127.0.0.1", advertise_host="127.0.0.1", port=0))
        node.stop()
        for options, check in (({"kill_mode": "process"}, "kill_mode"), ({"wrapper": True}, "main_pid")):
            with self.subTest(check=check):
                node.start(**options)
                state = node.ok("execution")
                self.assertEqual((state["state"], state["reason"], state["job_object"]["check"]),
                                 ("blocked", "service_unit_unavailable", check))
                self.assertEqual(worker_starts(node), [])
                node.stop()

    def test_cleanup_collects_a_still_running_test_unit(self):
        node = self.node(1)
        node.start()
        unit = node.units.current
        self.assertIn(unit, node.units.remaining())
        try:
            node.units.cleanup()
            node.process.wait(10)
        finally:
            # Independent cleanup for a deliberately broken guard in a review copy.
            if node.units.owns(unit):
                systemctl("stop", unit)
            node.process.wait(25)
            node.reader.join(timeout=4)
            node.process = None
