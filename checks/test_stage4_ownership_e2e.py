"""Observe the real web server's startup order and ownership of real worker subprocesses."""

from concurrent.futures import ThreadPoolExecutor
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

import psutil

from checks.stage4_privacy import AuditedNode, inspect_live_jobs
from checks.stage0_runtime import PROJECT, generation_payload, safe_state
from checks.test_stage1_cluster_e2e import LOCAL, Node, wait_for
from checks.test_stage2_inventory_e2e import completed, instrument_node, isolate_caches, logged_tail, support_source
from checks.test_stage4_ownership_logic import ensure_scratch, read_line, reap
from stage2_web.cluster.keys import ensure_key_dir, read_secret, write_secret


# The server and worker modules are selected by the interpreter. Popen auditing counts
# actual manager starts, including starts made after a crash. Never identify a test PID by name.
PROCESS_SETUP = """
import json, os, pathlib, re, sys, time, subprocess
modules = {"stage2_web.runs", "stage2_web.stage9_worker", "stage2_web.experiment_worker"}
def observe(event, args):
    if event == "subprocess.Popen":
        command = str(args[1])
        selected = next((name for name in modules if name in command), "other")
        identifiers = re.findall(r"(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])", command)
        with (root / "starts").open("a", encoding="utf8") as out:
            out.write(json.dumps(selected+" "+(identifiers[-1] if identifiers and selected!="other" else ""))+"\\n")
    if event != "cpython.run_module":
        return
    module = args[0]
    if module == "stage2_web.server":
        (root / "server-pid").write_text(str(os.getpid()), encoding="ascii")
        if (root / "block-job").is_file():
            from stage2_web.cluster import job_object
            job_object.attach = lambda: {"ok": False, "reason": "job_object_unavailable"}
    if module in modules and (root / "hold-workers").is_file():
        child = subprocess.Popen([sys.executable, "-B", "-c", "import time; time.sleep(180)"],
                                 stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        (root / (module.split(".")[-1]+".pid")).write_text(json.dumps([os.getpid(),child.pid]),encoding="ascii")
        while (root / "hold-workers").is_file():
            time.sleep(.1)
sys.addaudithook(observe)
"""


def member_of_job(pid):
    from stage2_web.cluster.job_object import _kernel, _checked
    kernel = _kernel()
    process = _checked(kernel.OpenProcess(0x1000, False, pid))
    try:
        member = wintypes.BOOL()
        _checked(kernel.IsProcessInJob(process, None, ctypes.byref(member)))
        return bool(member.value)
    finally:
        kernel.CloseHandle(process)


def sizes(root):
    return {p.relative_to(root): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in root.rglob("*") if p.is_file()}


class OwnershipProcessesTest(unittest.TestCase):
    def setUp(self):
        ensure_scratch()
        self.root = Path(tempfile.mkdtemp(dir=safe_state(os.environ["TEMP"]), prefix="stage4-owner-"))
        self.nodes = []
        self.leftovers = []
        self.fake_wrappers = []
        self.secrets = set()
        self.addCleanup(self.cleanup)

    def node(self, number):
        node = AuditedNode(self.root, number, self.secrets, self.nodes)
        self.nodes.append(node)
        isolate_caches(node, support_source())
        instrument_node(node)
        with (node.temp / "sitecustomize.py").open("a", encoding="utf8", newline="\n") as setup:
            setup.write(PROCESS_SETUP)
        return node

    def tearDown(self):
        inspect_live_jobs(self.nodes)

    def cleanup(self):
        try:
            if any(exc for _, exc in getattr(self._outcome.result, "errors", []) +
                   getattr(self._outcome.result, "failures", [])):
                for node in self.nodes:
                    logged_tail(node)
            for node in reversed(self.nodes):
                node.stop(force=True)
            reap(self.leftovers)
            for wrapper in self.fake_wrappers:
                wrapper.wait(timeout=5)
                wrapper.stdout.close()
            for node in self.nodes:
                node.inspect_state()
        finally:
            for attempt in range(50):
                try:
                    shutil.rmtree(self.root)
                    break
                except OSError:
                    if attempt == 49:
                        raise
                    time.sleep(.15)

    def kill_server(self, node, *, protected=True):
        server = psutil.Process(int((node.root / "server-pid").read_text()))
        launcher = psutil.Process(node.process.pid)
        self.assertTrue(server == launcher or server in launcher.children(recursive=True))
        descendants = server.children(recursive=True)
        self.leftovers.extend(descendants)
        if protected:
            self.assertTrue(member_of_job(server.pid))
        server.kill()
        node.process.wait(timeout=10)
        node.stop(force=True)
        return descendants

    @staticmethod
    def wait_open(node):
        return wait_for("작업 큐 시작", lambda: node.ok("execution")["state"] == "open", 45)

    @unittest.skipUnless(os.name == "nt", "Windows Job Object")
    def test_server_death_blocks_all_queues_and_recovery(self):
        node = self.node(1)
        node.start(direct_python=True)
        server = psutil.Process(int((node.root / "server-pid").read_text()))
        self.assertEqual((server.pid, server.ppid()), (node.process.pid, os.getpid()))
        self.wait_open(node)
        node.ok("network", dict(name="소유권 시험", bind_host="127.0.0.1", advertise_host="127.0.0.1", port=0))
        steps = node.ok("execution")["steps"]
        self.assertLessEqual(steps["job_object"], steps["storage_lock"])
        self.assertLessEqual(steps["storage_lock"], steps["run_store"])
        # Prepare one real version with TRAIN and VALID for both managers.
        base = generation_payload()
        members = []
        for day in (10, 11, 12):
            document = dict(base, duration_s=80, epoch_utc_iso=f"2026-10-{day}T02:03:38Z",
                            stage3=dict(base["stage3"], window_policy="scenario_group"))
            key = node.ok("/api/jobs", document)["id"]
            completed(node, "/api/jobs/" + key)
            members.append(key)
        collection = node.ok("/api/collections", dict(name="복구 시험", dataset_ids=members,
                             ratios={"TRAIN": 34, "VALID": 33, "TEST": 33}))["id"]
        profile = "MTI2_COMMON_SPEC"
        matrix = node.ok(f"/api/experiments/matrix?gyro_profile={profile}&mag_profile={profile}")["conditions"]
        condition = next(c for c in matrix if c["id"] == "mekf-direct-raw")
        experiment = dict(collection_id=collection, split="TEST", conditions=[condition],
                          raw_noise={k: {"mode": "dataset"} for k in ("gyro", "mag")},
                          reference_id=condition["id"], workers=1)
        train = dict(start="raw60", source_kind="collection", source_id=collection, profile=profile, batch=1, passes=1, threads=1,
                     cache_mib=16, rounds=1, validate_every=1, mode="raw", features=False)
        gen = {"truth": {"gyro_rate_hz": 10, "mag_rate_hz": 1}, "duration_s": 2, "orbit_source": "elements"}
        hold = node.root / "hold-workers"
        hold.touch()
        first = node.ok("/api/jobs", gen)["id"]
        training = node.ok("/api/stage9/jobs", train)["id"]
        experiment_id = node.ok("/api/experiments", experiment)["id"]
        second = node.ok("/api/jobs", gen)["id"]
        next_train = node.ok("/api/stage9/jobs", train)["id"]
        next_exp = node.ok("/api/experiments", experiment)["id"]
        pid_files = [node.root / (kind+".pid") for kind in ("runs", "stage9_worker", "experiment_worker")]
        wait_for("실제 매니저의 세 워커", lambda: all(p.is_file() and p.stat().st_size for p in pid_files), 60)
        server = psutil.Process(int((node.root / "server-pid").read_text()))
        ids = {p.pid for p in server.children(recursive=True)}
        for p in pid_files:
            for pid in json.loads(p.read_text()):
                self.assertIn(pid, ids)
                self.assertTrue(member_of_job(pid))
        children = self.kill_server(node)
        _, alive = psutil.wait_procs(children, timeout=10)
        self.assertEqual(alive, [])
        before = sizes(node.state)
        time.sleep(3)
        self.assertEqual(before, sizes(node.state))
        hold.unlink()

        record_paths = list((node.state / "runtime").glob("*/**/job.json"))
        record_paths.append(node.state / "runtime" / "experiments.sqlite3")
        before = {p: p.read_bytes() for p in record_paths}
        counter = (node.root / "starts").read_bytes()
        blocked = node.root / "block-job"
        blocked.touch()
        node.start()
        state = node.ok("execution")
        self.assertEqual((state["state"], state["reason"]), ("blocked", "job_object_unavailable"))
        for path in ("/api/jobs", "/api/batches", "/api/stage9/jobs", "/api/stage9/groups", "/api/experiments"):
            self.assertEqual(node.raw(path, {})[0], 503)
        time.sleep(5)
        self.assertEqual(before, {p: p.read_bytes() for p in before})
        self.assertEqual((node.root / "starts").read_bytes(), counter)
        server = psutil.Process(int((node.root / "server-pid").read_text()))
        self.assertEqual(server.children(recursive=True), [])
        node.stop()
        blocked.unlink()
        node.start()
        self.wait_open(node)
        steps = node.ok("execution")["steps"]
        self.assertEqual(list(steps), ["job_object", "storage_lock", "run_store", "reconcile",
                                       "previous_workers", "final_reconcile", "queues_open"])
        self.assertTrue(node.ok("/api/jobs/" + first)["interrupted"])
        self.assertEqual(node.ok("/api/stage9/jobs/" + training)["status"], "failed")
        self.assertEqual(node.ok("/api/experiments/" + experiment_id)["status"], "failed")
        for path in ("/api/jobs/" + second, "/api/stage9/jobs/" + next_train, "/api/experiments/" + next_exp):
            completed(node, path)
        counted = [json.loads(line) for line in (node.root / "starts").read_text(encoding="utf8").splitlines()]
        self.assertEqual(sum("stage2_web.runs" in cmd and second in cmd for cmd in counted), 1)
        self.assertEqual(sum("stage2_web.stage9_worker" in cmd and next_train in cmd for cmd in counted), 1)
        self.assertEqual(sum("stage2_web.experiment_worker" in cmd for cmd in counted), 2)
        node.ok("/api/experiments/" + experiment_id + "/retry", {})
        completed(node, "/api/experiments/" + experiment_id)

    def test_previous_worker_compared_again_after_exit(self):
        node = self.node(1)
        node.start(mode="off")
        hold = node.root / "hold-workers"
        hold.touch()
        doc = {"truth": {"gyro_rate_hz": 10, "mag_rate_hz": 1}, "duration_s": 2, "orbit_source": "elements"}
        active = node.ok("/api/jobs", doc)["id"]
        queued = node.ok("/api/jobs", doc)["id"]
        pid_file = node.root / "runs.pid"
        wait_for("구버전 생성 워커", lambda: pid_file.is_file() and pid_file.stat().st_size > 0)
        worker_pid, _ = json.loads(pid_file.read_text())
        self.kill_server(node, protected=False)
        self.assertTrue(psutil.pid_exists(worker_pid))
        # Same worker module and recorded argument, different cwd. Its PID is only
        # eligible for cleanup by the test process that launched it.
        other = safe_state(self.root / "other")
        other.mkdir()
        (other / "sitecustomize.py").write_text(
            "import os,sys,time\n"
            "def hold(event,args):\n"
            "    if event=='cpython.run_module':\n"
            "        print(os.getpid(),flush=True)\n"
            "        time.sleep(90)\n"
            "sys.addaudithook(hold)\n", encoding="utf8", newline="\n")
        args = [sys.executable, "-B", "-m", "stage2_web.runs", str(node.state / "runtime" / "jobs" / active)]
        fake = subprocess.Popen(args, cwd=other, env={**os.environ, "PYTHONPATH": str(other)},
                                stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
        self.fake_wrappers.append(fake)
        owner = psutil.Process(fake.pid)
        self.leftovers.append(owner)
        fake_pid = int(read_line(fake.stdout, 10))
        children = owner.children(recursive=True)
        self.assertIn(fake_pid, {owner.pid, *(p.pid for p in children)})
        self.leftovers.extend(children)
        node.start()
        status = wait_for("이전 워커 대기", lambda: (s if (s:=node.ok("execution"))["state"]
                                                    == "waiting_previous_workers" else None), 20)
        self.assertTrue(any(w["ownership"] == "owned_previous" and w["record_id"] == active and w["pid"] == worker_pid
                            for w in status["previous_workers"]))
        self.assertTrue(any(w["pid"] == fake_pid and w["ownership"] == "unknown" for w in status["previous_workers"]))
        self.assertEqual(node.ok("previous-workers/terminate", {"pid": fake_pid}), {"terminated":[]})
        self.assertEqual(node.ok("/api/jobs/"+queued)["status"], "queued")
        self.assertEqual(node.ok("/api/jobs/"+active)["status"], "running")
        # Check the immediately revalidated PID-specific operation cannot terminate a process from another root.
        self.assertEqual(node.ok("previous-workers/terminate", {"pid": os.getpid()}), {"terminated": []})
        self.assertEqual(node.ok("previous-workers/terminate", {"pid": worker_pid}), {"terminated":[worker_pid]})
        hold.unlink()
        self.wait_open(node)
        self.assertEqual(node.ok("/api/jobs/"+active)["status"], "failed")
        completed(node, "/api/jobs/"+queued)

    def test_copied_identity_does_not_heartbeat(self):
        from checks.test_stage4_jobs_e2e import FAULTS, short_generation
        first, source, clone, moved = [self.node(number) for number in (1, 2, 3, 4)]
        with (source.temp / "sitecustomize.py").open("a", encoding="utf8", newline="\n") as setup:
            setup.write(FAULTS)
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(Node.start, (first, source)))
        net = first.ok("network", dict(name="복제 감지", label="1번", bind_host=LOCAL, advertise_host=LOCAL, port=0))
        req = source.ok("join", dict(label="2번", invite_code=first.invite()["invite_code"],
                                    endpoint=net["endpoint"], ca_fingerprint=net["ca_fingerprint"]))
        first.ok("approve", dict(enrollment_id=req["enrollment_id"], permissions=["read","execute","serve"]))
        node_id = wait_for("가입", lambda: source.ok("status").get("node_id"), 30)
        def central_node():
            return next(n for n in first.ok("nodes")["nodes"] if n["node_id"] == node_id)
        def last_seen():
            return central_node()["last_seen"]
        wait_for("원본 heartbeat", last_seen, 12)
        (source.root / "crash-registered").touch()
        request = {"target_node_id": node_id, "kind": "generate",
                   "params": {"name": "복제본 실행 차단", "document": short_generation()}}
        key = first.ok("jobs", request)["job_id"]
        wait_for("큐 등록 직후 원본 중단", lambda: source.process.poll() is not None, 60)
        self.assertEqual(source.process.returncode, 75)
        local_id = json.loads((source.root / "observed-crash").read_bytes())["local_id"]
        source.stop(force=True)
        observed = last_seen()
        for copy in (clone, moved):
            shutil.copytree(source.state, copy.state)
            ensure_key_dir(copy.keys)
            for path in source.keys.iterdir():
                if path.is_file():
                    if os.name == "posix":
                        write_secret(copy.keys / path.name, read_secret(path))
                    else:
                        shutil.copyfile(path, copy.keys / path.name)
        clone.start()
        status = clone.ok("execution")
        self.assertEqual(status["state"], "clone_suspected")
        time.sleep(2)
        self.assertEqual(observed, last_seen())
        self.assertEqual(clone.ok("/api/jobs/" + local_id)["status"], "queued")
        def clone_workers(node=clone):
            trace = node.root / "starts"
            return [line for line in trace.read_text(encoding="utf8").splitlines()
                    if "stage2_web.runs" in line] if trace.exists() else []
        self.assertEqual(clone_workers(), [])
        source.start()
        wait_for("원본 노드 heartbeat", lambda: last_seen() > observed, 15)
        self.assertEqual(clone.ok("execution")["state"], "clone_suspected")
        conflicted_at = central_node()["last_session_conflict_at"] or 0
        clone.ok("clone/confirm-original", {})
        wait_for("원본 실행 세션 충돌", lambda: (central_node()["last_session_conflict_at"] or 0) > conflicted_at, 20)
        self.assertEqual(clone_workers(), [])
        self.assertEqual(clone.ok("/api/jobs/" + local_id)["status"], "queued")
        clone.stop()
        conflicted_at = central_node()["last_session_conflict_at"] or 0
        clone.start()
        wait_for("재시작 뒤에도 원본 세션 보호", lambda: (central_node()["last_session_conflict_at"] or 0) > conflicted_at, 20)
        self.assertEqual(clone_workers(), [])
        clone.ok("clone/rejoin", {})
        self.assertFalse(clone.ok("status").get("node_id"))
        self.assertEqual(source.ok("status")["node_id"], node_id)
        completed(source, "/api/jobs/" + local_id)
        wait_for("원본 시도 결과", lambda: first.ok("jobs/" + key)["status"] == "succeeded", 90)
        self.assertEqual(clone.ok("/api/jobs/" + local_id)["status"], "queued")
        self.assertEqual(clone_workers(), [])
        source.stop()
        # A confirmed move may take the session after the original has stopped.
        # The original already published this attempt. Its older queued snapshot
        # must not compute it a second time, and must not consume a generation slot.
        moved.start()
        self.assertEqual(moved.ok("execution")["state"], "clone_suspected")
        moved.ok("clone/confirm-original", {})
        self.wait_open(moved)
        self.assertEqual(clone_workers(moved), [])
        new_key = first.ok("jobs", request)["job_id"]
        wait_for("이동한 노드의 새 작업", lambda: first.ok("jobs/" + new_key)["status"] == "succeeded", 90)
        starts = clone_workers(moved)
        self.assertEqual(len(starts), 1)
        self.assertNotIn(local_id, starts[0])
