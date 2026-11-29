"""Durable delivery and recovery with real coordinator, agent and local generation records."""
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from checks.stage0_runtime import safe_state
from checks.test_stage3_transfer_logic import check_test_paths


class BoundaryCrash(BaseException):
    """Represents loss of in-memory state after a durable boundary."""


class ExecutionRecovery(unittest.TestCase):
    def exercise(self, boundary):
        from checks.test_stage1_cluster_e2e import wait_for
        from checks.test_stage4_ledger import JobLedgerCases
        from stage2_web import jobs as local_jobs
        from stage2_web.runs import RunStore, write_json
        from stage2_web.cluster import db, executors
        from stage2_web.cluster.agent import AgentStore
        from stage2_web.cluster.execution import Execution

        ledger = JobLedgerCases()
        ledger.setUp()
        self.addCleanup(ledger.doCleanups)
        ledger.beat()
        job = ledger.submit()
        root = safe_state(ledger.path.parent / "local")
        path = root / "cluster" / "agent.sqlite3"
        executions = []
        def running_instance():
            agent = SimpleNamespace(store=AgentStore(path), session_id=ledger.session,
                relay=lambda uri, body: ledger.post(uri.removeprefix("/v1/"), body, ledger.target))
            store = RunStore(root, start=False)
            self.addCleanup(store.close)
            runtime = SimpleNamespace(agent=agent, store=store)
            return Execution(runtime), store

        exe, store = running_instance()
        delivered = ledger.claim()
        attempt, = delivered["attempts"]
        key = attempt["attempt_id"]
        reserved_id = None

        def prepare(runtime, row):
            # Independent reader must see the committed reservation before the manager touches its files.
            with db.transaction(path, write=False) as conn:
                reservation = conn.execute("SELECT local_id,fence FROM execution_inbox WHERE attempt_id=?", (key,)).fetchone()
                self.assertEqual(tuple(reservation), (row["local_id"], attempt["fence"]))
            runtime.store.submit("복구 시험", {}, {"orbit_source":"elements", "duration_s":2,
                "attitude":{"model":"test"}}, job_id=row["local_id"],
                cluster={k:row[k] for k in ("job_id","attempt_id","request_sha256","issuer_node_id")})

        def worker(command, **kwargs):
            directory = Path(command[-1])
            self.assertEqual(command[1:4], ["-B", "-m", "stage2_web.runs"])
            executions.append(directory.name)
            write_json(directory / "summary.json", {"duration_s":2})
            (directory / "results.zip").touch()
            return SimpleNamespace(wait=lambda: 0, poll=lambda: 0)

        def publish(runtime, row):
            return {"summary":{"duration_s":2}, "result":{"node_id":ledger.target,"local_id":row["local_id"]}}

        real_publish = local_jobs._publish_output
        def crash_after_publish(source, destination):
            real_publish(source, destination)
            raise BoundaryCrash

        with ExitStack() as patches:
            patches.enter_context(patch.object(executors, "prepare", prepare))
            patches.enter_context(patch.object(executors, "publish", publish))
            patches.enter_context(patch("stage2_web.runs.subprocess.Popen", side_effect=worker))
            if boundary != "before_reserve":
                exe.reserve(delivered)
                reserved_id = exe.rows()[0]["local_id"]
            if boundary in ("after_rename","after_registration","after_completion"):
                exe.flush()
                if boundary == "after_rename":
                    with patch.object(local_jobs, "_publish_output", crash_after_publish), self.assertRaises(BoundaryCrash):
                        exe.reconcile()
                else:
                    exe.reconcile()
                self.assertTrue((store.jobs / reserved_id / "job.json").exists())
                if boundary == "after_completion":
                    store.open_queues()
                    wait_for("완료 표식", lambda: store.find_cluster(reserved_id)["status"] == "done", 10)
                    self.assertTrue((store.jobs / reserved_id / "summary.json").is_file())
            store.close()
            exe, store = running_instance()
            exe.claim()
            exe.flush()
            store.classify()
            store.reconcile()
            exe.reconcile()
            store.open_queues()
            wait_for("재시작 실행", lambda: store.list() and all(r["status"] == "done" for r in store.list()), 10)
            for _ in range(3):
                exe.reconcile()
                exe.flush()
            job_record = ledger.get("jobs/" + job)
            self.assertEqual(job_record["status"], "succeeded")
            self.assertEqual(len(job_record["attempts"]), 1)
            accepted = job_record["attempts"][0]
            self.assertEqual((accepted["attempt_id"],accepted["fence"]), (key,attempt["fence"]))
            self.assertEqual(executions, [accepted["local_id"]])
            if reserved_id:
                self.assertEqual(accepted["local_id"],reserved_id)
            self.assertEqual([p.parent.name for p in store.jobs.glob("*/job.json")], executions)
            self.assertFalse(exe.active())
            self.assertEqual([e["state"] for e in job_record["events"]].count("succeeded"),1)

    def test_gap_replay_and_stale_stop(self):
        from checks.test_stage4_ledger import JobLedgerCases
        from stage2_web.cluster.agent import AgentStore
        from stage2_web.cluster import db
        from stage2_web.cluster.execution import Execution

        check_test_paths()
        ledger = JobLedgerCases()
        ledger.setUp()
        self.addCleanup(ledger.doCleanups)
        ledger.beat()
        jid = ledger.submit()
        path = safe_state(ledger.path.parent / "recipient.sqlite3")
        agent = SimpleNamespace(store=AgentStore(path), session_id=ledger.session,
            relay=lambda uri, body: ledger.post(uri.removeprefix("/v1/"), body, ledger.target))
        exe = Execution(SimpleNamespace(agent=agent))
        exe.reserve(ledger.claim())
        row, = exe.rows()
        exe.flush()
        exe.event(row, "preparing", phase="input_check")
        exe.event(row, "preparing", phase="local_queue", local_state="registered")
        with db.transaction(path) as conn:
            conn.execute("UPDATE execution_outbox SET sent=1 WHERE event_seq=2")
        exe.flush()  # Central still expects event 2. Replay the saved bytes from that sequence.
        with db.transaction(path, write=False) as conn:
            self.assertEqual([r[0] for r in conn.execute("SELECT sent FROM execution_outbox ORDER BY event_seq")], [1,0,0])
        exe.flush()
        self.assertEqual([e["seq"] for e in ledger.get("jobs/" + jid)["events"]], [1,2,3])
        ledger.now += 7
        ledger.post("jobs/" + jid + "/retry", dict(protocol_version=1, retry_key="f"*32,
                    expected_attempt=1, abandon_unknown=True))
        exe.event(row, "succeeded", result={"node_id":ledger.target, "local_id":row["local_id"]})
        exe.flush()
        self.assertEqual(exe.rows()[0]["state"], "stale")
        self.assertFalse(exe.active())
        exe.flush()
        self.assertEqual(ledger.get("jobs/" + jid)["audit_count"], 1)

    def test_cancel_before_registration_and_in_local_queue(self):
        from checks.test_stage4_ledger import JobLedgerCases
        from stage2_web.cluster.agent import AgentStore
        from stage2_web.cluster.execution import Execution
        from stage2_web.runs import RunStore

        check_test_paths()
        for registered in (False, True):
            with self.subTest(registered=registered):
                ledger = JobLedgerCases()
                ledger.setUp()
                self.addCleanup(ledger.doCleanups)
                path = safe_state(ledger.path.parent / "agent.sqlite3")
                agent = SimpleNamespace(store=AgentStore(path), session_id=ledger.session,
                    relay=lambda uri, body: ledger.post(uri.removeprefix("/v1/"), body, ledger.target))
                store = RunStore(safe_state(path.parent / "local"), start=False)
                self.addCleanup(store.close)
                exe = Execution(SimpleNamespace(agent=agent, store=store))
                ledger.beat()
                jid = ledger.submit()
                exe.claim()
                exe.flush()
                row, = exe.rows()
                if registered:
                    store.submit("취소 시험", {}, {"orbit_source":"elements","duration_s":2,"attitude":{"model":"test"}},
                        job_id=row["local_id"], cluster={k:row[k] for k in
                        ("job_id","attempt_id","request_sha256","issuer_node_id")})
                    exe.event(row, "preparing", phase="local_queue", local_state="registered")
                    exe.flush()
                self.assertTrue(ledger.post("jobs/" + jid + "/cancel", {"protocol_version":1})["cancel_requested"])
                exe.claim()
                exe.reconcile()
                exe.flush()
                self.assertEqual(ledger.get("jobs/" + jid)["status"], "cancelled")
                record = store.find_cluster(row["local_id"])
                if registered:
                    self.assertTrue(record["cancelled"])
                else:
                    self.assertIsNone(record)

    def test_clone_can_be_confirmed_at_new_location(self):
        import shutil
        from checks.stage1_agent_cases import AgentCases
        from stage2_web.cluster import ownership
        from stage2_web.cluster.agent import AgentStore
        from stage2_web.cluster.runtime import Runtime

        check_test_paths()
        case = AgentCases()
        case.setUp()
        self.addCleanup(case.doCleanups)
        original = case._runtime()
        first = case._network(original)
        original.close()
        folder = safe_state(case.root / "moved")
        shutil.copytree(original.folder, folder / "cluster")
        rt = Runtime(original.config, SimpleNamespace(folder=folder), None)
        rt.collect = case._capabilities
        self.addCleanup(rt.close)
        with (patch("stage2_web.cluster.transport.request") as network,
              patch("stage2_web.cluster.provider.Provider.tick") as provider,
              patch("stage2_web.cluster.transfer.TransferManager.start") as transfer,
              patch("stage2_web.cluster.inventory.Inventory.start") as scan):
            rt.start()
            self.assertEqual(rt.execution_state(), "clone_suspected")
            self.assertIsNone(rt.thread)
            for action in (network, provider, transfer, scan):
                action.assert_not_called()
        rt.action("clone/confirm-original", {})
        self.assertFalse(rt.clone)
        self.assertEqual(rt.status()["node_id"], first["node_id"])
        self.assertEqual(rt.agent.store.read()["installation_binding"], ownership.installation_binding(folder))
        self.assertEqual(AgentStore(original.agent.store.path).read()["installation_binding"],
                         ownership.installation_binding(original.store.folder))

    def test_boundary_recovery(self):
        check_test_paths()
        for point in ("before_reserve","after_reserve","after_rename","after_registration","after_completion"):
            with self.subTest(point=point):
                self.exercise(point)


def load_tests(loader, tests, pattern):
    check_test_paths()
    tests.addTests(loader.loadTestsFromNames(["checks.test_stage4_ledger", "checks.test_stage4_generation",
                                            "checks.test_stage4_ownership_logic"]))
    return tests
