"""Leaving a network: what blocks it, what can be discarded, and what is undone on refusal."""
from threading import Event, RLock
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from stage2_web.cluster.errors import ClusterError
from stage2_web.cluster.runtime import Runtime


def runtime(role="agent", state="active"):
    stub = SimpleNamespace(lock=RLock(), stop=Event(), wake=Event(), clone=False, _started=True,
                           agent=SimpleNamespace(store=SimpleNamespace(read=lambda: {"role": role, "state": state})),
                           _stop_services=MagicMock(), start=MagicMock(), _resolve_clone=MagicMock(return_value="done"))
    return stub


IDLE = dict(running=0, pending=0)
PENDING = dict(running=0, pending=2)
RUNNING = dict(running=1, pending=0)
IMPORTS = {"imports": [{"asset_id": "a" * 64, "kind": "collection"}, {"asset_id": "b" * 64, "kind": "training_result"}]}


class LeaveCases(unittest.TestCase):
    def leave(self, stub, blockers, body=None, listing=None, remove=None):
        with patch("stage2_web.cluster.runtime.operations.leave_blockers", side_effect=blockers), \
                patch("stage2_web.cluster.imports.listing", return_value=listing or {"imports": []}), \
                patch("stage2_web.cluster.imports.remove", remove or MagicMock()):
            return Runtime._leave(stub, {"confirm": True} if body is None else body)

    def refused(self, reason, *args, **kwargs):
        with self.assertRaises(ClusterError) as caught:
            self.leave(*args, **kwargs)
        self.assertEqual(caught.exception.reason, reason)

    def test_confirmation_and_configuration_are_required(self):
        self.refused("invalid_request", runtime(), [IDLE], body={"confirm": "yes"})
        self.refused("invalid_request", runtime(), [IDLE], body={"confirm": True, "extra": 1})
        self.refused("invalid_request", runtime(), [IDLE], body={"confirm": True, "discard": 1})
        self.refused("network_unconfigured", runtime(role="unconfigured"), [IDLE])

    def test_pending_work_needs_discard_and_running_work_always_blocks(self):
        stub = runtime()
        self.refused("leave_busy", stub, [PENDING])
        self.assertFalse(stub.stop.is_set())
        stub._stop_services.assert_not_called()
        self.refused("leave_running", runtime(), [RUNNING], body={"confirm": True, "discard": True})
        stub = runtime()
        self.assertEqual(self.leave(stub, [PENDING, PENDING], body={"confirm": True, "discard": True}), "done")
        stub._resolve_clone.assert_called_once_with("clone/rejoin", owned=True)

    def test_work_arriving_during_stop_restarts_services(self):
        stub = runtime(role="coordinator")
        self.refused("leave_running", stub, [IDLE, RUNNING])
        stub._stop_services.assert_called_once()
        stub.start.assert_called_once()
        self.assertFalse(stub.clone)
        stub._resolve_clone.assert_not_called()

    def test_revoked_pc_leaves_despite_leftovers(self):
        for state in ("revoked", "rejected"):
            stub = runtime(state=state)
            self.assertEqual(self.leave(stub, [RUNNING, RUNNING]), "done")
            self.assertTrue(stub.clone)
            stub._resolve_clone.assert_called_once_with("clone/rejoin", owned=True)

    def test_imported_collections_leave_the_list_and_models_stay(self):
        stub, remove = runtime(), MagicMock()
        self.assertEqual(self.leave(stub, [IDLE, IDLE], listing=IMPORTS, remove=remove), "done")
        remove.assert_called_once_with(stub, {"asset_id": "a" * 64})

    def test_failed_import_removal_keeps_the_network(self):
        stub = runtime()
        with self.assertRaises(OSError):
            self.leave(stub, [IDLE, IDLE], listing=IMPORTS, remove=MagicMock(side_effect=OSError))
        stub.start.assert_called_once()
        self.assertFalse(stub.clone)
        stub._resolve_clone.assert_not_called()

    def test_idle_pc_leaves(self):
        stub = runtime()
        self.assertEqual(self.leave(stub, [IDLE, IDLE]), "done")
        self.assertTrue(stub.stop.is_set())
        stub.start.assert_not_called()


class BlockerCases(unittest.TestCase):
    def test_counts_running_unreported_and_transfers(self):
        import time
        from checks.stage1_agent_cases import AgentCases
        from checks.stage6_test_paths import check_paths
        from stage2_web.cluster import db, operations
        check_paths()
        case = AgentCases()
        case.setUp()
        self.addCleanup(case.doCleanups)
        runtime = case._runtime(start=False)
        case._network(runtime)
        self.addCleanup(runtime.close)
        agent = runtime.agent
        self.assertEqual(operations.leave_blockers(agent), IDLE)
        now = time.time()
        with db.transaction(agent.store.path) as conn:
            for n, state in enumerate(("reserved", "running", "publishing", "succeeded", "failed", "stale")):
                conn.execute("""INSERT INTO execution_inbox(attempt_id,job_id,number,fence,local_id,issuer_node_id,
                    kind,spec,request_sha256,state,created_at,updated_at) VALUES(?,?,1,1,?,?,'generate','{}','x',?,?,?)""",
                             (f"a{n}", f"j{n}", f"l{n}", "n", state, now, now))
            # A finished attempt whose result is not reported, and one already reported.
            conn.execute("INSERT INTO execution_outbox(attempt_id,event_seq,payload,sent) VALUES('a3',1,'{}',0)")
            conn.execute("INSERT INTO execution_outbox(attempt_id,event_seq,payload,sent) VALUES('a4',1,'{}',1)")
            conn.executemany("INSERT INTO transfer_requests(request_id,asset_id,state,created_at) VALUES(?,?,?,?)",
                             [("r1", "x", "waiting", 0), ("r2", "x", "preparing", 0), ("r3", "y", "verified", 0)])
        # reserved + succeeded-unreported, and one asset still to arrive.
        self.assertEqual(operations.leave_blockers(agent), dict(running=2, pending=3))

    def test_interrupted_leave_is_finished_on_restart_and_moves_its_keys(self):
        from uuid import uuid4
        from checks.stage1_agent_cases import AgentCases
        from checks.stage6_test_paths import check_paths
        check_paths()
        case = AgentCases()
        case.setUp()
        self.addCleanup(case.doCleanups)
        first = case._runtime()
        case._network(first)
        suffix = uuid4().hex
        state = first.agent.store.update(retiring_identity=suffix, retiring_owned=True)
        keys = [state[f] for f in ("key_name", "server_key_name", "ca_key_name") if state.get(f)]
        self.assertTrue(keys)
        first.close()
        # A coordinator that crashed during leave comes back asking to finish it, not as a copy.
        second = case._runtime()
        status = second.status()
        self.assertEqual((status["execution_state"], status["reason"]), ("clone_suspected", "rejoin_in_progress"))
        self.assertEqual(second.action("clone/rejoin", {})["role"], "unconfigured")
        for name in keys:
            self.assertFalse(first.agent.key_path(name).exists())
            self.assertTrue((case.keys / ("retired-" + suffix) / first.agent.key_path(name).name).is_file())


if __name__ == "__main__":
    unittest.main()
