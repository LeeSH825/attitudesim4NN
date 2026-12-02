"""Leaving a network refuses while work remains, also when work arrives while the services stop."""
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


IDLE = dict(active_attempts=0, active_transfers=0)
BUSY = dict(active_attempts=1, active_transfers=0)


class LeaveCases(unittest.TestCase):
    def leave(self, stub, activity, body=None):
        with patch("stage2_web.cluster.runtime.operations.activity", side_effect=activity):
            return Runtime._leave(stub, {"confirm": True} if body is None else body)

    def refused(self, reason, *args, **kwargs):
        with self.assertRaises(ClusterError) as caught:
            self.leave(*args, **kwargs)
        self.assertEqual(caught.exception.reason, reason)

    def test_confirmation_and_configuration_are_required(self):
        self.refused("invalid_request", runtime(), [IDLE], body={"confirm": "yes"})
        self.refused("invalid_request", runtime(), [IDLE], body={"confirm": True, "extra": 1})
        self.refused("network_unconfigured", runtime(role="unconfigured"), [IDLE])

    def test_busy_pc_keeps_running(self):
        stub = runtime()
        self.refused("leave_busy", stub, [BUSY])
        self.assertFalse(stub.stop.is_set())
        stub._stop_services.assert_not_called()
        stub._resolve_clone.assert_not_called()

    def test_work_arriving_during_stop_restarts_services(self):
        stub = runtime(role="coordinator")
        self.refused("leave_busy", stub, [IDLE, BUSY])
        stub._stop_services.assert_called_once()
        stub.start.assert_called_once()
        self.assertFalse(stub.clone)
        stub._resolve_clone.assert_not_called()

    def test_revoked_pc_leaves_despite_leftovers(self):
        for state in ("revoked", "rejected"):
            stub = runtime(state=state)
            self.assertEqual(self.leave(stub, [BUSY, BUSY]), "done")
            self.assertTrue(stub.clone)
            stub._resolve_clone.assert_called_once_with("clone/rejoin", owned=True)

    def test_idle_pc_leaves(self):
        stub = runtime()
        self.assertEqual(self.leave(stub, [IDLE, IDLE]), "done")
        self.assertTrue(stub.stop.is_set())
        stub.start.assert_not_called()


if __name__ == "__main__":
    unittest.main()
