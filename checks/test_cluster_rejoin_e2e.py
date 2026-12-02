"""A PC revoked in one network joins another, and a coordinator leaves its network for a new one."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import tempfile
import unittest

from checks.stage0_runtime import safe_state
from checks.test_stage1_cluster_e2e import LOCAL, Node, wait_for


class RejoinTest(unittest.TestCase):
    def network(self, node, name):
        node.ok("network", {"name": name, "label": f"{node.number}번", "advertise_host": LOCAL, "bind_host": LOCAL,
                            "port": 0})
        status = node.ok("status")
        return status["endpoint"], status["ca_fingerprint"]

    def test_revoked_node_joins_a_new_network_and_a_coordinator_leaves(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        root = Path(tempfile.mkdtemp(prefix="rejoin-e2e-", dir=safe_state(os.environ["TEMP"])))
        self.addCleanup(shutil.rmtree, root, True)
        secrets = set()
        old, member, new = nodes = [Node(root, number, secrets) for number in (1, 2, 3)]
        for node in nodes:
            self.addCleanup(node.stop, True)
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(Node.start, nodes))

        endpoint, fingerprint = self.network(old, "이전 네트워크")
        joined = member.ok("join", {"label": "2번", "endpoint": endpoint, "ca_fingerprint": fingerprint,
                                    "invite_code": old.invite()["invite_code"]})
        old.ok("approve", {"enrollment_id": joined["enrollment_id"], "permissions": ["read"]})
        first_id = wait_for("가입", lambda: member.ok("status").get("node_id"), 30)
        wait_for("활성", lambda: member.ok("status").get("state") == "active", 30)
        old.ok("revoke", {"node_id": first_id})
        wait_for("폐기 통지", lambda: member.ok("status").get("state") == "revoked", 30)
        old.stop()  # The old network is gone, as after its coordinator was reset.

        # The revoked PC joins a network made by another coordinator.
        endpoint, fingerprint = self.network(new, "새 네트워크")
        rejoined = member.ok("rejoin", {"label": "2번", "endpoint": endpoint, "ca_fingerprint": fingerprint,
                                        "invite_code": new.invite()["invite_code"]})
        pending = new.ok("enrollments")["enrollments"]
        self.assertEqual([e["previous_node_id"] for e in pending], [None])
        new.ok("approve", {"enrollment_id": rejoined["enrollment_id"], "permissions": ["read"]})
        status = wait_for("새 네트워크 참가", lambda: (lambda s: s if s.get("state") == "active" else None)(
            member.ok("status")), 30)
        self.assertNotEqual(status["node_id"], first_id)
        self.assertEqual(status["ca_fingerprint"], fingerprint)

        # The coordinator leaves; its identity is archived and it can make another network.
        code, refusal = new.raw("leave", {"confirm": False})
        self.assertEqual((code, refusal["reason"]), (400, "invalid_request"))
        new.ok("leave", {"confirm": True})
        status = new.ok("status")
        self.assertEqual((status["role"], status["network"]), ("unconfigured", False))
        self.assertTrue(list((new.state / "runtime").glob("cluster-retired-*")))
        self.assertTrue(list(new.keys.glob("retired-*")))
        _, remade = self.network(new, "다시 만든 네트워크")
        self.assertNotEqual(remade, fingerprint)

        # The member, now without its coordinator, leaves too and can join anew.
        member.ok("leave", {"confirm": True})
        self.assertEqual(member.ok("status")["role"], "unconfigured")
