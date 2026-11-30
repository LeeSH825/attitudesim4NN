"""Real remote generation and single training, verified from a different PC."""
import unittest

from checks.stage6_test_paths import check_paths

from checks.cluster_harness import network, wait_for
from checks.stage5_peer import remote_generation
from checks.stage6_results import verify_training


def setUpModule():
    check_paths()


class RemoteResults(unittest.TestCase):
    def test_generation_training_offline_and_saved_summary(self):
        with network("real", "single", 41, {}) as net:
            first, second, third = (net.nodes[i] for i in (1, 2, 3))
            done = remote_generation(net)
            path = "jobs/" + done["job_id"] + "/result"
            aid = net.prepare_input()
            jid = third.ok("jobs", net.body("train_single", aid))["job_id"]
            trained = net.finish(third, jid)
            verify_training(net, trained)
            second.stop(force=True)
            def unavailable():
                view = third.ok(path)
                return view if view["assets"][0]["reason"] == "provider_offline" else None
            view = wait_for("공급자 오프라인", unavailable, 45)
            self.assertEqual(view["job"]["events"], done["events"])
            status, error = third.raw(path + "/download")
            self.assertEqual((status, error["reason"], error["supply_reason"]),
                             (409, "result_unavailable", "provider_offline"))
            first.stop(force=True)
            stale = third.ok(path)
            self.assertTrue(stale["stale"])
            self.assertEqual(stale["job"], view["job"])
            self.assertGreater(stale["saved_at"], 0)
            first.start()
            wait_for("조정자 재접속", lambda: not third.ok(path)["stale"], 45)
            local_id = trained["result"]["local_id"]
            record = third.ok("/api/stage9/jobs/" + local_id)
            self.assertEqual(record["status"], "done")
            third.stop()
            third.start("off")
            self.assertEqual(third.ok("status"), {"enabled": False})
            self.assertEqual(third.ok("/api/stage9/jobs/" + local_id), record)
