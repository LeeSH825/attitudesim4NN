"""Exercise the release UI through authenticated, isolated localhost server processes."""
from contextlib import ExitStack
import sys
import unittest

from checks.stage8_help_screens import base, drive, form_comparison, screenshots


@unittest.skipIf(sys.platform == "linux", "브라우저 시험은 전용 Chromium을 설치한 Windows 시험 줄에서 실행합니다.")
class SingleModeBrowser(unittest.TestCase):
    def test_no_network_matches_off_forms_and_request_bytes(self):
        self.assertEqual(form_comparison()["forms"], 3)

    def test_first_join_rejection_restarts_with_local_queue_and_setup_forms(self):
        from checks.stage8_preview import LOOPBACK, preview
        from checks.test_stage1_cluster_e2e import wait_for
        from checks.test_stage4_ownership_e2e import PROCESS_SETUP

        with preview(empty=True) as sample, ExitStack() as stack:
            coordinator = sample.nodes[1]
            network = coordinator.ok("network", dict(LOOPBACK, name="가입 시험"))
            pc = sample.add(stack, 2)

            def join():
                return pc.ok("join", dict(label="처음 참가", endpoint=network["endpoint"],
                                          ca_fingerprint=network["ca_fingerprint"],
                                          invite_code=coordinator.invite()["invite_code"]))

            pending = join()
            coordinator.ok("reject", {"enrollment_id": pending["enrollment_id"]})
            wait_for("첫 가입 거절 통지", lambda: pc.ok("status").get("reason") == "enrollment_rejected")
            self.assertFalse(pc.ok("status")["network"])
            pc.stop()
            marker = pc.root / "block-job"
            marker.touch()
            with (pc.temp / "sitecustomize.py").open("a", encoding="utf8", newline="\n") as setup:
                setup.write(PROCESS_SETUP)
            pc.start(mode=None, direct_python=True)
            wait_for("로컬 큐 열기", lambda: pc.ok("execution")["state"] == "open")
            status = pc.ok("status")
            self.assertEqual((status["role"], status["state"], status.get("node_id")),
                             ("unconfigured", "rejected", None))
            self.assertFalse(status["network"])
            self.assertTrue(status["protection_warning"])
            drive(dict(mode="rejected", origin=base(pc), login_file=str(pc.keys / "operator-login.txt"),
                       warning=status["protection_warning"]))

            pc.stop()
            marker.unlink()
            pc.start(mode=None, direct_python=True)
            fresh = join()
            coordinator.ok("approve", {"enrollment_id": fresh["enrollment_id"], "permissions": ["read"]})
            wait_for("새 초대로 첫 가입 승인", lambda: pc.ok("status").get("state") == "active")
            self.assertTrue(pc.ok("status")["network"])

    def test_all_screens_have_accessible_help(self):
        empty, full = screenshots()
        self.assertTrue({"login-code", "advertise", "join-ca"} <= set(empty["keys"]))
        self.assertTrue({"role", "memo", "approve", "save-permissions", "backup", "catalog-kind", "job-id",
                         "attempt-id", "summary", "provider-port", "cache-max", "placement", "estimate"}
                        <= set(full["keys"]))


if __name__ == "__main__":
    unittest.main()
