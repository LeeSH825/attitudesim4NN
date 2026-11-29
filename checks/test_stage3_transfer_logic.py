"""Fast stage 3 checks using isolated state, real SQLite and loopback TLS."""
import os
import unittest

from checks.stage0_runtime import safe_state


def check_test_paths():
    safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
    for name in ("ORBIT_STUDIO_CLUSTER_KEY_DIR", "ORBIT_STUDIO_CLUSTER_CACHE_DIR"):
        if name in os.environ:
            safe_state(os.environ[name])


class LocalWebTest(unittest.TestCase):
    def test_disabled_routes_and_legacy_response_bytes(self):
        check_test_paths()
        from checks.test_stage0_services import ServiceTest

        ServiceTest.setUpClass()
        legacy = ServiceTest("test_previous_records")
        self.addCleanup(legacy.doCleanups)
        legacy.setUp()
        asset = "asset:" + "a" * 64
        for kind in ("dataset", "collection"):
            with self.subTest(kind=kind):
                code, _ = legacy.send("GET", f"/api/stage9/source?kind={kind}&id={asset}&include_pretrained=false")
                self.assertEqual(code, 404)
        for name in ("cache", "provider", "transfers"):
            self.assertEqual(legacy.send("GET", "/api/cluster/" + name)[0], 404)
        legacy.test_previous_records()


def load_tests(loader, tests, pattern):
    check_test_paths()
    tests.addTests(loader.loadTestsFromNames([
        "checks.stage3_provider_cases", "checks.stage3_cache_cases", "checks.stage3_receiver_cases",
    ]))
    return tests


if __name__ == "__main__":
    unittest.main()
