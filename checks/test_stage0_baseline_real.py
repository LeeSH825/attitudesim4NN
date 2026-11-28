"""실제 Basilisk·Torch 기준선은 ORBIT_STAGE0_REAL=1에서만 실행한다."""

import os
import unittest


@unittest.skipUnless(os.environ.get("ORBIT_STAGE0_REAL") == "1", "ORBIT_STAGE0_REAL=1에서 실계산")
class LocalBaselineTest(unittest.TestCase):
    def test_portable_baseline(self):
        from .stage0_baseline import main

        main(["--compare"])


if __name__ == "__main__":
    unittest.main()
