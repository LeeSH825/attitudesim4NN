"""응답 앞에 넣은 본체 자기장을 독립적인 센서 스트림과 표본별로 대조한다."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from checks.stage0_runtime import safe_state
from checks.test_disturbance_identity import PROFILE, fixture
from srcs.datasets.metadata import sha256_file
from srcs.sensors import simulation


class BeforeResponse(unittest.TestCase):
    def test_mask_pulse_bias_and_shared_noise(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        with TemporaryDirectory(dir=os.environ["TEMP"]) as scratch:
            root = Path(scratch)
            args = (True, "scenario_group", ("gyro", "mag"))
            options = dict(duration=168, width=80)
            vector = [14., -7., 1.5]
            event = dict(kind="external_field", sensor="mag", profile="*", unit="uT", start_s=9,
                         duration_s=None, vector=vector, period_s=8, duty=.5)
            settings = dict(version=1, init_window="clear", field_injection="before_response", manual=[event])
            base, oracle, actual = (root / name for name in ("baseline", "expected", "actual"))
            fixture(base, *args, **options)
            manifest = fixture(actual, *args, settings=settings, **options)
            original_field = simulation.platform_field

            def applied(times):
                masked = ((times > 0) & (times <= 60)) | ((times > 80) & (times <= 140))
                return (times >= 9) & ~masked & (((times - 9) % 8) < 4)

            def disturbed_platform(times, *args, **kwargs):
                field = original_field(times, *args, **kwargs)
                field[applied(times)] += vector
                return field

            # Use the original white-noise and sensor pipeline as an independent oracle.
            with patch.object(simulation, "platform_field", disturbed_platform):
                fixture(oracle, *args, **options)
            summary = manifest["disturbances"]
            self.assertEqual(sha256_file(actual / "disturbances.json"), summary["sha256"])
            record = json.loads((actual / "disturbances.json").read_bytes())
            self.assertEqual((summary["count"], summary["windows"], record["order"][0]), (1, 2, "before_response"))
            self.assertEqual(record["disturbances"][0]["samples"], {PROFILE: 48})
            self.assertEqual(record["disturbances"][0]["affected"], {PROFILE: int(applied(np.arange(1, 169)).sum())})
            for row in manifest["records"]:
                profile = Path(row["profiles"][PROFILE]["path"])
                entry = row["disturbance"]["files"][PROFILE]
                self.assertEqual(sha256_file(actual / entry["path"]), entry["sha256"])
                receipt = json.loads((actual / profile.parent / "receipt.json").read_bytes())
                self.assertEqual(row, receipt)
                self.assertEqual(record["windows"][str(row["id"])], row["disturbance"]["ids"])
                with (np.load(actual / profile) as a, np.load(base / profile) as b, np.load(oracle / profile) as o,
                      np.load(actual / entry["path"]) as d):
                    times = a["mag_t_s"]
                    active = applied(times)
                    for key in a.files:
                        self.assertEqual(a[key].tobytes(), o[key].tobytes(), key)
                        if key != "mag_raw_uT":
                            self.assertEqual(a[key].tobytes(), b[key].tobytes(), key)
                    self.assertEqual(a["mag_raw_uT"][~active].tobytes(), b["mag_raw_uT"][~active].tobytes())
                    delta = a["mag_raw_uT"] - b["mag_raw_uT"]
                    np.testing.assert_array_equal(delta, d["mag_disturbance_uT"])
                    self.assertTrue(np.any(np.abs(delta[active] - vector) > 1e-7))
                    np.testing.assert_array_equal(d["mag_disturbance_ids"][:, 0], (times - 1) % 80 >= 60)
                    self.assertEqual(d["mag_disturbance_ids"].dtype, np.int32)
                    self.assertFalse(d["gyro_disturbance_ids"].any())
