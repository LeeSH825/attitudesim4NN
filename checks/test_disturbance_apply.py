"""센서 단위 변환, 교란의 순서·경계, 시드 독립성과 저장한 성분을 확인한다."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from srcs.configs import stage3
from srcs.disturbances import DISTURBANCE_NOISE_ID, WindowState, realize


def row(kind, **values):
    return {"kind": kind, "sensor": "mag", "profile": "*", **values}


def setup(rows, *, duration=8, starts=(0,), width=8, init="allow", injection=None):
    settings = dict(version=1, manual=rows, init_window=init)
    if injection:
        settings["field_injection"] = injection
    record = realize(settings, 7, duration, {"sample": ["gyro", "mag"]},
                     saved_starts=starts, window_s=width, native=True)
    return record, WindowState(record)


def apply(state, times, original, window_id=0, sensor="mag", sigma=1.):
    unit = "uT" if sensor == "mag" else "rad_s"
    values = np.array(original, copy=True)
    arrays = {sensor + "_t_s": times, f"{sensor}_raw_{unit}": values}
    ids, files = state.apply("sample", 3, window_id, arrays, {f"{sensor}_{unit}": sigma})
    return values, ids, files


class SampleRules(unittest.TestCase):
    def test_additive_definitions_and_signed_zero_outside(self):
        cases = [
            (row("bias_step", unit="uT", magnitude=3, axis="x", start_s=2, duration_s=3),
             [0, 3, 3, 3, 0, 0, 0, 0]),
            (row("spike", unit="uT", magnitude=4, axis="x", time_s=2.5, length_samples=2),
             [0, 0, 4, 4, 0, 0, 0, 0]),
            (row("external_field", unit="uT", vector=[3., 0., 0.], period_s=2., duty=.5,
                 start_s=2, duration_s=None), [0, 3, 0, 3, 0, 3, 0, 3]),
        ]
        times = np.arange(1, 9)
        before = np.full((8, 3), -0.0)
        for event, delta in cases:
            injection = "output" if event["kind"] == "external_field" else None
            with self.subTest(kind=event["kind"]):
                record, state = setup([event], injection=injection)
                after, ids, files = apply(state, times, before)
                np.testing.assert_array_equal(after[:, 0], delta)
                np.testing.assert_array_equal(after[:, 1:].view(np.uint64), before[:, 1:].view(np.uint64))
                np.testing.assert_array_equal(files["mag_disturbance_uT"], after - before)
                self.assertEqual(ids, [1])
                mask = files["mag_disturbance_ids"][:, 0] == 0
                np.testing.assert_array_equal(after[mask].view(np.uint64), before[mask].view(np.uint64))
                self.assertEqual(record["disturbances"][0]["samples"]["sample"], (~mask).sum())
                self.assertEqual(record["disturbances"][0]["affected"]["sample"], np.count_nonzero(delta))

    def test_drift_and_stuck_across_unsaved_window(self):
        # Window 1 is a GUARD. Its first sample sets the hold used in the next saved window.
        rows = [
            row("bias_drift", unit="uT/h", rate=3600, axis="x", after="hold", start_s=2, duration_s=3),
            row("stuck", axis="y", start_s=4, duration_s=None),
        ]
        _, state = setup(rows, starts=(0, 6), width=3, duration=9)
        values = []
        for window in range(3):
            times = np.arange(3 * window + 1, 3 * window + 4)
            before = np.column_stack((np.zeros(3), times, np.zeros(3)))
            after, _, _ = apply(state, times, before, window)
            values.extend(after.tolist())
        np.testing.assert_array_equal(np.asarray(values)[:, 0], [0, 0, 1, 2, 3, 3, 3, 3, 3])
        np.testing.assert_array_equal(np.asarray(values)[:, 1], [1, 2, 3, 3, 3, 3, 3, 3, 3])

    def test_overlapping_stuck_axes_preserve_original_anchor(self):
        along_xy = [float(2**-.5), float(2**-.5), 0.]
        _, state = setup([row("stuck", axis="x", start_s=2, duration_s=5),
                          row("stuck", axis=along_xy, start_s=3, duration_s=2)])
        times = np.arange(1, 9)
        before = np.column_stack((times, times, times)).astype(float)
        after, _, _ = apply(state, times, before)
        # The oblique hold changes x while active. The first hold still owns its original anchor.
        self.assertNotEqual(after[3, 0], after[0, 0])
        np.testing.assert_array_equal(after[4:6, 0], [1., 1.])

    def test_initialization_mask_and_new_stuck_anchor(self):
        events = [
            row("stuck", axis="x", start_s=2, duration_s=None),
            row("bias_drift", unit="uT/h", rate=3600, axis="y", start_s=0, duration_s=None, after="zero"),
            row("spike", unit="uT", magnitude=20, axis="z", time_s=200, length_samples=2),
        ]
        record, state = setup(events, starts=(100, 200), width=100, duration=300, init="clear")
        for w in range(3):
            t = np.arange(w * 100 + 1, (w + 1) * 100 + 1)
            raw = np.column_stack((t.astype(float), np.full(100, -0.), np.full(100, -0.)))
            after, _, files = apply(state, t, raw, w)
            if w:
                np.testing.assert_array_equal(after[:60].view(np.uint64), raw[:60].view(np.uint64))
                np.testing.assert_array_equal(files["mag_disturbance_ids"][:60], 0)
                np.testing.assert_array_equal(after[60:, 0], w * 100 + 60)
                np.testing.assert_array_equal(after[60:, 1], t[60:])
            if w == 1:
                self.assertEqual(after[-1, 2], 20)
            if w == 2:
                self.assertFalse(after[:, 2].any())
        spike = next(e for e in record["disturbances"] if e["kind"] == "spike")
        self.assertEqual(spike["applied_intervals"], [dict(start_s=200, end_s=200)])
        self.assertEqual(spike["masked_samples"], 1)
        self.assertTrue(record["warnings"])

    def test_order_and_overlapping_ids(self):
        events = [
            row("spike", unit="uT", magnitude=9, axis="x", time_s=2, length_samples=4),
            row("stuck", axis="x", start_s=3, duration_s=3),
            row("saturation", unit="uT", limit=4, axis="x", start_s=2, duration_s=4),
            row("saturation", unit="uT", limit=1, axis="x", start_s=4, duration_s=1),
        ]
        record, state = setup(events)
        times = np.arange(1, 9)
        before = np.column_stack((times, times, times)).astype(float)
        after, _, files = apply(state, times, before)
        np.testing.assert_array_equal(after[:, 0], [1, 4, 4, 1, 4, 6, 7, 8])
        ids = files["mag_disturbance_ids"]
        self.assertEqual((ids.dtype, ids.shape), (np.int32, (8, 4)))
        np.testing.assert_array_equal(ids[3], [1, 2, 3, 4])
        np.testing.assert_array_equal(ids[0], 0)
        cap = next(x for x in record["disturbances"] if x.get("limit") == 1)
        self.assertEqual(cap["samples"], {"sample": 1})

    def test_noise_seed_and_units(self):
        events = [row("noise_burst", sensor="gyro", start_s=0., duration_s=1000., unit="ratio", factor=3.),
                  row("bias_step", sensor="gyro", start_s=1000., duration_s=None, unit="deg/s",
                      magnitude=180., axis="xyz")]
        _, state = setup(events, starts=(0,), width=1001, duration=1001)
        t = np.arange(1, 10011) / stage3.GYRO_HZ
        before = np.random.default_rng(123).standard_normal((len(t), 3))
        after, _, files = apply(state, t, before, sensor="gyro")
        mask = t < 1000.
        rng = np.random.default_rng([7, DISTURBANCE_NOISE_ID, 1, 3, stage3.GYRO_WHITE_ID, 0])
        expected = before[mask] + np.sqrt(8) * rng.standard_normal((mask.sum(), 3))
        np.testing.assert_array_equal(after[mask], expected)
        np.testing.assert_array_equal(after[~mask], before[~mask] + np.pi)
        # The relative SE of a Gaussian standard deviation at 29997 draws is about 0.0041.
        self.assertAlmostEqual(after[mask].std(), 3., delta=.07)
        np.testing.assert_array_equal(files["gyro_disturbance_rad_s"], after - before)

    def test_writer_carries_guard_and_records_hashes(self):
        from checks.stage0_runtime import safe_state
        from checks.test_stage3_noise_only import truth_window
        from srcs.datasets.metadata import sha256_file
        from srcs.disturbances.dataset import write_dataset
        from srcs.configs.truth import LEGACY_RATES
        from stage2_web.disturbance_views import _preview_counts

        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        profile = dict(rng_id=8, gyro_asd_deg_s_sqrt_hz=0.09, mag_output_rms_uT=0.75)
        config = dict(version=1, init_window="allow", manual=[
            row("bias_drift", unit="uT/h", rate=3600, axis="x", after="hold", start_s=4, duration_s=4),
            row("stuck", axis="y", start_s=8.5, duration_s=None),
        ])
        with TemporaryDirectory(dir=os.environ["TEMP"]) as scratch:
            root = safe_state(scratch) / "example"
            m = write_dataset(root, truth_window, 14, receipt_s=[3.5, 9.5], profiles={"profiles": {"p": profile}},
                              window_s=3, seed=7, epoch_utc="2026-01-01T00:00:00Z", noise_scale=0.,
                              disturbances=config)
            self.assertEqual([r["id"] for r in m["records"]], [1, 3])
            history = json.loads((root / "disturbances.json").read_bytes())
            self.assertEqual(history["windows"], {"1": [1], "3": [1, 2]})
            # Complete windows 1 and 3 were saved, 0 and 2 were GUARD, and samples 13–14 are the tail.
            self.assertIn("GUARD", history["counts_rule"])
            self.assertEqual([e["samples"]["p"] for e in history["disturbances"]], [11, 6])
            self.assertEqual([e["saved_samples"]["p"] for e in history["disturbances"]], [6, 3])
            starts = [r["start_s"] for r in m["records"]]
            preview = realize(config, 7, 14, {"p": ["mag", "gyro"]}, saved_starts=starts, window_s=3, native=False)
            _preview_counts(preview, starts, 3, LEGACY_RATES)
            for predicted, actual in zip(preview["disturbances"], history["disturbances"], strict=True):
                self.assertEqual(predicted["samples"], actual["samples"])
                self.assertEqual(predicted["saved_samples"], actual["saved_samples"])
            counted = {e["id"]: 0 for e in history["disturbances"]}
            for record in m["records"]:
                with np.load(root / record["disturbance"]["files"]["p"]["path"]) as archive:
                    ids = archive["mag_disturbance_ids"]
                    for event_id in counted:
                        counted[event_id] += np.count_nonzero(np.any(ids == event_id, axis=1))
            for event in history["disturbances"]:
                self.assertEqual(event["saved_samples"]["p"], counted[event["id"]])
            self.assertEqual(m["disturbances"]["sha256"], sha256_file(root / "disturbances.json"))
            last = root / "windows/0003"
            receipt = json.loads((last / "receipt.json").read_bytes())
            self.assertEqual(receipt, m["records"][-1])
            file = receipt["disturbance"]["files"]["p"]
            self.assertEqual(file["sha256"], sha256_file(root / file["path"]))
            with np.load(last / "p.npz") as measurement, np.load(root / file["path"]) as components:
                times = np.arange(10., 13.)
                expected = np.column_stack((times + 4., np.full(3, 16.), -times))
                np.testing.assert_array_equal(measurement["mag_raw_uT"], expected)
                np.testing.assert_array_equal(components["mag_disturbance_ids"], [[1, 2]] * 3)
                np.testing.assert_array_equal(components["mag_disturbance_uT"], expected - truth_window(9, 12)["mag_true_B_uT"])
                self.assertEqual(components["gyro_disturbance_ids"].shape, (30, 1))
                self.assertFalse(components["gyro_disturbance_rad_s"].any())
