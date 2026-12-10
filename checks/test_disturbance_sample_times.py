"""균일 격자와 실측 표본 시각에서 교란의 사건·표본·난수 대응을 확인한다."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from srcs.configs import stage3
from srcs.disturbances import SampleTimeline, WindowState, realize


CHANNELS = {"p": ["gyro", "mag"]}


def gyro(kind, **values):
    return dict(kind=kind, sensor="gyro", profile="p", **values)


def mag(kind, **values):
    return dict(kind=kind, sensor="mag", profile="p", **values)


class SampleTimes(unittest.TestCase):
    def test_bee_disturbed_dataset_matches_base(self):
        from checks.stage0_runtime import BASE_COPIES, safe_state
        from checks.test_disturbance_identity import fixture

        base = BASE_COPIES / "base-7636ac0"
        if not (base / "checks/test_disturbance_identity.py").is_file():
            self.skipTest("7636ac0 기준 사본이 필요합니다.")
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        settings = dict(version=1, init_window="clear", field_injection="before_response", manual=[
            dict(kind="external_field", sensor="mag", profile="*", unit="uT", vector=[3., -1., 2.],
                 start_s=59., duration_s=None, period_s=3., duty=.5),
            dict(kind="noise_burst", sensor="gyro", profile="*", unit="ratio", factor=4.,
                 start_s=58., duration_s=85.5),
            dict(kind="spike", sensor="gyro", profile="*", unit="deg/s", axis="x", magnitude=2.,
                 time_s=71.95, length_samples=6),
        ], random=[dict(kind="bias_drift", sensor="mag", profile="*", unit="uT/h", rate_per_hour=300.,
                        rate=[-1., 2.], axis="random_direction", duration_s=[3., 7.], after="hold")])
        options = dict(model=True, policy="scenario_group", kinds=["gyro", "mag"], settings=settings,
                       duration=144, width=72)
        with TemporaryDirectory(dir=os.environ["TEMP"]) as scratch:
            old, new = Path(scratch) / "old", Path(scratch) / "new"
            probe = ("import json, sys; from pathlib import Path; from checks.test_disturbance_identity import fixture; "
                     "assert Path(fixture.__code__.co_filename).resolve().is_relative_to(Path.cwd()); "
                     "fixture(Path(sys.argv[1]), **json.loads(sys.argv[2]))")
            subprocess.run([sys.executable, "-B", "-c", probe, str(old), json.dumps(options)], cwd=base,
                           env={**os.environ, "PYTHONPATH": "", "ORBIT_STUDIO_STATE_DIR": str(Path(scratch) / "state")},
                           check=True, timeout=120)
            manifest = fixture(new, **options)
            history = json.loads((new / "disturbances.json").read_bytes())
            self.assertTrue(any(e["masked_samples"] for e in history["disturbances"]))
            self.assertTrue(all(row["disturbance"]["files"] for row in manifest["records"]))
            old_paths = {p.relative_to(old) for p in old.rglob("*") if p.is_file()}
            new_paths = {p.relative_to(new) for p in new.rglob("*") if p.is_file()}
            self.assertEqual(old_paths | {Path("generation_source.json")}, new_paths)
            for path in sorted(old_paths - {Path("manifest.json")}):
                self.assertTrue((old / path).read_bytes() == (new / path).read_bytes(), str(path))
            base_manifest = json.loads((old / "manifest.json").read_bytes())
            current_manifest = json.loads((new / "manifest.json").read_bytes())
            for key in ("generator_sha256", "generator_files_sha256", "prepare_sha256"):
                base_manifest.pop(key)
                current_manifest.pop(key)
            self.assertEqual(base_manifest, current_manifest)

    def test_uniform_events_intervals_outputs_and_counts(self):
        times = {"gyro": np.arange(1, 2401) / 10, "mag": np.arange(1., 241.)}
        rows = [
            gyro("spike", time_s=59.9, length_samples=8, magnitude=2., axis="z", unit="deg/s"),
            mag("bias_step", start_s=59.5, duration_s=121., magnitude=1., axis="x", unit="uT"),
            mag("bias_drift", start_s=119., duration_s=2., rate=2., axis="y", unit="uT/h", after="hold"),
            mag("external_field", start_s=65., duration_s=None, vector=[2., 0., 1.], unit="uT"),
            gyro("noise_burst", start_s=106., duration_s=None, factor=3., unit="ratio"),
            mag("stuck", start_s=118., duration_s=68., axis="x"),
            mag("saturation", start_s=115., duration_s=77., limit=1., axis="xyz", unit="uT"),
        ]
        generators = [gyro("spike", length_samples=[2, 20], rate_per_hour=250.,
                           magnitude=[1., 3.], axis="random_direction", unit="deg/s")]
        cfg = dict(version=1, manual=rows, random=generators, init_window="clear", field_injection="output")
        geometry = dict(saved_starts=[0, 120], window_s=120, native=True)
        grid = realize(cfg, 42, 240, CHANNELS, **geometry)
        timed = realize(cfg, 42, 240, CHANNELS, **geometry, sample_times=times)
        self.assertEqual(grid["disturbances"], timed["disturbances"])

        self.assertEqual(grid["warnings"], timed["warnings"])
        states = [WindowState(grid), WindowState(timed)]
        for window_id, start in enumerate((0, 120), 1):
            outcomes = []
            for state in states:
                data = {}
                for sensor, unit in (("gyro", "rad_s"), ("mag", "uT")):
                    t = times[sensor]
                    t = t[(start < t) & (t <= start + 120)]
                    data[sensor + "_t_s"] = t
                    data[f"{sensor}_raw_{unit}"] = np.column_stack((t, .5 * t, -t))
                ids, components = state.apply("p", 3, window_id, data, {"gyro_rad_s": .01, "mag_uT": 1.})
                outcomes.append((ids, components, data))
            self.assertEqual(outcomes[0][0], outcomes[1][0])
            for left, right in zip(outcomes[0][1:], outcomes[1][1:]):
                self.assertEqual(left.keys(), right.keys())
                for key in left:
                    np.testing.assert_array_equal(left[key], right[key])
        self.assertEqual(grid["disturbances"], timed["disturbances"])

    def test_uniform_spike_with_unsaved_window(self):
        times = np.arange(1., 241.)
        spike = mag("spike", time_s=119., length_samples=64, magnitude=1., axis="x", unit="uT")
        cfg = dict(version=1, manual=[spike], init_window="clear")
        geometry = dict(saved_starts=[0, 60, 180], window_s=60, native=True)
        grid = realize(cfg, 9, 240, {"p": ["mag"]}, **geometry)
        timed = realize(cfg, 9, 240, {"p": ["mag"]}, **geometry, sample_times={"mag": times})
        self.assertEqual(grid["disturbances"], timed["disturbances"])

    def test_irregular_spikes_across_gap_history_and_end(self):
        core = np.array([59.9, 60., 60.11, 99.9, 160.2, 160.27, 219.99, 220., 220.16, 259.75])
        history = np.array([-1., 97.99, 99.9, 150.12, 158., 159.96])
        rows = [
            gyro("spike", time_s=99.8, length_samples=3, magnitude=1., axis="x", unit="deg/s"),
            gyro("bias_step", start_s=150.1, duration_s=10., magnitude=1., axis="y", unit="deg/s"),
            gyro("spike", time_s=258., length_samples=10, magnitude=1., axis="z", unit="deg/s"),
            gyro("spike", time_s=259.9, length_samples=1, magnitude=1., axis="x", unit="deg/s"),
        ]
        geom = dict(saved_starts=[0, 160], window_s=100, native=True,
                    sample_times={"gyro": core}, history_times={"gyro": history}, realization=3)
        cfg = dict(version=1, manual=rows, init_window="allow")
        record = realize(cfg, 8, 260, {"p": ["gyro"]}, **geom)
        e1, e2, e3, e4 = record["disturbances"]
        timeline = SampleTimeline({"gyro": core}, {"gyro": history}, saved_starts=[0, 160],
                                  window_s=100, duration_s=260, init_window="allow")
        self.assertEqual([timeline.count_samples(e) for e in (e1, e2, e3, e4)], [4, 3, 1, 0])
        self.assertEqual(e1["applied_intervals"], [
            {"start_s": 99.9, "end_s": 99.9}, {"start_s": 160.2, "end_s": 160.27}])
        self.assertEqual(e2["applied_intervals"], [{"start_s": 150.12, "end_s": 159.96}])
        self.assertEqual(e3["applied_intervals"], [{"start_s": 259.75, "end_s": 259.75}])
        self.assertTrue(e3["clipped"])
        self.assertTrue(e4["clipped"])
        self.assertEqual(e4["applied_intervals"], [])
        t = np.r_[history[1:], core[4:]]
        data = {"gyro_t_s": t, "gyro_raw_rad_s": np.zeros((t.size, 3))}
        _, files = WindowState(record).apply("p", 9, 2, data, {"gyro_rad_s": .2})
        np.testing.assert_array_equal(files["gyro_disturbance_ids"][:, 0], [0, 1, 2, 2, 2, 1, 1, 0, 0, 0, 3])

        step = gyro("bias_step", start_s=0., duration_s=None, magnitude=1., axis="x", unit="deg/s")
        record = realize(dict(cfg, manual=[step], init_window="clear"), 8, 260, {"p": ["gyro"]}, **geom)
        e = record["disturbances"][0]
        self.assertEqual(e["masked_samples"], 6)
        self.assertEqual(e["applied_intervals"], [
            {"start_s": 60.11, "end_s": 159.96}, {"start_s": 220.16, "end_s": 259.75}])

    def test_short_window_clears_later_history_and_random_starts(self):
        core = np.array([25., 30., 80.2, 109.9])
        history = np.array([22.3, 40., 60., 60.01, 75.])
        geometry = dict(saved_starts=[0, 80], window_s=30, duration_s=110, init_window="clear")
        timeline = SampleTimeline({"gyro": core}, {"gyro": history}, **geometry)
        step = gyro("bias_step", start_s=0., duration_s=None, magnitude=1., axis="x", unit="deg/s")
        gen = gyro("bias_step", rate_per_hour=1000., duration_s=[1., 2.], magnitude=[1., 3.],
                   axis="random_axis", unit="deg/s")
        cfg = dict(version=1, manual=[step], random=[gen], init_window="clear")
        record = realize(cfg, 8, 110, {"p": ["gyro"]}, saved_starts=[0, 80], window_s=30,
                         native=True, sample_times=timeline, realization=2)
        step, *events = record["disturbances"]
        self.assertEqual(step["applied_intervals"], [{"start_s": 60.01, "end_s": 75.}])
        self.assertEqual(timeline.count_samples(step), 2)
        self.assertTrue(events)
        self.assertTrue(all(60. < e["start_s"] < 80. for e in events))

    def test_realization_rng_and_row_wise_noise(self):
        t = np.array([.11, .25, .48, .77])
        gen = gyro("bias_step", magnitude=[1, 2], axis="x", duration_s=[.01, .02],
                   rate_per_hour=18000., unit="deg/s")
        timeline = SampleTimeline({"gyro": t}, saved_starts=[0], window_s=1, duration_s=1, init_window="allow")
        kwargs = dict(saved_starts=[0], window_s=1, native=True, sample_times=timeline)
        cfg = dict(version=1, init_window="allow", random=[gen])
        for draw in [0, 3]:
            rec = realize(cfg, 19, 1, {"p": ["gyro"]}, realization=draw, **kwargs)
            rng = np.random.default_rng(np.random.SeedSequence([19, 35001, 0, draw]))
            starts = np.sort(rng.uniform(0., 1., rng.poisson(5.)))
            np.testing.assert_array_equal([e["start_s"] for e in rec["disturbances"]], starts)
            noise = gyro("noise_burst", start_s=.2, duration_s=.4, factor=2., unit="ratio")
            rec = realize(dict(version=1, init_window="allow", manual=[noise]), 19, 1, {"p": ["gyro"]},
                          realization=draw, **kwargs)
            self.assertIn("window_id,realization]", rec["rng_rule"])
            sigma = .05 * np.sqrt(1 / (2 * np.diff(t, prepend=0.)))
            data = {"gyro_t_s": t, "gyro_raw_rad_s": np.zeros((4, 3))}
            WindowState(rec).apply("p", 701, 8, data, {"gyro_rad_s": sigma[:, None]})
            rng = np.random.default_rng(np.random.SeedSequence([19, 35002, 1, 701, stage3.GYRO_WHITE_ID, 8, draw]))
            expected = np.zeros((4, 3))
            expected[1:3] = (sigma[1:3] * np.sqrt(3.))[:, None] * rng.standard_normal((2, 3))
            np.testing.assert_array_equal(data["gyro_raw_rad_s"], expected)
