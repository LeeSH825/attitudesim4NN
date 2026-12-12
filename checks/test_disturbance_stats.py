"""무작위 교란의 자세 구간별 발생률과 방향 퍼짐: 설정 검사, 구간표, 구간별 개수, 0인 축, v1.1.5 바이트 동일성."""

from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from checks.stage0_runtime import safe_state
from checks.test_disturbance_identity import BASE_COPIES, PROFILE, fixture, truth


PROJECT = Path(__file__).resolve().parents[1]
DURATION, WIDTH = 168, 80
# v1.1.5도 읽는 설정 꼴. 짧은 임무에서도 사건이 나오게 발생률만 키웠다.
GENERATOR = dict(kind="external_field", sensor="mag", profile="*", unit="uT", rate_per_hour=120.,
                 duration_s=[20., 30.], magnitude_uT=[17.7, 154.2], direction="random_direction")
BIAS = dict(kind="bias_step", sensor="gyro", profile="*", unit="deg/s", rate_per_hour=60.,
            duration_s=[5., 9.], magnitude=[-.2, .3], axis="random_direction")


def v115_settings(form):
    """old는 v1.1.5 꼴 그대로, equal은 세 칸·세 값을 같게 적은 꼴, usual은 «평소 자세 중» 칸만 열린 자료에서
    잠긴 두 칸이 0인 꼴(잠금 검사를 거친다)이다."""
    def generator(row):
        if form == "old":
            return row
        out = {k: v for k, v in row.items() if k != "rate_per_hour"}
        rate = row["rate_per_hour"]
        out["rate_per_hour_by_attitude"] = (dict.fromkeys(("sun", "slew", "station"), rate) if form == "equal"
                                            else {"sun": rate, "slew": 0., "station": 0.})
        if row["kind"] == "external_field":
            out["direction_spread"] = [2.5, 2.5, 2.5]
        return out
    return {"before": dict(version=1, init_window="clear", field_injection="before_response",
                           random=[generator(GENERATOR), generator(BIAS)]),
            "output": dict(version=1, init_window="allow", field_injection="output", random=[generator(GENERATOR)])}


def probe(output, form):
    """기준 사본과 현재 트리에서 같은 교란 자료를 만든다(test_disturbance_identity의 방식)."""
    settings = v115_settings(form)
    if form == "usual":
        from srcs.disturbances.attitude_segments import USUAL_ONLY
        from srcs.disturbances.settings import lock_attitudes
        settings = {key: lock_attitudes(value, USUAL_ONLY) for key, value in settings.items()}
    fixture(output / "before", True, "scenario_group", ("gyro", "mag"), settings["before"], duration=DURATION, width=WIDTH)
    fixture(output / "output", False, "scenario_group", ("mag",), settings["output"], duration=DURATION, width=WIDTH)


def segment_kind(segments, t):
    return next(s["kind"] for s in segments if s["start_s"] <= t < s["end_s"])


class StatsSettings(unittest.TestCase):
    def check(self, row, injection="output"):
        from srcs.disturbances.settings import canonical

        settings = dict(version=1, init_window="allow", random=[row])
        if row["kind"] == "external_field":
            settings["field_injection"] = injection
        return canonical(settings, 3600., {PROFILE: ["gyro", "mag"]}, True)["random"][0]

    def test_equal_rates_are_stored_as_one_rate(self):
        row = {k: v for k, v in GENERATOR.items() if k != "rate_per_hour"}
        same = self.check(dict(row, rate_per_hour_by_attitude={"sun": 3, "slew": 3., "station": 3.}))
        self.assertEqual(same, self.check(dict(row, rate_per_hour=3.)))
        self.assertNotIn("rate_per_hour_by_attitude", same)
        split = self.check(dict(row, rate_per_hour_by_attitude={"sun": 1., "slew": 7., "station": 2.}))
        self.assertEqual(split["rate_per_hour_by_attitude"], {"sun": 1., "slew": 7., "station": 2.})
        self.assertNotIn("rate_per_hour", split)

    def test_rate_errors(self):
        row = {k: v for k, v in GENERATOR.items() if k != "rate_per_hour"}
        cases = {
            "모두 입력": {"sun": 1., "slew": 2.},
            "0 이상": {"sun": 1., "slew": -.5, "station": 2.},
            "하나 이상은 0보다": {"sun": 0, "slew": 0., "station": -0.},
            "유한한": {"sun": 1., "slew": float("inf"), "station": 2.},
        }
        for message, rates in cases.items():
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.check(dict(row, rate_per_hour_by_attitude=rates))
        # 0인 칸은 허용한다(그 자세 구간에서는 생기지 않음).
        only_station = self.check(dict(row, rate_per_hour_by_attitude={"sun": 0, "slew": -0., "station": 3}))
        self.assertEqual(json.dumps(only_station["rate_per_hour_by_attitude"]), '{"sun": 0.0, "slew": 0.0, "station": 3.0}')
        with self.assertRaisesRegex(ValueError, "하나로만"):
            self.check(dict(row, rate_per_hour=1., rate_per_hour_by_attitude={"sun": 1., "slew": 2., "station": 3.}))

    def test_spread(self):
        self.assertNotIn("direction_spread", self.check(dict(GENERATOR, direction_spread=[2, 2, 2])))
        self.assertEqual(self.check(dict(GENERATOR, direction_spread=[1, 0, 3]))["direction_spread"], [1., 0., 3.])
        cases = {"0 이상": [1., -1., 3.], "모두 0": [0, 0, 0], "세 축": [1., 2.], "유한한": [1., "2", 3.]}
        for message, spread in cases.items():
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.check(dict(GENERATOR, direction_spread=spread))
        with self.assertRaisesRegex(ValueError, "무작위 방향에서만"):
            self.check(dict(GENERATOR, direction="z", direction_spread=[1., 0., 3.]))
        with self.assertRaisesRegex(ValueError, "지원하지 않는"):
            self.check(dict(BIAS, direction_spread=[1., 0., 3.]))

    def test_normalize_does_not_need_segments(self):
        from srcs.disturbances import normalize, realize

        row = {k: v for k, v in GENERATOR.items() if k != "rate_per_hour"}
        row["rate_per_hour_by_attitude"] = {"sun": 1., "slew": 50., "station": 2.}
        settings = dict(version=1, init_window="clear", field_injection="output", random=[row, BIAS])
        args = (5, 3600, {PROFILE: ["gyro", "mag"]})
        cfg = normalize(settings, *args, saved_starts=[0], window_s=3600, native=True)
        self.assertEqual(cfg["random"][0]["rate_per_hour_by_attitude"], row["rate_per_hour_by_attitude"])
        with self.assertRaisesRegex(ValueError, "자세 구간표"):
            realize(settings, *args, saved_starts=[0], window_s=3600, native=True)

    def test_preview_leaves_out_segmented_generators(self):
        """생성 전 미리보기는 자세 구간별 생성기만 빼고 알린다. 다른 생성기는 실제 생성과 같은 사건이다."""
        from srcs.disturbances import realize
        from srcs.disturbances.events import SegmentedSettings

        row = {k: v for k, v in GENERATOR.items() if k != "rate_per_hour"}
        row["rate_per_hour_by_attitude"] = {"sun": 0., "slew": 50., "station": 2.}
        settings = dict(version=1, init_window="clear", field_injection="output", random=[row, BIAS])
        args = (5, 3600, {PROFILE: ["gyro", "mag"]})
        preview = realize(settings, *args, saved_starts=[0], window_s=3600, native=True, defer_segmented=True)
        self.assertIn("무작위 1행: 자세 구간은 자료를 만들 때 정해져 미리보기에 없습니다.", preview["warnings"])
        self.assertNotIn("attitude_segments", preview)
        self.assertEqual(preview["settings"]["random"][0]["rate_per_hour_by_attitude"], row["rate_per_hour_by_attitude"])
        segments = [{"kind": "sun", "start_s": 0., "end_s": 1000.}, {"kind": "slew", "start_s": 1000., "end_s": 1100.},
                    {"kind": "station", "start_s": 1100., "end_s": 3600.}]
        full = realize(SegmentedSettings(settings, segments, "x"), *args, saved_starts=[0], window_s=3600, native=True)
        strip = lambda events: [{k: v for k, v in e.items() if k != "id"} for e in events if e["source_index"] == 1]
        self.assertTrue(strip(full["disturbances"]))
        self.assertEqual(strip(preview["disturbances"]), strip(full["disturbances"]))
        self.assertEqual({e["source_index"] for e in preview["disturbances"]}, {1})


class AttitudeSegments(unittest.TestCase):
    def test_station_passes(self):
        from srcs.disturbances.attitude_segments import station_pass_segments

        def table(intervals, slew=63., duration=5400.):
            return [(s["kind"], s["start_s"], s["end_s"]) for s in station_pass_segments(intervals, slew, duration)]

        self.assertEqual(table([]), [("sun", 0., 5400.)])
        self.assertEqual(table([[1000., 1500.]]), [("sun", 0., 1000.), ("slew", 1000., 1063.), ("station", 1063., 1437.),
                                                  ("slew", 1437., 1500.), ("sun", 1500., 5400.)])
        # 짧은 통과는 두 기동이 길이를 나눠 갖고 지상국 지향 구간이 없다.
        self.assertEqual(table([[3000., 3100.]]), [("sun", 0., 3000.), ("slew", 3000., 3100.), ("sun", 3100., 5400.)])
        # 임무 시작에 걸린 통과는 진입 기동이 없고, 임무 끝까지 이어진 통과는 복귀 기동이 없다.
        self.assertEqual(table([[0., 200.], [5300., 5400.]]),
                         [("station", 0., 137.), ("slew", 137., 200.), ("sun", 200., 5300.),
                          ("slew", 5300., 5363.), ("station", 5363., 5400.)])
        self.assertEqual(table([[0., 5400.]]), [("station", 0., 5400.)])

    def test_truth_segments_need_station_pointing_record(self):
        from srcs.disturbances.attitude_segments import truth_segments

        visibility = {"station_id": "s", "min_elevation_deg": 5., "slew_s": 63., "min_contact_s": 126.}
        config = {"attitude": {"model": "sun_pointing", "schedule_s": [], "station_visibility": visibility}}
        manifest = {"attitude": {"station_visibility": dict(visibility, intervals_s=[[100., 300.]], skipped_intervals_s=[])}}
        self.assertEqual([s["kind"] for s in truth_segments(manifest, config, 600)], ["sun", "slew", "station", "slew", "sun"])
        # 지구 지향 + 지상국 고도각 지향도 같은 기록과 규칙으로 구간표를 만든다(«평소 자세 중» = 지구 지향 중).
        earth = {"attitude": {"model": "earth_pointing", "station_visibility": visibility}}
        self.assertEqual(truth_segments(manifest, earth, 600), truth_segments(manifest, config, 600))
        with self.assertRaisesRegex(ValueError, "통과 구간 기록이 없어"):
            truth_segments({"attitude": {}}, config, 600)
        for attitude in ({"model": "sun_pointing"}, {"model": "earth_pointing"}, {},
                         {"model": "reaction_wheels", "station_visibility": visibility},
                         {"model": "scheduled_pointing", "station_visibility": visibility},
                         {"model": "sun_pointing", "schedule_s": [10, 20, 30, 40], "station_visibility": visibility}):
            with self.subTest(attitude=attitude), self.assertRaisesRegex(ValueError, "«평소 자세 중» 칸만"):
                truth_segments(manifest, {"attitude": attitude}, 600)


class AttitudeLocks(unittest.TestCase):
    """자료의 자세 설정에 없는 자세의 칸은 0으로 잠기고, 0이 아니면 서버가 막는다."""

    ROW = dict(kind="spike", sensor="gyro", profile="*", unit="deg/s", length_samples=[1, 2], magnitude=[.5, 1.], axis="z")
    VISIBILITY = {"station_id": "s", "min_elevation_deg": 5., "slew_s": 63., "min_contact_s": 126.}

    def settings(self, rates):
        return dict(version=1, init_window="allow", random=[dict(self.ROW, rate_per_hour_by_attitude=rates)])

    def test_open_attitudes(self):
        from srcs.disturbances.attitude_segments import USUAL_ONLY, open_attitudes

        everything = ("sun", "slew", "station")
        visibility = self.VISIBILITY
        timetable = {"initial_target": "sun", "transitions": [{"start_s": 10, "end_s": 20, "target": "earth"}]}
        cases = [({"model": "sun_pointing"}, USUAL_ONLY), ({}, USUAL_ONLY), ({"model": "earth_pointing"}, USUAL_ONLY),
                 ({"model": "sun_pointing", "station_visibility": visibility}, everything),
                 ({"model": "sun_pointing", "schedule_s": [], "station_visibility": visibility}, everything),
                 ({"model": "earth_pointing", "station_visibility": visibility}, everything),
                 # 예약 지향과 반작용휠은 지상국 고도각 지향을 켜도 «평소 자세 중» 칸만 열린다.
                 ({"model": "scheduled_pointing", "schedule_s": timetable}, USUAL_ONLY),
                 ({"model": "scheduled_pointing", "schedule_s": timetable, "station_visibility": visibility}, USUAL_ONLY),
                 ({"model": "sun_pointing", "schedule_s": timetable, "station_visibility": visibility}, USUAL_ONLY),
                 ({"model": "reaction_wheels", "commands": []}, USUAL_ONLY),
                 ({"model": "reaction_wheels", "station_visibility": dict(visibility, slew_s=None)}, USUAL_ONLY)]
        for attitude, expected in cases:
            with self.subTest(attitude=attitude):
                self.assertEqual(open_attitudes({"attitude": attitude}), expected)
        with self.assertRaisesRegex(ValueError, "지향 모드를 알 수 없어"):
            open_attitudes({"attitude": {"model": "SCA1B"}})

    def test_one_open_field_is_the_whole_mission_rate(self):
        from srcs.disturbances.attitude_segments import USUAL_ONLY
        from srcs.disturbances.settings import lock_attitudes

        given = self.settings({"sun": 5, "slew": 0, "station": -0.})
        locked = lock_attitudes(given, USUAL_ONLY)
        self.assertEqual(locked["random"], [dict(self.ROW, rate_per_hour=5.)])
        self.assertIn("rate_per_hour_by_attitude", given["random"][0])  # 받은 설정은 바꾸지 않는다.
        old = dict(version=1, init_window="allow", random=[dict(self.ROW, rate_per_hour=5.)])
        self.assertIs(lock_attitudes(old, USUAL_ONLY), old)
        # 세 칸이 모두 열린 자료에서는 그대로 둔다.
        split = self.settings({"sun": 5, "slew": 2, "station": 0})
        self.assertEqual(lock_attitudes(split, ("sun", "slew", "station")), split)

    def test_locked_field_must_be_zero(self):
        from srcs.disturbances.attitude_segments import USUAL_ONLY
        from srcs.disturbances.settings import lock_attitudes

        for rates, label in (({"sun": 5, "slew": 2, "station": 0}, "회전 중"), ({"sun": 5, "slew": 0, "station": 3}, "지상국 지향 중"),
                             ({"sun": 5, "slew": 5, "station": 5}, "회전 중")):
            with self.subTest(rates=rates), self.assertRaisesRegex(
                    ValueError, f"^무작위 1행: 이 자료의 자세 설정에는 «{label}» 구간이 없어 그 칸은 0이어야 합니다.$"):
                lock_attitudes(self.settings(rates), USUAL_ONLY)
        with self.assertRaisesRegex(ValueError, "^무작위 1행: 자세 구간별 시간당 평균 발생 수 중 하나 이상은 0보다"):
            lock_attitudes(self.settings({"sun": 0, "slew": 0, "station": 0}), USUAL_ONLY)

    def test_preview_and_submission_use_the_lock(self):
        from stage2_web.disturbance_views import sensor_disturbances

        def run(attitude, rates, normalize_only=False):
            output = {"window_s": 60, "window_policy": "scenario_group", "sensor_model": {}, "profiles": ["p"],
                      "seed": 4, "disturbances": rates if "version" in rates else self.settings(rates)}
            cfg = {"duration_s": 600, "epoch_utc_iso": "2026-01-01T00:00:00Z", "attitude": attitude,
                   "truth": {"gyro_rate_hz": 10, "mag_rate_hz": 1}}
            return sensor_disturbances(output, cfg, normalize_only=normalize_only)

        sun = {"model": "sun_pointing"}
        old = dict(version=1, init_window="allow", random=[dict(self.ROW, rate_per_hour=50.)])
        self.assertEqual(run(sun, {"sun": 50, "slew": 0, "station": 0}), run(sun, old))
        self.assertEqual(run(sun, {"sun": 50, "slew": 0, "station": 0}, True)["random"], old["random"])
        with self.assertRaisesRegex(ValueError, "«지상국 지향 중» 구간이 없어"):
            run(sun, {"sun": 50, "slew": 0, "station": 1}, True)
        station = dict(sun, station_visibility=self.VISIBILITY)
        record = run(station, {"sun": 50, "slew": 0, "station": 1})
        self.assertIn("무작위 1행: 자세 구간은 자료를 만들 때 정해져 미리보기에 없습니다.", record["warnings"])


class SegmentCounts(unittest.TestCase):
    """긴 합성 임무에서 구간 종류별 사건 수가 «길이 합 × 발생률 / 3600»에 맞고 시작 시각이 그 종류의 구간에 든다."""

    def test_counts_follow_rates(self):
        from srcs.disturbances import realize
        from srcs.disturbances.events import SegmentedSettings

        period, cycles = 6000., 60
        segments = []
        for k in range(cycles):
            t = k * period
            for kind, length in (("sun", 4000.), ("slew", 100.), ("station", 1800.), ("slew", 100.)):
                segments.append({"kind": kind, "start_s": t, "end_s": t + length})
                t += length
        duration = int(period * cycles)
        rates = {"sun": 20., "slew": 600., "station": 50.}
        totals = {kind: sum(s["end_s"] - s["start_s"] for s in segments if s["kind"] == kind) for kind in rates}
        row = dict(kind="spike", sensor="gyro", profile="*", unit="deg/s", length_samples=[1, 1], magnitude=[1., 1.],
                   axis="x", rate_per_hour_by_attitude=rates)
        width = 5400
        starts = list(range(0, duration - width + 1, width))
        settings = SegmentedSettings(dict(version=1, init_window="clear", random=[row]), segments, "합성 구간표")
        record = realize(settings, 21, duration, {PROFILE: ["gyro"]}, saved_starts=starts, window_s=width, native=True)
        self.assertEqual(record["attitude_segments"], segments)
        self.assertEqual(record["attitude_segments_source"], "합성 구간표")
        self.assertIn("per attitude segment kind", record["rng_rule"])
        counts = dict.fromkeys(rates, 0)
        for event in record["disturbances"]:
            t = event["start_s"]
            counts[segment_kind(segments, t)] += 1
            # «비움»으로 막힌 저장 창의 첫 60초에는 시작하지 않는다.
            self.assertFalse(any(s < t <= s + 60 for s in starts), t)
        for kind, rate in rates.items():
            mean = totals[kind] * rate / 3600
            with self.subTest(kind=kind, mean=mean, count=counts[kind]):
                self.assertLess(abs(counts[kind] - mean), 4 * mean ** .5)
        # 같은 시드는 같은 실현이다.
        again = realize(settings, 21, duration, {PROFILE: ["gyro"]}, saved_starts=starts, window_s=width, native=True)
        self.assertEqual(json.dumps(record, sort_keys=True), json.dumps(again, sort_keys=True))

    def test_zero_rate_kinds_get_no_events(self):
        """«지상국 지향 중에만 생김»: 다른 두 칸이 0이면 사건이 모두 지상국 지향 구간에서 시작한다."""
        from srcs.disturbances import realize
        from srcs.disturbances.events import SegmentedSettings

        segments = []
        for k in range(20):
            t = k * 3000.
            for kind, length in (("sun", 2000.), ("slew", 60.), ("station", 880.), ("slew", 60.)):
                segments.append({"kind": kind, "start_s": t, "end_s": t + length})
                t += length
        row = dict(kind="spike", sensor="gyro", profile="*", unit="deg/s", length_samples=[1, 1], magnitude=[1., 1.],
                   axis="x", rate_per_hour_by_attitude={"sun": 0., "slew": 0., "station": 30.})
        settings = SegmentedSettings(dict(version=1, init_window="allow", random=[row]), segments, "x")
        record = realize(settings, 8, 60000, {PROFILE: ["gyro"]}, saved_starts=[0], window_s=60000, native=True)
        self.assertGreater(len(record["disturbances"]), 20)
        self.assertEqual({segment_kind(segments, e["start_s"]) for e in record["disturbances"]}, {"station"})

    def test_equal_rates_take_the_old_path(self):
        from srcs.disturbances import realize
        from srcs.disturbances.events import SegmentedSettings

        row = {k: v for k, v in GENERATOR.items() if k != "rate_per_hour"}
        equal = dict(row, rate_per_hour_by_attitude=dict.fromkeys(("sun", "slew", "station"), 120.),
                     direction_spread=[.5, .5, .5])
        args = (9, 3600, {PROFILE: ["gyro", "mag"]})
        base = dict(version=1, init_window="clear", field_injection="output")
        old = realize(dict(base, random=[GENERATOR]), *args, saved_starts=[0], window_s=3600, native=True)
        segments = [{"kind": "sun", "start_s": 0., "end_s": 3600.}]
        for settings in (dict(base, random=[equal]), SegmentedSettings(dict(base, random=[equal]), segments, "x")):
            new = realize(settings, *args, saved_starts=[0], window_s=3600, native=True)
            self.assertEqual(json.dumps(old, sort_keys=True), json.dumps(new, sort_keys=True))


class ZeroAxis(unittest.TestCase):
    def test_zero_spread_axis_is_exactly_zero(self):
        from srcs.disturbances import realize

        row = dict(GENERATOR, rate_per_hour=400., direction_spread=[1., 0., 3.])
        settings = dict(version=1, init_window="allow", field_injection="output", random=[row])
        record = realize(settings, 4, 3600, {PROFILE: ["mag"]}, saved_starts=[0], window_s=3600, native=False)
        events = record["disturbances"]
        self.assertGreater(len(events), 100)
        self.assertIn("direction_spread", record["rng_rule"])
        for event in events:
            self.assertEqual(event["direction"][1], 0.)
            self.assertEqual(event["vector"][1], 0.)
        x, z = (np.mean([abs(e["direction"][i]) for e in events]) for i in (0, 2))
        self.assertGreater(z, x)

    def test_zero_axis_in_saved_component(self):
        temp = Path(self.enterContext(TemporaryDirectory(dir=os.environ.get("TEMP"))))
        row = dict(GENERATOR, direction_spread=[1., 0., 3.])
        settings = dict(version=1, init_window="allow", field_injection="output", random=[row])
        manifest = fixture(temp / "d", False, "scenario_group", ("mag",), settings, duration=DURATION, width=WIDTH)
        seen = 0
        for record in manifest["records"]:
            entry = record["disturbance"]["files"].get(PROFILE)
            if entry is None:
                continue
            with np.load(temp / "d" / entry["path"]) as data:
                component = data["mag_disturbance_uT"]
            self.assertTrue(np.all(component[:, 1] == 0.))
            seen += int(np.any(component[:, [0, 2]] != 0.))
        self.assertTrue(seen)


class TruthFolder(unittest.TestCase):
    """참값 폴더(manifest.json, environment/run.json)에서 구간표를 구해 교란 기록에 남긴다."""

    def make_truth(self, root, intervals, station=True, model="sun_pointing"):
        duration = 600
        chunk = truth(0, duration)
        (root / "truth").mkdir(parents=True)
        (root / "environment").mkdir()
        np.savez(root / "truth" / "chunk-00001.npz", **chunk)
        np.savez(root / "environment" / "environment.npz", t_s=np.arange(duration + 1, dtype=float),
                 r_I_m=np.tile([7e6, 0., 0.], (duration + 1, 1)), sun_I_m=np.tile([1.5e11, 0., 0.], (duration + 1, 1)))
        visibility = {"station_id": "s", "min_elevation_deg": 5., "slew_s": 63., "min_contact_s": 126.}
        attitude = {"model": model, "schedule_s": []}
        if station:
            attitude["station_visibility"] = visibility
        run = {"format_version": 1, "config": {"duration_s": duration, "epoch_utc_iso": "2026-01-01T00:00:00Z",
                                               "attitude": attitude},
               "environment_npz_sha256": sha256((root / "environment" / "environment.npz").read_bytes()).hexdigest()}
        manifest = {"format_version": 1, "counts": {"duration_s": duration, "gyro_samples": 10 * duration,
                                                    "mag_samples": duration, "environment_samples": duration + 1,
                                                    "truth_chunks": 1},
                    "truth": {"first_index": 1, "last_index": 1}, "attitude": {}}
        if intervals is not None:
            manifest["attitude"]["station_visibility"] = dict(visibility, intervals_s=intervals, skipped_intervals_s=[])
        (root / "environment" / "run.json").write_text(json.dumps(run), encoding="utf-8")
        (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return root

    def write(self, source, out, settings):
        from srcs.disturbances.dataset import write_stage2_dataset
        from srcs.sensors.profiles import load_sensor_config

        config = load_sensor_config()
        config = {**config, "profiles": {PROFILE: config["profiles"][PROFILE]}}
        return write_stage2_dataset(source, out, window_s=600, seed=3, profiles=config, window_policy="scenario_group",
                                    sensor_profiles={"gyro": [PROFILE], "mag": [PROFILE]}, disturbances=settings)

    def test_segments_reach_the_record(self):
        temp = Path(self.enterContext(TemporaryDirectory(dir=os.environ.get("TEMP"))))
        rows = [dict(kind="spike", sensor="gyro", profile="*", unit="deg/s", length_samples=[1, 2], magnitude=[.5, 1.],
                     axis="z", rate_per_hour_by_attitude={"sun": .001, "slew": 600., "station": .001})]
        settings = dict(version=1, init_window="allow", random=rows)
        expected = [("sun", 0., 100.), ("slew", 100., 163.), ("station", 163., 237.), ("slew", 237., 300.), ("sun", 300., 600.)]
        for model in ("sun_pointing", "earth_pointing"):
            with self.subTest(model=model):
                source = self.make_truth(temp / model / "truth", [[100., 300.]], model=model)
                self.write(source, temp / model / "out", settings)
                record = json.loads((temp / model / "out" / "disturbances.json").read_bytes())
                self.assertEqual([(s["kind"], s["start_s"], s["end_s"]) for s in record["attitude_segments"]], expected)
                self.assertIn("station_visibility", record["attitude_segments_source"])
                self.assertTrue(record["disturbances"])
                for event in record["disturbances"]:
                    self.assertEqual(segment_kind(record["attitude_segments"], event["start_s"]), "slew")

    def test_old_truth_without_passes(self):
        temp = Path(self.enterContext(TemporaryDirectory(dir=os.environ.get("TEMP"))))
        source = self.make_truth(temp / "truth", None)
        row = {k: v for k, v in GENERATOR.items() if k != "rate_per_hour"}
        split = dict(version=1, init_window="allow", field_injection="output",
                     random=[dict(row, rate_per_hour_by_attitude={"sun": 1., "slew": 60., "station": 2.})])
        with self.assertRaisesRegex(ValueError, "통과 구간 기록이 없어"):
            self.write(source, temp / "split", split)
        # 세 칸이 같으면 구간표가 필요 없고 한 칸 설정과 같은 자료가 된다.
        equal = dict(split, random=[dict(row, rate_per_hour_by_attitude=dict.fromkeys(("sun", "slew", "station"), 60.))])
        old = dict(split, random=[dict(row, rate_per_hour=60.)])
        self.write(source, temp / "equal", equal)
        self.write(source, temp / "old", old)
        files = sorted(p.relative_to(temp / "old") for p in (temp / "old").rglob("*") if p.is_file())
        self.assertEqual(files, sorted(p.relative_to(temp / "equal") for p in (temp / "equal").rglob("*") if p.is_file()))
        for key in files:
            self.assertTrue((temp / "old" / key).read_bytes() == (temp / "equal" / key).read_bytes(), str(key))


    def test_usual_attitude_only(self):
        """태양 지향만 한 참값과 반작용휠 참값: «평소 자세 중» 값이 임무 전체의 발생률이고, 잠긴 칸이 0이 아니면 막는다."""
        temp = Path(self.enterContext(TemporaryDirectory(dir=os.environ.get("TEMP"))))
        row = {k: v for k, v in GENERATOR.items() if k != "rate_per_hour"}
        base = dict(version=1, init_window="allow", field_injection="output")
        for name, model, station in (("sun", "sun_pointing", False), ("wheels", "reaction_wheels", True)):
            with self.subTest(model=model):
                root = temp / name
                source = self.make_truth(root / "truth", [[100., 300.]] if station else None, station=station, model=model)
                with self.assertRaisesRegex(ValueError, "«회전 중» 구간이 없어"):
                    self.write(source, root / "bad", dict(base, random=[dict(row, rate_per_hour_by_attitude={"sun": 60., "slew": 1., "station": 0.})]))
                self.write(source, root / "usual", dict(base, random=[dict(row, rate_per_hour_by_attitude={"sun": 60., "slew": 0., "station": 0.})]))
                self.write(source, root / "old", dict(base, random=[dict(row, rate_per_hour=60.)]))
                files = sorted(p.relative_to(root / "old") for p in (root / "old").rglob("*") if p.is_file())
                self.assertEqual(files, sorted(p.relative_to(root / "usual") for p in (root / "usual").rglob("*") if p.is_file()))
                for key in files:
                    self.assertTrue((root / "old" / key).read_bytes() == (root / "usual" / key).read_bytes(), str(key))


@unittest.skipUnless((BASE_COPIES / "base-7ecc608/srcs/datasets/writer.py").is_file(), "7ecc608 기준 사본이 필요합니다.")
class V115Bytes(unittest.TestCase):
    """세 칸·세 값을 같게 적은 설정이 v1.1.5(7ecc608)의 한 칸 설정과 바이트까지 같은 자료를 만든다."""

    def setUp(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)

    def run_probe(self, cwd, form):
        scratch = cwd / ".tmp"
        scratch.mkdir(exist_ok=True)
        tmp = Path(self.stack.enter_context(TemporaryDirectory(dir=scratch)))
        output = tmp / "output"
        output.mkdir()
        env = {**os.environ, "TEMP": str(tmp), "TMP": str(tmp), "TMPDIR": str(tmp),
               "PYTHONPATH": "", "ORBIT_STUDIO_STATE_DIR": str(tmp / "state")}
        env.pop("RUNNER_ENVIRONMENT", None)
        script = ("import runpy,sys; from pathlib import Path; "
                  "runpy.run_path(sys.argv[1])['probe'](Path(sys.argv[2]), sys.argv[3])")
        result = subprocess.run([sys.executable, "-B", "-c", script, __file__, str(output), form],
                                cwd=cwd, env=env, capture_output=True, timeout=360)
        self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", "replace")[-3500:])
        return output

    def test_equal_fields_match_v115(self):
        # 기준 사본 트리에서도 이 파일을 실행하므로 새 함수는 여기서 가져온다.
        from checks.test_disturbance_identity import same_generated_bytes

        old = self.run_probe(BASE_COPIES / "base-7ecc608", "old")
        files = sorted(p.relative_to(old) for p in old.rglob("*") if p.is_file())
        self.assertTrue(any(p.name == "disturbances.json" for p in files))
        for form in ("old", "equal", "usual"):
            with self.subTest(form=form):
                new = self.run_probe(PROJECT, form)
                self.assertEqual(files, sorted(p.relative_to(new) for p in new.rglob("*") if p.is_file()))
                for key in files:
                    self.assertTrue(same_generated_bytes(old / key, new / key), str(key))


if __name__ == "__main__":
    unittest.main()
