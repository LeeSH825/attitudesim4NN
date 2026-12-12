"""외부 자기장의 사각형·삼각형 모양: 설정 검사, 난수 소비, 초별 기록과 v1.1.5 바이트 동일성."""

from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from checks.stage0_runtime import safe_state
from checks.test_disturbance_identity import BASE_COPIES, PROFILE, fixture


PROJECT = Path(__file__).resolve().parents[1]
DURATION, WIDTH = 168, 80
VECTOR = [14., -7., 1.5]
# BEE 교란 설정과 같은 꼴의 무작위 생성기(지속 58–62 s, 무작위 방향). 짧은 임무에서도 사건이 나오게 발생률만 키웠다.
GENERATOR = dict(kind="external_field", sensor="mag", profile="*", unit="uT", rate_per_hour=120.,
                 duration_s=[20., 30.], magnitude_uT=[17.7, 154.2], direction="random_direction")


def triangle(t, start, length):
    return np.clip(1. - np.abs(2. * (t - start) / length - 1.), 0., 1.)


def masked(t):
    # 초기화 구간 «비움»: 창 시작 0 s와 80 s 뒤 60초.
    return ((t > 0) & (t <= 60)) | ((t > 80) & (t <= 140))


def rectangle_settings(explicit=False):
    """v1.1.5도 읽는 사각형 설정. explicit이면 이번 화면처럼 모양을 사각형으로 적어 보낸다."""
    shape = {"shape": "rectangle"} if explicit else {}
    manual = [dict(kind="external_field", sensor="mag", profile="*", unit="uT", start_s=50.25, duration_s=40.,
                   vector=VECTOR, **shape),
              dict(kind="external_field", sensor="mag", profile="*", unit="uT", start_s=141., duration_s=None,
                   vector=[-3., 2., 5.], period_s=8., duty=.5, **shape)]
    return {"before": dict(version=1, init_window="clear", field_injection="before_response", manual=manual,
                           random=[dict(GENERATOR, **shape)]),
            "output": dict(version=1, init_window="allow", field_injection="output",
                           random=[dict(GENERATOR, **shape)])}


def probe(output, target):
    """기준 사본과 현재 트리에서 같은 사각형 교란 자료를 만든다(test_disturbance_identity의 방식)."""
    settings = rectangle_settings(explicit=target == "explicit")
    fixture(output / "before", True, "scenario_group", ("gyro", "mag"), settings["before"], duration=DURATION, width=WIDTH)
    fixture(output / "output", False, "scenario_group", ("mag",), settings["output"], duration=DURATION, width=WIDTH)


def with_shape(settings, shape):
    rows = lambda group: [dict(row, shape=shape) if row["kind"] == "external_field" else row for row in group]
    return {**settings, **{key: rows(settings[key]) for key in ("manual", "random") if key in settings}}


def windows(root, manifest):
    for row in manifest["records"]:
        entry = row.get("disturbance", {}).get("files", {}).get(PROFILE)
        with np.load(root / row["profiles"][PROFILE]["path"]) as data:
            arrays = {key: data[key] for key in data.files}
        delta = {}
        if entry is not None:
            with np.load(root / entry["path"]) as file:
                delta = {key: file[key] for key in file.files}
        yield row, arrays, delta


class ShapeSettings(unittest.TestCase):
    def check(self, row, **kwargs):
        from srcs.disturbances.settings import canonical

        settings = dict(version=1, init_window="allow", manual=[row])
        if row["kind"] == "external_field":
            settings["field_injection"] = "output"
        return canonical(settings, 100., {PROFILE: ["gyro", "mag"]}, True, **kwargs)["manual"][0]

    def test_rectangle_is_not_stored_and_triangle_is(self):
        base = dict(kind="external_field", sensor="mag", profile="*", unit="uT", start_s=1., duration_s=10.,
                    vector=[1., 2., 3.])
        self.assertEqual(self.check(base), self.check(dict(base, shape="rectangle")))
        self.assertNotIn("shape", self.check(dict(base, shape="rectangle")))
        self.assertEqual(self.check(dict(base, shape="triangle")), dict(self.check(base), shape="triangle"))
        until_end = dict(base, duration_s=None)
        with self.assertRaisesRegex(ValueError, "삼각형 모양에는 지속시간 또는 주기 펄스"):
            self.check(dict(until_end, shape="triangle"))
        self.assertEqual(self.check(dict(until_end, shape="triangle", period_s=8., duty=.5))["shape"], "triangle")
        with self.assertRaisesRegex(ValueError, "사각형 또는 삼각형"):
            self.check(dict(base, shape="sine"))
        step = dict(kind="bias_step", sensor="mag", profile="*", unit="uT", start_s=1., duration_s=10., axis="x",
                    magnitude=1., shape="triangle")
        with self.assertRaisesRegex(ValueError, "지원하지 않는 교란 항목입니다: shape"):
            self.check(step)


class ShapeData(unittest.TestCase):
    def setUp(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.temp = Path(stack.enter_context(TemporaryDirectory(dir=os.environ["TEMP"])))

    def test_same_events_and_rng_as_rectangle(self):
        for injection, model, kinds in (("output", False, ("mag",)), ("before", True, ("gyro", "mag"))):
            with self.subTest(injection=injection):
                settings = rectangle_settings()[injection]
                square, tri = self.temp / (injection + "-square"), self.temp / (injection + "-triangle")
                a = fixture(square, model, "scenario_group", kinds, settings, duration=DURATION, width=WIDTH)
                b = fixture(tri, model, "scenario_group", kinds, with_shape(settings, "triangle"),
                            duration=DURATION, width=WIDTH)
                old = json.loads((square / "disturbances.json").read_bytes())
                new = json.loads((tri / "disturbances.json").read_bytes())
                self.assertGreaterEqual(len(old["disturbances"]), 3)
                self.assertEqual(len(old["disturbances"]), len(new["disturbances"]))
                for e, f in zip(old["disturbances"], new["disturbances"], strict=True):
                    self.assertNotIn("shape", e)
                    self.assertEqual(f.pop("shape"), "triangle")
                    for key in ("samples", "saved_samples", "affected"):
                        e.pop(key), f.pop(key)
                    # 사건 시각·지속·크기·방향과 적용 구간이 모두 같다.
                    self.assertEqual(e, f)
                for (row, x, dx), (_, y, dy) in zip(windows(square, a), windows(tri, b), strict=True):
                    for key in x:
                        if key != "mag_raw_uT":
                            self.assertEqual(x[key].tobytes(), y[key].tobytes(), key)
                    if dx:
                        np.testing.assert_array_equal(dx["mag_disturbance_ids"], dy["mag_disturbance_ids"])
                        quiet = ~np.any(dx["mag_disturbance_uT"] != 0, axis=1)
                        self.assertEqual(x["mag_raw_uT"][quiet].tobytes(), y["mag_raw_uT"][quiet].tobytes())

    def test_output_record_is_the_triangle(self):
        manual = [dict(kind="external_field", sensor="mag", profile="*", unit="uT", start_s=50.25, duration_s=40.,
                       vector=VECTOR, shape="triangle"),
                  dict(kind="external_field", sensor="mag", profile="*", unit="uT", start_s=141.5, duration_s=None,
                       vector=[-3., 2., 5.], period_s=8., duty=.5, shape="triangle")]
        settings = dict(version=1, init_window="clear", field_injection="output", manual=manual)
        root = self.temp / "output"
        manifest = fixture(root, False, "scenario_group", ("mag",), settings, duration=DURATION, width=WIDTH)
        base = fixture(self.temp / "plain", False, "scenario_group", ("mag",), duration=DURATION, width=WIDTH)
        for (row, x, d), (_, plain, _) in zip(windows(root, manifest), windows(self.temp / "plain", base), strict=True):
            t = x["mag_t_s"]
            first = triangle(t, 50.25, 40.) * (t <= 90.25)
            phase = (t - 141.5) % 8.
            pulse = (t >= 141.5) * (phase < 4.) * triangle(phase, 0., 4.)
            expected = np.where(masked(t)[:, None], 0., first[:, None] * VECTOR + pulse[:, None] * [-3., 2., 5.])
            np.testing.assert_allclose(d["mag_disturbance_uT"], expected, rtol=0, atol=1e-12)
            np.testing.assert_array_equal(d["mag_disturbance_uT"], x["mag_raw_uT"] - plain["mag_raw_uT"])

    def test_before_response_record_follows_the_platform_triangle(self):
        from srcs.sensors import simulation

        event = dict(kind="external_field", sensor="mag", profile="*", unit="uT", start_s=140.5, duration_s=20.,
                     vector=VECTOR, shape="triangle")
        settings = dict(version=1, init_window="clear", field_injection="before_response", manual=[event])
        args = (True, "scenario_group", ("gyro", "mag"))
        actual, base, oracle = (self.temp / name for name in ("actual", "base", "oracle"))
        manifest = fixture(actual, *args, settings=settings, duration=DURATION, width=WIDTH)
        plain = fixture(base, *args, duration=DURATION, width=WIDTH)
        original = simulation.platform_field

        def disturbed(times, *a, **k):
            field = original(times, *a, **k)
            factor = np.where(masked(times), 0., triangle(times, 140.5, 20.) * (times <= 160.5))
            return field + factor[:, None] * VECTOR

        with patch.object(simulation, "platform_field", disturbed):
            expected = fixture(oracle, *args, duration=DURATION, width=WIDTH)
        record = json.loads((actual / "disturbances.json").read_bytes())
        self.assertEqual(record["disturbances"][0]["shape"], "triangle")
        seen = False
        for (row, a, d), (_, b, _), (_, o, _) in zip(windows(actual, manifest), windows(base, plain),
                                                    windows(oracle, expected), strict=True):
            self.assertEqual(a["mag_raw_uT"].tobytes(), o["mag_raw_uT"].tobytes())
            if d:
                seen = True
                np.testing.assert_array_equal(d["mag_disturbance_uT"], a["mag_raw_uT"] - b["mag_raw_uT"])
                size = np.linalg.norm(d["mag_disturbance_uT"], axis=1)
                t = a["mag_t_s"]
                inside = (t > 140.5) & (t <= 160.5)
                peak = int(np.argmax(size))
                self.assertTrue(np.all(size[~inside] == 0))
                self.assertIn(t[peak], (150., 151.))
                self.assertLess(size[inside][0], size[peak] / 5)
        self.assertTrue(seen)


@unittest.skipUnless((BASE_COPIES / "base-7ecc608/srcs/datasets/writer.py").is_file(), "7ecc608 기준 사본이 필요합니다.")
class RectangleBytes(unittest.TestCase):
    """사각형 교란 자료가 v1.1.5(7ecc608)와 바이트까지 같다. 모양을 사각형으로 적어 보내도 같다."""

    def setUp(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)

    def run_probe(self, cwd, target):
        # test_disturbance_identity.run_probe와 같다. 이 파일의 probe를 그 트리의 srcs로 실행한다.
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
        result = subprocess.run([sys.executable, "-B", "-c", script, __file__, str(output), target],
                                cwd=cwd, env=env, capture_output=True, timeout=360)
        self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", "replace")[-3500:])
        return output

    def test_rectangle_matches_v115(self):
        # 기준 사본 트리에서도 이 파일을 실행하므로 새 함수는 여기서 가져온다.
        from checks.test_disturbance_identity import same_generated_bytes

        old = self.run_probe(BASE_COPIES / "base-7ecc608", "rectangle")
        files = sorted(p.relative_to(old) for p in old.rglob("*") if p.is_file())
        self.assertTrue(any(p.name == "disturbances.json" for p in files))
        for target in ("rectangle", "explicit"):
            with self.subTest(target=target):
                new = self.run_probe(PROJECT, target)
                self.assertEqual(files, sorted(p.relative_to(new) for p in new.rglob("*") if p.is_file()))
                for key in files:
                    self.assertTrue(same_generated_bytes(old / key, new / key), str(key))


if __name__ == "__main__":
    unittest.main()
