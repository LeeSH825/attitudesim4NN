"""사용자가 선택한 센서 교란 설정의 필수 항목, 정규형, 무작위 실현을 검증한다."""

import json
import unittest

from srcs.disturbances import normalize, realize


CHANNELS = {"flat": ["gyro", "mag"]}
STEP = dict(kind="bias_step", sensor="gyro", profile="flat", unit="deg/s",
            start_s=0., duration_s=10., magnitude=1., axis="x")
FIELD = dict(kind="external_field", sensor="mag", profile="*", unit="uT",
             start_s=0., duration_s=None, vector=[1., 2., 3.])
GEOMETRY = dict(saved_starts=[0, 120], window_s=120, native=True)


def settings(row, **extra):
    return dict(version=1, init_window="allow", manual=[row], **extra)


class Config(unittest.TestCase):
    def test_context_and_required_values(self):
        for cfg, reason in [
            (settings(dict(STEP, start_s=240)), "시작 시각"),
            (settings(dict(STEP, duration_s=241)), "임무 끝까지"),
            (settings(dict(STEP, duration_s=0)), "0보다"),
            (settings(dict(STEP, profile="missing")), "채널"),
            (settings(dict(STEP, unit="uT")), "단위"),
            (settings(dict(FIELD, sensor="gyro"), field_injection="output"), "자력계"),
            (dict(version=1, manual=[STEP]), "초기화 구간 정책"),
            (settings(FIELD), "주입 위치"),
            (settings(STEP, field_injection="output"), "외부 자기장이"),
            (settings(dict(STEP, unknown=1)), "지원하지"),
            (dict(version=1, init_window="clear"), "하나 이상"),
            (settings({k: v for k, v in STEP.items() if k != "duration_s"}), "duration_s"),
        ]:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                normalize(cfg, 11, 240, CHANNELS, **GEOMETRY)
        with self.assertRaisesRegex(ValueError, "잡음만 쓰는"):
            normalize(settings(FIELD, field_injection="before_response"), 11, 240,
                      CHANNELS, **dict(GEOMETRY, native=False))
        with self.assertRaisesRegex(ValueError, "파일 이름"):
            normalize(settings(STEP), 11, 240, {"Disturbance_FLAT": ["gyro"]}, **GEOMETRY)
        spike = dict(kind="spike", sensor="mag", profile="*", unit="uT", time_s=239.2,
                     magnitude=10, axis="xyz")
        with self.assertRaisesRegex(ValueError, "length_samples"):
            normalize(settings(spike), 11, 240, CHANNELS, **GEOMETRY)
        with self.assertRaisesRegex(ValueError, "남아 있지"):
            normalize(settings(dict(spike, length_samples=2)), 11, 240, CHANNELS, **GEOMETRY)

    def test_normal_form_and_clear_random_starts(self):
        gen = dict(kind="bias_step", sensor="gyro", profile="*", unit="deg/s",
                   magnitude=[1, 2], axis="random_direction", duration_s=[1, 12], rate_per_hour=900)
        cfg = dict(version=1, init_window="clear", random=[gen])
        norm = normalize(cfg, 97, 240, CHANNELS, **GEOMETRY)
        reordered = dict(version=1, random=[dict(reversed(list(gen.items())))], init_window="clear")
        self.assertEqual(json.dumps(norm), json.dumps(normalize(reordered, 97, 240, CHANNELS, **GEOMETRY)))
        def records(seed):
            return realize(norm, seed, 240, CHANNELS, **GEOMETRY)["disturbances"]
        events = records(97)
        self.assertGreater(len(events), 20)
        self.assertEqual(events, records(97))
        self.assertNotEqual(events, records(98))
        for event in events:
            self.assertFalse(0 < event["start_s"] <= 60 or 120 < event["start_s"] <= 180)
        with self.assertRaisesRegex(ValueError, "교란 수가 너무 많습니다"):
            normalize(dict(cfg, random=[dict(gen, rate_per_hour=1e12)]), 97, 240, CHANNELS, **GEOMETRY)
