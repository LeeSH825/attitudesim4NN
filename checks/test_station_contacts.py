"""지상국 고도각 조건에서 최소 가시 시간보다 짧은 구간을 건너뛰는지 확인한다."""

import unittest
from unittest.mock import patch

import numpy as np

from checks.test_earth_pointing import _circular_env
from srcs.attitude.guidance import make_attitude
from srcs.attitude.visibility_guidance import long_contacts
from srcs.configs.attitude import resolve_attitude_config

STATION = "yonsei_science_hall"


def _rule(**extra):
    return {"station_id": STATION, "min_elevation_deg": 10.0, **extra}


class MinimumContactTest(unittest.TestCase):
    def test_defaults_and_validation(self):
        timed = resolve_attitude_config({"attitude": {"model": "sun_pointing", "station_visibility": _rule(slew_s=7.5)}})
        self.assertEqual(timed["station_visibility"]["min_contact_s"], 15.0)
        command = resolve_attitude_config({"attitude": {"model": "reaction_wheels", "station_visibility": _rule()}})
        self.assertEqual(command["station_visibility"]["min_contact_s"], 0.0)
        chosen = resolve_attitude_config({"attitude": {"model": "earth_pointing",
                                                       "station_visibility": _rule(min_contact_s=3)}})
        self.assertEqual(chosen["station_visibility"]["min_contact_s"], 3.0)
        again = resolve_attitude_config({"attitude": timed})
        self.assertEqual(again["station_visibility"], timed["station_visibility"])
        for bad in (-1, float("nan"), float("inf"), True, "20"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "최소 가시 시간"):
                resolve_attitude_config({"attitude": {"model": "sun_pointing", "station_visibility": _rule(min_contact_s=bad)}})

    def test_short_contacts_are_skipped_but_a_whole_run_contact_is_kept(self):
        intervals = [(0.0, 5.0), (30.0, 31.0), (50.0, 90.0), (110.0, 120.0)]
        used, skipped, final = long_contacts(intervals, 0.0, 120.0, 20.0, True)
        self.assertEqual((used, skipped, final), ([(50.0, 90.0)], [(0.0, 5.0), (30.0, 31.0), (110.0, 120.0)], False))
        self.assertEqual(long_contacts(intervals, 0.0, 120.0, 0.0, True), (intervals, [], True))
        self.assertEqual(long_contacts([(0.0, 12.0)], 0.0, 12.0, 20.0, True), ([(0.0, 12.0)], [], True))
        self.assertEqual(long_contacts([(0.0, 12.0)], 0.0, 12.0, 20.0, False), ([], [(0.0, 12.0)], False))

    def run_with_contacts(self, contacts, final, **rule):
        cfg = {"attitude": {"model": "sun_pointing", "station_visibility": _rule(slew_s=10.0, **rule)}}
        env = _circular_env()
        # A non-rotating Earth is enough here: the contacts themselves are given.
        env["C_EarthFixed_from_I"] = np.tile(np.eye(3), (len(env["t_s"]), 1, 1))
        with patch("srcs.attitude.visibility.station_access", return_value=(contacts, final)):
            return make_attitude(env, cfg)

    def test_a_short_pass_keeps_the_base_target_and_a_normal_rate(self):
        contacts = [(10.0, 10.5), (40.0, 90.0)]
        kept = self.run_with_contacts(contacts, False, min_contact_s=0.0)
        skipped = self.run_with_contacts(contacts, False)
        self.assertEqual(kept.station_access_intervals_s, contacts)
        self.assertEqual(kept.station_skipped_intervals_s, [])
        self.assertEqual(skipped.station_access_intervals_s, [(40.0, 90.0)])
        self.assertEqual(skipped.station_skipped_intervals_s, [(10.0, 10.5)])
        short = np.linspace(9.0, 12.0, 301)
        rate = lambda att, t: np.rad2deg(np.linalg.norm(att(t, 1), axis=1)).max()
        self.assertGreater(rate(kept, short), 100.0)
        self.assertLess(rate(skipped, short), 1.0)
        # The long pass is unchanged by the rule.
        long = np.linspace(40.0, 90.0, 501)
        np.testing.assert_allclose(skipped(long).as_quat(), kept(long).as_quat(), rtol=0, atol=1e-12)
        none = self.run_with_contacts([(10.0, 10.5)], False)
        base = make_attitude(_circular_env(), {"attitude": {"model": "sun_pointing"}})
        t = np.linspace(0.0, 120.0, 241)
        np.testing.assert_array_equal(none(t).as_quat(), base(t).as_quat())


if __name__ == "__main__":
    unittest.main()
