"""D-4 comparisons using the Stage 5 harness and Stage 7 lane report formats."""

import unittest

from checks.stage7_compare import MISSING, difference, measurements, render


def harness(platform, nonce):
    asset = "asset-" + nonce
    children = [{"method": method, "local_id": nonce + method} for method in ("c2", "c4", "c5")]
    fixture = {"fixture": "collection", "expected_asset_id": asset,
               "member_assets": {nonce + "a": "a", nonce + "b": "b"},
               "files": {asset: [{"path": "manifest.json", "sha256": "collection"}],
                         "a": [{"path": "manifest.json", "sha256": "m1"}, {"path": "split_lock.json", "sha256": "s1"}],
                         "b": [{"path": "manifest.json", "sha256": "m2"}, {"path": "split_lock.json", "sha256": "s2"}]}}
    models = []
    for node, methods in ((5, ["single", "c2", "c4", "c5"]), (3, ["c5", "c2", "c4"]), (2, ["single"])):
        for method in methods:
            models.append({"node": node, "local_id": (nonce * 2 if node == 5 else nonce) + method,
                           "config_sha256": str(node) + method, "web_result_sha256": "w", "selected_sha256": "h",
                           "inputs": {"manifest_sha256": "manifest", "split_sha256": "split"},
                           "numbers": {"best_rms_deg": 1.0, "validation": [[1, 1.0], [2, 0.0]]}})
    return {"platform": {"platform": platform, "cpu_capability": "AVX2", "python": "3.13", "torch": "2.9.1+cpu"},
            "settings": {"mode": "real", "fixture": "collection"}, "seed": 41, "models": models,
            "attempts": [{"kind": "train_group", "result": {"assets": {"source": asset}, "children": children}},
                         {"kind": "train_single", "result": {"assets": {"source": asset}, "local_id": nonce + "single"}}],
            "inputs": [fixture]}


class CompareTests(unittest.TestCase):
    def test_duplicate_names_and_incomplete_runs_are_identifiable(self):
        partial = {"settings": {"mode": "real"}, "seed": 41, "platform": {"platform": "Linux"}, "passed": False}
        whole = {**harness("Linux", "next"), "passed": True}
        text = render([("report.json", partial), ("report.json", whole)])
        self.assertIn("| [1] report.json | Linux | 측정 누락 | 측정 누락 | 측정 누락 | 실패 또는 미완료 |", text)
        self.assertIn("| [2] report.json | Linux | 3.13 | 2.9.1+cpu | AVX2 | 성공 |", text)
        self.assertIn("| 항목 | [1] report.json | [2] report.json |", text)
        self.assertIn("## [1] report.json → [2] report.json", text)

    def test_models_and_collection_members_align_across_random_ids(self):
        a, b = harness("Linux", "A"), harness("Linux", "B")
        b["inputs"][0]["member_assets"] = dict(reversed(b["inputs"][0]["member_assets"].items()))
        first, second = measurements(a), measurements(b)
        self.assertEqual(first, second)
        self.assertEqual(second["real · seed 41 · collection · 3번 c4 · config_sha256"], "3c4")
        self.assertEqual(second["real · seed 41 · collection · 5번 c5 · config_sha256"], "5c5")
        self.assertEqual(second["real · seed 41 · collection 입력 1 · 멤버 [manifest_sha256, split_sha256]"],
                         [["m1", "s1"], ["m2", "s2"]])

    def test_bitwise_repeats_and_zero_relative_difference(self):
        self.assertEqual(difference("best_rms_deg", 0.0, -0.0, True), "비트 불일치")
        self.assertEqual(difference("validation", [[1, -0.0]], [[1, 0.0]], True), "비트 불일치")
        self.assertEqual(difference("best_rms_deg", 0., 1., False), "절대 1, 상대 정의 불가(기준 0)")
        self.assertEqual(difference("best_rms_deg", -2., -1., False), "절대 1, 상대 0.5")
        self.assertEqual(difference("validation", [[2, 3.]], [[1, 1.], [2, 6.]], False),
                         "1회 한쪽 라운드 없음 / 2회 절대 3, 상대 1")
        self.assertEqual(difference("best_rms_deg", None, None, True), "해당 없음")
        self.assertEqual(difference("best_rms_deg", MISSING, MISSING, True), "측정 누락")
        self.assertEqual(difference("web_result_sha256", "a", "b", False), "SHA 다름")

    def test_all_report_pairs_and_http_samples(self):
        a, b, c = harness("Windows", "a"), harness("Linux", "b"), harness("Linux", "c")
        lane = {"groups": [], "set": "ci", "platform": b["platform"],
                "http_sample": {"manifest_sha256": "http-m", "split_sha256": "http-s"}}
        b["models"][0]["numbers"]["best_rms_deg"] = 2.
        del c["models"][0]["selected_sha256"]
        text = render([("win", a), ("lin1", b), ("lin2", c), ("lane", lane)])
        self.assertIn("| 보고서 이름 | 플랫폼 | Python | torch | CPU 기능 |", text)
        self.assertIn("| 기존 회귀 2 예제 · manifest_sha256 |", text)
        self.assertIn("http-m", text)
        win_to_lin = text.split("## win → lin1")[1].split("##")[0]
        self.assertIn("절대 1, 상대 1", win_to_lin)
        self.assertNotIn("비트", win_to_lin)
        linux_repeat = text.split("## lin1 → lin2")[1]
        for status in ("비트 일치", "비트 불일치", "측정 누락"):
            self.assertIn(status, linux_repeat)
