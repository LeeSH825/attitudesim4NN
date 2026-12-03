"""HTTP history, member navigation and guarded deletion on an isolated store."""
from http.client import HTTPConnection
from contextlib import closing
import json
from unittest import TestCase

from checks.batch_fixtures import batch, isolated_layout, job, run_id, serve
from stage2_web.runs import RunStore


class BatchWeb(TestCase):
    def setUp(self):
        layout = self.layout = self.enterContext(isolated_layout())
        self.key = "b" * 32
        batch(layout, self.key, 23, ready=True)
        self.paused = "a" * 32
        batch(layout, self.paused, 1, status="paused")
        self.single = job(layout, "e" * 32)
        self.store = RunStore(layout.runtime, start=False, layout=layout)
        self.addCleanup(self.store.close)
        self.api = self.enterContext(serve(self.store))
        self.path = "/api/batches/" + self.key

    def test_lists_and_page_compatibility(self):
        for query in ("?limit=0", "?limit=-1", "?limit=100001", "?limit=x"):
            self.assertEqual(self.api.request("GET", "/api/history" + query)[0], 400)
        for query in ("", "?limit=1", "?limit=100000"):
            code, history = self.api.request("GET", "/api/history" + query)
            self.assertEqual((code, history["total"]), (200, 3))
            self.assertEqual(len(history["entries"]), 1 if query == "?limit=1" else 3)
        code, jobs = self.api.request("GET", "/api/jobs?limit=200")
        self.assertEqual(code, 200)
        self.assertEqual(jobs, {"jobs": self.store.list(200), "total": 25})
        key = run_id(self.key, 22)
        code, located = self.api.request("GET", self.path + "?member=" + key)
        self.assertEqual((code, located.pop("member_index")), (200, 22))
        self.assertEqual(located, self.api.request("GET", self.path + "?page=1")[1])
        self.assertEqual((located["page"], located["jobs"][-1]["id"]), ({"size": 20, "pages": 2, "index": 1}, key))
        for query in ("?member=bad", "?member=", "?member=" + "A" * 32, "?page=1&member=" + key):
            self.assertEqual(self.api.request("GET", self.path + query)[0], 400)
        self.assertEqual(self.api.request("GET", self.path + "?member=" + self.single)[0], 404)
        self.assertEqual(self.api.request("GET", "/api/jobs/" + key)[1]["batch_name"], "일괄 bbbb")

    def test_confirm_check_blockers_and_missing(self):
        code, check = self.api.request("GET", self.path + "/delete-check")
        self.assertEqual(code, 200)
        self.assertTrue(check["can_delete"])
        self.assertEqual((check["runs"], check["versions"], check["shared"], check["blockers"]), (23, [], 0, []))
        self.assertGreater(check["bytes"], 0)
        missing = "/api/batches/" + "f" * 32
        self.assertEqual(self.api.request("GET", missing + "/delete-check")[0], 404)
        self.assertEqual(self.api.request("DELETE", missing)[0], 404)
        code, blocked = self.api.request("DELETE", "/api/batches/" + self.paused)
        self.assertEqual(code, 409)
        self.assertEqual([r["kind"] for r in blocked["blockers"]], ["generating"])
        self.assertIn("먼저 생성 중단을 누르세요", blocked["blockers"][0]["name"])
        key = run_id(self.key, 0)
        code, body = self.api.request("DELETE", "/api/jobs/" + key)
        self.assertEqual((code, body["error"]), (409, "일괄 생성 묶음의 실행은 묶음 단위로 지웁니다."))
        for header in ("Origin", "Host"):
            with self.subTest(header=header):
                conn = HTTPConnection("localhost", self.api.port, timeout=5)
                try:
                    conn.request("DELETE", self.path, headers={header: "untrusted.invalid"})
                    response = conn.getresponse()
                    self.assertEqual(response.status, 403)
                    self.assertIn("error", json.load(response))
                finally:
                    conn.close()
        code, deleted = self.api.request("DELETE", self.path)
        self.assertEqual((code, deleted["id"], deleted["deleted_runs"], deleted["deleted_versions"]),
                         (200, self.key, 23, 0))
        self.assertEqual(self.api.request("DELETE", self.path)[0], 404)
        for action in ("pause", "resume", "retry", "cancel"):
            self.assertEqual(self.api.request("POST", self.path + "/" + action, {}),
                             (404, {"error": "일괄 생성 기록을 찾을 수 없습니다."}))
        self.assertEqual(self.api.request("DELETE", "/api/jobs/" + self.single), (200, {"id": self.single}))

    def test_old_controls_after_restart(self):
        self.assertEqual(self.api.request("DELETE", self.path)[0], 200)
        with closing(RunStore(self.layout.runtime, start=False, layout=self.layout)) as restarted, serve(restarted) as api:
            for action in ("pause", "resume", "retry", "cancel"):
                self.assertEqual(api.request("POST", self.path + "/" + action, {}),
                                 (404, {"error": "일괄 생성 기록을 찾을 수 없습니다."}))
            self.assertEqual(api.request("POST", "/api/batches/" + "f" * 32 + "/cancel", {})[0], 404)
