"""Local TLE settings, scheduler receipts and the HTTP settings boundary."""

from contextlib import closing, contextmanager, redirect_stderr
from datetime import datetime, timezone
from functools import partial
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

from checks.stage0_runtime import PROJECT
from stage2_web import tle_server
from stage2_web.server import Handler
from stage2_web.tle_sync import DailyTleSync


LOCAL_URL = "http://127.0.0.1:8765/api/orbit"


@contextmanager
def serve(handler):
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        worker.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            worker.join()


class TleServerSettings(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.settings = self.root / "settings/tle_server.json"
        self.catalog = self.root / "config/tle_histories.json"
        self.catalog.parent.mkdir()
        self.catalog.write_text('{"histories":[]}', encoding="utf-8")
        self.enterContext(patch.object(tle_server, "SETTINGS_PATH", self.settings))
        self.enterContext(patch.object(tle_server, "TLE_CATALOG_PATH", self.catalog))

    def test_round_trip_and_legacy_catalog(self):
        empty = {"server_url": None, "source": None}
        self.assertEqual(tle_server.get_tle_server(), empty)
        self.assertFalse(self.settings.exists())
        self.catalog.write_text(json.dumps({"sync_api_url": LOCAL_URL}), encoding="utf-8")
        self.assertEqual(tle_server.get_tle_server(), {"server_url": LOCAL_URL, "source": "catalog"})
        url = "http://[::1]:8080/api/orbit"
        self.assertEqual(tle_server.set_tle_server(" " + url + " "), {"server_url": url, "source": "user"})
        self.assertEqual(json.loads(self.settings.read_bytes()), {"server_url": url})
        self.assertEqual(tle_server.get_tle_server(), {"server_url": url, "source": "user"})
        self.assertEqual(tle_server.set_tle_server(None), empty)
        self.assertEqual(json.loads(self.settings.read_bytes()), {"server_url": None})
        self.assertEqual(tle_server.get_tle_server(), empty)

    def test_url_validation(self):
        prefix = "https://example.org/"
        for url in (LOCAL_URL, prefix + "orbit", "http://[::1]:8080/api/orbit", "http://lab-pc:8765/",
                    "https://lab-pc:65535/", prefix.ljust(2048, "x")):
            with self.subTest(valid=url[:40]):
                self.assertEqual(tle_server.validate_url(url), url)
        for url in ("", "ftp://example.org/orbit", "http:///orbit", "http://127.0.0.1:8765",
                    prefix + "?a=b", prefix + "?", prefix + "#frag", prefix + "#", "http://user:pass@lab-pc/",
                    "http://lab-pc/a b", "http://lab-pc/a\tb", "http://lab-pc:0/", "http://lab-pc:70000/",
                    "http://lab-pc:abc/", "http://lab-pc:/", prefix + "한글", "http://[::1]junk/",
                    prefix.ljust(2049, "x"), 42):
            with self.subTest(invalid=str(url)[:40]), self.assertRaises(ValueError) as error:
                tle_server.validate_url(url)
            self.assertEqual(str(error.exception), tle_server.URL_ERROR)

    def test_direct_sync_uses_explicit_or_legacy_url(self):
        from srcs.scenario.tle_sync import sync_histories

        catalog = json.loads((PROJECT / "config/tle_histories.json").read_bytes())
        row = catalog["histories"][0]
        catalog["histories"] = [row]
        feed = json.loads((PROJECT / row["path"]).with_suffix(".json").read_bytes())
        fetch = Mock(return_value=feed)
        args = {"catalog_path": self.catalog, "live_dir": self.root / "live", "fetch": fetch}
        self.catalog.write_text(json.dumps(catalog), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "TLE 서버 주소를 설정하세요"):
            sync_histories(**args)
        fetch.assert_not_called()
        catalog["sync_api_url"] = LOCAL_URL
        self.catalog.write_text(json.dumps(catalog), encoding="utf-8")
        suffix = "?satellite=" + row["source_satellite"]
        self.assertNotIn("source_url", sync_histories(**args))
        fetch.assert_called_once_with(LOCAL_URL + suffix)
        override = "http://[::1]:8080/api/orbit"
        sync_histories(api_url=override, **args)
        fetch.assert_called_with(override + suffix)

    def test_unconfigured_then_immediately_due(self):
        now = datetime(2026, 11, 30, tzinfo=timezone.utc)
        result = {"histories": {}, "updated": False}
        fetch = Mock(return_value=result)
        sync = DailyTleSync(self.root / "live", fetch=fetch, clock=lambda: now)
        sync.directory.mkdir()
        stamp = now.isoformat()
        sync.status_path.write_text(json.dumps({
            "phase": "failed", "last_finished_utc": stamp, "last_success_utc": stamp, "last_error": LOCAL_URL,
            "result": {**result, "source_url": LOCAL_URL},
        }), encoding="utf-8")
        self.assertNotIn(LOCAL_URL, json.dumps(sync.status()))
        self.assertEqual(sync.run_due(), "unconfigured")
        fetch.assert_not_called()
        status = sync.status()
        self.assertEqual((status["phase"], status["server_configured"], status["server_source"]),
                         ("unconfigured", False, None))
        self.assertIsNone(status.get("last_error"))
        self.assertIsNone(status.get("last_finished_utc"))
        self.assertEqual((status["result"], status["last_success_utc"]), (result, stamp))
        self.assertNotIn(LOCAL_URL, sync.status_path.read_text(encoding="utf-8"))
        tle_server.set_tle_server(LOCAL_URL)
        self.assertEqual(sync.run_due(), "success")
        fetch.assert_called_once_with(api_url=LOCAL_URL)
        self.assertEqual(sync.run_due(), "waiting")
        self.assertEqual(sync.status()["server_source"], "user")

    def test_error_redacts_url_and_authority(self):
        tle_server.set_tle_server(LOCAL_URL)
        host = urlsplit(LOCAL_URL).netloc
        fetch = Mock(side_effect=ValueError(f"응답 오류 {LOCAL_URL}?satellite=test ({host})"))
        sync = DailyTleSync(self.root / "live", fetch=fetch)
        self.assertEqual(sync.run_due(), "failed")
        self.assertIn("TLE 서버", sync.status()["last_error"])
        self.assertNotIn(host, sync.status_path.read_text(encoding="utf-8"))
        self.assertNotIn(host, json.dumps(sync.status()))

    def test_catch_up_before_nine_still_checks_at_nine(self):
        from stage2_web.tle_sync import _due

        now = datetime(2026, 11, 30, 1, tzinfo=timezone.utc)
        for success, due in (("2026-11-29T23:00:00+00:00", datetime(2026, 11, 30, tzinfo=timezone.utc)),   # 08:00 KST
                             ("2026-11-30T00:00:00+00:00", datetime(2026, 12, 1, tzinfo=timezone.utc)),    # 09:00 KST
                             ("2026-11-30T01:00:00+00:00", datetime(2026, 12, 1, tzinfo=timezone.utc))):   # 10:00 KST
            with self.subTest(success=success):
                self.assertEqual(_due({"last_success_utc": success}, now), due)

    def test_corrupt_status_keeps_the_page_and_the_daily_thread(self):
        tle_server.set_tle_server(LOCAL_URL)
        fetch = Mock(return_value={"histories": {}, "updated": False})
        sync = DailyTleSync(self.root / "live", fetch=fetch)
        sync.directory.mkdir()
        for broken in ({"last_error": 42}, {"phase": ["x"]}):
            with self.subTest(broken=broken):
                sync.status_path.write_text(json.dumps(broken), encoding="utf-8")
                self.assertEqual(sync.status()["phase"], "failed")
        self.assertEqual(sync.run_due(), "success")
        self.assertEqual(sync.status()["phase"], "success")

        def fail_once():
            sync.stopped.set()
            raise TypeError("unexpected")

        logs = io.StringIO()
        with patch.object(sync, "run_due", side_effect=fail_once), redirect_stderr(logs):
            sync._loop()
        self.assertEqual(logs.getvalue().splitlines(), ["TLE 동기화 오류: TypeError"])

    def test_loop_logs_error_detail_without_url(self):
        sync = DailyTleSync(self.root / "live")

        def fail_once():
            sync.stopped.set()
            raise OSError(f"상태 파일 쓰기 실패 {LOCAL_URL}")

        logs = io.StringIO()
        with patch.object(sync, "run_due", side_effect=fail_once), redirect_stderr(logs):
            sync._loop()
        self.assertEqual(logs.getvalue().splitlines(), ["TLE 동기화 상태 저장소 오류: 상태 파일 쓰기 실패 TLE 서버"])

    def test_http_api_and_console(self):
        logs = io.StringIO()
        sync = DailyTleSync(self.root / "live")
        with redirect_stderr(logs), serve(partial(Handler, store=None, tle_sync=sync)) as port:
            origin = f"http://127.0.0.1:{port}"

            def request(method, endpoint, body=None, sender=None):
                headers = {"Content-Type": "application/json"}
                if sender is not None:
                    headers["Origin"] = sender
                with closing(HTTPConnection("127.0.0.1", port, timeout=5)) as conn:
                    conn.request(method, endpoint, json.dumps(body) if body is not None else None, headers)
                    response = conn.getresponse()
                    return response.status, json.load(response)

            path = "/api/tle-server"
            empty = {"server_url": None, "source": None}
            self.assertEqual(request("GET", path), (200, empty))
            for sender in (None, "https://example.org"):
                self.assertEqual(request("POST", path, {"server_url": LOCAL_URL}, sender)[0], 403)
            self.assertFalse(self.settings.exists())
            for body in ({}, {"server_url": LOCAL_URL, "extra": 1}, [], {"server_url": False},
                         {"server_url": LOCAL_URL + "#bad"}):
                code, error = request("POST", path, body, origin)
                self.assertEqual(code, 400)
                self.assertNotIn("127.0.0.1:8765", error["error"])
            data = {"server_url": LOCAL_URL}
            expected = (200, {**data, "source": "user"})
            self.assertEqual(request("POST", path, data, origin), expected)
            self.assertEqual(request("GET", path), expected)
            code, status = request("GET", "/api/tle-sync")
            self.assertEqual((code, status["server_source"], status["server_configured"]), (200, "user", True))
            self.assertNotIn("127.0.0.1:8765", json.dumps(status))
            self.assertEqual(request("POST", path, {"server_url": None}, origin), (200, empty))
        self.assertIn("POST /api/tle-server", logs.getvalue())
        self.assertNotIn("127.0.0.1:8765", logs.getvalue())

    def test_one_shot_scheduler(self):
        catalog = json.loads((PROJECT / "config/tle_histories.json").read_bytes())
        self.catalog.write_text(json.dumps(catalog), encoding="utf-8")
        feeds = {row["source_satellite"]: (PROJECT / row["path"]).with_suffix(".json").read_bytes()
                 for row in catalog["histories"]}
        received = []
        fail = False

        class Feed(BaseHTTPRequestHandler):
            def do_GET(self):
                url = urlsplit(self.path)
                received.append((url.path, parse_qs(url.query)))
                if fail:
                    self.send_error(500)
                else:
                    payload = feeds[parse_qs(url.query)["satellite"][0]]
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)

            def log_message(self, *args):
                pass

        with serve(Feed) as port:
            host = f"127.0.0.1:{port}"
            url = f"http://{host}/api/orbit"
            receipt = self.root / "data/tle/live/sync-status.json"

            def run(outcome, code=0):
                env = {**os.environ, "ORBIT_STUDIO_STATE_DIR": str(self.root), "NO_PROXY": "127.0.0.1"}
                proc = subprocess.run([sys.executable, "-B", "-m", "stage2_web.tle_sync"], cwd=PROJECT, env=env,
                                      capture_output=True, encoding="utf-8", timeout=60)
                self.assertNotIn(host, proc.stdout + proc.stderr)
                self.assertNotIn(host, receipt.read_text(encoding="utf-8"))
                self.assertEqual(proc.returncode, code, proc.stderr)
                status = json.loads(proc.stdout)
                self.assertEqual(status["outcome"], outcome)
                return status

            self.assertFalse(run("unconfigured")["server_configured"])
            self.assertEqual(received, [])
            tle_server.set_tle_server(url)
            self.assertEqual(set(run("success")["result"]["histories"]), {r["id"] for r in catalog["histories"]})
            self.assertCountEqual(received, [("/api/orbit", {"satellite": [key]}) for key in feeds])
            receipt.unlink()
            fail = True
            self.assertIn("500", run("failed", 1)["last_error"])

    @unittest.skipUnless((PROJECT / ".git").exists(), "Git 메타데이터가 없는 배치 사본입니다.")
    def test_settings_file_is_ignored(self):
        subprocess.run(["git", "check-ignore", "-q", "settings/tle_server.json"], cwd=PROJECT, check=True)
