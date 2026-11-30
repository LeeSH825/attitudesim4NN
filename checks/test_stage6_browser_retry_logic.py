"""Exercise real browser JSON clicks and native downloads against deterministic result responses."""
from collections import Counter
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from checks.browser_env import browser_environment, browser_python
from checks.stage0_runtime import PROJECT, safe_state
from checks.stage6_test_paths import check_paths


JID = "c" * 32
FILE = b"stage6 download"
LABEL = "stage2-" + JID[:12] + ".zip"


def run_driver(base, directory):
    from playwright.sync_api import sync_playwright
    from checks.stage6_browser_driver import Driver

    with sync_playwright() as api:
        browser = api.chromium.launch(downloads_path=directory)
        try:
            page = browser.new_page(accept_downloads=True)
            port = int(base.rsplit(":",1)[1])
            driver = Driver(dict(shots=str(directory),audit_dirs=[],endpoint=base,
                                 login1=base+"/#",login3=base+"/#",download_observers={str(port):directory}),browser)
            page.on("response",lambda response: driver.observe(response,port))
            page.goto(base + "/#cluster/jobs/" + JID + "/result")
            scope = page.get_by_role("heading",name="결과 본문").locator("..")
            driver.result_part(page,scope,"생성 설정",JID+"/result/settings")
            assert driver.result_retries == 1
            digest = driver.result_part(page,scope,"생성 ZIP 다운로드",JID+"/result/download",LABEL)
            assert digest == sha256(FILE).hexdigest() and driver.result_retries == 2
            try:
                driver.result_part(page,scope,"생성 그래프",JID+"/result/summary")
            except AssertionError as exc:
                assert str(exc) == "result_http_409_provider_not_authorized"
            else:
                raise AssertionError("permanent_result_error_accepted")
            assert driver.result_retries == 2
            assert not driver.errors
            errors = [(r["reason"],r["supply_reason"]) for r in driver.requests if r["status"] == 409]
            assert ("result_unavailable","provider_offline") in errors
            assert ("result_unavailable","no_replica") in errors
            assert ("result_unavailable","provider_not_authorized") in errors
        finally:
            browser.close()


@unittest.skipIf(sys.platform == "linux", "Linux 브라우저 실행은 7단계 범위 밖입니다.")
class BrowserRetry(unittest.TestCase):
    def test_native_and_json_retry_only_temporary_409(self):
        from stage2_web.cluster import web
        from stage2_web.cluster.errors import ClusterError
        from checks.stage6_browser_results import observe_native_download_errors

        root = check_paths()
        counts = Counter()
        def dispatch(handler, runtime, name):
            part = name.rsplit("/",1)[1]
            if part == "result":
                return dict(job=dict(job_id=JID,status="succeeded",kind="generate"),
                            assets=[dict(kind="generation_result",asset_id="a"*64,available=True,
                                         parts=["settings","summary","download"])])
            counts[part] += 1
            if part == "settings" and counts[part] == 1:
                raise ClusterError("result_unavailable",409,supply_reason="provider_offline")
            if part == "download" and counts[part] == 1:
                raise ClusterError("result_unavailable",409,supply_reason="no_replica")
            if part == "summary":
                raise ClusterError("result_unavailable",409,supply_reason="provider_not_authorized")
            if part == "download":
                handler.send_response(200)
                handler.send_header("Content-Disposition",'attachment; filename="' + LABEL + '"')
                handler.send_header("Content-Length",str(len(FILE)))
                handler.end_headers()
                handler.wfile.write(FILE)
                return None
            return dict(settings=True)

        class Handler(BaseHTTPRequestHandler):
            def send(self,status,mime,body):
                self.send_response(status)
                self.send_header("Content-Type",mime)
                self.send_header("Content-Length",str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/":
                    html = ('<html><meta charset="utf-8"><body><main id="cluster-nodes"></main>'
                            '<script src="/cluster-results.js"></script><script src="/cluster-help.js"></script>'
                            '<script>ClusterResults.open(document.querySelector("main"),"'+JID
                            +'",new AbortController().signal)</script>')
                    self.send(200,"text/html",html.encode())
                elif self.path in ("/cluster-results.js", "/cluster-help.js"):
                    self.send(200,"application/javascript",(PROJECT/"stage2_web/static"/self.path[1:]).read_bytes())
                elif self.path.startswith("/api/cluster/"):
                    web.dispatch(self,None,self.path[len("/api/cluster/"):])
                else:
                    self.send(404,"text/plain",b"")

            def _json(self,status,data):
                self.send(status,"application/json",json.dumps(data).encode())

            def log_message(self, *args):
                pass

        with (TemporaryDirectory(dir=root) as folder, patch.object(web,"_dispatch",dispatch),
              patch.object(web,"dispatch",web.dispatch), ThreadingHTTPServer(("127.0.0.1",0),Handler) as http):
            path = safe_state(folder)
            observe_native_download_errors(path)
            server = Thread(target=http.serve_forever,daemon=True)
            server.start()
            env = browser_environment()
            env.pop("ORBIT_STAGE6_SHOTS",None)
            try:
                run = subprocess.run([str(browser_python()),"-B","-m",__name__,
                                      f"http://127.0.0.1:{http.server_port}",str(path)],
                                     cwd=env["TEMP"],env=env,capture_output=True,text=True,timeout=90)
                self.assertEqual(run.returncode,0,run.stderr)
            finally:
                http.shutdown()
                server.join()
        self.assertEqual(counts,{"settings":2,"download":2,"summary":1})


if __name__ == "__main__":
    run_driver(sys.argv[1],safe_state(sys.argv[2]))
