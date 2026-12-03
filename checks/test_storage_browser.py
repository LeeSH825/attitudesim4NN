"""설정 화면의 경로 입력, 옮기기 확인 및 다시 시작 안내를 검사한다."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from checks.browser_env import browser_environment, browser_python
from checks.stage0_runtime import PROJECT, live_server, safe_state
from checks.stage6_test_paths import check_paths


def drive(origin, folder):
    from playwright.sync_api import expect, sync_playwright

    roots = {kind: str(safe_state(folder / kind)) for kind in ("generation", "training", "analysis")}
    locations = {kind: {"path": str(folder / "original"), "default": True, "usage": {"files": 1, "bytes": 256},
                        "free_bytes": 2 ** 30} for kind in roots}
    status = {"locations": locations, "busy": [], "pending": None, "result": None, "restart": "launcher",
              "shared_cache": {"usage": {"files": 2, "bytes": 128}}}
    calls = []

    def reply(route):
        name = route.request.url[len(origin):]
        if route.request.method == "GET":
            route.fulfill(json=status)
            return
        body = route.request.post_data_json
        calls.append((name, body))
        if name == "/api/restart":
            status.update(pending=None, result={"status": "success", "message": "자료를 옮겼습니다.", "remaining": []})
            for k, path in roots.items():
                locations[k].update(path=path, default=False)
            route.fulfill(status=202, json={"restart": "systemd"})
        elif name == "/api/storage/plan":
            route.fulfill(json={"items": [{"kind": k, "source": v["path"], "target": body[k], "create": True,
                                          "files": 1, "bytes": 256, "free_bytes": 2 ** 30, "required_bytes": 256,
                                          "same_drive": k == "generation"} for k, v in locations.items()]})
        else:
            status["pending"] = None if name.endswith("/cancel") else body
            route.fulfill(json=status)

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        try:
            page = browser.new_page(locale="ko-KR")
            page.route("**/api/storage**", reply)
            page.route("**/api/restart", reply)
            page.goto(origin)
            page.get_by_role("link", name="설정", exact=True).click()
            expect(page).to_have_url(origin + "/#settings")
            expect(page.get_by_role("heading", name="저장 위치")).to_be_visible()
            expect(page.locator("#storage-shared")).to_contain_text("파일 2개")
            for kind, value in roots.items():
                page.locator("#default-" + kind).uncheck()
                page.locator("#path-" + kind).fill(value)
            show_plan = page.get_by_role("button", name="옮기기 계획 보기")
            show_plan.click()
            expect(page.locator("#storage-preview")).to_contain_text("복사하고 검증합니다")
            expect(page.locator("#storage-preview")).to_contain_text("같은 드라이브")
            field = page.locator("#path-generation")
            field.focus()
            save = page.get_by_role("button", name="저장", exact=True)
            status["busy"] = ["학습 작업"]
            expect(page.locator("#storage-busy")).to_contain_text("학습 작업")
            expect(save).to_be_disabled()
            expect(show_plan).to_be_disabled()
            expect(field).to_be_focused()
            expect(field).to_have_value(roots["generation"])
            status["busy"] = []
            expect(save).to_be_enabled()
            save.click()
            expect(page.get_by_role("heading", name="다음 시작 때 옮깁니다")).to_be_visible()
            expect(page.get_by_role("button", name="지금 다시 시작")).to_be_visible()
            assert calls == [("/api/storage/plan", roots), ("/api/storage", roots)]
            status["restart"] = None
            expect(page.get_by_text("앱을 닫고 다시 시작하면 옮깁니다.", exact=True)).to_be_visible()
            expect(page.get_by_role("button", name="지금 다시 시작")).to_be_hidden()
            status["restart"] = "systemd"
            expect(page.locator("#storage-guidance")).to_contain_text("systemctl --user restart orbit-studio-node")
            expect(page.get_by_role("button", name="지금 다시 시작")).to_be_visible()
            page.get_by_role("button", name="예약 취소").click()
            expect(page.locator("#storage-pending")).to_be_hidden()
            assert calls[-1] == ("/api/storage/cancel", {})
            page.get_by_role("link", name="데이터 생성", exact=True).first.click()
            expect(page.locator("#storage-settings")).to_be_hidden()
            status["pending"] = roots.copy()
            status["result"] = {"status": "deferred", "message": "남은 작업이 있어 옮기기를 미뤘습니다.",
                                "busy": ["파일 전송"], "remaining": []}
            page.go_back()
            expect(page.get_by_role("heading", name="다음 시작 때 옮깁니다")).to_be_visible()
            expect(page.locator("#storage-remaining")).to_contain_text("남은 작업 · 파일 전송")
            expect(page.locator("#path-generation")).to_have_value(roots["generation"])
            page.get_by_role("button", name="지금 다시 시작").click()
            expect(page.locator("#storage-outcome")).to_have_text("자료를 옮겼습니다.")
            expect(page.locator("#storage-pending")).to_be_hidden()
            assert calls[-1] == ("/api/restart", {})
        finally:
            browser.close()


@unittest.skipIf(sys.platform == "linux", "브라우저 시험은 전용 Chromium을 설치한 Windows 시험 줄에서 실행합니다.")
class StorageBrowser(unittest.TestCase):
    def test_plan_save_busy_and_restart_guidance(self):
        try:
            driver = browser_python()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        with TemporaryDirectory(dir=check_paths()) as tmp:
            base = safe_state(tmp)
            with live_server(safe_state(base / "state")) as api:
                subprocess.run([driver, "-B", "-m", "checks.test_storage_browser",
                                json.dumps([f"http://127.0.0.1:{api.port}", str(base)])],
                               check=True, cwd=PROJECT, env=browser_environment(), timeout=90)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        url, target = json.loads(sys.argv[1])
        drive(url, Path(target))
    else:
        unittest.main()
