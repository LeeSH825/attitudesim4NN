"""시험용 묶음의 TEST 확인 칸과 개봉 뒤 결과·이력 표시를 Chromium에서 확인한다."""

from contextlib import closing
import subprocess
import sys
import unittest
from urllib.parse import urlsplit

from checks.browser_env import browser_environment, browser_python


def drive(port):
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as driver, driver.chromium.launch() as browser:
        page = browser.new_page(locale="ko-KR")
        page.goto(f"http://localhost:{port}/#collections")
        panel = page.locator("#dc-test-evaluation")
        expect(panel).to_be_visible()
        panel.get_by_label("TEST 묶음").select_option(index=1)
        select = panel.get_by_label("학습한 모델")
        expect(select).to_be_enabled()
        select.select_option(index=1)
        run = panel.get_by_role("button", name="TEST 평가 실행")
        expect(run).to_be_disabled()
        panel.get_by_label("TEST 창을 엽니다").check()
        expect(run).to_be_enabled()
        with page.expect_response(lambda r: urlsplit(r.url).path.endswith("/test-evaluations")
                                  and r.request.method == "POST", timeout=60000) as sent:
            run.click()
        response = sent.value
        assert response.ok, response.text()
        expect(panel.get_by_role("status")).to_contain_text("TEST 평가 완료 · 1창")
        expect(panel).to_contain_text("이 묶음의 TEST는 이미 열렸습니다")
        expect(page.locator("#dc-sources")).to_contain_text("이 묶음의 TEST는 이미 열렸습니다")
        expect(run).to_be_disabled()
        page.reload()
        panel.get_by_label("TEST 묶음").select_option(index=1)
        expect(panel).to_contain_text("이 묶음의 TEST는 이미 열렸습니다")


class GracefoTestBrowser(unittest.TestCase):
    def test_confirmation_and_saved_history(self):
        from checks.batch_fixtures import isolated_layout, serve
        from checks.test_gracefo_test_evaluation import fixture, trained
        from stage2_web.runs import RunStore

        with isolated_layout() as layout:
            trained(layout, fixture(layout))
            with closing(RunStore(layout.runtime, start=False, layout=layout)) as store, serve(store) as service:
                child = subprocess.run([str(browser_python()), "-B", "-m", __name__, str(service.port)],
                                       cwd=layout.state.parent, env=browser_environment(), capture_output=True,
                                       encoding="utf-8", errors="replace", timeout=90)
                self.assertEqual(child.returncode, 0, child.stderr[-4000:])


if __name__ == "__main__":
    drive(int(sys.argv[1]))
