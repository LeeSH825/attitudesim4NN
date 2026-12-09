"""브라우저의 실측·합성 VALID 표 전체와 내려받은 CSV를 대조한다."""

from contextlib import closing
import csv
from pathlib import Path
import subprocess
import sys
import unittest

from checks.browser_env import browser_environment, browser_python


def drive(port):
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as driver, driver.chromium.launch() as browser:
        page = browser.new_page(locale="ko-KR")
        page.set_default_timeout(8000)
        page.goto(f"http://localhost:{port}/#experiments")
        host = page.locator("#exp-gracefo-pairs")
        with page.expect_response(lambda r: r.url.endswith("/api/experiments/gracefo-pairs")) as choices:
            host.get_by_role("button", name="VALID 결과 선택").click()
        assert choices.value.ok, choices.value.text()
        host.get_by_label("실측 실행 조건", exact=True).select_option(index=1)
        synthetic = host.get_by_label("합성 실현과 실행 조건", exact=True)
        expect(synthetic).to_contain_text("실현 1")
        synthetic.select_option(index=1)
        host.get_by_role("button", name="짝 비교", exact=True).click()
        expect(host.locator("tbody tr")).to_have_count(47)
        expect(host.locator("tbody tr").last).to_contain_text("공통 창 47")
        expect(host.locator("tfoot")).to_contain_text("중앙값")
        with page.expect_download() as got:
            host.get_by_role("link", name="CSV 내려받기").click()
        with Path(got.value.path()).open(encoding="utf-8-sig", newline="") as stream:
            records = list(csv.reader(stream))
        assert [int(r[0]) for r in records[1:48]] == list(range(1, 48))
        assert records[-2][1] == "평균" and records[-1][1] == "중앙값"
        host.get_by_label("창별 지표 (°)", exact=True).select_option("final_error_deg")
        expect(host.locator("table")).to_have_count(0)
        host.get_by_role("button", name="짝 비교", exact=True).click()
        expect(host).to_contain_text("완료된 결과")


class GracefoPairsBrowser(unittest.TestCase):
    def test_saved_valid_rows_and_download(self):
        from checks.batch_fixtures import isolated_layout, serve
        from checks.test_gracefo_pairs import saved_results
        from stage2_web.runs import RunStore

        python = browser_python()
        with isolated_layout() as layout, closing(RunStore(layout.runtime, start=False, layout=layout)) as store:
            with saved_results(layout.runtime.parent, store), serve(store) as service:
                result = subprocess.run([str(python), "-B", "-m", __name__, str(service.port)],
                                        cwd=layout.runtime.parent, env=browser_environment(), capture_output=True,
                                        encoding="utf8", errors="replace", timeout=90)
                self.assertEqual(result.returncode, 0, result.stderr[-4000:])


if __name__ == "__main__":
    drive(int(sys.argv[1]))
