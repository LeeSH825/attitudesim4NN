"""데이터셋 관리에서 실측 원본, 온도 항과 실현 수를 고르는 절차를 확인한다."""

from contextlib import closing
import subprocess
import sys
import unittest
from urllib.parse import urlsplit, urlunsplit

from checks.browser_env import browser_environment, browser_python


def open_collections(page, port):
    page.goto(urlunsplit(("http", f"localhost:{port}", "/", "", "collections")))


def drive(port):
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as engine, engine.chromium.launch() as browser:
        page = browser.new_page(locale="ko-KR")
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        open_collections(page, port)
        source = page.locator("#dc-replay-source")
        expect(source).to_be_visible()
        source.select_option(index=1)
        page.get_by_role("button", name="같은 구간 합성 만들기").click()
        profile = page.locator("#dc-replay-profile")
        expect(profile.locator("option")).to_have_count(4)
        expect(profile).not_to_contain_text("GRACE-FO 2")
        profile.select_option(index=1)
        expect(page.locator("#dc-replay-no-terms")).to_be_visible()
        seed, count = page.locator("#dc-replay-seed"), page.locator("#dc-replay-count")
        expect(seed).to_have_value("")
        expect(count).to_have_value("")
        submit = page.get_by_role("button", name="합성 생성 등록")
        expect(submit).to_be_disabled()
        seed.fill("0")
        count.fill("2")
        page.get_by_role("radio", name="넣지 않음", exact=True).check()
        expect(submit).to_be_enabled()
        profile.select_option("BNO086_RAW_REFERENCE")
        expect(submit).to_be_disabled()
        page.locator("#dc-replay-off").check()
        with page.expect_response(lambda r: urlsplit(r.url).path == "/api/batches/gracefo-replay") as sent:
            submit.click()
        got = sent.value
        assert got.status == 202, got.text()
        payload = got.request.post_data_json
        assert payload["seed"] == 0 and payload["realizations"] == 2 and payload["no_temperature_terms"] is True
        assert payload["disturbances"] == "none"
        expect(page.get_by_text("실행별 진행 상태 (2개)", exact=True)).to_be_visible()
        assert not errors, errors


def run_with_measured_fixture(module):
    from checks.batch_fixtures import isolated_layout, serve
    from checks.stage6_test_paths import check_paths
    from checks.test_gracefo_jobs import measured_fixture
    from stage2_web.gracefo_jobs import register_measured
    from stage2_web.runs import RunStore

    check_paths()
    with isolated_layout() as layout:
        register_measured(measured_fixture(layout), layout)
        with closing(RunStore(layout.runtime, start=False, layout=layout)) as store:
            for _ in range(3):
                with serve(store) as service:
                    result = subprocess.run([str(browser_python()), "-B", "-m", module, str(service.port)],
                                            cwd=layout.state.parent, env=browser_environment(), capture_output=True,
                                            encoding="utf8", errors="replace", timeout=90)
                # Windows can assign an ephemeral port reserved by Chromium for another protocol.
                if "net::ERR_UNSAFE_PORT" not in result.stderr:
                    break
            return result


class GracefoJobsBrowser(unittest.TestCase):
    def test_replay_form(self):
        result = run_with_measured_fixture(__name__)
        self.assertEqual(result.returncode, 0, result.stderr[-4000:])


if __name__ == "__main__":
    drive(int(sys.argv[1]))
