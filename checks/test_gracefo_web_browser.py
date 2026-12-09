"""브라우저에서 실측 묶음 설명, 실행별 잡음 참고값, 읽기 전용 프로파일 표를 확인한다."""

from contextlib import closing
import subprocess
import sys
import unittest

from checks.browser_env import browser_environment, browser_python
from checks.test_recorded_start_browser import V2


REPLAY = "d" * 32


def drive(port):
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as driver, driver.chromium.launch() as browser:
        page = browser.new_page(locale="ko-KR")
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(f"http://localhost:{port}/#workspace")
        page.locator('[data-tab="truth"]').click()
        profiles = page.locator(".gracefo-profile")
        expect(profiles).to_have_count(2)
        for i in range(2):
            profile = profiles.nth(i)
            profile.locator("summary").click()
            tables = profile.locator("table")
            expect(tables).to_have_count(2)
            expect(tables.first.locator("tbody td")).to_have_count(9)
            expect(tables.last.locator("tbody td")).to_have_count(18)
            assert tables.last.locator("thead th").all_text_contents()[1:] == ["1A", "2A", "3A", "1B", "2B", "3B"]
            expect(profile.locator("input, select, textarea")).to_have_count(0)
        page.goto(f"http://localhost:{port}/#filter/{V2}")
        page.locator("#fw-tab-filter").click()
        expect(page.locator("#fw-gracefo")).to_contain_text("기준(SCA1B)")
        expect(page.locator("#fw-gracefo")).to_contain_text("8 Hz")
        expect(page.locator("#fw-noise-reference")).to_contain_text("0.0362 / 0.0434 / 0.0145")
        expect(page.locator("#fw-gyro-sigma")).to_have_value("")
        expect(page.locator("#fw-mag-sigma")).to_have_value("")
        page.goto(f"http://localhost:{port}/#filter/{REPLAY}")
        expect(page.locator("#fw-gracefo")).to_contain_text("합성")
        expect(page.locator("#fw-gracefo")).to_contain_text("원본 실측 묶음 SHA-256")
        expect(page.locator("#fw-gracefo")).to_contain_text("프로파일 백색 잡음")
        page.locator("#fw-initial").select_option("nominal")
        expect(page.locator("#fw-recorded-state [data-gracefo-hint]").first).to_be_visible()
        expect(page.locator("#fw-recorded-state [data-gracefo-hint]").first).to_contain_text("0.065")
        expect(page.locator("#fw-noise-reference")).to_contain_text("0.0362 / 0.0434 / 0.0145")
        assert not errors, errors


class GracefoWebBrowser(unittest.TestCase):
    def test_profiles_and_measured_noise(self):
        from checks.batch_fixtures import isolated_layout, job, serve
        from checks.test_gracefo_import import TEST_FILTER_NOISE, fixed_extract
        from srcs.datasets.gracefo_import import _source_records, _write_bundle
        from srcs.datasets.gracefo_synth import synthesize_gracefo
        from stage2_web.runs import RunStore
        with isolated_layout() as layout:
            job(layout, V2)
            source = layout.runtime.parent / "recorded"
            fixed_extract(source)
            _write_bundle(_source_records(source, "GF1"), layout.jobs / V2 / "data/stage3", "GF1", TEST_FILTER_NOISE)
            job(layout, REPLAY)
            synthesize_gracefo(layout.jobs / V2 / "data/stage3", layout.jobs / REPLAY / "data/stage3",
                               profile="BNO086_RAW_REFERENCE", seed=11, realization=1, no_temperature_terms=True)
            with closing(RunStore(layout.runtime, start=False, layout=layout)) as store, serve(store) as service:
                result = subprocess.run([str(browser_python()), "-B", "-m", __name__, str(service.port)],
                                        cwd=layout.runtime.parent, env=browser_environment(), capture_output=True,
                                        encoding="utf8", errors="replace", timeout=90)
                self.assertEqual(result.returncode, 0, result.stderr[-4000:])


if __name__ == "__main__":
    drive(int(sys.argv[1]))
