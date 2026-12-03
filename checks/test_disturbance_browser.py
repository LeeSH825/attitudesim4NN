"""Exercise the disturbance editor and measured sensor results through Chromium."""
import os
import re
import subprocess
import sys
import unittest

from checks.browser_env import browser_environment, browser_python
from checks.stage0_runtime import PROJECT


JOB = "d" * 32


def build_result(layout):
    from checks.batch_fixtures import document, job
    from checks.test_stage3_noise_only import truth_window
    from srcs.disturbances.dataset import write_dataset

    job(layout, JOB, name="센서 교란 시험")
    directory = layout.jobs / JOB
    model = {"profiles": {"test": {"rng_id": 3, "gyro_asd_deg_s_sqrt_hz": .1, "mag_output_rms_uT": .05}}}
    settings = {"version": 1, "init_window": "clear", "field_injection": "output", "manual": [
        {"kind": "external_field", "sensor": "mag", "profile": "test", "unit": "uT",
         "start_s": 52, "duration_s": 30, "vector": [2, 3, 4]}]}
    manifest = write_dataset(directory / "data/stage3", truth_window, 120, window_s=120, seed=42,
                             epoch_utc="2026-10-01T00:00:00Z", window_policy="scenario_group",
                             profiles=model, disturbances=settings)
    document(directory / "summary.json", {"duration_s": 120, "environment_samples": 121,
             "attitude_samples": 121, "gyro_samples": 1200, "mag_samples": 120, "truth_chunks": 1,
             "stage3": {"window_s": 120, "profiles": ["test"], "saved_windows": 1,
                        "disturbances": manifest["disturbances"]}})


def drive(port):
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as engine:
        browser = engine.chromium.launch()
        try:
            page = browser.new_page(locale="ko-KR")
            page.set_default_timeout(15000)
            origin = f"http://localhost:{port}/"
            page.goto(origin + "#workspace")
            page.locator("#tab-truth").click()
            editor = page.locator("#dist-editor")
            expect(editor.locator("[data-enable]")).not_to_be_checked()
            editor.locator("[data-enable]").check()
            page.locator("#run").click()
            expect(editor.locator("[data-error]")).to_contain_text("초기화 구간 정책을 고르세요")
            editor.locator("[name=dist-init_window][value=allow]").check()
            editor.locator("[data-add=manual]").click()
            editor.locator("[data-key=kind]").select_option("external_field")
            expect(editor.locator("[name=dist-field_injection]:checked")).to_have_count(0)
            page.locator("#run").click()
            expect(editor.locator("[data-error]")).to_contain_text("외부 자기장 주입 위치를 고르세요")
            editor.locator("[name=dist-field_injection][value=output]").check()
            editor.locator("[data-key=sensor]").select_option("mag")
            editor.locator("[data-key=profile]").select_option("*")
            editor.locator("[data-key=start_s]").fill("1")
            editor.locator("[data-key=end_mode]").select_option("finite")
            editor.locator("[data-key=duration_s]").fill("8")
            for axis, value in zip("xyz", ["1", "2", "3"]):
                editor.locator(f"[data-key=vector_{axis}]").fill(value)
            editor.locator("[data-key=pulse]").select_option("continuous")
            editor.locator("[data-preview]").click()
            expect(editor.locator("[data-preview-area] table")).to_contain_text("외부 자기장")
            page.locator("#run").click()
            confirm = page.get_by_role("dialog", name="센서 교란 생성 확인")
            expect(confirm).to_contain_text("초기화 구간 허용")
            expect(confirm).to_contain_text("출력에 직접 더함")
            confirm.get_by_role("button", name="취소").click()

            page.goto(origin + "#history/" + JOB)
            card = page.locator("#result-card .dist-result")
            expect(card).to_contain_text("초기화 구간 비움")
            mark = card.locator("[data-event]").first
            mark.focus()
            page.keyboard.press("Enter")
            expect(card.locator("[data-detail]")).to_contain_text("교란 1 상세")
            expect(card.locator("[data-detail]")).to_contain_text("저장 창 활성 표본 수 (교란 전체) · test 21")
            expect(card.locator(".dist-table")).to_contain_text("61")
            expect(card.locator("[data-plots] svg")).to_have_count(2)
            expect(card.locator("[data-plots] [data-shade]")).to_have_count(1)
            card.locator("[data-component-toggle]").check()
            expect(card.locator("polyline[data-component]")).to_have_count(6)
            card.locator("[data-component-toggle]").uncheck()
            expect(card.locator("polyline[data-component]")).to_have_count(0)
            for filename in ("disturbances.json", "disturbances.csv"):
                link = card.locator(f'a[download="{filename}"]')
                with page.expect_download() as received:
                    link.click()
                assert received.value.suggested_filename == filename
        finally:
            browser.close()


@unittest.skipUnless(os.environ.get("ORBIT_STUDIO_BROWSER_PYTHON"), "브라우저 시험용 Python이 필요합니다.")
class Browser(unittest.TestCase):
    def test_required_choices_and_generated_results(self):
        from checks.batch_fixtures import isolated_layout, serve
        from checks.stage0_runtime import sanitize_diagnostic
        from stage2_web.runs import RunStore

        with isolated_layout() as layout:
            build_result(layout)
            store = RunStore(layout.runtime, start=False, layout=layout)
            try:
                with serve(store) as service:
                    result = subprocess.run([browser_python(), "-B", "-m", "checks.test_disturbance_browser",
                                             str(service.port)], cwd=PROJECT, env=browser_environment(),
                                            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=150)
                    if result.returncode:
                        diagnostic = sanitize_diagnostic(result.stderr)
                        diagnostic = re.sub(r"""https?://[^\s'"<>]+|\b(?:\d{1,3}\.){3}\d{1,3}\b|[\w-]{43,}""",
                                            "[생략]", diagnostic)
                        self.fail(diagnostic[-3000:])
            finally:
                store.close()


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1].isdigit():
        drive(int(sys.argv[1]))
    else:
        unittest.main()
