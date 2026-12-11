"""Exercise the disturbance editor and measured sensor results through Chromium."""
import os
import re
import subprocess
import sys
import unittest

from checks.browser_env import browser_environment, browser_python
from checks.stage0_runtime import PROJECT


JOB = "d" * 32
CLEAN = "c" * 32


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
                             profiles=model, disturbances=settings, physical_parent_id="browser-scenario")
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
            page.locator("#gyro").fill("10")
            page.locator("#mag").fill("1")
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
            shape = editor.locator("[data-key=shape]")
            expect(shape.locator("option")).to_have_text(["선택하세요", "사각형 (켜진 동안 같은 크기)",
                                                           "삼각형 (앞 절반 오름 · 뒤 절반 내림)"])
            editor.locator("[data-preview]").click()
            expect(editor.locator("[data-error]")).to_contain_text("모양 항목을 고르세요")
            shape.select_option("triangle")
            editor.locator("[data-key=end_mode]").select_option("end")
            expect(editor.locator("[data-key=shape]")).to_have_value("triangle")
            editor.locator("[data-preview]").click()
            expect(editor.locator("[data-error]")).to_contain_text("삼각형 모양에는 지속시간 또는 주기 펄스를 지정하세요")
            editor.locator("[data-key=end_mode]").select_option("finite")
            editor.locator("[data-key=duration_s]").fill("8")
            with page.expect_request(lambda request: request.url.endswith("/api/disturbances/preview")) as sent:
                editor.locator("[data-preview]").click()
            assert sent.value.post_data_json["config"]["stage3"]["disturbances"]["manual"][0]["shape"] == "triangle"
            expect(editor.locator("[data-preview-area] table")).to_contain_text("외부 자기장")
            expect(editor.locator("[data-preview-area] table")).to_contain_text("1, 2, 3 µT · 삼각형")
            shape.select_option("rectangle")
            with page.expect_request(lambda request: request.url.endswith("/api/disturbances/preview")) as sent:
                editor.locator("[data-preview]").click()
            assert "shape" not in sent.value.post_data_json["config"]["stage3"]["disturbances"]["manual"][0]
            expect(editor.locator("[data-preview-area] table")).to_contain_text("1, 2, 3 µT · 사각형")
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
            expect(card.locator(".dist-table")).to_contain_text("2, 3, 4 µT · 사각형")
            expect(card.locator("[data-plots] svg")).to_have_count(2)
            expect(card.locator("[data-plots] [data-shade]")).to_have_count(1)
            card.locator("[data-component-toggle]").check()
            expect(card.locator("polyline[data-component]")).to_have_count(6)
            card.locator("[data-component-toggle]").uncheck()
            expect(card.locator("polyline[data-component]")).to_have_count(0)
            for filename in ("disturbances.json", "disturbances.csv", "disturbances.zip"):
                link = card.locator(f'a[download="{filename}"]')
                with page.expect_download() as received:
                    link.click()
                assert received.value.suggested_filename == filename

            page.goto(origin + "#history/" + CLEAN)
            expect(page.locator("#result-card")).to_contain_text("이 데이터로 필터 분석")
            expect(page.locator('#result-card a[download="disturbances.zip"]')).to_have_count(0)
            page.goto(origin + "#collections")
            badge = "교란 포함 (교란 창 1개)"
            expect(page.locator("#dc-sources")).to_contain_text(badge)
            expect(page.locator("#dc-detail table.dc-counts").first).to_contain_text(badge)
            page.goto(origin + "#experiments")
            for key in ("exp-collection", "exp-split", "exp-saved"):
                expect(page.locator("#" + key)).to_contain_text(badge)
            run_id = page.locator("#exp-saved option").last.get_attribute("value")
            with page.expect_response(lambda response: response.url.endswith("/api/experiments/" + run_id)):
                page.locator("#exp-saved").select_option(run_id)
            expect(page.locator("#exp-saved option:checked")).to_contain_text(badge)
            with page.expect_response(lambda response: response.url.endswith("/api/experiments/" + run_id)):
                pass  # The queued experiment refreshes its status automatically.
            expect(page.locator("#exp-saved option:checked")).to_contain_text(badge)

            page.goto(origin + "#filter/" + JOB)
            page.locator("#fw-run").click()
            canvas = page.locator("#fw-canvas")
            expect(canvas).to_be_visible()
            expect(page.locator("#fw-chart-note")).to_contain_text("지상국 통과 기록 없음")
            box = canvas.bounding_box()
            x = 60 + (box["width"] - 73) * 70 / 120
            canvas.hover(position={"x": x, "y": box["height"] / 2})
            tooltip = page.locator("#fw-canvas + .dist-band-tooltip")
            expect(tooltip).to_contain_text("외부 자기장 · 자력계 · test")
            expect(tooltip).to_contain_text("61–81 s")
        finally:
            browser.close()


@unittest.skipUnless(os.environ.get("ORBIT_STUDIO_BROWSER_PYTHON"), "브라우저 시험용 Python이 필요합니다.")
class Browser(unittest.TestCase):
    def test_required_choices_and_generated_results(self):
        from checks.batch_fixtures import document, isolated_layout, job, serve
        from checks.stage0_runtime import sanitize_diagnostic
        from stage2_web.runs import RunStore

        with isolated_layout() as layout:
            build_result(layout)
            job(layout, CLEAN, name="깨끗한 센서", ready=True)
            document(layout.jobs / CLEAN / "summary.json", {"duration_s": 120, "stage3": {
                "window_s": 60, "profiles": ["MTI2_COMMON_SPEC"], "saved_windows": 2}})
            store = RunStore(layout.runtime, start=False, layout=layout)
            try:
                with serve(store) as service:
                    code, collection = service.request("POST", "/api/collections", {
                        "name": "센서 교란 포함 시험", "dataset_ids": [JOB],
                        "ratios": {"TRAIN": 0, "VALID": 0, "TEST": 100}})
                    self.assertEqual(code, 201, collection)
                    code, matrix = service.request("GET", "/api/experiments/matrix?gyro_profile=test&mag_profile=test")
                    self.assertEqual(code, 200, matrix)
                    raw = next(row for row in matrix["conditions"] if row["id"] == "mekf-direct-raw")
                    code, run = service.request("POST", "/api/experiments", {
                        "collection_id": collection["id"], "split": "TEST", "raw_noise": dict(gyro=dict(mode="dataset"), mag=dict(mode="dataset")), "conditions": [raw],
                        "reference_id": raw["id"], "workers": 1})
                    self.assertEqual(code, 202, run)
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
