"""브라우저에서 실측 묶음 설명, 실행별 잡음 참고값, 읽기 전용 프로파일 표를 확인한다."""

from contextlib import closing
from pathlib import Path
import subprocess
import sys
import unittest

from checks.browser_env import browser_environment, browser_python
from checks.test_recorded_start_browser import V2


REPLAY = "d" * 32


def drive(port, collection):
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
        expect(page.locator("#fw-gracefo")).to_contain_text("자이로 고정 자료 시험용")
        expect(page.locator("#fw-gracefo")).to_contain_text("자력계 고정 자료 시험용")
        expect(page.locator("#fw-noise-reference")).to_contain_text("0.0362 / 0.0434 / 0.0145")
        expect(page.locator("#fw-gyro-sigma")).to_have_value("")
        expect(page.locator("#fw-mag-sigma")).to_have_value("")
        page.goto(f"http://localhost:{port}/#filter/{REPLAY}")
        expect(page.locator("#fw-gracefo")).to_contain_text("합성")
        expect(page.locator("#fw-gracefo")).to_contain_text("원본 실측 묶음 SHA-256")
        expect(page.locator("#fw-gracefo")).to_contain_text("프로파일 백색 잡음")
        page.locator("#fw-initial").select_option("nominal")
        expect(page.locator("#fw-recorded-state [data-gracefo-hint]").first).to_be_visible()
        expect(page.locator("#fw-recorded-state [data-gracefo-hint]").first).to_contain_text("GF2 추천: 축별 0.0600 / 0.0240 / 0.0096")
        expect(page.locator("#fw-noise-reference")).to_contain_text("0.0379 / 0.0462 / 0.0156")
        page.goto(f"http://localhost:{port}/#experiments/collection/{collection}")
        expect(page.locator("#exp-split")).to_have_value("TEST")
        gyro = page.get_by_label("원시 입력 MEKF · 자이로 잡음 (rad/s)", exact=True)
        mag = page.get_by_label("원시 입력 MEKF · 자력계 잡음 (µT)", exact=True)
        expect(gyro).to_have_value("")
        expect(mag).to_have_value("")
        expect(page.locator("#exp-preview")).to_be_disabled()
        gyro.select_option("dataset")
        mag.select_option("manual")
        expect(page.locator("#exp-noise-field")).to_contain_text("보정 전 TRAIN RMS: GF1 0.1000")
        page.get_by_label("자력계 표준편차 (µT)", exact=True).fill("0.2")
        expect(page.locator("#exp-preview")).to_be_enabled()
        page.locator('input[value="mekf-nominal-input"]').check()
        expect(page.locator("#exp-preview")).to_be_disabled()
        fields = page.locator("#exp-raw-start [data-initial-key]")
        for field in fields.all():
            field.fill("0")
        expect(page.locator("#exp-preview")).to_be_enabled()
        with page.expect_request(lambda req: req.url.endswith("/api/experiments/preview")) as sent:
            page.locator("#exp-preview").click()
        condition = next(c for c in sent.value.post_data_json["conditions"] if c["id"] == "mekf-nominal-input")
        assert condition["config"]["initial_state"]["attitude_std_deg"] == [0, 0, 0]
        assert not errors, errors


class GracefoWebBrowser(unittest.TestCase):
    def test_profiles_and_measured_noise(self):
        from checks.batch_fixtures import isolated_layout, job, serve
        from checks.test_gracefo_import import TEST_FILTER_NOISE, fixed_extract
        from srcs.datasets.gracefo_import import _source_records, _write_bundle
        from srcs.datasets.gracefo_synth import synthesize_gracefo
        from stage2_web.collections import create_collection
        from stage2_web.gracefo_jobs import register_measured
        from stage2_web.runs import RunStore
        with isolated_layout() as layout:
            job(layout, V2)
            source = layout.runtime.parent / "recorded"
            fixed_extract(source, splits=("TRAIN", "TEST"))
            _write_bundle(_source_records(source, "GF1"), layout.jobs / V2 / "data/stage3", "GF1", TEST_FILTER_NOISE)
            job(layout, REPLAY)
            second = layout.runtime.parent / "recorded-gf2"
            fixed_extract(second, satellite="GF2")
            measured = layout.runtime.parent / "measured-gf2"
            _write_bundle(_source_records(second, "GF2"), measured, "GF2", TEST_FILTER_NOISE)
            synthesize_gracefo(measured, layout.jobs / REPLAY / "data/stage3",
                               profile="BNO086_RAW_REFERENCE", seed=11, realization=1, no_temperature_terms=True)
            registered = register_measured(layout.jobs / V2 / "data/stage3", layout)
            with closing(RunStore(layout.runtime, start=False, layout=layout)) as store, serve(store) as service:
                collection = create_collection(store, dict(name="실측 잡음 비교", dataset_ids=[registered],
                                                           ratios={"TRAIN": 0, "VALID": 0, "TEST": 100}))
                result = subprocess.run([str(browser_python()), "-B", "-m", __name__, str(service.port), collection["id"]],
                                        cwd=Path(__file__).resolve().parents[1], env=browser_environment(), capture_output=True,
                                        encoding="utf8", errors="replace", timeout=90)
                self.assertEqual(result.returncode, 0, result.stderr[-4000:])


if __name__ == "__main__":
    drive(int(sys.argv[1]), sys.argv[2])
