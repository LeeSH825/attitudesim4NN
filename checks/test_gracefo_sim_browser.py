"""생성 센서 카드와 같은 구간 합성 교란 편집기를 브라우저로 조작한다."""
import sys
import unittest

from checks.test_gracefo_jobs_browser import open_collections, run_with_measured_fixture


def drive(port):
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as driver, driver.chromium.launch() as browser:
        page = browser.new_page(locale="ko-KR")
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        open_collections(page, port)
        page.locator("#dc-replay-source").select_option(index=1)
        page.locator("#dc-replay-open").click()
        profile = page.locator("#dc-replay-profile").select_option(index=1)[0]
        page.locator("#dc-replay-seed").fill("31")
        page.locator("#dc-replay-count").fill("2")
        editor = page.locator("#dc-replay-disturbances")
        submit = page.locator("#dc-replay-submit")
        expect(editor.locator("[data-replay-choice]:checked")).to_have_count(0)
        expect(submit).to_be_disabled()
        expect(page.locator("#dc-replay-status")).to_contain_text("넣지 않음 또는 넣음")
        editor.get_by_role("radio", name="넣음", exact=True).check()
        expect(editor.locator("[data-content]")).to_be_visible()
        editor.get_by_role("radio", name="허용").check()
        editor.locator("[data-add=manual]").click()
        editor.locator("[data-key=kind]").select_option("spike")
        editor.locator("[data-key=sensor]").select_option("mag")
        names = editor.locator("[data-key=profile]")
        expect(names.locator("option")).to_have_count(2)
        names.select_option(profile)
        editor.locator("[data-key=time_s]").fill("1")
        editor.locator("[data-key=length_samples]").fill("2")
        editor.locator("[data-key=axis]").select_option("x")
        editor.locator("[data-key=magnitude]").fill("3")
        editor.locator("[data-preview]").click()
        expect(editor.locator("[data-preview-area]")).to_contain_text("합계 2개")
        submit.click()
        confirm = page.get_by_role("dialog", name="센서 교란 생성 확인")
        expect(confirm).to_contain_text("교란 2개")
        confirm.get_by_role("button", name="취소").click()
        attempts = []

        def failed_delivery(route):
            attempts.append(route.request.post_data_json)
            route.fulfill(status=503, content_type="application/json", body='{"error":"retry"}')

        page.route("**/api/batches/gracefo-replay", failed_delivery)
        for magnitude in ("3", "3", "4"):
            editor.locator("[data-key=magnitude]").fill(magnitude)
            submit.click()
            confirm.get_by_role("button", name="이 설정으로 생성").click()
            expect(page.locator("#dc-replay-status")).to_have_text("retry")
        assert attempts[0]["request_id"] == attempts[1]["request_id"] != attempts[2]["request_id"]
        assert attempts[2]["disturbances"]["manual"][0]["magnitude"] == 4
        # 같은 구간 합성은 측정 자세 그대로라 «평소 자세 중» 칸만 열리고 나머지는 0으로 잠긴다.
        editor.locator("[data-add=random]").click()
        row = editor.locator("[data-group=random] tr").last
        row.locator("[data-key=kind]").select_option("spike")
        row.locator("[data-key=sensor]").select_option("mag")
        row.locator("[data-key=profile]").select_option(profile)
        expect(row.locator("label:has([data-key=rate_sun]) span")).to_have_text("평소 자세 중 시간당 평균 발생 수 (≥ 0)")
        expect(row.locator("[data-key=rate_sun]")).to_be_enabled()
        for key in ("rate_slew", "rate_station"):
            expect(row.locator(f"[data-key={key}]")).to_be_disabled()
            expect(row.locator(f"[data-key={key}]")).to_have_value("0")
        row.locator("[data-key=rate_sun]").fill("5")
        row.locator("[data-key=length_samples_lo]").fill("1")
        row.locator("[data-key=length_samples_hi]").fill("2")
        row.locator("[data-key=axis]").select_option("x")
        row.locator("[data-key=magnitude_lo]").fill("1")
        row.locator("[data-key=magnitude_hi]").fill("2")
        with page.expect_response(lambda r: r.url.endswith("/api/disturbances/preview")) as answered:
            editor.locator("[data-preview]").click()
        assert answered.value.ok, answered.value.text()
        generator = answered.value.request.post_data_json["replay"]["disturbances"]["random"][0]
        assert generator["rate_per_hour"] == 5 and "rate_per_hour_by_attitude" not in generator, generator
        row.locator("[data-dist-remove]").click()
        page.evaluate("location.hash = '#workspace/truth'")
        for kind in ("gyro", "mag"):
            card = page.locator(f"[data-sensor-channel={kind}]")
            card.locator("[data-channel-profile]").first.select_option(profile)
            expect(card.locator("[data-sensor-rate]")).to_have_value("")
            expect(card.locator("[data-gracefo-rate]")).to_contain_text("공칭 8 Hz")
            card.locator("[data-sensor-rate]").fill("10" if kind == "gyro" else "1")
        expect(card.locator("[data-torquer-term]")).to_be_visible()
        card.locator("[data-edit-sensor]").first.click()
        tables = page.locator("#sensor-profile-fields table")
        expect(tables.first.locator("tbody td")).to_have_count(9)
        expect(tables.last.locator("tbody td")).to_have_count(18)
        expect(tables.locator("input")).to_have_count(0)
        page.locator("#sensor-profile-form button[type=submit]").click()
        config = page.evaluate("payload()")
        assert config["stage3"]["torquer_term"] == "none"
        for settings, expected in ((config["stage3"], ["토커 항 없음 (이 시뮬레이션에는 토커 전류가 없음)"]),
                                   ({"enabled": True}, [])):
            terms = page.evaluate("""stage3 => {
                const body = document.createElement("div");
                showSavedSettings(body, {configuration: {stage3}});
                const sensors = [...body.querySelectorAll("section")].find(s => s.querySelector("h3").textContent === "센서 설정");
                return [...sensors.querySelectorAll("dt")].filter(dt => dt.textContent === "토커 항")
                    .map(dt => dt.nextElementSibling.textContent);
            }""", settings)
            assert terms == expected
        assert config["truth"]["gyro_rate_hz"] == 10 and config["truth"]["mag_rate_hz"] == 1
        assert "disturbances" not in config["stage3"]
        assert not errors, errors


class GracefoSimulationBrowser(unittest.TestCase):
    def test_sensor_cards_and_replay_disturbances(self):
        result = run_with_measured_fixture(__name__)
        self.assertEqual(result.returncode, 0, result.stderr[-4000:])


if __name__ == "__main__":
    drive(int(sys.argv[1]))
