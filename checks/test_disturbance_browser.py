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
SEGMENTED = "e" * 32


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


def build_segmented_result(layout):
    """자세 구간별 발생률과 방향 퍼짐을 쓴 결과. 구간표는 결과 화면에 요약된다."""
    from checks.batch_fixtures import document, job
    from checks.test_stage3_noise_only import truth_window
    from srcs.disturbances.dataset import write_dataset
    from srcs.disturbances.events import SegmentedSettings

    job(layout, SEGMENTED, name="자세 구간 교란 시험")
    directory = layout.jobs / SEGMENTED
    model = {"profiles": {"test": {"rng_id": 3, "gyro_asd_deg_s_sqrt_hz": .1, "mag_output_rms_uT": .05}}}
    row = {"kind": "external_field", "sensor": "mag", "profile": "test", "unit": "uT", "duration_s": [5, 8],
           "magnitude_uT": [10, 20], "direction": "random_direction", "direction_spread": [1, 0, 3],
           "rate_per_hour_by_attitude": {"sun": 1, "slew": 900, "station": 2}}
    segments = [{"kind": "sun", "start_s": 0, "end_s": 30}, {"kind": "slew", "start_s": 30, "end_s": 50},
                {"kind": "station", "start_s": 50, "end_s": 90}, {"kind": "slew", "start_s": 90, "end_s": 100},
                {"kind": "sun", "start_s": 100, "end_s": 120}]
    settings = SegmentedSettings({"version": 1, "init_window": "allow", "field_injection": "output", "random": [row]},
                                 segments, "브라우저 시험 구간표")
    manifest = write_dataset(directory / "data/stage3", truth_window, 120, window_s=120, seed=42,
                             epoch_utc="2026-10-01T00:00:00Z", window_policy="scenario_group",
                             profiles=model, disturbances=settings, physical_parent_id="browser-segmented")
    document(directory / "summary.json", {"duration_s": 120, "environment_samples": 121,
             "attitude_samples": 121, "gyro_samples": 1200, "mag_samples": 120, "truth_chunks": 1,
             "stage3": {"window_s": 120, "profiles": ["test"], "saved_windows": 1,
                        "disturbances": manifest["disturbances"]}})


def random_generator(page, editor):
    """무작위 생성기 행: 자세 구간별 발생률 세 칸(자세 설정에 없는 자세의 칸은 0으로 잠김)과 무작위 방향의 퍼짐 세 칸."""
    from playwright.sync_api import expect

    def station_pointing(on):
        page.locator("#tab-attitude").click()
        page.locator("#station-visibility-enabled").set_checked(on)
        page.locator("#tab-truth").click()

    def pointing_mode(mode):
        page.locator("#tab-attitude").click()
        page.locator("#attitude-mode").select_option(mode)
        page.locator("#tab-truth").click()

    def locked(keys, value=True):
        for key in keys:
            field = row.locator(f"[data-key={key}]")
            if value:
                expect(field).to_be_disabled()
                expect(field).to_have_value("0")
            else:
                expect(field).to_be_enabled()

    editor.locator("[data-add=random]").click()
    row = editor.locator("[data-group=random] tr").last
    row.locator("[data-key=kind]").select_option("external_field")
    row.locator("[data-key=sensor]").select_option("mag")
    row.locator("[data-key=profile]").select_option("*")
    labels = {"rate_sun": "평소 자세 중 시간당 평균 발생 수 (≥ 0)", "rate_slew": "회전 중 시간당 평균 발생 수 (≥ 0)",
              "rate_station": "지상국 지향 중 시간당 평균 발생 수 (≥ 0)"}
    for key, label in labels.items():
        expect(row.locator(f"label:has([data-key={key}]) span")).to_have_text(label)
    # 기본 자세(태양 지향만)에는 회전·지상국 지향 구간이 없다. «평소 자세 중» 칸만 열린다.
    expect(row.locator("[data-key=rate_sun]")).to_have_value("")
    locked(("rate_sun",), False)
    locked(("rate_slew", "rate_station"))
    row.locator("[data-key=rate_sun]").fill("2")
    expect(row.locator("[data-key=rate_per_hour]")).to_have_count(0)
    row.locator("[data-key=duration_s_lo]").fill("5")
    row.locator("[data-key=duration_s_hi]").fill("8")
    row.locator("[data-key=field_mode]").select_option("direction")
    row.locator("[data-key=direction]").select_option("random_direction")
    for axis in "xyz":
        # 처음 열면 세 값이 같다.
        expect(row.locator(f"[data-key=spread_{axis}]")).to_have_value("1")
    expect(row).to_contain_text("«센서 응답 앞»이면 본체 좌표의 X·Y·Z, «출력에 직접 더함»이면 자력계 출력의 X·Y·Z")
    row.locator("[data-key=magnitude_uT_lo]").fill("10")
    row.locator("[data-key=magnitude_uT_hi]").fill("20")
    row.locator("[data-key=pulse]").select_option("continuous")
    row.locator("[data-key=shape]").select_option("rectangle")

    def sent_row():
        with page.expect_request(lambda request: request.url.endswith("/api/disturbances/preview")) as sent:
            editor.locator("[data-preview]").click()
        return sent.value.post_data_json["config"]["stage3"]["disturbances"]["random"][0]

    # 열린 칸이 하나면 그 값이 임무 전체의 발생률이다(예전 설정과 같은 꼴).
    usual = sent_row()
    assert usual["rate_per_hour"] == 2 and "rate_per_hour_by_attitude" not in usual and "direction_spread" not in usual, usual
    # 지상국 고도각 지향을 켜면 세 칸이 모두 열린다. 열린 세 칸·세 값이 같으면 예전 설정과 같은 꼴로 보낸다.
    station_pointing(True)
    locked(("rate_slew", "rate_station"), False)
    for key in ("rate_slew", "rate_station"):
        row.locator(f"[data-key={key}]").fill("2")
    same = sent_row()
    assert same["rate_per_hour"] == 2 and "rate_per_hour_by_attitude" not in same and "direction_spread" not in same, same
    # 지구 지향도 세 칸이 열리고, 예약 지향과 반작용휠은 지상국 고도각 지향을 켜도 «평소 자세 중» 칸만 열린다.
    for mode, opened in (("earth_pointing", True), ("scheduled_pointing", False), ("reaction_wheels", False), ("sun_pointing", True)):
        pointing_mode(mode)
        locked(("rate_slew", "rate_station"), not opened)
        locked(("rate_sun",), False)
    row.locator("[data-key=spread_y]").fill("-1")
    editor.locator("[data-preview]").click()
    expect(editor.locator("[data-error]")).to_contain_text("방향 퍼짐은 0 이상이어야 합니다.")
    for axis in "xyz":
        row.locator(f"[data-key=spread_{axis}]").fill("0")
    editor.locator("[data-preview]").click()
    expect(editor.locator("[data-error]")).to_contain_text("방향 퍼짐이 모두 0이면 방향을 정할 수 없습니다.")
    for axis, value in zip("xyz", ("1", "0", "3")):
        row.locator(f"[data-key=spread_{axis}]").fill(value)
    row.locator("[data-key=rate_slew]").fill("-1")
    editor.locator("[data-preview]").click()
    expect(editor.locator("[data-error]")).to_contain_text("자세 구간별 시간당 평균 발생 수는 0 이상이어야 합니다.")
    for key in ("rate_sun", "rate_slew", "rate_station"):
        row.locator(f"[data-key={key}]").fill("0")
    editor.locator("[data-preview]").click()
    expect(editor.locator("[data-error]")).to_contain_text("자세 구간별 시간당 평균 발생 수 중 하나 이상은 0보다 커야 합니다.")
    row.locator("[data-key=rate_station]").fill("30")
    split = sent_row()
    assert split["rate_per_hour_by_attitude"] == {"sun": 0, "slew": 0, "station": 30}, split
    assert "rate_per_hour" not in split and split["direction_spread"] == [1, 0, 3], split
    # 생성 전 미리보기는 이 생성기를 빼고 알린다. 직접 지정한 교란은 그대로 보인다.
    area = editor.locator("[data-preview-area]")
    expect(area).to_contain_text("무작위 1행: 자세 구간은 자료를 만들 때 정해져 미리보기에 없습니다.")
    expect(area.locator("table")).to_contain_text("1, 2, 3 µT · 사각형")
    station_pointing(False)
    locked(("rate_slew", "rate_station"))
    editor.locator("[data-preview]").click()
    expect(editor.locator("[data-error]")).to_contain_text("자세 구간별 시간당 평균 발생 수 중 하나 이상은 0보다 커야 합니다.")
    row.locator("[data-key=rate_sun]").fill("4")
    usual = sent_row()
    assert usual["rate_per_hour"] == 4 and "rate_per_hour_by_attitude" not in usual, usual
    row.locator("[data-dist-remove]").click()
    expect(editor.locator("[data-group=random] tr")).to_have_count(0)


def drive(port):
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as engine:
        browser = engine.chromium.launch()
        try:
            page = browser.new_page(locale="ko-KR")
            page.set_default_timeout(15000)
            origin = f"http://localhost:{port}/"
            page.goto(origin + "#workspace")
            # 생성 화면 처음값은 기준 BEE 설정(5,400초, 지상국 지향 켬)이다.
            # 이 시험은 예전 처음값(600초 실행·창, 지상국 지향 끔)에서 교란 설정만 본다.
            page.locator("#tab-orbit").click()
            page.locator("#duration-preset").select_option("600")
            page.locator("#tab-attitude").click()
            page.locator("#station-visibility-enabled").set_checked(False)
            page.locator("#tab-truth").click()
            page.locator("#stage3-window").fill("600")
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
            random_generator(page, editor)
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

            page.goto(origin + "#history/" + SEGMENTED)
            segmented = page.locator("#result-card .dist-result")
            expect(segmented).to_contain_text("자세 구간 (구간별 발생률에 사용) · 평소 자세 중 50 s · 회전 중 30 s · "
                                              "지상국 지향 중 40 s · 구간 5개")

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
            build_segmented_result(layout)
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
