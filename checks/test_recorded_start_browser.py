"""실제 필터·학습 화면에서 기록 자세 선택과 초기 상태 요청을 확인한다."""

from contextlib import closing
import json
import subprocess
import sys
import unittest
from urllib.parse import parse_qs, urlsplit

from checks.browser_env import browser_environment, browser_python


V1 = "a" * 32
V2 = "b" * 32
PENDING = "c" * 32
STATE = dict(attitude_std_deg=[0.12, 0.23, 0.34], bias_rad_s=[0.001, -0.002, 0.003],
             bias_std_rad_s=0.00004, qb_rad2_s3=0.000000005)


def fill_state(box):
    for key, value in STATE.items():
        inputs = box.locator(f'[data-initial-key="{key}"]')
        for axis, number in enumerate(value if isinstance(value, list) else [value]):
            inputs.nth(axis).fill(str(number))


def check_empty(box, submit):
    from playwright.sync_api import expect

    expect(box).to_be_visible()
    assert box.locator("input").evaluate_all("fields => fields.every(f => f.value === '')")
    expect(submit).to_be_disabled()
    expect(box.locator("[data-initial-error]")).to_contain_text("모두 입력")
    expect(box.locator("[data-gracefo-hint]").first).to_be_visible()
    expect(box.locator("[data-gracefo-hint]").first).to_contain_text("GF1 추천: 축별 0.0651 / 0.0268 / 0.0094")


def group_form(page, origin):
    from playwright.sync_api import expect

    page.goto(f"{origin}/#filters/dataset/{V1}")
    choices = page.locator("#ft-start-options")
    nominal = choices.locator('[value="nominal"]')
    reference = choices.locator('[value="reference_first"]')
    expect(nominal).to_be_visible()
    expect(reference).to_be_visible()
    expect(nominal).to_be_disabled()
    expect(reference).to_be_disabled()
    expect(page.locator("#ft-start-note")).to_contain_text("공칭 자세가 없어")
    box = page.locator("#ft-form [data-initial-fields]")
    expect(box.locator("[data-gracefo-hint]").first).to_be_hidden()
    scales = page.locator("#ft-form [data-scales]")
    assert scales.locator("input").evaluate_all("a => a.map(f => f.valueAsNumber)") == [1, 2, 5, 2]
    expect(scales.locator("[data-scale-hint]").first).to_be_hidden()
    page.locator("#ft-source").select_option("dataset:" + PENDING)
    expect(nominal).to_be_enabled()
    nominal.check()
    check_empty(box, page.locator("#ft-start"))
    fill_state(box)
    expect(page.locator("#ft-source-note")).to_contain_text("필터 잡음")
    expect(page.locator("#ft-start")).to_be_disabled()
    page.locator("#ft-source").select_option("dataset:" + V2)
    expect(reference).to_be_enabled()
    page.locator("#ft-none").click()
    page.locator('#ft-methods [value="c3"]').check()
    nominal.uncheck()
    reference.check()
    submit = page.locator("#ft-start")
    check_empty(box, submit)
    expect(box.locator("[data-state-usage]")).to_contain_text("이 모델에는 쓰이지 않음")
    expect(box.locator("[data-reference-start]")).to_contain_text("참고 행")
    fill_state(box)
    expect(submit).to_be_disabled()
    expect(scales.locator("[data-scale-hint]").first).to_be_visible()
    expect(scales.locator("[data-scale-hint]").last).to_contain_text("0.2°")
    assert scales.locator("input").evaluate_all("a => a.every(f => f.value === '')")
    for index, value in enumerate([.0002, .0003, .0004, .2]):
        scales.locator("input").nth(index).fill(str(value))
    expect(submit).to_be_enabled()
    with page.expect_response(lambda r: urlsplit(r.url).path == "/api/stage9/groups/expand") as got:
        submit.click()
    response = got.value
    assert response.ok, response.text()
    payload = response.request.post_data_json
    assert payload["gyro_cnn_scale_deg_s"] == [.0002, .0003, .0004] and payload["attitude_scale_deg"] == .2
    assert payload["start"] == "reference_first" and payload["initial_state"] == STATE
    dialog = page.get_by_role("dialog", name="학습 요청 확인")
    expect(dialog).to_contain_text("Qb")
    with page.expect_response(lambda r: urlsplit(r.url).path == "/api/stage9/groups"
                              and r.request.method == "POST") as posted:
        dialog.get_by_role("button", name="학습 시작").click()
    assert posted.value.ok, posted.value.text()
    assert posted.value.request.post_data_json["initial_state"] == STATE


def single_training_form(page, origin):
    from playwright.sync_api import expect

    page.goto(f"{origin}/#filter/{V1}")
    page.locator("#fw-tab-training").click()
    form = page.locator("#fw-training form")
    source = form.locator('[name="source"]')
    source.select_option("dataset:" + V1)
    scales = form.locator("[data-scales]")
    expect(scales.locator("input").first).to_have_value("1")
    source.select_option("dataset:" + V2)
    expect(scales.locator("[data-scale-hint]").first).to_be_visible()
    expect(scales.locator("input").first).to_have_value("")
    form.locator('[name="mode"]').select_option("sensor")
    form.locator('[name="start"]').select_option("raw60")
    submit = form.locator('[type="submit"]')
    expect(submit).to_be_disabled()
    expect(scales.locator("[data-gain-unused]")).to_be_visible()
    for index, value in enumerate([.0002, .0003, .0004, .2]):
        scales.locator("input").nth(index).fill(str(value))
    form.locator('[name="gyro_dt_input"]').check()
    expect(submit).to_be_enabled()
    submit.click()
    dialog = page.get_by_role("dialog", name="학습 요청 확인")
    with page.expect_response(lambda r: urlsplit(r.url).path == "/api/stage9/jobs"
                              and r.request.method == "POST") as got:
        dialog.get_by_role("button", name="학습 시작").click()
    response = got.value
    assert response.ok, response.text()
    payload = response.request.post_data_json
    assert payload["gyro_cnn_scale_deg_s"] == [.0002, .0003, .0004] and payload["attitude_scale_deg"] == .2
    assert payload["gyro_dt_input"] == "normalized"


def workbench_form(page, origin):
    from playwright.sync_api import expect

    page.goto(f"{origin}/#filter/{V1}")
    page.locator("#fw-tab-filter").click()
    select = page.locator("#fw-initial")
    expect(select.locator('[value="nominal"]')).to_be_disabled()
    expect(select.locator('[value="reference_first"]')).to_be_disabled()
    expect(page.locator("#fw-initial-note")).to_contain_text("공칭 자세가 없어")
    page.goto(f"{origin}/#filter/{V2}")
    page.locator("#fw-tab-filter").click()
    expect(select.locator('[value="reference_first"]')).to_be_enabled()
    select.select_option("nominal")
    box = page.locator("#fw-recorded-state [data-initial-fields]")
    submit = page.locator("#fw-run")
    check_empty(box, submit)
    expect(box.locator("[data-state-usage]")).to_be_hidden()
    with page.expect_response(lambda r: urlsplit(r.url).path == "/api/filter/settings"
                              and "initial_state=" in r.url) as got:
        fill_state(box)
    settings = got.value
    assert settings.ok, settings.text()
    assert json.loads(parse_qs(urlsplit(settings.url).query)["initial_state"][0]) == STATE
    expect(submit).to_be_enabled()
    with page.expect_response(lambda r: urlsplit(r.url).path == "/api/filter/run") as got:
        submit.click()
    response = got.value
    assert response.ok, response.text()
    payload = response.request.post_data_json
    assert payload["initial"] == "nominal" and payload["initial_state"] == STATE
    select.select_option("direct")
    expect(box).to_be_hidden()
    expect(submit).to_be_enabled()
    with page.expect_request(lambda r: urlsplit(r.url).path == "/api/filter/run") as direct:
        submit.click()
    assert "initial_state" not in direct.value.post_data_json


def drive(port):
    from playwright.sync_api import sync_playwright

    origin = f"http://localhost:{port}"
    with sync_playwright() as driver, driver.chromium.launch() as browser:
        for test in (group_form, single_training_form, workbench_form):
            page = browser.new_page(locale="ko-KR")
            page.set_default_timeout(12000)
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            test(page, origin)
            assert not errors, errors
            page.close()


class RecordedStartBrowser(unittest.TestCase):
    def test_training_and_filter_requests(self):
        import torch
        from checks.batch_fixtures import isolated_layout, job, serve
        from checks.compare_options_fixture import _dataset
        from checks.stage6_test_paths import check_paths
        from checks.test_gracefo_import import fixed_extract, TEST_FILTER_NOISE
        from srcs.datasets.gracefo_import import _source_records, _write_bundle
        from stage2_web.runs import RunStore

        check_paths()
        python = browser_python()
        torch.set_num_threads(1)
        with isolated_layout() as layout:
            for identifier in (V1, V2, PENDING):
                job(layout, identifier)
            _dataset(layout.jobs / V1 / "data/stage3", 70, ["TRAIN", "VAL"], rotating=True)
            source = layout.runtime.parent / "recorded"
            fixed_extract(source, splits=("TRAIN", "VAL", "TEST"))
            for identifier, noise in ((V2, TEST_FILTER_NOISE), (PENDING, None)):
                _write_bundle(_source_records(source, "GF1"), layout.jobs / identifier / "data/stage3", "GF1", noise)
            with closing(RunStore(layout.runtime, start=False, layout=layout)) as store, serve(store) as service:
                result = subprocess.run([str(python), "-B", "-m", __name__, str(service.port)],
                                        cwd=layout.runtime.parent, env=browser_environment(), capture_output=True,
                                        encoding="utf8", errors="replace", timeout=100)
                self.assertEqual(result.returncode, 0, result.stderr[-4000:])


if __name__ == "__main__":
    drive(int(sys.argv[1]))
