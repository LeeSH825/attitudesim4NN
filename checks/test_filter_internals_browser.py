"""Exercise lazy filter replay, condition overlays and shared cursors in Chromium."""
from contextlib import closing
import os
import subprocess
import sys
import unittest

from checks.browser_env import browser_environment, browser_python
from checks.stage0_runtime import PROJECT, sanitize_diagnostic


def observe_start_band(page, canvas_id):
    """실제로 그린 음영 사각형과 그 안에 찍은 문구를 확인한다."""
    page.evaluate("""id => {
        const canvas = document.getElementById(id), ctx = canvas.getContext("2d");
        const fill = ctx.fillRect.bind(ctx), label = ctx.fillText.bind(ctx);
        let band;
        ctx.fillRect = (x, y, w, h) => { band = {x, y, w, h}; return fill(x, y, w, h); };
        ctx.fillText = (text, x, y, ...rest) => {
            if (text === "시작 전" && band && x >= band.x && x < band.x + band.w &&
                    y >= band.y && y <= band.y + band.h)
                canvas.dataset.startBand = text;
            return label(text, x, y, ...rest);
        };
    }""", canvas_id)


def drive(port, dataset, experiment):
    from playwright.sync_api import expect, sync_playwright

    expect.set_options(timeout=45000)
    with sync_playwright() as engine:
        browser = engine.chromium.launch()
        try:
            page = browser.new_page(locale="ko-KR")
            page.set_default_timeout(45000)
            origin = f"http://localhost:{port}/"
            requests = []
            page.on("request", lambda req: requests.append(req.method) if "/internals" in req.url else None)
            page.goto(origin + "#filter/" + dataset)
            page.locator("#fw-run").click()
            panel = page.locator("#fw-internals")
            expect(panel.locator("summary")).to_be_visible()
            assert requests == []
            panel.locator("summary").click()
            expect(panel.get_by_role("status")).to_contain_text("계산하고")
            expect(panel.locator(".fi-chart canvas")).to_be_visible()
            assert requests == ["POST"]
            expect(panel.locator('option[value="gain_factor"], option[value="mag_check"]')).to_have_count(0)
            page.locator("#fw-chart").select_option("error")
            page.locator("#fw-sample").press("Home")
            page.locator("#fw-sample").press("ArrowRight")
            expect(panel.locator(".fi-chart")).to_have_attribute("data-cursor-time", "2")
            panel.locator(".fi-chart canvas").click(position={"x": 85, "y": 50})
            assert int(page.locator("#fw-sample").input_value()) != 1
            assert float(panel.locator(".fi-chart").get_attribute("data-cursor-time")) == (
                int(page.locator("#fw-sample").input_value()) + 1)
            internal_sample = page.locator("#fw-sample").input_value()
            page.locator("#fw-canvas").click(position={"x": 85, "y": 50})
            assert page.locator("#fw-sample").input_value() == internal_sample

            def trusted_result(route):
                result = route.fetch().json()
                result["settings"].update(initial="trusted60", tracking_start_s=90, fallback_all=True)
                trace = result["series"]
                trace["tracking_time_s"] = [t for t in trace["time_s"] if t > 90]
                for i, t in enumerate(trace["time_s"]):
                    if t <= 90:
                        trace["attitude_error_deg"][i] = None
                        trace["q_est_wxyz"][i] = [None] * 4
                route.fulfill(json=result)

            page.route("**/api/filter/run", trusted_result)
            observe_start_band(page, "fw-canvas")
            page.locator("#fw-run").click()
            expect(page.locator("#fw-window option:checked")).to_contain_text("시작 90초 · 모든 초로 시작한 창")
            for chart in ("error", "rpy", "quaternion"):
                page.locator("#fw-canvas").evaluate("c => delete c.dataset.startBand")
                page.locator("#fw-chart").select_option(chart)
                expect(page.locator("#fw-canvas")).to_have_attribute("data-start-band", "시작 전")
                page.locator("#fw-sample").press("Home")
                expect(page.locator("#fw-values dd").first).to_have_text("—")
            page.goto(origin + "#experiments/run/" + experiment)
            page.locator("#ec-load").click()
            panel = page.locator("#ec-internals")
            expect(panel.locator("summary")).to_be_visible()
            assert requests == ["POST"]
            panel.locator("summary").click()
            expect(panel.get_by_role("status")).to_contain_text("계산하고")
            expect(panel.locator(".fi-chart canvas")).to_be_visible()
            assert panel.locator(".fi-selectors select").count() == 4, panel.locator(".fi-selectors").inner_text()
            panel.get_by_label("비교 조건", exact=True).select_option("1")
            panel.get_by_label("비교할 내부 값", exact=True).select_option("correction_deg")
            expect(panel.locator("h3")).to_contain_text("자세 보정량")
            assert requests == ["POST", "GET", "GET"]
            page.locator("#ec-sample-time").fill("75")
            page.locator("#ec-sample-time").press("Enter")
            page.locator("#ec-sample-time").blur()
            expect(panel.locator(".fi-chart")).to_have_attribute("data-cursor-time", "75")
            panel.locator(".fi-chart canvas").click(position={"x": 115, "y": 75})
            selected = panel.locator(".fi-chart").get_attribute("data-cursor-time")
            assert selected == page.locator("#ec-sample-time").input_value() and selected != "75"
            page.locator("#ec-scale-form").locator("xpath=..").locator("summary").click()
            page.locator("#ec-x-min").fill("70")
            page.locator("#ec-x-max").fill("80")
            page.locator("#ec-scale-form button[type=submit]").click()
            panel.locator(".fi-chart canvas").click(position={"x": 115, "y": 75})
            assert 70 <= float(page.locator("#ec-sample-time").input_value()) <= 80

            # Exercise the optional model channels with a deterministic two-update response.
            page.evaluate("""() => {
                const host = document.createElement("section");
                host.id = "optional-model";
                document.body.append(host);
                const values = {time_s:[1,2], series:{gain_factor:[.4,.8], mag_check:[[0,.1],[.2,0]],
                                mag_variance_uT2:[[4,9,16],[1,1,1]]},
                                hidden_available:true};
                window.hiddenRequests = 0;
                const panel = FilterInternals.mount(host, [{label:"Split", load:async hidden => {
                    if (!hidden) return values;
                    window.hiddenRequests++;
                    return {...values, hidden_time_s:[1,2], hidden:{h1:[[0,.2],[.3,-.1]]}};
                }}], seconds => panel.sync([1,2],seconds));
                panel.sync([1,2],1);
            }""")
            optional = page.locator("#optional-model")
            optional.locator("summary").first.click()
            expect(optional.locator("h3")).to_contain_text("이득 배율 w")
            optional.get_by_label("표시할 내부 값").select_option("mag_check")
            expect(optional.locator("dl")).to_contain_text("방향 차이")
            optional.get_by_label("표시할 내부 값").select_option("mag_std_uT")
            expect(optional.locator("dd").first).to_have_text("2 µT")
            assert page.evaluate("window.hiddenRequests") == 0
            optional.locator(".fi-hidden summary").click()
            expect(optional.get_by_role("img", name="h1", exact=False)).to_be_visible()
            assert page.evaluate("window.hiddenRequests") == 1
        finally:
            browser.close()


@unittest.skipUnless(os.environ.get("ORBIT_STUDIO_BROWSER_PYTHON"), "브라우저 시험용 Python이 필요합니다.")
class FilterInternalsBrowser(unittest.TestCase):
    def test_workbench_and_experiment(self):
        from checks.batch_fixtures import isolated_layout, serve
        from checks.test_disturbance_browser import JOB, build_result
        from stage2_web.collections import create_collection
        from stage2_web.filter_data import list_datasets
        from stage2_web.runs import RunStore

        with isolated_layout() as layout:
            build_result(layout)
            with closing(RunStore(layout.runtime, start=False, layout=layout)) as store, serve(store) as service:
                dataset = next(d["id"] for d in list_datasets(store) if JOB in d["id"])
                collection = create_collection(store, {"name": "내부 값", "dataset_ids": [dataset],
                                               "ratios": {"TRAIN": 0, "VALID": 0, "TEST": 100}})
                conditions = [
                    {"id": key, "label": label, "config": {"gyro_profile": "test", "mag_profile": "test",
                     "initial": "direct", "q0": initial}}
                    for key, label, initial in (("direct", "MEKF · 단위 자세", [1., 0., 0., 0.]), ("second", "MEKF · 다른 시작 자세", [0.99, 0.1, 0., 0.]))
                ]
                experiment = store.experiments.create(dict(name="내부 값", workers=1, split="TEST",
                    raw_noise=dict(gyro=dict(mode="dataset"), mag=dict(mode="dataset")),
                    collection_id=collection["id"], conditions=conditions, reference_id="direct"))
                store.experiments.start()
                completed = service.wait("/api/experiments/" + experiment["id"], timeout=120)
                self.assertEqual(completed["failed"], 0, [r.get("error") for r in store.experiments.rows(experiment["id"])])
                result = subprocess.run([browser_python(), "-B", "-m", __name__, str(service.port), dataset,
                                         experiment["id"]], env=browser_environment(), cwd=PROJECT, timeout=180,
                                        encoding="utf8", errors="replace", capture_output=True)
                if result.returncode:
                    self.fail(sanitize_diagnostic(result.stderr).split("Aria snapshot:")[0][-3000:])


if __name__ == "__main__":
    if len(sys.argv) == 4:
        drive(*sys.argv[1:])
    else:
        unittest.main()
