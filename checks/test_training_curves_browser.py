"""Exercise the training record, group comparison and node result charts in Chromium."""
import os
import subprocess
import sys
import unittest
from urllib.parse import unquote, urlparse

from checks.browser_env import browser_environment, browser_python
from checks.stage0_runtime import PROJECT, sanitize_diagnostic
from checks.stage6_test_paths import check_paths


def drive():
    from playwright.sync_api import expect, sync_playwright

    static = PROJECT / "stage2_web" / "static"
    jobs = [dict(id=name, run_id=f"web_stage9/{name}", status="running", name=name, method=method,
                 request=dict(mode="joint", rounds=8)) for name, method in (("first", "c4"), ("second", "c6"))]
    asset = "a" * 64
    imported_id = "cluster/" + asset[:32]
    source = dict(kind="dataset", id="test", label="시험 창", profiles=["p"], train_windows=8,
                  validation_windows=4, window_s=600, pretrained=[])
    live_count = 1
    backfills = []
    deferred = []
    hold_second = False
    errors = []

    def data(count):
        return dict(source="local", selected_step=1, selected_round=count,
                    pretrain=[dict(step=n, objective=n, lg=n/2, lm=n/3, ld=n/5, gradient_norm=12, clip=10/12)
                              for n in range(1, 4)]
                             + [dict(step=1, validation=0.5)],
                    training=[dict(round=n, loss=n / 2, phases=[dict(phase="gain", branch=n % 2, objective=n,
                            gradient_norm=n, clip=.5), dict(phase="sensor", objective=n/2, ld=n/5,
                            gradient_norm=2*n, clip=1)]) for n in range(1, count+1)],
                    validation=[dict(round=n, mean_rms_deg=n, window_rms_deg=[n/2, n*1.5])
                                for n in range(1, count+1)])

    def node_data():
        return dict(pretrain=[dict(step=1, validation=.3)], training=[dict(round=1, loss=1)],
                    start_gate_pretrain=[dict(cycle=1, train_loss=.7, selection_loss=.8)],
                    mag_gate_pretrain=[dict(cycle=1, train_loss=.5, selection_loss=.6),
                                       dict(cycle=2, train_loss=.4, selection_loss=.45),
                                       dict(cycle=3, train_loss=.3, selection_loss=.45)],
                    validation=[dict(round=1, mean_rms_deg=1)], selected_round=1)

    def serve(route):
        path = unquote(urlparse(route.request.url).path)
        if path == "/":
            return route.fulfill(content_type="text/html", body=
                '<meta charset="utf-8"><div id="fw-training"></div><div id="filter-training-groups"></div>'
                '<div id="node-result"></div>')
        if path == "/api/stage9":
            result = dict(sources=[source], jobs=jobs, imported_runs=[dict(
                id=imported_id, asset_id=asset, name="가져온 실행", selected_validation_windows=19)])
        elif path == "/api/stage9/source":
            result = source
        elif path == "/api/stage9/options":
            result = dict(defaults={})
        elif path.startswith("/api/stage9/jobs/"):
            result = next(j for j in jobs if j["id"] == path.split("/")[-1])
        elif path == "/api/stage9/groups":
            result = dict(groups=[], methods=[dict(id="c4", label="센서 고정"), dict(id="c6", label="연계 학습")])
        elif path == "/api/stage9/groups/g":
            result = dict(id="g", name="비교", methods=["c4","c6"], source=source, profile="p", jobs=jobs)
        elif path.endswith("/test-evaluation"):
            result = dict(state="complete", windows=3, rms_deg=.0123, checkpoint_sha256=asset)
        elif path == f"/api/stage9/runs/{imported_id}/curve":
            result = dict(node_data() if backfills else {}, source="imported", curve_available=bool(backfills))
        elif path.endswith("/curve") and path.startswith("/api/stage9/runs/web_stage9/"):
            if hold_second and path.endswith("/second/curve"):
                deferred.append(route)
                return
            result = data(live_count)
        elif path == "/api/cluster/jobs/node/result":
            result = dict(job=dict(job_id="node", status="done", kind="train_single"),
                          assets=[dict(kind="training_curve", local_id="first", asset_id=asset, available=True, parts=["curve"])])
        elif path == "/api/cluster/jobs/node/result/curve":
            result = node_data()
        elif path == "/api/cluster/session":
            result = dict(csrf="fixture")
        elif path == "/api/cluster/import":
            backfills.append((route.request.post_data_json, route.request.headers.get("x-orbit-csrf")))
            result = dict(kind="training_result", state="imported", curve_available=True)
        else:
            return route.fulfill(status=404, json=dict(error="예상하지 않은 경로"))
        return route.fulfill(json=result)

    with sync_playwright() as engine:
        browser = engine.chromium.launch()
        try:
            page = browser.new_page(locale="ko-KR")
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.route("**/*", serve)
            page.goto("http://localhost/")
            page.evaluate("""() => {
              window.api = async (path, opts) => {
                const r = await fetch(path, opts); if (!r.ok) throw Error(path); return r.json();
              };
              window.esc = String;
              window.get = id => document.getElementById(id);
              window.ClusterPlacement = {mount:()=>({}), sources:(p, rows)=>rows, cpuCount:(p, local)=>local};
              window.ClusterHelp = {mark:n=>n, reading:()=>false, refreshContents:(n,c)=>n.replaceChildren(c)};
            }""")
            for css in ("visuals", "training-curves"):
                page.add_style_tag(path=static / f"{css}.css")
            for script in ("visuals", "model-evaluation", "training-curves", "stage9-training", "filter-training-groups", "cluster-results"):
                page.add_script_tag(path=static / f"{script}.js")
            page.evaluate("""() => {
                const original = drawTrace;
                window.drawTrace = (canvas, data, lines, clock) => {
                  canvas.dataset.range = JSON.stringify(clock.xRange);
                  canvas.dataset.selected = String(clock.selectedX);
                  canvas.dataset.cursor = String(clock.cursorTime);
                  canvas.dataset.fill = String(lines.some(l => l.fillTo));
                  return original(canvas, data, lines, clock);
                };
                Stage9Training.mount(get("fw-training"), {});
            }""")
            form = page.locator("#fw-training")
            charts = form.locator(".curve-panel")
            expect(charts).to_have_count(2)
            expect(charts.locator("h4")).to_have_text(["사전학습", "Split 학습"])
            expect(charts.nth(1)).to_contain_text("선택 라운드 1")
            for label in ("센서 기울기 크기", "센서 기울기 잘림", "자기장 방향 손실 (rad²)"):
                expect(charts.first).to_contain_text(label)
            live_count = 6
            expect(charts.nth(1)).to_contain_text("선택 라운드 6", timeout=10000)
            for label in ("가지 0", "가지 1", "이득 기울기 잘림", "센서 목적함수"):
                expect(charts.nth(1)).to_contain_text(label)
            form.get_by_label("로그 축", exact=False).check()
            form.get_by_label("이동평균", exact=False).check()
            plot = charts.nth(1).locator("canvas")
            plot.scroll_into_view_if_needed()
            rect = plot.bounding_box()
            x, y = rect["x"] + rect["width"] * .3, rect["y"] + 35
            page.mouse.move(x, y)
            page.mouse.down()
            page.mouse.move(x + rect["width"] * .4, y)
            page.mouse.up()
            view = plot.get_attribute("data-range")
            assert view != "[1,6]"
            assert plot.get_attribute("data-cursor") != "undefined"
            form.get_by_role("button", name="전체 범위").click()
            expect(plot).to_have_attribute("data-range", "[1,6]")

            jobs[0]["status"] = "done"
            live_count = 7
            expect(form.locator('[data-role="progress"]')).to_contain_text("완료", timeout=10000)
            expect(charts.nth(1)).to_contain_text("선택 라운드 7")
            expect(form.locator('[data-role="evaluation-actions"]')).to_contain_text("TEST 전체 3창 · 자세 오차 RMS 0.0123°")
            hold_second = True
            with page.expect_request(lambda req: unquote(req.url).endswith("/web_stage9/second/curve")):
                form.locator("[name=job]").select_option("second")
            form.locator("[name=job]").select_option(imported_id)
            expect(form.locator('[data-role="progress"]')).to_have_text("노드에서 가져온 학습 실행 · 모델 선택 VALID 19창 · 실행 설정 · 기록 없음")
            expect(form.get_by_role("button", name="곡선만 가져오기")).to_be_visible()
            assert len(deferred) == 1
            with page.expect_event("requestfinished", predicate=lambda req: unquote(req.url).endswith("/web_stage9/second/curve")):
                deferred[0].fulfill(json=data(2))
            hold_second = False
            expect(form.locator(".curve-note")).to_contain_text("가져오지 않았습니다")
            form.get_by_role("button", name="곡선만 가져오기").click()
            expect(form.locator(".curve-note")).to_contain_text("노드에서 가져온 실행에는 없음")
            start_gate = charts.filter(has_text="시작용 배율")
            expect(start_gate.locator(".curve-legend span")).to_have_text(["TRAIN 손실"])
            gate = charts.filter(has_text="자력계 배율 사전학습")
            expect(gate.locator(".curve-legend span")).to_have_text(["TRAIN 손실"])
            expect(gate.locator("canvas")).to_have_attribute("data-range", "[1,3]")
            assert backfills == [(dict(kind="training_result", asset_id=asset, curve_only=True), "fixture")]

            page.evaluate("() => FilterTrainingGroups.open('group', 'g')")
            page.locator("#ft-curves summary").click()
            legends = page.locator("#ft-overlay .curve-legend span")
            expect(legends).to_have_text(["센서 고정", "연계 학습"])
            assert len(set(legends.locator("i").evaluate_all("ns => ns.map(n=>getComputedStyle(n).color)"))) == 2
            page.locator("#ft-curve-run").select_option(jobs[1]["run_id"])
            expect(page.locator("#ft-curve-detail .curve-panel")).to_have_count(2)

            page.evaluate("() => ClusterResults.open(get('node-result'), 'node', new AbortController().signal)")
            page.locator("#node-result").get_by_role("button", name="학습 곡선").click()
            expect(page.locator("#node-result .curve-panel")).to_have_count(4)
            expect(page.locator("#node-result .curve-note")).to_contain_text("노드에서 가져온 실행에는 없음")
            assert not errors, errors
        finally:
            browser.close()


@unittest.skipUnless(os.environ.get("ORBIT_STUDIO_BROWSER_PYTHON"), "브라우저 시험용 Python이 필요합니다.")
class TrainingCurvesBrowser(unittest.TestCase):
    def test_run_group_and_node_charts(self):
        check_paths()
        result = subprocess.run([browser_python(), "-B", "-m", "checks.test_training_curves_browser", "drive"],
                                env=browser_environment(), cwd=PROJECT, timeout=90, capture_output=True,
                                encoding="utf-8", errors="replace")
        if result.returncode:
            self.fail(sanitize_diagnostic(result.stderr)[-3500:])


if __name__ == "__main__":
    if sys.argv[1:] == ["drive"]:
        drive()
    else:
        unittest.main()
