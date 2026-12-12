"""합성 응답을 사용하는 브라우저에서 TEST 진행, 출처와 개봉 이력을 확인한다."""

from pathlib import Path
import subprocess
import sys
import unittest
from urllib.parse import parse_qs, unquote, urlsplit

from checks.browser_env import ROOT, browser_environment, browser_python


class RemoteTestBrowser(unittest.TestCase):
    def test_node_progress_evaluator_history_and_fallback(self):
        process = subprocess.run([str(browser_python()), "-B", "-m", "checks.remote_test_browser_cases"],
                                 cwd=ROOT, env=browser_environment(), capture_output=True,
                                 encoding="utf8", errors="replace", timeout=100)
        self.assertEqual(process.returncode, 0, process.stderr[-2500:])


def drive():
    from playwright.sync_api import expect, sync_playwright

    job_id = "a" * 32
    source = dict(kind="dataset", id="fixture", label="시험 데이터", profiles=["p"], train_windows=2,
                  validation_windows=1, test_windows=7, window_s=70, pretrained=[])
    job = dict(id=job_id, status="running", name="시험 모델", request=dict(mode="raw"),
               cluster={"test_windows": "b" * 64}, test_evaluation=dict(state="running", done=2, total=7))
    event = dict(seq=1, state="running", summary=dict(training=dict(test_done=2, test_total=7)))
    attempt = dict(number=1, state="running", local_id=job_id, node_id="worker", fence=1, lease_until=1)
    remote = dict(job_id=job_id, kind="train_single", status="running", current_attempt=1, attempts=[attempt],
                  spec=dict(params=dict(name="시험 학습", training=dict(mode="raw"))), events=[event])
    arrays = dict(state="remote", node_id="worker")
    run_id = "cluster/" + "7"*32
    summary_asset = "8"*64
    history = [dict(id="c"*32, run_id="시험 모델", opened_at="2026-01-01", evaluated_by={"node_id": "worker"}, arrays=arrays)]
    summary = dict(state="complete", id="c"*32, rms_deg=.12, windows=7, checkpoint_sha256="d"*64)
    responses = {
        "/api/stage9": dict(jobs=[job], sources=[source]), "/api/stage9/source": source,
        "/api/stage9/options": dict(defaults=dict(start=None, gyro_nn="legacy", mag_nn="legacy", seed=11,
            mag_disturbance_loss="include", feature_sources=None, feature_control="none", injection="film", feature_norm="legacy")),
        "/api/stage9/jobs/" + job_id: job,
        "/api/stage9/test-evaluations": dict(models=[], openings=history, profiles=["p"]),
        "/api/cluster/nodes": dict(nodes=[dict(node_id="worker", label="시험실 PC")]),
        "/api/cluster/status": dict(network=True, node_id="owner"), "/api/cluster/session": {},
        "/api/cluster/imports": dict(imports=[dict(asset_id="9"*64, local_id=run_id),
                                             dict(asset_id=summary_asset, local_id=summary["id"])]),
        "/api/cluster/execution": dict(state="open", submissions=[], inbox=[]), "/api/cluster/jobs": dict(jobs=[remote]),
        "/api/cluster/jobs/" + job_id: remote, "/api/cluster/jobs/" + job_id + "/result": dict(job=remote, assets=[]),
    }
    models = {"known": dict(evaluated_by={"node_id": "worker"}, arrays=arrays), "unknown": dict(node_id="unlisted")}
    fallback = dict(node_failed="노드 TEST 실패", node_cancelled="노드 TEST 취소", no_result="노드 TEST 결과 없음",
                    rejected="노드 결과 대조 거부")
    models.update((reason, dict(fallback={"reason": reason})) for reason in fallback)
    for name, fields in models.items():
        responses[f"/api/stage9/runs/{name}/test-evaluation"] = dict(summary, **fields)
    responses[f"/api/stage9/runs/{run_id}/test-evaluation"] = dict(summary, **models["known"])
    responses["/api/stage9/test-evaluations/" + summary["id"]] = dict(
        summary, **models["known"], summary_asset_id=summary_asset)
    responses["/api/cluster/jobs/" + job_id + "/result"]["assets"] = [
        dict(kind="test_evaluation_result", local_id=job_id, test_id=summary["id"], asset_id=summary_asset, available=True)]
    missing = dict(state="failed", error="이 PC에 원본 데이터가 없어 TEST를 계산할 수 없습니다.",
                   fallback=dict(reason="node_failed", detail="시험 오류"), checkpoint_sha256="d"*64)
    responses["/api/stage9/runs/missing/test-evaluation"] = missing
    fetches = []
    offline = "그래프 자료가 있는 노드(시험실 PC)가 꺼져 있습니다"
    pending_id = "5"*32
    rejected = "그래프 자료의 파일 목록 또는 SHA-256이 TEST 요약과 다릅니다."

    def route_request(route):
        path = unquote(urlsplit(route.request.url).path)
        if path == "/":
            route.fulfill(content_type="text/html", body='<meta charset="utf-8"><div id="fw-training"></div>'
                '<div id="cluster-nodes"></div><div id="history"></div><div id="test-form"></div><div id="models"></div>')
        elif path == "/api/cluster/test_arrays":
            body = route.request.post_data_json
            fetches.append(body)
            if body == {"all": True}:
                route.fulfill(json=dict(state="transferring", items=[
                    dict(state="transferring", id=pending_id, arrays=arrays),
                    dict(state="rejected", id="4"*32, arrays=dict(arrays, state="rejected", detail=rejected)),
                    dict(state="unavailable", id="6"*32, arrays=dict(arrays, detail=offline))]))
            elif len(fetches) == 1:
                route.fulfill(json=dict(id=body["id"], state="unavailable", arrays=dict(arrays, detail=offline)))
            elif len(fetches) == 2:
                route.fulfill(json=dict(id=body["id"], state="transferring", arrays=arrays))
            else:
                route.fulfill(json=dict(id=body["id"], state="available", arrays=dict(state="local")))
        elif path in responses:
            route.fulfill(json=responses[path])
        else:
            route.fulfill(status=404, json={})

    with sync_playwright() as driver, driver.chromium.launch() as browser:
        page = browser.new_page(locale="ko-KR")
        page.route("**/*", route_request)
        page.goto("http://ui.invalid/")
        page.evaluate("""() => {
          window.get = id => document.getElementById(id);
          window.esc = text => String(text);
          window.api = async (path, options) => (await fetch(path, options)).json();
          window.ClusterNodes = {initialStatus:Promise.resolve({enabled:false})};
          window.ClusterHelp = {mark:node => node, reading:() => false,
            refreshContents:(node, content) => node.replaceChildren(content)};
        }""")
        for name in ("model-evaluation", "stage9-training", "cluster-placement", "cluster-results", "cluster-jobs",
                     "gracefo-data", "evaluation-noise", "gracefo-test-evaluation"):
            page.add_script_tag(path=ROOT / "stage2_web/static" / (name + ".js"))
        page.evaluate("""() => Stage9Training.mount(get("fw-training"), {getSource:() => ({dataset_id:"fixture"})})""")
        expect(page.locator('#fw-training [data-role="progress"]')).to_contain_text("노드에서 TEST 평가 중 2/7창")
        expect(page.locator("#fw-training").get_by_role("button", name="그래프 자료 모두 가져오기")).to_be_visible()
        page.evaluate("(id) => ClusterJobs.open(id)", job_id)
        expect(page.locator("#cluster-nodes table")).not_to_have_count(0)
        expect(page.locator("#cluster-nodes table").get_by_text("노드에서 TEST 평가 중 2/7창")).to_be_visible()
        attempt.update(state="succeeded", result=dict(run=dict(
            test=dict(state="complete", node_id="worker", windows=7, rms_deg=.12, asset_id=summary_asset),
            result_asset_id="9"*64)))
        remote.update(status="succeeded")
        page.evaluate("(id) => ClusterJobs.open(id)", job_id)
        table = page.locator("#cluster-nodes table").filter(has_text="TEST 평가")
        expect(table.get_by_role("button", name="그래프 자료 가져오기")).to_be_enabled()
        expect(table).to_contain_text("그래프 자료: 노드에 있음 (시험실 PC)")
        page.evaluate("(id) => { location.hash = '#cluster/jobs/'+id+'/result'; return ClusterJobs.open(id); }", job_id)
        expect(page.locator("#cluster-nodes table")).to_contain_text("평가한 PC · 시험실 PC")
        expect(page.locator("#cluster-nodes table").get_by_role("button", name="그래프 자료 가져오기")).to_be_enabled()
        page.evaluate("""(runs) => {
          for (const run of runs) {
            const div = document.createElement("div");
            div.id = run; get("models").append(div);
            ModelEvaluation.actions(div, [{run}]);
          }
        }""", [*models, "missing"])
        expect(page.locator("#known")).to_contain_text("평가한 PC · 시험실 PC")
        expect(page.locator("#known")).to_contain_text("그래프 자료: 노드에 있음 (시험실 PC)")
        expect(page.locator("#missing")).to_contain_text(missing["error"])
        expect(page.locator("#missing")).to_contain_text("노드 TEST 실패 · 시험 오류")
        expect(page.locator("#unknown")).to_contain_text("평가한 PC · unlisted")
        for reason, label in fallback.items():
            result = page.locator("#" + reason)
            expect(result).to_contain_text("평가한 PC · 이 PC")
            expect(result).to_contain_text(label)
            expect(result.get_by_role("button", name="TEST 전체 다시 평가")).to_be_enabled()
        page.evaluate("""([source, records]) => {
          get("history").innerHTML = GracefoData.markup({test_openings:records});
          GracefoTestEvaluation.mount(get("test-form"), [source]);
        }""", [source, history])
        expect(page.locator("#history dd").filter(has_text="시험 모델")).to_contain_text("평가한 PC · 시험실 PC")
        page.locator("#test-form select[name=dataset]").select_option(index=1)
        expect(page.locator("#test-form [data-openings]")).to_contain_text("평가한 PC · 시험실 PC")
        openings = page.locator("#test-form [data-openings]")
        expect(openings).to_contain_text("그래프 자료: 노드에 있음 (시험실 PC)")
        assert not fetches
        openings.get_by_role("button", name="그래프 자료 가져오기").click()
        expect(openings).to_contain_text(offline)
        page.locator("#known").get_by_role("button", name="그래프 자료 가져오기").click()
        expect(openings).to_contain_text("그래프 자료를 가져오는 중")
        expect(openings.get_by_role("button", name="그래프 자료 가져오기")).to_be_disabled()
        for panel in (openings, page.locator("#known"), page.locator("#history"), page.locator("#cluster-nodes table")):
            expect(panel).to_contain_text("그래프 자료: 이 PC")
            expect(panel.get_by_role("button", name="그래프 자료 가져오기")).to_have_count(0)
        assert fetches == [{"id": summary["id"]}] * 3
        check_late_test_import(page, responses)
        bulk = page.locator("#filter-experiments .exp-saved")
        bulk.get_by_role("button", name="그래프 자료 모두 가져오기").click()
        expect(bulk).to_contain_text("그래프 자료를 가져오는 중")
        expect(bulk).to_contain_text(offline)
        expect(bulk).to_contain_text(rejected)
        expect(bulk.get_by_role("button", name="그래프 자료 모두 가져오기")).to_be_enabled()
        assert fetches[3:] == [{"all": True}, {"id": pending_id}]


def check_late_test_import(page, responses):
    from playwright.sync_api import expect

    model_id, test_id = "1"*64, "2"*64
    models = [dict(kind="training_result", asset_id=model_id, bytes=8000,
                   aliases=[dict(origin_node_id="worker", display_name="저장한 모델")])]
    tests, requests = [], []
    imports = [dict(asset_id=model_id, local_id="cluster/" + "3"*32)]
    responses.update({"/api/cluster/status": dict(enabled=True, network=True, session=True, node_id="owner"),
                      "/api/cluster/imports": dict(imports=imports), "/api/experiments": dict(experiments=[]),
                      "/api/collections": dict(collections=[])})

    def catalog(route):
        kind = parse_qs(urlsplit(route.request.url).query)["kind"][0]
        route.fulfill(json=dict(assets={"training_result": models, "test_evaluation_result": tests}[kind]))

    def receive(route):
        requests.append(route.request.post_data_json)
        if len(requests) == 1:
            route.fulfill(json=dict(state="transferring", received_bytes=512, total_bytes=4096))
        else:
            imports.append(dict(asset_id=test_id, local_id="4"*32))
            route.fulfill(json=dict(state="imported", local_id=imports[0]["local_id"]))

    page.route("**/api/cluster/catalog?*", catalog)
    page.route("**/api/cluster/import", receive)
    page.evaluate("""() => { document.body.appendChild(document.createElement("div")).id = "filter-experiments"; }""")
    for name in ("gracefo-pairs", "filter-experiments"):
        page.add_script_tag(path=ROOT / "stage2_web/static" / (name + ".js"))
    page.evaluate("() => FilterExperiments.open('collection', '')")
    panel = page.locator("#exp-imports")
    panel.locator("summary").click()
    row = panel.locator("li").filter(has_text="저장한 모델")
    expect(row.get_by_text("가져옴", exact=True)).to_be_visible()
    expect(row.get_by_role("button")).to_have_count(0)

    tests.append(dict(kind="test_evaluation_result", asset_id=test_id, dependencies={"training_result": model_id}))
    page.locator("#exp-refresh").click()
    panel.locator("summary").click()
    row.get_by_role("button", name="가져오기", exact=True).click()
    expect(panel.locator("#exp-import-note")).to_contain_text("받는 중")
    expect(row.get_by_text("가져옴", exact=True)).to_have_count(1, timeout=10000)
    expect(row.get_by_role("button", include_hidden=True)).to_have_count(0)
    assert requests == [dict(kind="training_result", asset_id=model_id)] * 2


if __name__ == "__main__":
    drive()
