"""Drive the comparison UI against stored one-hour traces and two paired datasets."""
from contextlib import ExitStack, closing
from datetime import datetime, timezone
from io import BytesIO
import os
import subprocess
import sys
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

from checks.browser_env import browser_environment, browser_python
from checks.stage0_runtime import PROJECT, sanitize_diagnostic


def checkpoints(root, profile):
    import torch
    from checks.batch_fixtures import document
    from srcs.filters.split_gain import build_gain
    from srcs.sensors.calibration import build_sensor

    norm = dict(gmean=[0.] * 3, gstd=[1.] * 3, gyro_cap_rad_s=.1, mmean=[0.] * 3, mstd=[1.] * 3,
                affine_C=torch.eye(3, dtype=torch.float64), affine_d=[.1, .2, -.1], fieldscale=30., alpha=1.)
    names = []
    for seed in (11, 13):
        name = "comparison/" + str(seed)
        folder = root / name
        options = dict(feature_sources=["mag_check"], injection="gain_sigmoid", seed=seed)
        cfg = dict(dataset=dict(profile=profile, manifest_sha256="a" * 64, split_sha256="b" * 64),
                   rounds=4, pretrain_updates=2, window_s=3600, selected_step=1, features=True,
                   sensor_nn=True, joint=False, **options)
        document(folder / "config.json", cfg)
        (folder / "validation.jsonl").write_bytes(b'{"round":1,"eligible":true,"mean_rms_deg":1}\n{"round":4,"eligible":true,"mean_rms_deg":2}\n')
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            torch.save(dict(norm=norm, gain=build_gain(norm, True, options=options).state_dict(),
                            sensor=build_sensor(norm).state_dict(), config=cfg, options=options,
                            round=1), folder / "best.pt")
        names.append(name)
    return names


def stored_trace(folder, manifest, config, start, *, needs_torch):
    import numpy as np
    from checks.test_disturbance_identity import PROFILE

    width = manifest["window_s"]
    t = np.arange(1, width + 1, dtype=float)
    with np.load(folder / "truth.npz") as archive:
        truth = archive["q_true_wxyz"][1:]
    with np.load(folder / (PROFILE + ".npz")) as archive:
        gyro, mag = archive["gyro_raw_rad_s"], archive["mag_raw_uT"]
    t_gyro = np.arange(1, len(gyro) + 1) / 10
    error = .1 + np.abs(np.sin(t / 100)) * (2 if config.get("stage9_run") else 1)
    angle = np.radians(error / 2)
    estimate = np.column_stack((np.cos(angle), np.sin(angle), np.zeros((width, 2))))
    out = BytesIO()
    np.savez_compressed(out, time_s=t, q_true_wxyz=truth, q_est_wxyz=estimate, attitude_error_deg=error,
                        gyro_time_s=t_gyro, rate_est_rad_s=gyro - .01, bias_time_s=t,
                        bias_est_rad_s=np.zeros((width, 3)), mag_used_uT=mag + 1.,
                        correction_time_s=t, mag_correction_uT=np.ones_like(mag))
    common = error[t > start]
    rms = float(np.sqrt(np.mean(error**2)))
    metrics = dict(common_samples=len(common), common_rmse_deg=float(np.sqrt(np.mean(common**2))),
                   window_rmse_deg=rms, common_p95_deg=float(np.percentile(common, 95)),
                   common_max_deg=float(common.max()), error_at_60_deg=float(error[59]),
                   final_error_deg=float(error[-1]), native_samples=width, native_rmse_deg=rms)
    return metrics, out.getvalue()


def datasets(layout):
    from checks.batch_fixtures import document, job
    from checks.test_disturbance_identity import PROFILE, fixture

    settings = dict(version=1, init_window="allow", manual=[dict(kind="bias_step", sensor="mag", profile=PROFILE,
                    unit="uT", axis="x", start_s=1200, duration_s=120, magnitude=4.)])
    for identifier, disturbances in (("a" * 32, settings), ("b" * 32, None)):
        job(layout, identifier)
        folder = layout.jobs / identifier / "data"
        manifest = fixture(folder / "stage3", False, "scenario_group", ("gyro", "mag"), disturbances,
                           duration=7200, width=3600)
        document(folder / "manifest.json", dict(attitude=dict(station_visibility=dict(intervals_s=[[900, 1550]]))))
        document(folder.parent / "summary.json", dict(stage3=dict(window_s=3600, profiles=[PROFILE], saved_windows=2,
                                                      disturbances=manifest.get("disturbances"))))


def experiments(stack, layout, service, store):
    from checks.test_disturbance_identity import PROFILE
    from stage2_web.collections import create_collection
    from stage2_web.filter_data import list_datasets

    model_ids = checkpoints(layout.runs, PROFILE)
    stack.enter_context(patch("stage2_web.stage9_checkpoints.RUNS", layout.runs, create=True))
    stack.enter_context(patch("stage2_web.experiments.EvaluationProcess.evaluate", side_effect=stored_trace))
    stack.enter_context(patch("stage2_web.filter_internals.experiment_internals",
                        return_value=dict(time_s=list(range(1, 3601)),
                                          series=dict(gain_factor=[.3, .7] * 1800,
                                                      gyro_correction_deg_s=[[.1, .2, .3]] * 3600))))
    configs = [("raw", "원시 MEKF", dict(initial="direct", gyro_profile=PROFILE, mag_profile=PROFILE)),
               ("adjusted", "MEKF 2", dict(initial="direct", gyro_profile=PROFILE, mag_profile=PROFILE, q0=[0.99, 0.1, 0., 0.]))]
    configs += [(f"model{i}", "학습 조건 " + str(i), dict(stage9_run=name, initial="direct"))
                for i, name in enumerate(model_ids)]
    conditions = [dict(id=cid, label=label, config=params) for cid, label, params in configs]
    runs = []
    store.experiments.start()
    for identifier in ("a" * 32, "b" * 32):
        dataset = next(row["id"] for row in list_datasets(store) if identifier in row["id"])
        col = create_collection(store, dict(name=identifier[0], dataset_ids=[dataset], ratios=dict(TRAIN=0, VALID=0, TEST=100)))
        record = store.experiments.create(dict(name="한 시간 비교 " + identifier[0], workers=1, split="TEST",
                    raw_noise=dict(gyro=dict(mode="dataset"), mag=dict(mode="dataset")),
                    collection_id=col["id"], conditions=conditions, reference_id="raw"))
        result = service.wait("/api/experiments/" + record["id"], timeout=100)
        if result["failed"]:
            raise AssertionError([row["error"] for row in store.experiments.rows(record["id"]) if row["error"]])
        runs.append(record["id"])
    return runs


def drive(port, disturbed, clean):
    from playwright.sync_api import expect, sync_playwright
    from checks.test_filter_internals_browser import observe_start_band

    with sync_playwright() as engine, engine.chromium.launch() as browser:
        page = browser.new_page(viewport={"width": 1500, "height": 1000}, locale="ko-KR")
        page.set_default_timeout(30000)
        expect.set_options(timeout=30000)
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        failed_scripts = []
        def record_script_error(request, reason):
            path = urlsplit(request.url).path
            if path.startswith("/static/") and path.endswith(".js"):
                failed_scripts.append((path.rsplit("/", 1)[-1], reason))
        page.on("requestfailed", lambda request: record_script_error(request, request.failure))
        page.on("response", lambda response: record_script_error(response.request, response.status) if response.status >= 400 else None)
        page.add_init_script("""(() => {
          const send = window.fetch.bind(window);
          const held = new Promise(resolve => { window.releaseGain = resolve; });
          window.gainRequests = 0;
          window.fetch = (input, options) => {
            const url = typeof input === "string" ? input : input.url;
            if (url?.includes("/internals?")) {
              window.gainRequests++;
              return held.then(() => send(input, options));
            }
            return send(input, options);
          };
        })()""")
        page.goto(f"http://localhost:{port}/#experiments/run/{disturbed}")
        main = page.locator("#cv-main")
        assert not failed_scripts, failed_scripts
        expect(main).to_have_attribute("data-ready", "true")
        page.wait_for_function("window.gainRequests === 1")
        expect(page.locator("#cv-gain-status")).to_contain_text("계산")
        expect(page.locator("#cv-main + .cv-end-labels span, #cv-main ~ .cv-end-labels span").first).to_be_visible()
        page.evaluate("window.releaseGain()")
        expect(page.locator("#cv-gain ~ .cv-end-labels span").first).to_be_visible()
        view = page.locator("#cv-view")
        assert len(view.locator("option").all()) == 7
        methods = page.locator('#cv-methods input[type="checkbox"]')
        for choice in methods.all():
            choice.check()
        expect(page.locator("#cv-gain")).to_be_visible()
        expect(page.locator(".cv-end-labels > span").first).to_be_visible()
        labels = page.locator("#cv-main ~ .cv-end-labels > span")
        expect(labels).to_have_count(3)
        positions = labels.evaluate_all("els => els.map(el => el.getBoundingClientRect().top).sort((a,b) => a-b)")
        assert all(b-a >= 16 for a, b in zip(positions, positions[1:])), positions
        expect(page.get_by_role("button", name="보는 값 도움말")).to_be_visible()
        page.locator("[data-cv-range=event]").click()
        assert main.get_attribute("data-range-start") == "1020"
        assert main.get_attribute("data-range-end") == "1739"
        page.locator("[data-cv-range=pass]").click()
        assert main.get_attribute("data-range-start") == "720"
        assert main.get_attribute("data-range-end") == "1730"
        page.locator("[data-cv-range=all]").click()
        main.click(position={"x": 145, "y": 65})
        assert page.evaluate("window.gainRequests") == 1
        event = page.locator("#cv-main")
        assert page.locator("[data-cv-range]").count() == 3
        page.locator("#cv-scale").select_option("log")
        for value in ("rpy", "axisError", "rate", "mag", "bias", "magError"):
            view.select_option(value)
            expect(main).to_have_attribute("data-view", value)
            expect(main).to_have_attribute("data-ready", "true")
            page.locator("#cv-axis").select_option(index=1)
        page.locator("#cv-scale").select_option("linear")
        view.select_option("rpy")
        methods.last.uncheck()
        view.select_option("error")
        expect(methods.last).to_be_checked()
        view.select_option("rpy")
        expect(methods.last).not_to_be_checked()
        page.locator("#cv-axis").select_option(index=2)
        first = main.get_attribute("data-window-key")
        page.locator("#cv-next").click()
        expect(main).not_to_have_attribute("data-window-key", first)
        meta = page.request.get(f"http://localhost:{port}/api/experiments/{disturbed}/comparison").json()
        second = next(w for w in meta["windows"] if w["key"] == main.get_attribute("data-window-key"))
        assert second["start_s"] > 0
        utc = datetime.fromisoformat(second["epoch_utc"].replace("Z", "+00:00")).astimezone(timezone.utc)
        expect(page.locator("#cv-window option:checked")).to_contain_text(utc.strftime("%Y-%m-%dT%H:%M:%S UTC"))
        expect(page.locator("[data-cv-range=event]")).to_be_disabled()
        expect(page.locator("[data-cv-range=pass]")).to_be_disabled()
        page.locator("#cv-prev").click()
        expect(main).to_have_attribute("data-window-key", first)
        page.locator("#cv-pass-only").check()
        expect(page.locator("#cv-window option")).to_have_count(1)
        expect(page.locator("#cv-axis")).to_have_value("2")
        page.locator("#cv-seed").select_option("13")
        expect(page.locator("#cv-seed")).to_have_value("13")
        page.locator("#cv-version").select_option(clean)
        expect(main).to_have_attribute("data-ready", "true")
        expect(page.locator("#cv-version")).to_have_value(clean)
        expect(page.locator("[data-cv-range=event]")).to_be_disabled()
        expect(page.locator("#cv-seed")).to_have_value("13")
        page.locator("#cv-version").select_option(disturbed)
        expect(page.locator("[data-cv-range=event]")).to_be_enabled()
        expect(page.locator("#cv-view")).to_have_value("rpy")
        cutoff = page.locator("#cv-cutoff")
        expect(cutoff).to_have_value("900")
        with page.expect_response(lambda r: "comparison-summary?" in r.url and "1500" in r.url):
            cutoff.fill("1500")
            cutoff.press("Enter")
            cutoff.blur()
        expect(page.locator("#cv-summary table")).to_have_count(2)
        from csv import DictReader
        with page.expect_download() as download:
            page.locator("#cv-download").click()
        with download.value.path().open(encoding="utf-8-sig", newline="") as source:
            csv_rows = list(DictReader(source))
        assert csv_rows and all(row["settled_s"] == "1500" and row["seed"] == "13"
                                and row["pair_id"] == clean for row in csv_rows)
        view.select_option("error")
        for choice in methods.all():
            choice.check()
        page.locator("[data-cv-range=event]").click()
        # Scan the graph at the centre height. Its responsive layout determines the interval's pixels.
        event.scroll_into_view_if_needed()
        box = event.bounding_box()
        for x in range(6, int(box["width"]) - 5, 8):
            page.mouse.move(box["x"] + x, box["y"] + box["height"] / 2)
            if page.locator(".dist-band-tooltip:visible").count():
                break
        expect(page.locator(".dist-band-tooltip:visible")).to_contain_text("µT")
        page.locator("[data-cv-range=all]").click()
        main.click(position={"x": 140, "y": 72})
        assert float(main.get_attribute("data-cursor-time")) > 0
        gain = page.locator("#cv-gain")
        for coordinate in ("data-cursor-time", "data-range-start", "data-range-end"):
            assert gain.get_attribute(coordinate) == main.get_attribute(coordinate)
        # Time a user change through curve retrieval, plotting, label placement and the following paint.
        started = page.evaluate("""() => {
            const plot = ComparisonChart.plot;
            window.paintCosts = [];
            ComparisonChart.plot = (...args) => {
                const start = performance.now();
                const result = plot(...args);
                if (args[0].id === 'cv-main' && args[1].length)
                    paintCosts.push({ms:performance.now()-start, lines:args[1].length});
                return result;
            };
            return performance.now();
        }""")
        view.select_option("rate")
        expect(main).to_have_attribute("data-view", "rate")
        expect(main).to_have_attribute("data-ready", "true")
        finished = page.evaluate("new Promise(ok => requestAnimationFrame(() => requestAnimationFrame(() => ok(performance.now()))))")
        costs = page.evaluate("window.paintCosts")
        assert costs and costs[-1]["lines"] >= methods.count(), costs
        print(f"3600 s, {methods.count()} conditions, {costs[-1]['lines']} curves, "
              f"canvas and labels {costs[-1]['ms']:.1f} ms, request through paint {finished-started:.1f} ms", flush=True)
        # Exercise a singleton family independently of the measured model set.
        def single_seed(route):
            record = route.fetch().json()
            for index, window in enumerate(record["windows"]):
                window.update(common_start_s=90 + index * 50, fallback_all=index == 1)
            for family in record["families"]:
                for member in family["members"]:
                    if member["condition_id"] == "raw":
                        member["seed"] = 11
                    elif member["condition_id"] == "model0":
                        member.update(gain_sigmoid=False, rule_gate=True)
            route.fulfill(json=record)

        page.route("**/api/experiments/*/comparison", single_seed)
        page.route("**/internals?*condition_id=model0*", lambda route: route.fulfill(json={
            "time_s": list(range(1, 3601)), "series": {"gain_factor": [0.] * 241 + [1.] + [0.] * 3358}}))
        page.reload()
        assert not failed_scripts, failed_scripts
        expect(main).to_have_attribute("data-ready", "true")
        expect(page.locator("#cv-window option:checked")).to_contain_text("시작 90초")
        expect(page.locator("#cv-summary")).to_contain_text("교란 없음 · 추적 시작 이후")
        expect(page.locator("#cv-panel")).to_contain_text("각 창에서 가장 늦은 공통 시작")
        observe_start_band(page, "cv-main")
        for kind in ("rpy", "error"):
            main.evaluate("c => delete c.dataset.startBand")
            view.select_option(kind)
            expect(main).to_have_attribute("data-start-band", "시작 전")
        page.locator("#cv-next").click()
        expect(page.locator("#cv-window option:checked")).to_contain_text("시작 140초 · 모든 초로 시작한 창")
        page.locator("#cv-prev").click()
        page.evaluate("""() => {
            const plot = ComparisonChart.plot;
            ComparisonChart.plot = (canvas, lines, ...rest) => {
                if (canvas.id === 'cv-gain' && lines.some(line =>
                    line.values[line.times.indexOf(242)] === 1 && line.values[line.times.indexOf(243)] === 0))
                    window.sawRuleRelease = true;
                return plot(canvas, lines, ...rest);
            };
        }""")
        page.evaluate("window.releaseGain()")
        page.locator("#cv-seed").select_option("13")
        fixed = "원시 MEKF (단일 시드 11)"
        expect(page.locator("#cv-methods label").filter(has_text=fixed)).to_have_count(1)
        expect(page.locator("#cv-main ~ .cv-end-labels span").filter(has_text=fixed)).to_have_count(1)
        expect(page.locator("#cv-summary th").filter(has_text=fixed)).to_have_count(2)
        expect(page.locator("#cv-values td").filter(has_text=fixed)).to_have_count(1)
        # Selecting a result row for the other trained seed opens that model's curve.
        page.evaluate("w => ExperimentCharts.selectWindow(w.dataset_id,w.window_id,['raw','model0'])", meta["windows"][0])
        expect(page.locator("#cv-seed")).to_have_value("11")
        expect(page.locator('#cv-methods input[value="model0"]')).to_be_checked()
        page.wait_for_function("window.sawRuleRelease === true")
        assert not errors, errors


@unittest.skipUnless(os.environ.get("ORBIT_STUDIO_BROWSER_PYTHON"), "브라우저 시험용 Python이 필요합니다.")
class ComparisonBrowser(unittest.TestCase):
    def test_hour_window_controls(self):
        from checks.batch_fixtures import isolated_layout, serve
        from stage2_web.runs import RunStore

        with ExitStack() as stack:
            layout = stack.enter_context(isolated_layout())
            datasets(layout)
            store = stack.enter_context(closing(RunStore(layout.runtime, start=False, layout=layout)))
            service = stack.enter_context(serve(store))
            ids = experiments(stack, layout, service, store)
            result = subprocess.run([browser_python(), "-B", "-m", __name__, str(service.port), *ids],
                                    cwd=PROJECT, env=browser_environment(), capture_output=True, timeout=210,
                                    encoding="utf8", errors="replace")
            if result.returncode:
                self.fail(sanitize_diagnostic(result.stderr)[-2800:])
            print(result.stdout.strip(), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 4:
        drive(*sys.argv[1:])
    else:
        unittest.main()
