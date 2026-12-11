"""센서 표본 주파수의 생성 요청, 분산 수신 및 입력 화면을 확인한다."""
from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


def drive(port):
    from playwright.sync_api import expect, sync_playwright
    from checks.test_gracefo_jobs_browser import open_collections

    with sync_playwright() as driver, driver.chromium.launch() as browser:
        page = browser.new_page(locale="ko-KR")
        open_collections(page, port)
        page.evaluate("location.hash = '#workspace/truth'")
        gyro, mag = page.locator("#gyro"), page.locator("#mag")
        for field in (gyro, mag):
            expect(field).to_have_value("")
        submitted = []
        def capture(route):
            submitted.append(route.request.post_data_json)
            route.fulfill(status=400, content_type="application/json", body='{"error":"입력 확인"}')
        page.route("**/api/jobs", capture)
        run = page.locator("#run")
        run.click()
        expect(page.locator("#submit-error")).to_contain_text("양의 정수")
        gyro.fill("0.5")
        mag.fill("2")
        run.click()
        expect(page.locator("#submit-error")).to_contain_text("양의 정수")
        gyro.fill("9")
        run.click()
        expect(page.locator("#submit-error")).to_contain_text("정수배")
        assert submitted == []
        gyro.fill("20")
        run.click()
        expect(page.locator("#submit-error")).to_contain_text("입력 확인")
        assert (submitted[0]["truth"]["gyro_rate_hz"], submitted[0]["truth"]["mag_rate_hz"]) == (20, 2)
        page.locator("#batch-mode-link").click()
        page.locator("#tab-truth").click()
        for field in (gyro, mag):
            expect(field).to_have_value("")
        page.route("**/api/batches/preview", capture)
        page.locator("#batch-preview").click()
        expect(page.locator("#batch-notice")).to_contain_text("양의 정수")
        assert len(submitted) == 1
        gyro.fill("8")
        mag.fill("1")
        page.locator("#batch-preview").click()
        expect(page.locator("#batch-notice")).to_contain_text("입력 확인")
        rates = submitted[-1]["base_config"]["truth"]
        assert (rates["gyro_rate_hz"], rates["mag_rate_hz"]) == (8, 1)
        page.evaluate("location.hash = '#workspace/truth'")
        expect(gyro).to_have_value("20")
        expect(mag).to_have_value("2")


class GenerationRateWeb(unittest.TestCase):
    def test_empty_fields_and_both_forms(self):
        from checks.test_gracefo_jobs_browser import run_with_measured_fixture
        result = run_with_measured_fixture(__name__)
        self.assertEqual(result.returncode, 0, result.stderr[-4000:])

    def test_submission_requires_rates_even_without_sensors(self):
        from checks.batch_fixtures import isolated_layout, serve
        from stage2_web.runs import RunStore

        layout = self.enterContext(isolated_layout())
        store = self.enterContext(closing(RunStore(layout.runtime, start=False, layout=layout)))
        api = self.enterContext(serve(store))
        request = {"orbit_source": "elements", "duration_s": 80}
        for rates in ({}, {"gyro_rate_hz": 8}, {"gyro_rate_hz": 8, "mag_rate_hz": 0.5},
                      {"gyro_rate_hz": 9, "mag_rate_hz": 2}):
            doc = dict(request, truth=rates)
            for route, payload in (("/api/jobs", doc), ("/api/batches/preview", {"base_config": doc,
                                               "count": 1, "window_s": 80, "ratios": {"TRAIN": 100, "VALID": 0, "TEST": 0}})):
                with self.subTest(route=route, rates=rates):
                    status, result = api.request("POST", route, payload)
                    self.assertEqual(status, 400, result)
                    self.assertRegex(result["error"], "양의 정수|정수배")

    def test_worker_reads_archived_rates_without_rewriting_configuration(self):
        from checks.batch_fixtures import isolated_layout
        from stage2_web.runs import _worker

        layout = self.enterContext(isolated_layout())
        directory = layout.jobs / ("a" * 32)
        directory.mkdir(parents=True)
        (directory / "request.json").write_bytes(b"{}")
        config = directory / "configuration.json"
        with patch("stage2_web.jobs.run_job", return_value={}) as execute:
            for saved in ({}, {"truth": {"chunk_duration_s": 2}}):
                config.write_bytes(json.dumps(saved).encode())
                original = config.read_bytes()
                _worker(directory)
                rates = execute.call_args.args[1]["truth"]
                self.assertEqual((rates["gyro_rate_hz"], rates["mag_rate_hz"]), (10, 1))
                self.assertEqual(config.read_bytes(), original)
            for partial in ({"gyro_rate_hz": 20}, {"mag_rate_hz": 2}):
                config.write_bytes(json.dumps({"truth": partial}).encode())
                execute.reset_mock()
                with self.assertRaisesRegex(ValueError, "양의 정수"):
                    _worker(directory)
                execute.assert_not_called()

    def test_catalog_and_remote_training_carry_two_frequencies(self):
        import numpy as np
        from checks.batch_fixtures import isolated_layout
        from checks.stage2_artifact_cases import dataset, test_context, json_file
        from stage2_web.cluster import artifacts, catalog, jobs, training_spec
        from stage2_web.cluster.errors import ClusterError

        layout = self.enterContext(isolated_layout())
        ctx = test_context(layout.state)
        key = "a" * 32
        directory = dataset(ctx, key, legacy=True)
        manifest = json.loads((directory / "manifest.json").read_bytes())
        manifest.update(gyro_nominal_hz=20, mag_rate_hz=2)
        json_file(directory / "manifest.json", manifest)
        for row in manifest["records"]:
            if row["split"] in ("TRAIN", "VALID"):
                np.savez(directory / row["field"], time_s=np.arange(1, 161) / 2)
        item = next(row for row in artifacts.scan_item(ctx, "generation", key) if row["kind"] == "dataset")
        item.update(availability="confirmed", scope="generation", revision=1, verified_at=0,
                    last_success_at=0, error=None)
        catalog._item(item)
        summary = item["summary"]
        self.assertEqual((summary["gyro_nominal_hz"], summary["mag_rate_hz"], summary["window_s"]), (20, 2, 80))
        for mag in (0, True, 2.5, 3):
            bad = dict(item, summary=dict(summary, mag_rate_hz=mag))
            with self.subTest(mag=mag), self.assertRaises(ClusterError):
                catalog._item(bad)

        spec = json.loads(Path(__file__).with_name("fixtures").joinpath("stage5_jobs.json").read_bytes())[1]["spec"]
        old = spec["params"]["source"]
        aid = spec["inputs"]["source"]
        source = dict(summary, kind="collection", id="asset:" + aid, test_windows=1,
                      profiles=["common"], train_windows=1, validation_windows=1, fingerprint=old["fingerprint"])
        source.pop("manifest_sha256")
        source.pop("split_sha256")
        source["label"] = "표본 주파수 시험"
        body = dict(kind="train_group", target_node_id=spec["target_node_id"],
                    params=dict(source=dict(kind="collection", asset_id=aid), profile="common", methods=["c3"],
                                start="raw60", pretrain_updates=1, batch=1, threads=1, cache_mib=0,
                                passes=1, validate_every=1))
        alias = dict(origin_node_id=old["origin_node_id"], local_id=old["origin_local_id"])
        with (patch.object(training_spec, "catalog_training_source", return_value=(source, alias)),
              patch.object(training_spec, "_test_windows", return_value="d"*64)):
            frozen = training_spec.snapshot(None, body)
        self.assertEqual((frozen["params"]["source"]["gyro_nominal_hz"], frozen["params"]["source"]["mag_rate_hz"]),
                         (20, 2))
        bad = deepcopy(frozen)
        bad["params"]["source"]["mag_rate_hz"] = 3
        with self.assertRaises(ClusterError):
            jobs.validate_spec(bad)


if __name__ == "__main__":
    drive(int(sys.argv[1]))
