"""작은 고정 자료에서 체크포인트 선택, TEST 자동 평가와 화면의 기록을 확인한다."""

from contextlib import closing
import json
import subprocess
import sys
from time import monotonic, sleep
import unittest
from urllib.parse import quote

from checks.browser_env import browser_environment, browser_python


def drive(port, job_id, dataset):
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as driver, driver.chromium.launch() as browser:
        page = browser.new_page(locale="ko-KR")
        page.goto(f"http://localhost:{port}/#filter/{dataset}")
        training = page.locator("#fw-training")
        page.locator("#fw-tab-training").click()
        training.locator('[name="job"]').select_option(job_id, timeout=30000)
        expect(training.locator('[data-role="evaluation-actions"]')).to_contain_text("TEST 전체 1창", timeout=30000)
        expect(training.locator('[data-role="progress"]')).to_contain_text("모델 선택 VALID 2창")
        expect(training).not_to_contain_text("VALID RMS")
        expect(training.locator('[name=mode] option[value=joint]')).to_have_count(0)
        page.goto(f"http://localhost:{port}/#collections")
        panel = page.locator("#dc-test-evaluation")
        expect(panel).to_be_visible()
        panel.get_by_label("TEST 자료").select_option(index=1)
        expect(panel).to_contain_text("이 묶음의 TEST는 이미 열렸습니다")
        expect(panel.get_by_role("checkbox", name="TEST 창을 엽니다")).to_have_count(0)
        panel.locator('select[name="model"]').select_option("raw_mekf")
        expect(panel.get_by_role("button", name="TEST 평가 실행")).to_be_disabled()
        page.goto(f"http://localhost:{port}/#filters")
        choices = page.locator("#ft-methods")
        expect(choices.locator("input")).to_have_count(3)
        assert set(choices.locator("input").evaluate_all("(items) => items.map(item => item.value)")) == {"c2","c3","c4"}


class GracefoTestBrowser(unittest.TestCase):
    def test_selected_model_is_evaluated_on_test(self):
        from checks.batch_fixtures import isolated_layout, serve
        from checks.gracefo_function_runs import STATE, SCALES
        from checks.test_gracefo_test_evaluation import fixture, PROFILE
        from stage2_web.runs import RunStore

        with isolated_layout() as layout:
            dataset = fixture(layout)
            payload = dict(name="최종 평가 확인", source_kind="dataset", source_id=dataset, profile=PROFILE,
                           mode="raw", features=False, start="nominal", initial_state=STATE, **SCALES,
                           batch=1, passes=1, rounds=1, validate_every=1, cache_mib=0, threads=1)
            with closing(RunStore(layout.runtime, layout=layout)) as store, serve(store) as service:
                code, job = service.request("POST", "/api/stage9/jobs", payload)
                self.assertIn(code, (200, 201, 202), job)
                deadline = monotonic() + 150
                while monotonic() < deadline:
                    _, row = service.request("GET", "/api/stage9/jobs/" + job["id"])
                    self.assertNotIn(row["status"], ("cancelled", "failed"), row.get("error"))
                    state = row.get("test_evaluation", {}).get("state")
                    self.assertNotEqual(state, "failed", row.get("test_evaluation"))
                    if state == "complete":
                        break
                    sleep(.25)
                else:
                    self.fail(f"최종 평가 완료 기록이 없습니다. {row}")
                self.check_completed_run(layout, service, row, dataset)

    def check_completed_run(self, layout, service, row, dataset):
        result_dir = layout.runs / row["run_id"]
        record = json.loads((result_dir / "config.json").read_bytes())["run_settings"]
        self.assertEqual((record["validation_windows"], record["test_windows"]), (2, 1))
        self.assertEqual(record["mag_nn"], "none")
        valid = [json.loads(line) for line in (result_dir / "validation.jsonl").read_bytes().splitlines()]
        self.assertEqual(valid[-1]["ids"], [2, 3])
        code, result = service.request("GET", "/api/stage9/runs/" + quote(row["run_id"], safe="") + "/test-evaluation")
        self.assertEqual(code, 200, result)
        self.assertEqual((result["split"], result["windows"]), ("TEST", 1))
        self.assertTrue((layout.runtime / result["result_path"]).is_file() or
                        (layout.runtime / "test-evaluations" / result["id"] / "result.json").is_file())
        completed = subprocess.run([str(browser_python()), "-B", "-m", __name__, str(service.port),
                                    row["id"], dataset], env=browser_environment(),
                                   capture_output=True, encoding="utf-8", errors="replace", timeout=100)
        self.assertEqual(completed.returncode, 0, completed.stderr[-4500:])


if __name__ == "__main__":
    drive(int(sys.argv[1]), sys.argv[2], sys.argv[3])
