"""Exercise grouped history, paged source selection and deletion in Chromium."""
import os
import re
from subprocess import run
import sys
from time import monotonic
import unittest

from checks.browser_env import browser_environment, browser_python
from checks.stage0_runtime import PROJECT


BATCH = "a" * 32
PAUSED = "b" * 32
REMOTE = "c" * 32
FIRST_PAINT_SECONDS = 12


def drive(port):
    from playwright.sync_api import expect, sync_playwright
    from checks.test_batch_scale import run_id

    origin = f"http://localhost:{port}/"
    member = run_id(BATCH, 20)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        try:
            page = browser.new_page(locale="ko-KR")
            page.set_default_timeout(12000)

            def visit(fragment):
                page.goto(origin + fragment)

            def batch_row(container, key=BATCH):
                return page.locator(f'{container} [data-batch="{key}"]')

            started = monotonic()
            visit("#history")
            history = batch_row("#job-list")
            expect(history).to_be_visible(timeout=FIRST_PAINT_SECONDS * 1000)
            elapsed = monotonic() - started
            print(f"실행 기록 첫 그리기 {elapsed:.3f}초", flush=True)
            assert elapsed < FIRST_PAINT_SECONDS
            expect(page.locator("#job-list > *")).to_have_count(53)
            expect(history.locator("[data-expand]")).to_have_attribute("aria-expanded", "false")
            expect(page.locator("#result-card")).to_contain_text("작업을 선택")
            history.locator("[data-expand]").click()
            expect(history.locator(".batch-job-list li")).to_have_count(20)
            history.get_by_role("button", name="다음").click()
            history.locator(f'a[href="#history/{member}"]').click()
            expect(page).to_have_url(origin + "#history/" + member)
            expect(history.locator("li.active")).to_contain_text("21번 시나리오")
            expect(page.locator("#result-card")).to_contain_text("일괄 생성의 실행입니다. 묶음 단위로 지울 수 있습니다.")
            expect(page.locator("#delete-job")).to_have_count(0)
            page.locator("#refresh").click()
            expect(history.locator("li.active")).to_contain_text("21번 시나리오")
            history.locator("[data-expand]").click()
            expect(history.locator(".batch-record")).to_be_hidden()
            with page.expect_response(lambda response: f"?member={member}" in response.url):
                page.reload()
            expect(history.locator("li.active")).to_contain_text("21번 시나리오")
            expect(history.get_by_role("button", name="이전")).to_be_enabled()

            started = monotonic()
            page.locator("#collections-link").click()
            groups = page.locator("[data-source-group]")
            expect(groups).to_have_count(3, timeout=FIRST_PAINT_SECONDS * 1000)
            elapsed = monotonic() - started
            print(f"데이터셋 관리 첫 그리기 {elapsed:.3f}초", flush=True)
            assert elapsed < FIRST_PAINT_SECONDS
            expect(page.locator("#dc-batch-list [data-batch]")).to_have_count(3)
            expect(page.locator("input[data-source]")).to_have_count(50)
            source = page.locator(f'[data-source-group="{BATCH}"]')
            group = source.locator("[data-group]")
            expect(group).not_to_be_checked()
            source.locator("[aria-expanded]").click()
            expect(source.locator("[data-source]")).to_have_count(50)
            source.locator("[data-source]").first.check()
            assert group.evaluate("box => box.indeterminate")
            group.check()
            expect(page.locator("#dc-selected")).to_have_text("300개 선택")
            source.get_by_role("button", name="다음").click()
            expect(source.locator("[data-source]").first).to_have_value(run_id(BATCH, 50))
            expect(source.locator("[data-source]").first).to_be_checked()
            page.locator("#dc-all").check()
            expect(page.locator("#dc-selected")).to_have_text("950개 선택")
            page.locator("#dc-all").uncheck()
            expect(group).not_to_be_checked()
            assert not group.evaluate("box => box.indeterminate")

            visit("#collections/batch/" + BATCH)
            row = batch_row("#dc-batch-list")
            row.get_by_role("button", name="이 묶음으로 새 분할 만들기").click()
            expect(page.locator("#dc-selected")).to_have_text("300개 선택")
            with page.expect_request(lambda request: request.url.endswith("/api/collections/preview")) as event:
                page.locator("#dc-preview-button").click()
            assert set(event.value.post_data_json["dataset_ids"]) == {run_id(BATCH, i) for i in range(300)}
            expect(page.locator("#dc-preview-area")).to_be_visible()
            expect(page.locator("#dc-detail")).to_contain_text("원본: 일괄 생성")
            expect(page.locator("#dc-versions option:checked")).to_contain_text("· 일괄 생성")
            page.locator("#dc-detail a", has_text="원본: 일괄 생성").click()

            paused = batch_row("#dc-batch-list", PAUSED)
            paused.locator("[data-expand]").click()
            paused.get_by_role("button", name="묶음 삭제").click()
            dialog = page.locator("#batch-delete-dialog")
            expect(dialog).to_be_visible()
            expect(dialog).to_contain_text("먼저 생성 중단을 누르세요")
            expect(dialog.locator(f'a[href="#collections/batch/{PAUSED}"]')).to_be_visible()
            expect(dialog.get_by_role("button", name="묶음 삭제")).to_be_hidden()
            page.keyboard.press("Escape")
            expect(dialog).to_be_hidden()
            expect(paused.get_by_role("button", name="묶음 삭제")).to_be_focused()
            remote = batch_row("#dc-batch-list", REMOTE)
            remote.locator("[data-expand]").click()
            expect(remote).to_contain_text("다른 PC가 맡긴 묶음")
            expect(remote.get_by_role("button", name="이 묶음으로 새 분할 만들기")).to_be_visible()
            expect(remote.get_by_role("button", name="묶음 삭제")).to_have_count(0)

            visit("#workspace/batch/" + BATCH)
            manage = page.locator("#batch-manage")
            expect(manage).to_have_attribute("href", "#collections/batch/" + BATCH)
            expect(page.locator("#batch-progress").get_by_role("button", name="묶음 삭제")).to_have_count(0)
            manage.click()
            with page.expect_response(lambda reply: reply.url.endswith(BATCH + "/delete-check")) as checked:
                row.get_by_role("button", name="묶음 삭제").click()
            value = checked.value.json()
            assert checked.value.status == 200 and value["can_delete"], [b["kind"] for b in value.get("blockers", [])]
            expect(dialog).to_contain_text("삭제한 묶음은 복구할 수 없습니다.")
            expect(dialog).to_contain_text("자동 분할")
            endpoint = origin + "api/batches/" + BATCH
            blocker = {"kind": "reading", "id": BATCH, "name": "잠시 후 다시 시도하세요", "link": None}
            checks = []

            def changed_check(route):
                checks.append(route.request.method)
                route.fulfill(json={"can_delete": False, "runs": 300, "bytes": 100, "versions": [],
                                    "shared": 0, "blockers": [blocker]})

            pending = []

            def changed_delete(route):
                assert route.request.method == "DELETE"
                pending.append(route)

            page.route(endpoint, changed_delete)
            page.route(endpoint + "/delete-check", changed_check)
            dialog.get_by_role("button", name="묶음 삭제").click()
            expect(dialog.get_by_role("button", name="삭제 중…")).to_be_disabled()
            page.keyboard.press("Escape")
            expect(dialog).to_be_visible()
            expect(dialog.get_by_role("button", name="취소")).to_be_disabled()
            pending.pop().fulfill(status=409, json={"blockers": [blocker]})
            expect(dialog).to_contain_text("잠시 후 다시 시도하세요")
            expect(dialog.get_by_role("button", name="묶음 삭제")).to_be_hidden()
            assert checks == ["GET"]
            dialog.get_by_role("button", name="닫기").click()
            page.unroute(endpoint)
            page.unroute(endpoint + "/delete-check")

            row.get_by_role("button", name="묶음 삭제").click()
            dialog.get_by_role("button", name="묶음 삭제").click()
            expect(dialog).to_contain_text("삭제를 마치지 못했습니다. 다시 시도하세요.")
            dialog.get_by_role("button", name="취소").click()
            expect(row.locator(".badge")).to_have_text("삭제 중")
            expect(row.get_by_role("button", name="묶음 삭제")).to_be_enabled()
            visit("#history")
            expect(history.locator(".badge")).to_have_text("삭제 중")
            history.get_by_role("button", name="묶음 삭제").click()
            expect(dialog).to_contain_text("삭제를 마치지 못했습니다. 다시 시도하세요.")
            dialog.get_by_role("button", name="묶음 삭제").click()
            expect(dialog).to_be_hidden()
            expect(history).to_have_count(0)
            visit("#collections")
            expect(row).to_have_count(0)
            expect(page.locator("#dc-batch-list [data-batch]")).to_have_count(2)
            expect(page.locator("#dc-selected")).to_have_text("0개 선택")
        finally:
            browser.close()


@unittest.skipUnless(os.environ.get("ORBIT_STUDIO_BROWSER_PYTHON"), "브라우저 시험용 Python이 지정되지 않았습니다.")
class BatchBrowser(unittest.TestCase):
    def test_history_management_and_generation(self):
        from checks.batch_fixtures import batch, isolated_layout, job, run_id, serve
        from stage2_web.collections import create_collection, list_sources
        from stage2_web.runs import RunBusyError, RunStore
        from unittest.mock import patch

        with isolated_layout() as layout:
            batch(layout, BATCH, 300, name="시험 자료", created="2026-12-02T00:00:00Z", ready=True)
            batch(layout, PAUSED, 300, status="paused", ready=True)
            batch(layout, REMOTE, 300, cluster={}, ready=True)
            for index in range(50):
                job(layout, f"{index:032x}", ready=True)
            store = RunStore(layout.runtime, start=False, layout=layout)
            try:
                # The first-paint limits check the screens, not reading 950 new files cold (on
                # Windows also their antivirus scan). The release reads the same files the same way.
                list_sources(store)
                create_collection(store, {"name": "자동 분할", "dataset_ids": [run_id(BATCH, i) for i in range(3)],
                                          "ratios": {"TRAIN": 70, "VALID": 15, "TEST": 15}}, source_batch_id=BATCH)
                rename = store._rename_run
                fail_once = True

                def interrupt_once(*args, **kwargs):
                    nonlocal fail_once
                    if fail_once:
                        fail_once = False
                        raise RunBusyError("실행 파일이 사용 중입니다.")
                    return rename(*args, **kwargs)

                with patch.object(store, "_rename_run", interrupt_once), serve(store) as api:
                    result = run([browser_python(), "-B", "-m", "checks.test_batch_browser", str(api.port)],
                                 cwd=PROJECT, env=browser_environment(), capture_output=True, timeout=180,
                                 text=True, encoding="utf-8", errors="replace")
                    for line in result.stdout.splitlines():
                        if re.fullmatch(r"(실행 기록|데이터셋 관리) 첫 그리기 [\d.]+초", line):
                            print(line)
                    if result.returncode:
                        diagnostic = re.sub(r"https?://[^\s'\"]+|\b(?:\d{1,3}\.){3}\d{1,3}\b|[\w-]{43,}",
                                            "[생략]", result.stderr)
                        # Long accessibility snapshots can otherwise displace the failing action.
                        concise = [line[:300] for line in diagnostic.splitlines()
                                   if line.lstrip().startswith(('File "', 'expect(', 'assert ', 'page.', 'dialog.',
                                                                 'AssertionError', 'TimeoutError', 'Error:',
                                                                 'playwright.', 'Actual value:', 'Call log:',
                                                                 '- waiting for', '  - waiting for'))]
                        self.fail("\n".join(concise[:35]))
            finally:
                store.close()


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1].isdigit():
        drive(int(sys.argv[1]))
    else:
        unittest.main()
