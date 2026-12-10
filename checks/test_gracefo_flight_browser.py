"""생성 방식 전환, 빈 입력, 원자료 확인과 저장된 준비 다시 열기를 검증한다."""
from contextlib import closing
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import unittest
from unittest.mock import patch

from checks.browser_env import browser_environment, browser_python


def drive(port, archives, interpreter, sha):
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as engine, engine.chromium.launch() as browser:
        page = browser.new_page(locale="ko-KR")
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(f"http://127.0.0.1:{port}/#workspace")
        modes = page.get_by_role("navigation", name="데이터 생성 방식")
        expect(modes.get_by_role("link")).to_have_text(["단일 생성", "일괄 생성", "비행 데이터 사용"])
        modes.get_by_role("link", name="비행 데이터 사용").click()
        flight = page.locator("#flight-generation")
        expect(flight.get_by_role("heading", name="GRACE-FO 비행 데이터 사용")).to_be_visible()
        expect(page.locator("#single-generation")).to_be_hidden()
        expect(page.locator("#batch-generation")).to_be_hidden()
        expect(flight.locator('input[type="radio"]:checked')).to_have_count(0)
        for entry in flight.locator("input:not([type=radio]), select").all():
            expect(entry).to_have_value("")
        expect(flight.get_by_text("지난번 값: 5,400 s", exact=True)).to_be_visible()
        expect(flight.get_by_text("지난번 값: 0.0016 °/√h", exact=True)).to_be_visible()
        verify = flight.get_by_role("button", name="확인", exact=True)
        for stage in flight.locator("button[data-stage]").all():
            expect(stage).to_be_disabled()
        flight.get_by_label("준비 이름").fill("시험 준비")
        flight.get_by_role("button", name="새 준비 만들기").click()
        expect(flight.locator("#flight-current")).to_have_text("현재 준비 · 시험 준비")
        flight.get_by_label("L1B 압축 파일 폴더", exact=True).fill(archives)
        expect(verify).to_be_disabled()
        flight.get_by_label("원자료 처리 Python", exact=True).fill(interpreter)
        verify.click()
        expect(flight.locator("#flight-status-verify")).to_have_text("완료", timeout=30000)
        result = flight.locator("#flight-result-verify")
        expect(result).to_contain_text(sha)
        expect(result).to_contain_text("목록 없음")
        expect(result).to_contain_text("지난번 데이터셋을 만든 패키지 버전과 달라")
        expect(flight.get_by_label("2019-01-01 분할")).to_have_value("")
        expect(flight.get_by_role("button", name="추출", exact=True)).to_be_enabled()
        page.reload()
        expect(flight.locator("#flight-status-verify")).to_have_text("완료")
        expect(flight.get_by_label("L1B 압축 파일 폴더", exact=True)).to_have_value(archives)
        assert not errors, errors


class GracefoFlightBrowser(unittest.TestCase):
    def test_create_and_verify(self):
        from checks.batch_fixtures import isolated_layout, serve
        from checks.stage6_test_paths import check_paths
        from stage2_web.runs import RunStore

        check_paths()
        with isolated_layout() as layout:
            archives = layout.state.parent / "archives"
            archives.mkdir()
            path = archives / "gracefo_1B_2019-01-01_RL04.ascii.noLRI.tgz"
            with tarfile.open(path, "w:gz") as tar:
                data = b"sample\n"
                member = tarfile.TarInfo("checksum")
                member.size = len(data)
                tar.addfile(member, io.BytesIO(data))
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            packages = ("chaosmagpy", "astropy", "astropy-iers-data", "pyerfa", "scipy", "pandas", "numpy")
            versions = json.dumps(dict.fromkeys(packages, "0.0"))
            with patch("stage2_web.gracefo_flight_data.VERSION_PROBE", f"print({versions!r})"), \
                    closing(RunStore(layout.runtime, layout=layout)) as store, serve(store) as service:
                result = subprocess.run(
                    [str(browser_python()), "-B", "-m", __name__, str(service.port), str(archives), sys.executable, sha],
                    env=browser_environment(), cwd=layout.state.parent, capture_output=True,
                    encoding="utf8", errors="replace", timeout=120,
                )
                self.assertEqual(result.returncode, 0, result.stderr[-5000:])


if __name__ == "__main__":
    drive(*sys.argv[1:])
