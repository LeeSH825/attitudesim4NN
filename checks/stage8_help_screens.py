"""Capture real help states. Start with the app Python and drive Chromium in its own venv."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import re
from shutil import copyfile, rmtree
import subprocess
import sys
import traceback
from uuid import uuid4

from checks.browser_env import browser_environment, browser_python
from checks.stage0_runtime import PROJECT, safe_state


class HelpFailure(AssertionError):
    """Contains only a public field name, never browser diagnostics or an operator URL."""


def drive(config):
    env = browser_environment()
    result = subprocess.run([str(browser_python()), "-B", "-m", "checks.stage8_help_screens", "--driver"],
                            input=json.dumps(config), cwd=env["TEMP"], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, encoding="utf-8", timeout=260)
    try:
        record = json.loads(result.stdout)
    except ValueError:
        raise HelpFailure("브라우저 응답을 읽을 수 없습니다.") from None
    if result.returncode or record.get("error"):
        raise HelpFailure(record.get("error") or "브라우저 확인 실패")
    return record


def base(node):
    return f"http://127.0.0.1:{node.port}"


def publish(staged, destination):
    files = list(staged.glob("*.png"))
    previous = staged / "previous"
    previous.mkdir()
    for file in files:
        target = destination / file.name
        if target.resolve() != target:
            raise ValueError("스크린샷 저장 위치의 연결 경로를 확인하세요.")
        if target.exists():
            copyfile(target, previous / file.name)
    try:
        for file in files:
            file.replace(destination / file.name)
    except BaseException:
        # A missing staged file was already renamed, including an interrupt immediately after replace().
        for file in files:
            if not file.exists():
                target = destination / file.name
                backup = previous / file.name
                if backup.exists():
                    backup.replace(target)
                else:
                    target.unlink()
        raise


def screenshots(output=None):
    from checks.stage8_preview import preview
    reports = []
    staged = None
    with ExitStack() as stack:
        for empty in (True, False):
            with preview(empty=empty) as sample:
                node = sample.nodes[1]
                if output is not None and staged is None:
                    dest = safe_state(output)
                    dest.mkdir(parents=True, exist_ok=True)
                    # The published PNGs retain this directory's inherited ACL on Windows.
                    staged = dest / (".captures-" + uuid4().hex)
                    staged.mkdir()
                    stack.callback(rmtree, staged)
                reports.append(drive(dict(mode="empty" if empty else "full", origin=base(node),
                                          login_file=str(node.keys / "operator-login.txt"),
                                          target=sample.target, job=sample.job, output=str(staged) if staged else None)))
        # A failed setup or capture leaves the previous completed screenshots intact.
        if staged:
            publish(staged, dest)
    return reports


def form_comparison():
    from checks.stage8_preview import preview
    with preview(empty=True, mode="off") as off, preview(empty=True) as single:
        return drive(dict(mode="forms", off=base(off.nodes[1]), origin=base(single.nodes[1])))


AUDIT = """root => {
  const entries = window.ClusterHelp.entries;
  const missing = [];
  const names = new Set(Object.values(entries).map(entry => entry.item));
  const ids = new Set();
  const icons = [...root.querySelectorAll('button.cluster-help-icon')];
  const sources = root.querySelectorAll(
    'input,select,textarea,button:not(.cluster-help-icon),th,dt,[data-help-key]:not(.cluster-help-icon)');
  for (const field of new Set(sources)) {
    if (!field.getClientRects().length) continue;
    const key = field.dataset.helpKey;
    const ids = (field.getAttribute('aria-describedby') || '').split(/\\s+/);
    const tip = ids.map(id => document.getElementById(id)).find(t => t?.role === 'tooltip');
    const matches = icons.filter(i => i.dataset.helpKey === key &&
      i.getAttribute('aria-describedby')?.split(/\\s+/).includes(tip?.id));
    if (!entries[key] || !tip || matches.length !== 1) {
      const label = field.getAttribute('aria-label') || field.labels?.[0]?.innerText || field.textContent.trim();
      missing.push(entries[key]?.item || (names.has(label) ? label :
        /^[a-z][a-z_]{0,25}$/.test(field.name || '') ? field.name : field.tagName));
    }
  }
  for (const icon of icons) {
    const key = icon.dataset.helpKey, entry = entries[key], id = icon.getAttribute('aria-describedby');
    const tip = document.getElementById(id);
    if (!entry || !tip || tip.role !== 'tooltip' || ids.has(id) || icon.type !== 'button' || icon.tabIndex < 0 ||
        icon.getAttribute('aria-label') !== entry.item + ' 도움말' || tip.textContent !== entry.text)
      missing.push(entry?.item || '도움말 아이콘');
    ids.add(id);
  }
  for (const [key, entry] of Object.entries(entries))
    if (/[a-z]+_[a-z_]+/.test(entry.text) || /PRIVATE KEY|#cluster\\/login\\/[a-zA-Z0-9_-]+|[a-f0-9]{64}|[a-zA-Z0-9_-]{43}/.test(entry.text))
      missing.push(key);
  return [...new Set(missing)];
}"""


def check_scope(scope):
    missing = scope.evaluate(AUDIT)
    if missing:
        raise HelpFailure("도움말 연결 누락 · " + ", ".join(missing))


class Screens:
    def __init__(self, config, browser):
        self.cfg = config
        self.ctx = browser.new_context(viewport={"width": 1440, "height": 1000}, locale="ko-KR", service_workers="block")
        self.origin = config["origin"]
        self.ctx.route("**/*", lambda route: route.continue_() if route.request.url.startswith(self.origin + "/")
                       else route.abort())
        self.page = self.ctx.new_page()
        self.page.set_default_timeout(12000)
        self.phase = "시작"
        self.files = []
        self.seen = set()
        self.credentials = set()
        self.page_errors = []
        self.page.on("pageerror", lambda error: self.page_errors.append(type(error).__name__))
        self.page.on("console", lambda msg: self.page_errors.append("도움말 연결 오류")
                     if msg.type == "error" and ("도움말" in msg.text or "help" in msg.text.lower()) else None)

    def go(self, fragment):
        self.phase = fragment.split("/")[0] + (" 목록" if fragment.endswith("/catalog") else " 화면")
        self.page.goto(self.origin + "/#" + fragment)

    def login(self):
        # Login through the form. No secret ever enters a navigation URL or error message.
        link = safe_state(self.cfg["login_file"]).read_text("utf-8").strip()
        prefix = self.origin + "/#cluster/login/"
        if not link.startswith(prefix):
            raise HelpFailure("미리보기 로그인 파일과 웹 주소 불일치")
        code = link.removeprefix(prefix)
        self.credentials.add(code)
        self.page.locator("input[name=code]").fill(code)
        with self.page.expect_response(lambda r: r.url == self.origin + "/api/cluster/session"
                                       and r.request.method == "POST") as login:
            self.page.get_by_role("button", name="로그인", exact=True).click()
        self.credentials.add(login.value.json()["csrf"])
        self.credentials.update(cookie["value"] for cookie in self.ctx.cookies(self.origin))
        self.page.locator("input[name=code]").wait_for(state="detached")

    def check_button_colors(self, panel, required, *, hover=False):
        from playwright.sync_api import expect

        # CSS variables hold hex colors. Resolve them to the same format as computed styles.
        colors = panel.evaluate("""root => {
          const probe = root.appendChild(document.createElement('span'));
          const colors = {};
          for (const name of ['action-bg', 'action-text', 'action-hover', 'surface']) {
            probe.style.color = 'var(--' + name + ')';
            colors[name] = getComputedStyle(probe).color;
          }
          probe.remove();
          return colors;
        }""")
        self.page.mouse.move(1, 1)
        primary = "button.button:not(.secondary):visible"
        for key in required:
            expect(panel.locator(f'{primary}[data-help-key="{key}"]')).to_have_count(1)
        for button in panel.locator(primary).all():
            expect(button).to_have_css("background-color", colors["action-bg"])
            expect(button).not_to_have_css("background-color", "rgba(0, 0, 0, 0)")
            expect(button).to_have_css("color", colors["action-text"])
            if hover:
                button.hover()
                if button.is_disabled():
                    expect(button).to_have_css("cursor", "not-allowed")
                    expect(button).to_have_css("opacity", "0.55")
                    button.evaluate("el => Promise.all(el.getAnimations().map(a => a.finished))")
                    expect(button).to_have_css("background-color", colors["action-bg"])
                else:
                    expect(button).to_have_css("background-color", colors["action-hover"])
                self.page.mouse.move(1, 1)
        secondary = panel.locator("button.button.secondary:visible").first
        if secondary.count():
            expect(secondary).to_have_css("background-color", colors["surface"])

    def shot(self, name, key, scope="#cluster-nodes", *, primary=()):
        self.phase = name
        panel = self.page.locator(scope)
        icon = panel.locator(f"button.cluster-help-icon[data-help-key='{key}']").first
        icon.wait_for(state="visible")
        if primary:
            self.check_button_colors(panel, primary)
        # Polling may replace an info row. Retry the entire focus/read/screenshot operation
        # against the new row; never save a screenshot with the explanation closed.
        for _ in range(3):
            icon.scroll_into_view_if_needed()
            icon.focus()
            tip_id = icon.get_attribute("aria-describedby")
            if not tip_id:
                raise HelpFailure("도움말 설명 연결 누락 · " + key)
            tip = self.page.locator(f'[role=tooltip][id="{tip_id}"]')
            if not tip.is_visible():
                continue
            if not tip.evaluate("el => getComputedStyle(el).fontFamily === getComputedStyle(document.body).fontFamily"):
                raise HelpFailure("본문과 다른 도움말 글꼴 · " + key)
            check_scope(panel)
            self.seen.update(panel.locator("button.cluster-help-icon").evaluate_all("icons => icons.map(i => i.dataset.helpKey)"))
            pos = tip.bounding_box()
            if pos is None:
                continue
            if (pos["x"] < -1 or pos["y"] < -1 or pos["x"]+pos["width"] > 1441 or pos["y"]+pos["height"] > 1001):
                raise HelpFailure("도움말이 화면 밖에 표시됨 · " + key)
            if self.cfg["output"]:
                path = safe_state(Path(self.cfg["output"]) / (name + ".png"))
                clean = self.page.evaluate("""tokens => {
                    const visible = document.body.cloneNode(true);
                    visible.querySelectorAll('[data-secret],input[type=password],input[name=code],input[name=invite_code]')
                      .forEach(node => node.remove());
                    const fields = Array.from(document.querySelectorAll('input:not([type=password]):not([name=code])' +
                      ':not([name=invite_code]),textarea'), field => field.value);
                    return tokens.every(t => !visible.outerHTML.includes(t) && !fields.some(value => value.includes(t)));
                }""", list(self.credentials))
                if not clean:
                    raise HelpFailure("가림 영역 밖에 운영자 자격이 표시되었습니다.")
                redact = """[data-secret], input[type=password], input[name=code], input[name=invite_code] {
                    color:transparent !important; -webkit-text-fill-color:transparent !important;
                    caret-color:transparent !important; text-shadow:none !important;
                } [data-secret] { background:#465058 !important; }"""
                png = self.page.screenshot(style=redact, animations="disabled")
                if not tip.is_visible():
                    continue
                path.write_bytes(png)
                self.files.append(path.name)
            self.page.keyboard.press("Escape")
            return
        raise HelpFailure("도움말이 표시되지 않음 · " + key)

    def interaction(self):
        from playwright.sync_api import expect
        page = self.page
        self.phase = "키보드·마우스"
        field = page.locator("input[name=code]")
        form = page.locator("#cluster-nodes form")
        icon = form.locator(".cluster-help-icon[data-help-key=login-code]")
        tip = page.locator('[role=tooltip][id="' + icon.get_attribute("aria-describedby") + '"]')
        expect(field).to_have_attribute("aria-describedby", re.compile(re.escape(tip.get_attribute("id"))))
        card_text = page.locator("#cluster-nodes section").filter(has=page.locator("input[name=code]")).locator("p")
        expect(card_text).to_have_text("로그인 파일의 주소를 붙여 넣으세요.")
        for location in (r"%LOCALAPPDATA%\OrbitStudio", r"state\cluster-keys\operator-login.txt",
                         "node.env", "ORBIT_STUDIO_CLUSTER_KEY_DIR"):
            expect(tip).to_contain_text(location)
        for theme in ("dark", "light"):
            page.emulate_media(color_scheme=theme)
            expect(page.locator("html")).to_have_attribute("data-theme", theme)
            self.check_button_colors(page.locator("#cluster-nodes"), ("login",), hover=True)
        # Tab traversal starts outside the card and must reach a real button in document order.
        page.locator('#cluster-nodes nav a').last.focus()
        for _ in range(12):
            page.keyboard.press("Tab")
            if icon.evaluate("el => el === document.activeElement"):
                break
        else:
            raise HelpFailure("Tab 키로 로그인 도움말에 도달하지 못함")
        expect(tip).to_be_visible()
        page.keyboard.press("Tab")
        expect(tip).to_be_hidden()
        icon.hover()
        expect(tip).to_be_visible()
        page.mouse.move(1, 1)
        expect(tip).to_be_hidden()
        field.fill("도움말 시험")
        form.evaluate("f => {window.stage8Submits=0; f.addEventListener('submit', () => window.stage8Submits++)}")
        icon.click()
        expect(icon).to_have_attribute("aria-expanded", "true")
        page.mouse.move(1, 1)
        expect(tip).to_be_visible()
        icon.click()
        expect(icon).to_have_attribute("aria-expanded", "false")
        expect(tip).to_be_hidden()
        icon.click()
        form.locator('button.cluster-help-icon:not([data-help-key="login-code"])').first.click()
        expect(icon).to_have_attribute("aria-expanded", "false")
        expect(form.locator("button.cluster-help-icon[aria-expanded=true]")).to_have_count(1)
        page.keyboard.press("Escape")
        expect(form.locator("button.cluster-help-icon[aria-expanded=true]")).to_have_count(0)
        if page.evaluate("window.stage8Submits"):
            raise HelpFailure("도움말 클릭이 폼을 제출함")
        field.fill("")

    def visit(self):
        from playwright.sync_api import expect
        page = self.page
        self.go("cluster")
        if self.cfg["mode"] == "rejected":
            self.login()
            panel = page.locator("#cluster-nodes")
            expect(panel.get_by_text(self.cfg["warning"], exact=False).first).to_be_visible()
            for name in ("네트워크 만들기", "참가 요청"):
                submit = panel.get_by_role("button", name=name, exact=True)
                expect(submit).to_be_visible()
                expect(submit).to_be_disabled()
            self.check_button_colors(panel, ("create", "join"), hover=True)
        elif self.cfg["mode"] == "empty":
            self.interaction()
            self.shot("01-노드-운영자로그인", "login-code")
            self.login()
            self.shot("02-만들기-광고주소", "advertise", primary=("create", "join"))
            self.shot("03-참가-CA지문", "join-ca")
            for route in ("catalog", "jobs", "transfers"):
                self.go("cluster/" + route)
                expect(page.locator("#cluster-nodes")).to_contain_text("노드 네트워크를 만들거나 참가하면 쓸 수 있습니다.")
                expect(page.locator('#cluster-nodes a[href="#cluster"]:visible').last).to_be_visible()
        else:
            self.login()
            page.get_by_role("button", name="가입 승인", exact=True).wait_for()
            self.shot("04-노드-역할", "role", primary=("issue",))
            with page.expect_response(lambda r: r.url == self.origin + "/api/cluster/invite"
                                      and r.request.method == "POST") as issued:
                page.get_by_role("button", name="초대 발급", exact=True).click()
            self.credentials.add(issued.value.json()["invite_code"])
            page.locator("[data-secret=invite]").wait_for()
            self.shot("05-초대-메모", "memo")
            self.shot("06-승인대기-가입승인", "approve")
            self.shot("07-등록노드-권한저장", "save-permissions")
            self.shot("08-운영-조정자백업", "backup")
            self.go("cluster/catalog")
            page.locator("#cluster-nodes article.cluster-row").first.wait_for()
            self.shot("09-공유목록-종류", "catalog-kind")
            self.go("cluster/jobs")
            page.locator('#cluster-nodes a[href="#cluster/jobs/' + self.cfg["job"] + '"]').first.wait_for()
            self.shot("10-작업목록-작업ID", "job-id")
            self.go("cluster/jobs/" + self.cfg["job"])
            self.shot("11-작업상세-시도ID", "attempt-id")
            self.go("cluster/jobs/" + self.cfg["job"] + "/result")
            page.get_by_role("button", name="생성 설정", exact=True).wait_for()
            self.shot("12-작업결과-요약", "summary")
            self.go("cluster/transfers")
            page.get_by_role("button", name="제거", exact=True).first.wait_for()
            self.shot("13-전송-공급포트", "provider-port", primary=("receive", "save-cache", "save-provider"))
            self.shot("14-전송-캐시상한", "cache-max")
            self.go("workspace")
            # The sensor selection dialog's Apply button was transparent at b0ba82f.
            page.locator("#tab-truth").click()
            page.locator("#manage-sensors").click()
            apply = page.locator("#sensor-list-form button.button:not(.secondary)")
            expect(apply).to_be_visible()
            expect(apply).to_have_css("background-color", "rgba(0, 0, 0, 0)")
            page.locator("#sensor-list-cancel").click()
            page.locator("#gyro").fill("10")
            page.locator("#mag").fill("1")
            # 창 길이 처음값(5,400초)이 아래에서 고르는 실행 길이(600초)보다 길므로 함께 줄인다.
            page.locator("#stage3-window").fill("600")
            page.locator("#tab-orbit").click()
            target = page.locator("select[name=cluster_target]")
            target.select_option(self.cfg["target"])
            self.shot("15-생성-실행위치", "placement", ".cluster-placement")
            page.locator("label.radio-card").filter(has=page.locator("input[name=source][value=elements]")).click()
            page.locator("#duration-preset").select_option("600")
            page.locator("#run").click()
            self.shot("16-제출확인-다운로드예상", "estimate", "dialog.cluster-confirm", primary=("confirm-submit",))
        if self.page_errors:
            raise HelpFailure("화면 스크립트 오류 · " + self.phase)


def worker(config):
    from playwright.sync_api import sync_playwright
    from checks.stage6_browser_driver import off_forms
    with sync_playwright() as engine:
        browser = engine.chromium.launch(args=["--disable-background-networking"])
        viewer = None
        try:
            if config["mode"] == "forms":
                observed = []
                for origin, enabled in ((config["off"], False), (config["origin"], True)):
                    rows = []
                    off_forms(browser, {"base": origin, "enabled": enabled}, observations=rows)
                    observed.append(rows)
                if observed[0] != observed[1]:
                    index = next(i for i, (a, b) in enumerate(zip(*observed)) if a != b)
                    raise HelpFailure(f"로컬 양식 또는 제출 요청 바이트 불일치 (관측 {index + 1})")
                return {"forms": 3}
            viewer = Screens(config, browser)
            viewer.visit()
            return {"files": viewer.files, "keys": sorted(viewer.seen)}
        except HelpFailure:
            raise
        except Exception as exc:
            phase = viewer.phase if viewer else "로컬 폼 비교"
            diagnostic = type(exc).__name__
            if config["mode"] == "forms":
                frames = traceback.extract_tb(exc.__traceback__)
                line = next((f.lineno for f in reversed(frames) if Path(f.filename).name == "stage6_browser_driver.py"), None)
                if line is not None:
                    diagnostic += f" · 양식 검사 {line}행"
            if viewer:
                # Report common rendering exceptions from status feedback without including arbitrary text.
                alerts = viewer.page.locator('#cluster-nodes [role=status], #cluster-nodes .alert').all_text_contents()
                for message in alerts:
                    if re.fullmatch(r"Cannot read properties of (?:null|undefined) \(reading '[a-zA-Z]{1,24}'\)", message):
                        diagnostic += " · " + message
                    elif re.fullmatch(r"[A-Za-z]{1,24} is not (?:a function|defined)", message):
                        diagnostic += " · " + message
            raise HelpFailure(phase + " · " + diagnostic) from None
        finally:
            browser.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", "--out", type=Path, default=PROJECT / ".tmp" / "stage8-screens")
    parser.add_argument("--driver", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.driver:
        try:
            print(json.dumps(worker(json.load(sys.stdin))))
        except HelpFailure as exc:
            print(json.dumps({"error": str(exc)}))
            return 1
        except Exception as exc:
            print(json.dumps({"error": type(exc).__name__}))
            return 1
    else:
        result = screenshots(args.output.resolve())
        print(f"{args.output} · {sum(len(r['files']) for r in result)}장")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
