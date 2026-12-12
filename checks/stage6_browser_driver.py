"""Drive the two independent operator browsers. Communicate with the test parent over pipes."""
from collections import deque
from types import SimpleNamespace
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import traceback
import time
from urllib.parse import urlsplit

from playwright.sync_api import TimeoutError as BrowserTimeout
from playwright.sync_api import expect, sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from checks.stage0_runtime import safe_state
from checks.stage6_browser_results import DOWNLOAD_ERRORS, error_codes, request_digest, retryable
from checks.stage5_privacy import credential_digests, inspect_credentials


JOB = re.compile(r"[0-9a-f]{32}")
ASSET = re.compile(r"[0-9a-f]{64}")
PATH = re.compile(r"(?i)(?:(?<![a-z0-9])[a-z]:[\\/]|\\\\[^\\]+\\|/(?:Users|home)/)")
ADDRESS = re.compile(r"(?:localhost|127\.0\.0\.1):(\d+)", re.I)


PUBLIC_ROUTES = frozenset("""
api cluster filter options updates spacecraft ground-stations session status network nodes recovery backups
enrollments invite join approve catalog shares inventory jobs execution transfers cache provider settings summary
result config curve model download generation stage9 sources source groups collections datasets cancel
import imports experiments batches matrix
""".split())


def fixed_route(path):
    return "/" + "/".join(segment if segment in PUBLIC_ROUTES else "{id}" for segment in path.split("/") if segment)


def emit(**record):
    print(json.dumps(record, ensure_ascii=True), flush=True)


class SupplyChanged(Exception):
    """The result control was disabled while Chromium was preparing to click it."""


class Driver:
    def __init__(self, config, browser):
        self.cfg, self.browser = config, browser
        self.directory = safe_state(config["shots"])
        self.directory.mkdir(parents=True, exist_ok=True)
        self.export = None
        if os.environ.get("ORBIT_STAGE6_SHOTS"):
            self.export = safe_state(os.environ["ORBIT_STAGE6_SHOTS"])
            self.export.mkdir(parents=True, exist_ok=True)
        self.shots = []
        self.requests = deque(maxlen=40)
        self.errors = []
        self.result_retries = 0
        self.download_journals = {int(port):safe_state(directory) / DOWNLOAD_ERRORS
                                  for port, directory in config["download_observers"].items()}
        self.secrets = set(config.get("secrets", ()))
        self.invitation = None
        self.audit_nodes = [SimpleNamespace(temp=safe_state(path)) for path in config["audit_dirs"]]
        self.current = None
        self.phase = "start"
        self.origins = {key:config["login" + key].partition("/#")[0] for key in ("1", "3")}
        self.ports = {urlsplit(origin).port:{urlsplit(origin).port, *config.get("own_ports" + key, ())}
                      for key,origin in self.origins.items()}
        self.ports[urlsplit(self.origins["1"]).port].add(int(config["endpoint"].rsplit(":",1)[1]))
        self.paths = {urlsplit(origin).port:{str(Path(p)) for p in config.get("paths" + key, ())}
                      for key,origin in self.origins.items()}

    def remember(self, token):
        if not isinstance(token,str) or not re.fullmatch(r"[A-Za-z0-9_-]{43}|[0-9a-f]{64}", token):
            raise AssertionError("unexpected_credential_format")
        if token not in self.secrets:
            encoded = token.encode("ascii")
            emit(event="operator_digest",size=len(encoded),sha256=hashlib.sha256(encoded).hexdigest())
            self.secrets.add(token)

    def check_peer_proofs(self, public_text):
        payload = public_text.encode("utf-8")
        inspect_credentials(payload,credential_digests(self.audit_nodes),"browser")
        hashes = set()
        for node in self.audit_nodes:
            path = node.temp / "secret-digests"
            if path.is_file():
                hashes.update(path.read_text("ascii").split())
        for token in re.finditer(rb"[A-Za-z0-9+/_-]{80,1024}={0,2}", payload):
            if hashlib.sha256(token.group()).hexdigest() in hashes:
                raise AssertionError("transfer_credential_exposure")

    def check_text(self, text, port, *, paths=False):
        if any(secret and secret in text for secret in self.secrets):
            raise AssertionError("secret_exposure")
        if PATH.search(text) and not (paths and text in self.paths[port]):
            raise AssertionError("absolute_path_exposure")
        if any(int(m[1]) not in self.ports[port] for m in ADDRESS.finditer(text)):
            raise AssertionError("peer_address_exposure")
        if "orbit-studio-transfer-grant/1" in text:
            raise AssertionError("transfer_grant_exposure")
        if "PRIVATE KEY-----" in text:
            raise AssertionError("private_key_exposure")

    def validate_object(self, obj, port):
        if isinstance(obj, dict):
            for key, item in obj.items():
                self.check_text(key,port)
                if key.lower() in ("challenge","grant","grant_token","grant_signature","signature","invite_code",
                                   "login_code","private_key","csrf","session_cookie","operator_code"):
                    raise AssertionError("credential_field_exposure")
                self.validate_object(item,port)
        elif isinstance(obj, list):
            for item in obj:
                self.validate_object(item,port)
        elif isinstance(obj, str):
            self.check_text(obj,port)

    def observe(self, res, port):
        link = urlsplit(res.url)
        path = link.path
        if link.hostname != "127.0.0.1" or link.port != port:
            self.errors.append("unexpected_http_origin")
            return
        if not path.startswith("/api/"):
            return
        request = res.request
        fixed_path = fixed_route(path)
        request_id = None
        if path == "/api/cluster/jobs" and request.method == "POST":
            body = request.post_data_json or {}
            request_id = body.get("request_id")
        entry = {"method":request.method, "path":fixed_path, "status":res.status,
                 "request_id":request_id if isinstance(request_id, str) and JOB.fullmatch(request_id) else None}
        self.requests.append(entry)
        if "application/json" not in res.headers.get("content-type", ""):
            return
        # A completed response can lose its resource handle during navigation.
        # Read it in the response callback, before any subsequent navigation.
        try:
            data = res.json()
        except Exception:
            if request.failure:
                return
            self.errors.append("unreadable_json_response")
            return
        try:
            if isinstance(data,dict):
                data = dict(data)
                if res.status == 409:
                    entry.update(error_codes(data))
                if path == "/api/cluster/session" and res.ok and "csrf" in data:
                    self.remember(data.pop("csrf"))
                if path == "/api/cluster/invite" and request.method == "POST" and res.ok and "invite_code" in data:
                    self.remember(data.pop("invite_code"))
                if path == "/api/cluster/status" and data.get("session") is True:
                    for key in ("state_dir","key_dir","cache_dir","backups_dir"):
                        if key in data:
                            self.check_text(str(data.pop(key)),port,paths=True)
            self.validate_object(data,port)
            self.check_peer_proofs(json.dumps(data,ensure_ascii=False))
        except AssertionError as exc:
            self.errors.append(str(exc) + " in " + fixed_path)

    def login(self, key):
        link = self.cfg["login" + key]
        self.remember(link.partition("#cluster/login/")[2])
        origin = self.origins[key]
        port = urlsplit(origin).port
        ctx = self.browser.new_context(viewport={"width":1360, "height":950}, accept_downloads=True)
        ctx.route("**/*", lambda route: route.continue_() if route.request.url.startswith(origin + "/") else route.abort())
        ctx.on("response", lambda res: self.observe(res, port))
        page = ctx.new_page()
        self.current = page
        page.set_default_timeout(45000)
        with page.expect_response(lambda r: r.url == origin + "/api/cluster/session" and r.request.method == "POST") as login:
            page.goto(link)
        if not login.value.ok:
            raise AssertionError("operator_login_failed")
        self.remember(login.value.json()["csrf"])
        page.wait_for_url(origin + "/#cluster")
        expect(page.get_by_role("heading", name="이 PC", exact=True)).to_be_visible()
        cookies = [c for c in ctx.cookies() if c["name"] == "orbit_operator"]
        if len(cookies) != 1 or not cookies[0]["httpOnly"]:
            raise AssertionError("missing_operator_cookie")
        self.remember(cookies[0]["value"])
        return page

    def inspect(self, page):
        port = urlsplit(page.url).port
        # Only this PC's authenticated settings and the visible invitation are exceptions.
        values = page.evaluate("""() => {
          const result = [];
          const tree = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
          for(let n; (n=tree.nextNode()); ) {
            const parent = n.parentElement;
            if(parent.closest('script,style')) continue;
            const invite = parent.matches('code[data-secret=invite]') && location.hash === '#cluster'
              && parent.closest('section')?.querySelector('h2')?.textContent === '일회용 초대';
            const dd = parent.closest('dd');
            const own = location.hash === '#cluster' && dd?.closest('section')?.querySelector('h2')?.textContent === '이 PC'
              && ['클러스터 상태 경로','개인 키 폴더','캐시 폴더','백업 폴더'].includes(dd.previousElementSibling?.textContent);
            result.push([n.nodeValue,!!own,invite]);
          }
          for (const n of document.querySelectorAll('*')) {
            for (const a of n.attributes) result.push([a.value,false,false]);
            if (n.matches('input:not([type=password]):not([name=endpoint]),textarea')) result.push([n.value,false,false]);
          }
          return result;
        }""")
        public = []
        for value, own, invite in values:
            if invite and port == urlsplit(self.origins["1"]).port and value == self.invitation:
                continue
            public.append(value)
            try:
                self.check_text(value, port, paths=own)
            except AssertionError as exc:
                raise AssertionError(str(exc) + " in DOM") from None
        self.check_peer_proofs("\n".join(public))
        if self.errors:
            raise AssertionError(self.errors[0])

    def shot(self, page, label, *, failure=False):
        name = f"{len(self.shots) + 1:02d}-{label}.png"
        destination = self.directory / name
        try:
            self.inspect(page)
        except Exception:
            if not failure:
                raise
            self.errors.append("unsafe_failure_screen")
        mask = page.locator("body" if failure and self.errors else "[data-secret], input[type=password], input[name=endpoint]")
        page.screenshot(path=destination, mask=[mask], timeout=10000)
        self.shots.append(name)
        if self.export and self.export != self.directory:
            shutil.copyfile(destination, self.export / name)

    def go(self, page, key, route):
        self.current = page
        page.goto(self.origins[key] + "/#" + route)

    def enrollment(self, one, three):
        self.phase = "enrollment"
        with one.expect_response(lambda r: r.url == self.origins["1"] + "/api/cluster/invite"
                                 and r.request.method == "POST") as issued:
            one.get_by_role("button", name="초대 발급", exact=True).click()
        if not issued.value.ok:
            raise AssertionError("invitation_issue_failed")
        self.invitation = issued.value.json()["invite_code"]
        self.remember(self.invitation)
        displayed = one.locator("[data-secret=invite]")
        expect(displayed).to_be_visible()
        code = displayed.inner_text()
        if self.invitation != code:
            raise AssertionError("invitation_display_mismatch")
        fingerprint = one.locator("dt").filter(has_text="CA SHA-256 지문").first.locator("xpath=following-sibling::dd[1]").inner_text()
        self.shot(one, "invite")
        form = three.get_by_role("heading", name="네트워크에 참가", exact=True).locator("..").locator("form")
        form.locator("[name=label]").fill(self.cfg["label3"])
        form.locator("[name=endpoint]").fill(self.cfg["endpoint"])
        form.locator("[name=ca_fingerprint]").fill(fingerprint)
        form.locator("[name=invite_code]").fill(code)
        form.get_by_role("button", name="참가 요청", exact=True).click()
        key = three.get_by_text("가입 공개 키 SHA-256 지문", exact=True).locator("xpath=following-sibling::dd[1]").inner_text()
        if not ASSET.fullmatch(key):
            raise AssertionError("invalid_public_key_fingerprint")
        pending = one.locator("article").filter(has=one.get_by_text(key, exact=True))
        expect(pending.get_by_role("heading", name=self.cfg["label3"], exact=True)).to_be_visible()
        self.shot(one, "pending")
        for checkbox in pending.get_by_role("checkbox").all():
            checkbox.check()
        pending.get_by_role("button", name="가입 승인", exact=True).click()
        node_id = three.get_by_text("이 PC의 노드 ID", exact=True).locator("xpath=following-sibling::dd[1]").inner_text()
        expect(three.locator("article").filter(has=three.get_by_text(node_id, exact=True)).get_by_text("온라인", exact=True)).to_be_visible(timeout=60000)
        self.shot(three, "approved")
        emit(event="enrolled", node_id=node_id)
        setup = json.loads(sys.stdin.readline())
        if not setup.get("ok"):
            raise AssertionError("provider_setup_failed")
        if setup.get("provider_port"):
            self.ports[urlsplit(self.origins["3"]).port].add(setup["provider_port"])
        return node_id

    def discover(self, page, key):
        self.phase = "catalog"
        self.go(page, key, "cluster/catalog")
        links = page.locator("#cluster-nodes nav a")
        expect(links).to_have_text(["노드","공유 목록","작업","전송"])
        expect(links.nth(1)).to_have_attribute("aria-current", "page")
        asset = self.cfg["asset_id"]
        expect(page.locator(f'code[title="{asset}"]').first).to_be_visible(timeout=90000)
        self.shot(page, "catalog-" + key)

    def confirm(self, page, key, kind):
        self.phase = kind + "-confirmation"
        dialog = page.get_by_role("dialog", name="분산 작업 제출 확인")
        expect(dialog).to_be_visible()
        bytes_ = self.cfg["asset_bytes"] if kind == "training" else 0
        expect(dialog).to_contain_text(f"다운로드 예상 크기 · {bytes_:,} 바이트")
        target = self.cfg["node2"] if kind == "generation" else self.node3
        expect(dialog.locator(f'p[title="{target}"]')).to_contain_text(target[:8])
        if kind in ("training","group"):
            source = dialog.locator(f'[data-origin-node-id="{self.cfg["node5"]}"]').filter(
                has=page.locator(f'code[title="{self.cfg["asset_id"]}"]'))
            expect(source).to_have_count(1)
            expect(dialog).to_contain_text("원시 센서" if kind == "training" else "C3, C4, 의존 C2")
            expect(source).to_contain_text(self.source_label)
        self.shot(page, kind + "-preview")
        dialog.get_by_role("button", name="제출", exact=True).click()
        page.wait_for_url(re.compile(r"/#cluster/jobs/[0-9a-f]{32}$"))
        jid = page.url.rsplit("/",1)[-1]
        expect(page.get_by_text("작업 ID · " + jid, exact=True)).to_be_visible()
        return jid

    def generation(self, page):
        self.phase = "generation-form"
        self.go(page,"1","workspace")
        submit = page.locator("#run")
        target = page.get_by_label("실행 위치", exact=True)
        expect(target.locator("option").first).to_have_text("이 PC")
        expect(target).to_have_value("")
        page.locator("label.radio-card").filter(has=page.locator("input[name=source][value=elements]")).click()
        expect(page.locator("input[name=source][value=elements]")).to_be_checked()
        page.locator("#duration-preset").select_option("600")
        page.locator("#tab-truth").click()
        page.locator("#gyro").fill("10")
        page.locator("#mag").fill("1")
        # 창 길이 처음값(5,400초)이 고른 실행 길이(600초)보다 길므로 함께 줄인다.
        page.locator("#stage3-window").fill("600")
        target.select_option(self.cfg["node2"])
        submit.click()
        return self.confirm(page,"1","generation")

    def training(self, page):
        self.phase = "training-form"
        self.go(page,"3","filter")
        page.locator("#fw-tab-training").click()
        form = page.locator("#fw-training form")
        expect(form.get_by_label("실행 위치", exact=True)).to_have_value("")
        source = form.locator("[name=source]")
        source.select_option("dataset:asset:" + self.cfg["asset_id"])
        label = source.locator("option:checked").inner_text()
        self.source_label = label.rsplit(" · ",4)[1]
        if self.cfg["asset_id"][:12] not in label:
            raise AssertionError("source_version_missing")
        expect(form.locator("[data-role=source]")).to_contain_text("선택 VALID")
        form.locator("[name=mode]").select_option("raw")
        expect(form.get_by_label("학습이 끝나면 VALID 전체 평가")).to_have_count(0)
        form.locator("[name=start]").select_option("raw60")
        for key,value in {"rounds":1,"passes":1,"batch":1,"threads":1,"cache_mib":16,"validate_every":1}.items():
            form.locator(f"[name={key}]").fill(str(value))
        form.get_by_role("button", name="학습 시작").click()
        return self.confirm(page,"3","training")

    def group(self, page):
        self.phase = "group-form"
        self.go(page,"3","filters")
        expect(page.get_by_label("실행 위치", exact=True)).to_have_value("")
        page.locator("#ft-source").select_option("dataset:asset:" + self.cfg["asset_id"])
        expect(page.locator("#ft-source-note")).to_contain_text("선택 VALID")
        page.locator("#ft-none").click()
        expect(page.locator("#ft-evaluate")).to_have_count(0)
        page.locator('#ft-start-options [value="calibrated60"]').uncheck()
        page.locator('#ft-start-options [value="raw60"]').check()
        for method in ("c3","c4"):
            page.locator(f'input[name=method][value={method}]').check()
        page.get_by_text("학습 예산",exact=True).filter(visible=True).click()
        for key,value in {"batch":1,"passes":1,"pretrain_updates":1,"rounds":1,"threads":1,"cache_mib":16,"validate_every":1}.items():
            page.locator("#ft-" + key).fill(str(value))
        page.locator("#ft-start").click()
        return self.confirm(page,"3","group")

    def supply_state(self, control):
        # Supply and body are rendered from the same ordered assets in one UI refresh.
        # Group children may have identical titles or share the same asset ID.
        state = control.evaluate_all("""items => {
          if (!items.length) return "확인된 사본 없음";
          if (items.length !== 1) return "ambiguous";
          const block = items[0].closest("article");
          const index = Array.from(block.parentElement.querySelectorAll("article")).indexOf(block);
          const card = [...document.querySelectorAll("section")].find(s => s.querySelector("h2")?.textContent === "공급 가능 상태");
          return card?.querySelectorAll("article")[index]?.querySelector("p")?.textContent.split(" · ")[0] || "unknown";
        }""")
        if state == "열람 가능":
            return None
        known = {"확인된 사본 없음":"no_replica", "공급 노드 오프라인":"provider_offline",
                 "공급 노드 권한 없음":"provider_not_authorized", "공급 노드 연결 실패":"provider_unreachable",
                 "파일 해시 불일치":"hash_mismatch"}
        return known.get(state, "unknown")

    def result_part(self, page, scope, label, path, filename=None):
        control = scope.get_by_text(label, exact=True)
        path = "/api/cluster/jobs/" + path
        url = page.url.split("/#", 1)[0] + path
        summary_url = url.partition("/result/")[0] + "/result"
        deadline = time.monotonic() + 60
        clicked = 0
        def remaining():
            ms = int((deadline - time.monotonic()) * 1000)
            if ms <= 0:
                raise AssertionError("result_supply_timeout")
            return ms

        def click():
            nonlocal clicked
            try:
                control.click(timeout=min(1500, remaining()))
            except BrowserTimeout:
                state = self.supply_state(control)
                if state in ("provider_offline", "no_replica"):
                    raise SupplyChanged from None
                if state is not None:
                    raise AssertionError("result_supply_" + state) from None
                raise
            if clicked:
                self.result_retries += 1
            clicked += 1

        while True:
            wait = remaining()
            state = self.supply_state(control)
            if state is not None:
                if state not in ("provider_offline", "no_replica"):
                    raise AssertionError("result_supply_" + state)
                page.wait_for_timeout(min(wait, 200))
                continue
            try:
                if filename:
                    status, codes, digest = self.native_download(page, click, url, filename, remaining())
                else:
                    with page.expect_response(lambda r: r.url == url and r.request.method == "GET", timeout=remaining()) as result:
                        click()
                    response = result.value
                    status = response.status
                    codes = error_codes(response.json()) if status != 200 else {}
                    digest = None
            except SupplyChanged:
                continue
            if status == 200:
                after = self.supply_state(control)
                if after is None:
                    return digest
                if after not in ("provider_offline", "no_replica"):
                    raise AssertionError("result_supply_" + after)
            else:
                if not retryable(status, codes):
                    raise AssertionError("result_http_" + str(status) + "_" + codes.get("supply_reason", codes.get("reason", "unknown")))
                # The body can fail while the DOM still shows an older online heartbeat.
                # Wait for a fresh result-summary poll before allowing the next click.
                fresh = page.wait_for_event("response", predicate=lambda r: r.url == summary_url
                                            and r.request.method == "GET", timeout=remaining())
                if not fresh.ok:
                    raise AssertionError("result_summary_http_" + str(fresh.status))
                fresh.finished()

    def native_download(self, page, click, url, filename, timeout):
        port = urlsplit(url).port
        path = urlsplit(url).path
        journal = self.download_journals[port]
        offset = journal.stat().st_size if journal.exists() else 0
        with page.expect_download(lambda d: d.url == url, timeout=timeout) as event:
            click()
        download = event.value
        # download.failure() also waits for Chromium to finish/cancel the real download.
        failure = download.failure()
        if journal.exists():
            with journal.open("rb") as stream:
                stream.seek(offset)
                for line in stream:
                    row = json.loads(line)
                    if row["target"] == request_digest(path):
                        codes = error_codes(row)
                        self.requests.append(dict(method="GET",path=fixed_route(path),status=row["status"],
                                                  request_id=None,**codes))
                        return row["status"], codes, None
        if failure or download.suggested_filename != filename:
            raise AssertionError("native_download_failed" if failure else "unexpected_filename")
        with download.path().open("rb") as stream:
            return 200, {}, hashlib.file_digest(stream, "sha256").hexdigest()

    def save_retries(self):
        record = json.dumps({"result_retries":self.result_retries},ensure_ascii=True)
        (self.directory / "browser-result-retries.json").write_text(record,encoding="ascii")
        if self.export and self.export != self.directory:
            shutil.copyfile(self.directory / "browser-result-retries.json", self.export / "browser-result-retries.json")

    def group_results(self, page, jid):
        self.phase = "group-results"
        self.go(page,"1","cluster/jobs/" + jid)
        page.get_by_role("link",name="결과 열기").click()
        expect(page.get_by_text("마지막 확정 상태 · 완료",exact=True)).to_be_visible(timeout=600000)
        summary = page.get_by_role("heading",name="중앙 요약").locator("..")
        body = page.get_by_role("heading",name="결과 본문").locator("..")
        group = dict(job_id=jid,children={})
        for field,caption in (("attempt_id","시도 ID"),("local_id","로컬 ID")):
            group[field] = summary.get_by_text(re.compile("^" + caption + " · ")).inner_text().split(" · ")[1]
        self.shot(page,"group-summary")
        for method in ("c2","c3","c4"):
            title = re.compile(rf"^{method.upper()}(?: · |$)")
            row = summary.locator("tbody tr").filter(has=page.get_by_role("cell", name=title))
            expect(row).to_have_count(1)
            cells = row.locator("td").all_inner_texts()
            headers = summary.locator("thead th").all_inner_texts()
            fields = dict(zip(headers, cells, strict=True))
            lid, asset, expected_sha = (fields[key] for key in ("로컬 ID", "결과 자산 ID", "가중치 SHA-256"))
            if not JOB.fullmatch(lid) or not ASSET.fullmatch(asset) or not ASSET.fullmatch(expected_sha):
                raise AssertionError("group_child_identifiers")
            curve = body.get_by_role("heading",name="학습 곡선 · " + lid, exact=True).locator("..")
            path = jid + "/result/" + lid + "/"
            self.result_part(page,curve,"학습 곡선",path + "curve")
            chart = curve.locator(".curve-panel canvas:visible").first
            expect(chart).to_be_visible()
            chart.scroll_into_view_if_needed()
            self.shot(page,"group-" + method + "-curve")
            model = body.get_by_role("heading",name="선택 모델 · " + lid, exact=True).locator("..")
            self.result_part(page,model,"학습 설정",path + "config")
            expect(model.locator("pre")).to_contain_text("config")
            digest = self.result_part(page,model,"모델 다운로드",path + "model",
                                         "stage9-" + lid[:12] + ".pt")
            if digest != expected_sha:
                raise AssertionError("group_child_download_digest")
            group["children"][method] = dict(local_id=lid,asset_id=asset,sha256=digest)
        return group

    def navigation(self, page, key, jid):
        self.phase = "live-navigation"
        # A short generation can pass from queued to done within one 3.5 s page poll,
        # so any job-page state is accepted before the navigation checks.
        states = re.compile(r"^상태 · (배정 대기|준비 중|실행 중|결과 게시 중|완료)$")
        expect(page.get_by_text(states).first).to_be_visible(timeout=180000)
        self.shot(page,"job-page")
        url = page.url
        page.reload()
        expect(page.get_by_text("작업 ID · " + jid,exact=True)).to_be_visible()
        page.locator("#cluster-nodes nav").get_by_text("공유 목록").click()
        page.go_back()
        expect(page.get_by_text("작업 ID · " + jid,exact=True)).to_be_visible()
        fresh = page.context.new_page()
        try:
            fresh.goto(url)
            expect(fresh.get_by_text("작업 ID · " + jid,exact=True)).to_be_visible()
            expect(fresh.get_by_text(re.compile(r"^상태 · (준비 중|실행 중|결과 게시 중|완료)$")).first).to_be_visible()
            self.shot(fresh,"direct-link")
        finally:
            fresh.close()

    def results(self, page, key, jid, kind):
        self.phase = kind + "-result-" + key
        self.go(page,key,"cluster/jobs/" + jid)
        page.get_by_role("link", name="결과 열기").click()
        expect(page.get_by_text("마지막 확정 상태 · 완료",exact=True)).to_be_visible(timeout=600000)
        expect(page.get_by_role("heading",name="공급 가능 상태")).to_be_visible()
        body = page.get_by_role("heading",name="결과 본문").locator("..")
        if kind == "generation":
            self.result_part(page,body,"생성 설정",jid + "/result/settings")
            expect(body.locator("pre")).to_contain_text("elements")
            self.shot(page,"settings-" + key)
            self.result_part(page,body,"생성 그래프",jid + "/result/summary")
            expect(body.locator("canvas").first).to_be_visible()
            expect(body).to_contain_text("원본 PC에서만 볼 수 있음")
            label = "생성 ZIP 다운로드"
        else:
            self.result_part(page,body,"학습 설정",jid + "/result/config")
            expect(body.locator("pre")).to_contain_text("config")
            self.result_part(page,body,"학습 곡선",jid + "/result/curve")
            expect(body.locator(".curve-panel canvas:visible").first).to_be_visible()
            label = "모델 다운로드"
        body.locator("canvas:visible").first.scroll_into_view_if_needed()
        self.shot(page,kind + "-result-" + key)
        summary = page.get_by_role("heading",name="중앙 요약").locator("..")
        aid = summary.get_by_text(re.compile("^시도 ID · ")).inner_text().split(" · ")[1]
        lid = summary.get_by_text(re.compile("^로컬 ID · ")).inner_text().split(" · ")[1]
        filename = "stage2-" + jid[:12] + ".zip" if kind == "generation" else "stage9-" + lid[:12] + ".pt"
        part = "download" if kind == "generation" else "model"
        digest = self.result_part(page,body,label,jid + "/result/" + part,filename)
        assets = page.get_by_role("heading",name="공급 가능 상태").locator("..").locator("article code").all_inner_texts()
        if not JOB.fullmatch(aid) or not JOB.fullmatch(lid) or not assets or any(not ASSET.fullmatch(x) for x in assets):
            raise AssertionError("result_identifiers")
        return dict(job_id=jid,attempt_id=aid,local_id=lid,asset_ids=assets,sha256=digest)

    def imported_model(self, page, group):
        """Bring a model trained on node 3 into node 1's experiment lists from the experiment page."""
        self.phase = "experiment-import"
        aid = group["children"]["c4"]["asset_id"]
        self.go(page,"1","experiments")
        box = page.locator("#exp-imports")
        expect(box).to_be_visible(timeout=60000)
        box.locator("summary").click()
        button = box.locator(f'[data-import="{aid}"]')
        expect(button).to_be_visible(timeout=60000)
        self.shot(page,"experiment-imports")
        button.click()
        # The page reloads its lists after the import; the model is then listed as imported.
        expect(page.locator(f'#exp-imports [data-import="{aid}"]')).to_have_count(0,timeout=600000)
        expect(page.locator("#exp-imports")).to_contain_text("가져옴",timeout=60000)
        self.shot(page,"experiment-imported")
        return dict(asset_id=aid,sha256=group["children"]["c4"]["sha256"])

    def batch_placement(self, page):
        self.phase = "batch-placement"
        self.go(page,"1","workspace/batch")
        select = page.locator('#batch-generation select[name="cluster_target"]')
        expect(select).to_have_count(1,timeout=60000)
        # The remote options are added once the node list has loaded.
        expect(select.locator(f'option[value="{self.cfg["node2"]}"]')).to_have_count(1,timeout=60000)
        self.shot(page,"batch-placement")

    def run(self):
        one,three = self.login("1"),self.login("3")
        self.node3 = self.enrollment(one,three)
        nodes = {"3":self.node3}
        for number in ("1","2","5"):
            node = self.cfg["node" + number]
            expect(one.locator("article").get_by_text(node,exact=True)).to_be_visible()
            nodes[number] = node
        self.discover(one,"1")
        self.discover(three,"3")
        gen = self.generation(one)
        self.navigation(one,"1",gen)
        train = self.training(three)
        generation = self.results(one,"1",gen,"generation")
        if self.results(three,"3",gen,"generation") != generation:
            raise AssertionError("generation_reader_mismatch")
        training = self.results(three,"3",train,"training")
        if self.results(one,"1",train,"training") != training:
            raise AssertionError("training_reader_mismatch")
        group = self.group_results(one,self.group(three))
        imported = self.imported_model(one,group)
        self.batch_placement(one)
        if self.errors:
            raise AssertionError(self.errors[0])
        self.save_retries()
        emit(event="done",nodes=nodes,generation=generation,training=training,group=group,shots=self.shots,
             result_retries=self.result_retries,imported=imported)


def off_forms(browser, config, *, observations=None):
    """Capture the actual local POSTs while supplying one small, fixed training source."""
    base = config["base"]
    if urlsplit(base).hostname != "127.0.0.1":
        raise ValueError("invalid_local_origin")
    source = {"id":"sample", "label":"로컬 시험 원천", "kind":"dataset", "profiles":["MTI2_COMMON_SPEC"],
              "pretrained":[], "train_windows":5, "validation_windows":2, "test_windows":1, "window_s":80}
    posts = []
    for unavailable in ((False, True) if observations is None else (False,)):
        ctx = browser.new_context()
        if observations is not None:
            # The group form allocates a fresh 16-byte request ID on each independent PC.
            ctx.add_init_script("crypto.getRandomValues = array => array.fill(42)")
        def dispatch(route):
            req = route.request
            url = urlsplit(req.url)
            if not req.url.startswith(base + "/"):
                route.abort()
            elif url.path == "/api/cluster/status" and unavailable:
                route.fulfill(status=503, json={})
            elif url.path == "/api/stage9/groups/expand" and req.method == "POST":
                payload = req.post_data_json
                preview = dict(payload=payload, name="C3", filter_count=1,
                               jobs=[dict(method="c3", start="raw60", gyro_nn="legacy", dependency_only=False)])
                route.fulfill(json={"groups": [preview]})
            elif req.method == "POST":
                if observations is not None:
                    observations.append((url.path, req.post_data_buffer))
                posts.append((url.path, req.post_data_json))
                route.fulfill(status=400,json={"error":"로컬 제출 경로 확인 완료"})
            elif url.path == "/api/stage9":
                route.fulfill(json={"sources":[source],"jobs":[],"cpu_count":3})
            elif url.path == "/api/stage9/groups":
                route.fulfill(json={"methods":[{"id":"c3","label":"C3"}],"groups":[]})
            elif url.path == "/api/stage9/sources":
                route.fulfill(json={"sources":[source],"cpu_count":3})
            elif url.path == "/api/stage9/source":
                route.fulfill(json=source)
            else:
                route.continue_()
        ctx.route("**/*",dispatch)
        page = ctx.new_page()
        page.goto(base + "/#workspace")
        expect(page.locator("#duration-preset")).to_be_visible()
        expect(page.get_by_label("실행 위치")).to_have_count(0)
        if observations is not None:
            expect(page.locator("#cluster-link")).to_be_visible(visible=config["enabled"])
            # The TLE address is fetched separately. Compare the two complete forms after both are editable.
            expect(page.locator("#tle-server-url")).to_be_enabled()
            # Generation keeps its submit panel outside the editor form.
            observations.append((page.locator("#editor").evaluate("form => form.outerHTML"),
                                 page.locator("#run").evaluate("button => button.parentElement.outerHTML")))
        page.locator("#tab-truth").click()
        page.locator("#gyro").fill("10")
        page.locator("#mag").fill("1")
        body = page.evaluate("payload()")
        page.locator("#run").click()
        expect(page.locator("#submit-error")).to_contain_text("로컬 제출")
        if posts[-1] != ("/api/jobs",body):
            raise AssertionError("generation_post_changed")
        page.goto(base + "/#filter")
        page.locator("#fw-tab-training").click()
        form = page.locator("#fw-training form")
        expect(form.locator('[data-role="source"]')).to_contain_text("선택 VALID 2개")
        form.locator("[name=mode]").select_option("raw")
        form.locator("[name=start]").select_option("raw60")
        form.locator("[name=rounds]").fill("1")
        expect(form.get_by_label("실행 위치")).to_have_count(0)
        if observations is not None:
            observations.append(form.evaluate("el => el.outerHTML"))
        expect(form.get_by_label("학습이 끝나면 VALID 전체 평가")).to_have_count(0)
        form.get_by_role("button", name="학습 시작").click()
        page.get_by_role("dialog", name="학습 요청 확인").get_by_role("button", name="학습 시작").click()
        expect(form.locator("[data-role=notice]")).to_contain_text("로컬 제출")
        enabled = posts[-1][1]
        form.get_by_role("button", name="학습 시작").click()
        page.get_by_role("dialog", name="학습 요청 확인").get_by_role("button", name="학습 시작").click()
        expect(form.locator("[data-role=notice]")).to_contain_text("로컬 제출")
        # 처음값: CPU 스레드는 이 PC의 논리 CPU 수(위 /api/stage9 응답의 3), 창 캐시 상한은 2048 MiB.
        if form.locator("[name=threads]").input_value() != "3":
            raise AssertionError("single_training_threads_default")
        fixed = dict(source_kind="dataset",source_id="sample",profile="MTI2_COMMON_SPEC",name="",
                     batch=128,threads=3,cache_mib=2048,passes=1,validate_every=200,start="raw60")
        if enabled != posts[-1][1] or posts[-1] != (
                "/api/stage9/jobs",dict(fixed,rounds=1,mode="raw",features=False)):
            raise AssertionError("single_training_post_changed")
        page.goto(base + "/#filters")
        expect(page.locator("#ft-source-note")).to_contain_text("선택 VALID 2개")
        expect(page.get_by_label("실행 위치")).to_have_count(0)
        page.locator('#ft-start-options [value="calibrated60"]').uncheck()
        page.locator('#ft-start-options [value="raw60"]').check()
        if observations is not None:
            expect(page.locator("#ft-start")).to_be_enabled()
            observations.append(page.locator("#ft-form").evaluate("el => el.outerHTML"))
        expect(page.locator("#ft-evaluate")).to_have_count(0)
        page.locator("#ft-start").click()
        page.get_by_role("dialog", name="학습 요청 확인").get_by_role("button", name="학습 시작").click()
        expect(page.locator("#ft-create-error")).to_contain_text("로컬 제출")
        enabled = dict(posts[-1][1])
        enabled.pop("request_id")
        page.locator("#ft-start").click()
        page.get_by_role("dialog", name="학습 요청 확인").get_by_role("button", name="학습 시작").click()
        expect(page.locator("#ft-create-error")).to_contain_text("로컬 제출")
        path, request = posts[-1]
        if path != "/api/stage9/groups" or not JOB.fullmatch(request.pop("request_id", "")):
            raise AssertionError("group_training_route_changed")
        if enabled != request or request != dict(fixed,rounds=None,methods=["c3"],seed=[11, 12, 13]):
            raise AssertionError("group_training_post_changed")
        ctx.close()
    if len(posts) != (10 if observations is None else 5):
        raise AssertionError("extra_submissions")
    if observations is None:
        emit(event="done")


def main():
    config = json.loads(sys.stdin.readline())
    safe_state(config["shots"])
    driver = None
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(downloads_path=safe_state(config["shots"]), args=["--disable-background-networking"])
            try:
                if config.get("mode") == "off":
                    off_forms(browser,config)
                    return 0
                driver = Driver(config,browser)
                try:
                    driver.run()
                except Exception as exc:
                    if driver.current and not driver.current.is_closed():
                        if isinstance(exc, AssertionError) and "exposure" in str(exc):
                            driver.errors.append(str(exc))
                        try:
                            driver.shot(driver.current,"failure",failure=True)
                        except Exception:
                            pass
                    frames = [f.lineno for f in traceback.extract_tb(exc.__traceback__) if Path(f.filename) == Path(__file__)]
                    driver.save_retries()
                    diagnostics = {"result_retries":driver.result_retries,"phase":driver.phase, "error":type(exc).__name__, "driver_line":frames[-1] if frames else None,
                                   "guard":driver.errors[:1],"requests":list(driver.requests),"shots":driver.shots}
                    (driver.directory / "browser-requests.json").write_text(json.dumps(diagnostics),encoding="utf-8")
                    if driver.export and driver.export != driver.directory:
                        shutil.copyfile(driver.directory / "browser-requests.json", driver.export / "browser-requests.json")
                    emit(event="error", **diagnostics)
                    return 1
            finally:
                browser.close()
    except Exception as exc:
        if driver is None:
            emit(event="error",phase="browser_start",error=str(exc))
            return 1
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
