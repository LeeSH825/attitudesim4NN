"""Chromium에서 분산 저장 확인과 원본 사본의 상태를 확인한다."""
import subprocess
import unittest
from urllib.parse import urlsplit

from checks.browser_env import ROOT, browser_environment, browser_python


class CollectionCopyBrowser(unittest.TestCase):
    def test_remote_storage_and_copy(self):
        proc = subprocess.run([str(browser_python()), "-B", "-m", "checks.test_collection_copy_browser"],
                              cwd=ROOT, env=browser_environment(), capture_output=True,
                              encoding="utf8", errors="replace", timeout=95)
        self.assertEqual(proc.returncode,0,proc.stderr[-2200:])


def drive():
    from playwright.sync_api import expect, sync_playwright
    node = dict(node_id="node", label="생성 PC",display_no=2,state="online",permissions=["execute","serve"],
                capabilities=dict(protocol_version=1, job_kinds=["collection","generate","generate_batch"],
                                  slots=dict(generate=dict(total=1,used=1),train=dict(total=1,used=0))))
    source = dict(id="1"*32, source="workbench",origin_node_id="node",batch_id="2"*32,batch_name="시험 배치",
                  batch_index=1,manifest_sha256="a"*64, split_sha256="b"*64,window_count=2)
    counts = {k:dict(groups=int(k=="TRAIN"),datasets=int(k=="TRAIN"),windows=2*int(k=="TRAIN"))
              for k in ("TRAIN","VALID","TEST")}
    preview = dict(ratios=dict(TRAIN=100,VALID=0,TEST=0),counts=counts,can_save=True,preview_token="d"*64,
                   warnings=["기존 묶음이 학습 입력에서 빠집니다."],members=[dict(id=source["id"],split="TRAIN")],
                   groups=[dict(dataset_ids=[source["id"]],split="TRAIN")])
    jobs = []

    def route_request(route):
        path = urlsplit(route.request.url).path
        if path == "/":
            route.fulfill(content_type="text/html",body='<meta charset="utf-8"><main id="dataset-collections"></main>'
                '<form><button type="button" id="submit">생성</button></form><section id="result"></section>')
            return
        if path == "/api/cluster/jobs":
            jobs.append(route.request.post_data_json)
            response = dict(job_id=str(len(jobs)).zfill(32))
        elif path.startswith("/api/cluster/jobs/"):
            if path.endswith("/home-copy"):
                response = dict(state="transferring",received_bytes=12,total_bytes=50)
            else:
                issued = jobs[int(path.rsplit("/",1)[-1])-1]
                response = dict(status="succeeded",result={"list":dict(sources=[source]),"preview":dict(preview=preview),
                    "create":dict(collection_id="3"*32)}.get(issued["params"].get("action"),{}))
        else:
            response = {"/api/cluster/status":dict(enabled=True,network=True,session=True,node_id="self"),
                "/api/cluster/nodes":dict(nodes=[node,dict(node,node_id="old",capabilities=dict(job_kinds=[]))]),
                "/api/cluster/catalog":dict(assets=[]),"/api/cluster/session":{},
                "/api/batches":dict(batches=[]),"/api/collections":dict(collections=[]),
                "/api/collections/sources":dict(sources=[])}.get(path,{})
        route.fulfill(json=response)

    with sync_playwright() as driver, driver.chromium.launch() as browser:
        page = browser.new_page(locale="ko-KR")
        page.route("**/*",route_request)
        page.goto("https://ui.invalid/")
        page.evaluate("""() => {
          Object.assign(window, {get:id=>document.getElementById(id), esc:String, ico:()=>"", fmt:String,
            paintIcons:()=>{}, displayTag:v=>v||"", labelFor:v=>v||"", durationText:()=>"",
            api:async(url,opts)=>(await fetch(url,opts)).json(), ClusterHelp:{mark:n=>n},
            ClusterNodes:{initialStatus:Promise.resolve({enabled:true})},
            BatchRecords:{list:()=>({row:()=>"",render:(el,html)=>el.innerHTML=html}),pager:()=>""},
            GracefoTestEvaluation:{mount:()=>{}}, Disturbances:{badge:()=>"",mountReplay:()=>({choice:()=>true})}});
        }""")
        for name in ("model-evaluation","cluster-results","cluster-placement","dataset-collections"):
            page.add_script_tag(path=ROOT/"stage2_web/static"/(name+".js"))
        for kind, checked in (("generate",False),("generate_batch",True)):
            page.evaluate("""async kind => {
              const b=get('submit'), data=ClusterPlacement.mount(b,kind);
              await data.ready; data.target.value='node';
              const cfg={orbit_source:'elements',duration_s:80};
              await ClusterPlacement.intercept(b,kind==='generate'?cfg:{base_config:cfg,count:3,replicas:1,duration_s:80});
            }""",kind)
            dialog = page.get_by_role("dialog")
            check = dialog.get_by_role("checkbox", name="이 PC로 가져오기")
            expect(check).not_to_be_checked()
            expect(dialog.get_by_text("생성 자료 위치: 생성 PC에 보관",exact=True)).to_be_visible()
            if checked:
                check.check()
                expect(dialog).to_contain_text("생성 PC에 보관, 끝나면 이 PC로 가져옴")
            dialog.get_by_role("button",name="제출",exact=True).click()
            expect(dialog).to_have_count(0)
            assert jobs[-1]["home_copy"] == checked
        page.evaluate("() => {location.hash='collections';return DatasetCollections.open()}")
        expect(page.locator("#dc-origin option")).to_have_count(2)
        page.locator("#dc-origin").select_option("node")
        group = page.locator("[data-group]")
        group.check()
        page.locator("#dc-origin").select_option("")
        expect(page.locator("#dc-status")).to_contain_text("섞을 수 없습니다")
        page.locator("#dc-name").fill("저장 시험")
        page.locator("#dc-preview-button").click()
        expect(page.locator("#dc-preview")).to_contain_text(preview["warnings"][0])
        page.locator("#dc-save").click()
        dialog = page.get_by_role("dialog")
        expect(dialog.get_by_role("checkbox")).not_to_be_checked()
        dialog.get_by_role("checkbox").check()
        expect(dialog).to_contain_text("생성 PC에 보관, 끝나면 이 PC로 가져옴")
        dialog.get_by_role("button",name="제출",exact=True).click()
        expect(page.locator("#dc-status")).to_contain_text("묶음을 저장했습니다")
        assert jobs[-1]["home_copy"] and jobs[-1]["params"]["preview_token"] == preview["preview_token"]
        result = page.locator("#result")
        def show(state, requested=False, asset=True):
            page.evaluate("""([state,requested,asset]) => {
              const c=get('result'); c.replaceChildren();
              ClusterResults.locationInfo(c,{job_id:'job',kind:'generate',target_node_id:'node',status:'succeeded',
                result:{assets:asset?{original_copy:'copy'}:{}},home_copy:{state,requested,received_bytes:12,total_bytes:50,detail:'연결 끊김'}});
            }""",[state,requested,asset])
        show("idle",asset=False)
        expect(result).to_contain_text("생성 자료 위치: 생성 PC에 보관")
        expect(result.get_by_role("button")).to_have_count(0)
        show("idle")
        result.get_by_role("button",name="이 PC로 가져오기").click()
        expect(result).to_contain_text("이 PC로 가져오는 중 · 12 / 50 바이트")
        show("failed",True)
        expect(result).to_contain_text("끝나면 이 PC로 가져옴")
        expect(result).to_contain_text("실패 · 연결 끊김")
        result.get_by_role("button",name="다시 시도").click()
        expect(result).to_contain_text("이 PC로 가져오는 중")
        show("complete",True)
        expect(result).to_contain_text("이 PC로 가져오기 완료")


if __name__ == "__main__":
    drive()
