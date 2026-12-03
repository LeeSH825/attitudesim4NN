"""Install the real release payload and exercise migrations, rollback and offline mode."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest
from zipfile import ZipFile

from checks.stage0_runtime import PROJECT, generation_payload, safe_state
from checks.stage6_test_paths import check_paths
from checks.test_stage1_cluster_e2e import READY_TRAINING, Node, wait_for
from checks.test_stage2_inventory_e2e import completed, isolate_caches, support_source
from checks.test_stage3_transfer_e2e import PROVIDER
from checks.test_stage4_jobs_e2e import short_generation

TAGS = ("v1.0.0","v1.1.0","v1.2.0")
REPO = "example/orbit-studio"

# Installed code reads the fixture release API. Other site packages come from the application venv.
SUPPORT = """
import io,json,os
from pathlib import Path

def release_api(path, *, binary=False):
    base = Path(os.environ['ORBIT_FIXTURE_RELEASES'])
    if not path.startswith('/repos/example/orbit-studio/releases/'):
        raise ValueError('unexpected fixture route')
    name = path.rsplit('/',1)[1]
    if name == 'latest':
        name = (base/'latest').read_text('ascii')
    return (base/(name+('.zip' if binary else '.json'))).open('rb')
"""
SITE = """
import os,sys,pathlib,_thread,time,threading
from fixture_api import release_api
if pathlib.Path('release.json').is_file():
    sys.path.insert(0,str(pathlib.Path.cwd()))
    from orbit_update import client
    client._api = release_api
if os.environ.get('ORBIT_STUDIO_STATE_DIR') == os.environ.get('ORBIT_FIXTURE_STATE'):
    def stop():
        marker = pathlib.Path(os.environ['ORBIT_FIXTURE_STOP'])
        while not marker.exists(): time.sleep(.1)
        _thread.interrupt_main()
    threading.Thread(target=stop,daemon=True).start()
""" + READY_TRAINING


def snapshot(folder):
    return {p.relative_to(folder).as_posix():(hashlib.sha256(p.read_bytes()).digest(),p.stat().st_mtime_ns)
            for p in folder.rglob("*") if p.is_file()}


def releases(folder):
    from scripts.build_release import app_files,write_entry
    files = [(p.relative_to(PROJECT).as_posix(),p.read_bytes()) for p in app_files()]
    model = io.BytesIO()
    with ZipFile(model,"w") as archive:
        write_entry(archive,"runs/baseline/stub.pt",b"release model fixture")
    for version,tag in enumerate(TAGS):
        payload = io.BytesIO()
        with ZipFile(payload,"w") as archive:
            for name,data in files:
                if name == "stage2_web/cluster/agent.py" and version:
                    sql = "CREATE TABLE fixture_upgrade(stamp INTEGER);" if version == 1 else "INVALID SQL;"
                    data += f"\nAGENT_MIGRATIONS += ({sql!r},)\n".encode()
                    if version == 2:
                        data += b"AGENT_MIGRATIONS += ('INVALID SQL;',)\n"
                write_entry(archive,"my_filter/"+name,data)
            record = dict(tag=tag,repository=REPO,models_tag=TAGS[0],models_asset="my_filter-models.zip")
            write_entry(archive,"my_filter/release.json",json.dumps(record).encode())
        resources = [("my_filter-release.zip",payload.getvalue())]
        if not version:
            resources.append(("my_filter-models.zip",model.getvalue()))
        assets = []
        for index,(name,data) in enumerate(resources):
            aid = version*10+index+1
            (folder/f"{aid}.zip").write_bytes(data)
            assets.append(dict(id=aid,name=name,digest="sha256:"+hashlib.sha256(data).hexdigest(),
                               size=len(data),state="uploaded"))
        (folder/(tag+".json")).write_text(json.dumps(dict(tag_name=tag,draft=False,prerelease=False,assets=assets)),"utf-8")


def fixture_launcher(root, mode):
    root = safe_state(root)
    tag = json.loads((root/"current.json").read_bytes())["tag"]
    app = root/"versions"/tag/"my_filter"
    sys.path.insert(0,str(app))
    from fixture_api import release_api
    from orbit_update import launcher
    launcher.client._api = release_api
    launcher._environment = lambda *_: Path(sys.executable)
    original = launcher._app_env
    def server_env(root):
        env = original(root)
        env.pop("PYTHONNOUSERSITE",None)  # The supplied app interpreter obtains platformdirs from its user site.
        env["PYTHONPATH"] = os.environ["ORBIT_FIXTURE_SUPPORT"]
        return env
    launcher._app_env = server_env
    check = launcher._preflight
    def measured(root, app):
        before = snapshot(root/"state")
        try:
            return check(root,app)
        finally:
            if snapshot(root/"state") != before:
                raise AssertionError("사전 검사가 실제 상태 파일을 변경했습니다.")
            (root/("preflight-"+app.parent.name+".checked")).touch()
    launcher._preflight = measured
    os.environ.pop("ORBIT_STUDIO_CLUSTER_MODE",None)
    sys.argv = ["start.py","--port","0","--no-browser"]
    if mode == "off":
        os.environ["ORBIT_STUDIO_CLUSTER_MODE"] = "off"
    raise SystemExit(launcher.main(root))


class Installed(Node):
    def start_installed(self,expected,choice="default"):
        real_popen = subprocess.Popen
        def start(command,**kwargs):
            env = kwargs["env"]
            env["PYTHONPATH"] = os.pathsep.join((str(PROJECT),str(self.temp)))
            # The test runner has its own stop protocol. Only the server should receive the stop flag.
            env["ORBIT_STUDIO_STATE_DIR"] = str(self.root/"runner")
            env["ORBIT_FIXTURE_STATE"] = str(self.state)
            env["ORBIT_FIXTURE_STOP"] = str(self.root/"stop")
            env["ORBIT_FIXTURE_SUPPORT"] = str(self.temp)
            return real_popen([command[0],"-B","-m","checks.test_stage6_update_e2e",str(self.install),choice],**kwargs)
        with patch.object(subprocess,"Popen",side_effect=start):
            super().start(expected,direct_python=True)


@unittest.skipUnless(os.name == "nt", "Windows 설치기와 업데이트 실행기 E2E")
class InstalledUpgrade(unittest.TestCase):
    def test_release_survives_good_and_failed_migration(self):
        from orbit_update import launcher
        with TemporaryDirectory(dir=check_paths()) as tmp:
            parent = safe_state(tmp)
            first = Node(parent,1,set())
            node = Installed(parent,2,first.secrets)
            node.install = safe_state(node.root/"install")
            node.state = safe_state(node.install/"state")
            node.cluster = node.state/"runtime/cluster"
            fixtures = safe_state(parent/"releases")
            fixtures.mkdir()
            releases(fixtures)
            for n in (first,node):
                isolate_caches(n,support_source())
            (node.temp/"fixture_api.py").write_bytes(SUPPORT.encode())
            (node.temp/"sitecustomize.py").write_bytes(SITE.encode())
            node.extra_env["ORBIT_FIXTURE_RELEASES"]=str(fixtures)
            def fixture_api(path, *, binary=False):
                return (fixtures/(path.rsplit("/",1)[-1]+(".zip" if binary else ".json"))).open("rb")
            installed_env = launcher._app_env(node.install)
            installed_env.pop("PYTHONNOUSERSITE",None)
            with patch.object(launcher.client,"_api",side_effect=fixture_api), patch.object(
                    launcher,"_app_env",return_value=installed_env), patch.object(
                    launcher,"_environment",return_value=Path(sys.executable)):
                launcher.install(node.install,REPO,TAGS[0])
            (fixtures/"latest").write_text(TAGS[1],"ascii")
            try:
                first.start(direct_python=True)
                node.start_installed("on")
                network = first.ok("network",dict(PROVIDER,name="설치 시험",label="조정자"))
                entry = node.ok("join",dict(label="설치 노드",endpoint=network["endpoint"],
                        ca_fingerprint=network["ca_fingerprint"],invite_code=first.invite()["invite_code"]))
                first.ok("approve",dict(enrollment_id=entry["enrollment_id"],permissions=["read","execute","submit","serve"]))
                nid = wait_for("설치 노드 가입",lambda:node.ok("status").get("node_id"),60)
                cert = node.agent()["certificate"]
                first.ok("provider",PROVIDER)
                first.ok("shares",{"selected":[dict(scope="generation",local_id=None,enabled=True)]})
                local = first.ok("/api/jobs",dict(generation_payload(),name="설치 시험 입력"))["id"]
                completed(first,"/api/jobs/"+local)
                first.ok("rescan",{})
                def shared():
                    return next((r for r in node.ok("catalog?kind=dataset")["assets"]
                                 if any(a["local_id"]==local for a in r["aliases"])),None)
                aid = wait_for("설치 노드 목록 동기화",shared,100)["asset_id"]
                node.ok("transfers",{"asset_id":aid})
                wait_for("검증 사본",lambda:any(i["asset_id"]==aid for i in node.ok("cache")["items"]),160)
                cache = safe_state(Path(node.ok("status")["cache_dir"]))/"objects"/aid
                bytes_before = snapshot(cache)
                jid = first.ok("jobs",dict(kind="generate",target_node_id=nid,
                    params=dict(name="설치본 실행",document=short_generation())))["job_id"]
                done = wait_for("설치본 작업",lambda:(r if (r:=first.ok("jobs/"+jid))["status"]=="succeeded" else None),180)
                local_id = done["attempts"][0]["local_id"]
                old_schema = node.ok("status")["deployment"]["agent_schema"]
                self.assertEqual(node.ok("/api/updates/request",{"tag":TAGS[1]})["pending"],TAGS[1])
                node.stop()
                node.start_installed("on")
                self.assertEqual(json.loads((node.install/"current.json").read_bytes())["tag"],TAGS[1])
                self.assertTrue((node.install/("preflight-"+TAGS[1]+".checked")).is_file())
                self.assertEqual(node.ok("status")["deployment"]["agent_schema"],old_schema+1)
                self.assertTrue(node.agent()["certificate"]==cert)
                self.assertEqual(node.agent()["node_id"],nid)
                def resumed():
                    return next((n for n in first.ok("nodes")["nodes"] if n["node_id"]==nid and
                                 (n.get("capabilities") or {}).get("app_version")==TAGS[1]),None)
                self.assertFalse(wait_for("업데이트 후 heartbeat",resumed,70)["duplicate_session"])
                self.assertEqual(shared()["asset_id"],aid)
                self.assertEqual(snapshot(cache),bytes_before)
                self.assertEqual(node.ok("jobs/"+jid)["attempts"],done["attempts"])
                self.assertEqual(node.ok("/api/jobs/"+local_id)["status"],"done")
                node.stop()
                node.start_installed("off","off")
                self.assertEqual(node.ok("status"),{"enabled":False})
                self.assertEqual(node.ok("/api/jobs/"+local_id)["status"],"done")
                (fixtures/"latest").write_text(TAGS[2],"ascii")
                node.ok("/api/updates/request",{"tag":TAGS[2]})
                node.stop()
                node.start_installed("on")
                self.assertEqual(json.loads((node.install/"current.json").read_bytes())["tag"],TAGS[1])
                self.assertTrue((node.install/("preflight-"+TAGS[2]+".checked")).is_file())
                self.assertEqual(node.agent()["node_id"],nid)
            finally:
                try:
                    node.stop()
                finally:
                    first.stop(force=True)


if __name__ == "__main__" and len(sys.argv)==3:
    fixture_launcher(Path(sys.argv[1]),sys.argv[2])
