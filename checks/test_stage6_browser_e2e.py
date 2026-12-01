"""Drive two independent browser contexts and compare their observations with both ledgers."""
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
from queue import Empty, Queue
import re
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from checks.browser_env import browser_python, browser_environment
from checks.cluster_harness import network, PROVIDER, TrainingNode
from checks.stage5_privacy import inspect_credentials
from checks.stage0_runtime import PROJECT, safe_state
from checks.stage6_test_paths import check_paths


def query(path, sql, *args):
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro",uri=True)) as conn:
        return conn.execute(sql,args).fetchall()


@unittest.skipIf(sys.platform == "linux", "Linux 브라우저 실행은 7단계 범위 밖입니다.")
class BrowserAcceptance(unittest.TestCase):
    def test_off_forms_use_local_endpoints(self):
        from checks.stage0_runtime import live_server
        base = check_paths()
        with TemporaryDirectory(dir=base) as temp:
            root = safe_state(Path(temp))
            with live_server(root / "state") as server:
                config = dict(mode="off",base=f"http://127.0.0.1:{server.port}",shots=str(root / "downloads"))
                env = browser_environment()
                proc = subprocess.run([str(browser_python()),"-B",str(PROJECT / "checks/stage6_browser_driver.py")],
                                      input=json.dumps(config)+"\n",cwd=env["TEMP"],env=env,
                                      capture_output=True,text=True,encoding="utf-8",timeout=150)
                report = json.loads(proc.stdout)
                self.assertEqual(report.get("event"),"done",report.get("error"))
                self.assertEqual(proc.returncode,0)

    def test_enroll_place_view_and_download(self):
        base = check_paths()
        python = browser_python()
        env = browser_environment()
        subprocess.run([str(python),"-B","-c","from playwright.sync_api import sync_playwright\n"
                        "with sync_playwright() as p: p.chromium.launch().close()"],env=env,cwd=env["TEMP"],check=True,timeout=60)
        browser_hashes = {}
        original_inspect = TrainingNode.inspect
        node_start = TrainingNode.start
        def start(node, *args, **kwargs):
            if node.number in (1,3):
                with (node.temp / "sitecustomize.py").open("a",encoding="utf8",newline="\n") as stream:
                    stream.write("\nif 'stage2_web.server' in sys.orig_argv:\n"
                                 "    from checks.stage6_browser_results import observe_native_download_errors\n"
                                 "    observe_native_download_errors(temp)\n")
            return node_start(node,*args,**kwargs)

        def inspect(node, payload, needles, location, grant_hashes=()):
            original_inspect(node,payload,needles,location,grant_hashes)
            # Rendered operator credentials use the same base64url/hex text alphabet as enrollment challenges.
            if browser_hashes:
                inspect_credentials(payload,{"challenge":browser_hashes},"browser operator credentials")
        with (patch.object(TrainingNode,"inspect",inspect), patch.object(TrainingNode,"start",start),
              TemporaryDirectory(dir=base) as folder,
              network("real","single",41,{},pending_node=3) as net):
            shots = safe_state(Path(folder) / "shots")
            shots.mkdir()
            first,second,third,fifth = [net.nodes[i] for i in (1,2,3,5)]
            aid = net.prepare_input()
            endpoint = first.agent()["endpoint"]
            ports = {n.port for n in net.nodes.values()} | {int(endpoint.rsplit(":",1)[1])}
            for n in (first,second,fifth):
                ports.add(n.ok("provider")["port"])
            cfg = dict(login1=(first.keys / "operator-login.txt").read_text("utf-8").strip(),
                       login3=(third.keys / "operator-login.txt").read_text("utf-8").strip(),
                       label3="3번",endpoint=endpoint,node1=net.ids[1],node2=net.ids[2],node5=net.ids[5],
                       asset_id=aid,asset_bytes=sum(row["bytes"] for rows in net.oracles[aid].values() for row in rows),
                       shots=str(shots),forbidden_ports=sorted(ports),secrets=list(first.secrets),
                       audit_dirs=[str(n.temp) for n in net.nodes.values()],
                       download_observers={str(n.port):str(n.temp) for n in (first,third)},
                       own_ports1=[first.port,first.ok("provider")["port"],int(endpoint.rsplit(":",1)[1])],
                       own_ports3=[third.port])
            for n,i in ((first,1),(third,3)):
                cfg["paths"+str(i)] = [str(p) for p in (n.cluster,n.keys,n.cluster/"cache",n.cluster/"backups")]
            bus = Queue()
            proc = subprocess.Popen([str(python),"-B",str(PROJECT/"checks/stage6_browser_driver.py")],
                                    cwd=env["TEMP"],env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                                    text=True,encoding="utf-8",bufsize=1)
            def receive():
                for line in proc.stdout:
                    try:
                        bus.put(json.loads(line))
                    except ValueError:
                        break
                bus.put(None)
            reader = Thread(target=receive,daemon=True)
            reader.start()
            def send(message):
                proc.stdin.write(json.dumps(message)+"\n")
                proc.stdin.flush()
            try:
                send(cfg)
                while True:
                    try:
                        event = bus.get(timeout=1000)
                    except Empty:
                        self.fail("브라우저 단계 시간 초과")
                    if not event:
                        self.fail("브라우저 드라이버가 결과를 보내기 전에 종료했습니다.")
                    if event.get("event") == "operator_digest":
                        length = event["size"]
                        if length not in (43,64) or not re.fullmatch("[0-9a-f]{64}",event["sha256"]):
                            self.fail("브라우저 자격 감사 지문 형식 불일치")
                        browser_hashes.setdefault(length,set()).add(bytes.fromhex(event["sha256"]))
                    elif event.get("event") == "enrolled":
                        nid = third.ok("status")["node_id"]
                        self.assertEqual(event["node_id"],nid)
                        net.ids[3] = nid
                        port = third.ok("provider",PROVIDER)["port"]
                        send({"provider_port":port,"ok":True,"forbidden_ports":[port]})
                    elif event.get("event") == "done":
                        break
                    else:
                        self.fail("브라우저 단계 실패. 단계 스크린샷과 요청 진단을 확인하세요.")
                self.assertEqual(proc.wait(timeout=15),0)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(15)
                proc.stdin.close()
                reader.join(5)
                proc.stdout.close()
                # Browser logins rotate these protected files again. Include the replacement in every node's audit.
                for node in (first,third):
                    node.remember_login()
            self.assertEqual(event["nodes"],{str(i):nid for i,nid in net.ids.items()})
            self.assertTrue(event["shots"])
            self.assertGreaterEqual(event["result_retries"],0)
            self.assertGreaterEqual(len(browser_hashes.get(43,())),3)  # Two fresh cookies and the UI invitation.
            self.assertGreaterEqual(len(browser_hashes.get(64,())),2)  # Both operator CSRF values.
            for name,node in (("generation",second),("training",third)):
                row = event[name]
                job = first.ok("jobs/"+row["job_id"])
                self.assertEqual(job["status"],"succeeded")
                self.assertEqual(job["target_node_id"],net.ids[node.number])
                self.assertEqual([(a["attempt_id"],a["local_id"]) for a in job["attempts"]],
                                 [(row["attempt_id"],row["local_id"])])
                self.assertEqual(query(node.cluster/"agent.sqlite3","SELECT attempt_id,local_id FROM execution_inbox "
                                       "WHERE job_id=?",row["job_id"]),[(row["attempt_id"],row["local_id"])])
                self.assertTrue(row["asset_ids"])
                for asset in row["asset_ids"]:
                    self.assertTrue(query(first.cluster/"coordinator.sqlite3","SELECT 1 FROM assets WHERE asset_id=?",asset))
                folder = node.state/("runtime/jobs" if name=="generation" else "runs/web_stage9")/row["local_id"]
                self.assertTrue(re.fullmatch("[0-9a-f]{32}",row["local_id"]))
                file = folder/"results.zip" if name=="generation" else next(
                    p for p in (folder/"best.pt",folder/"pretrain_selected.pt") if p.is_file())
                self.assertEqual(sha256(file.read_bytes()).hexdigest(),row["sha256"])
            group = event["group"]
            detail = first.ok("jobs/" + group["job_id"])
            self.assertEqual((detail["kind"],detail["status"],detail["target_node_id"]),
                             ("train_group","succeeded",net.ids[3]))
            self.assertEqual([(a["attempt_id"],a["local_id"]) for a in detail["attempts"]],
                             [(group["attempt_id"],group["local_id"])])
            self.assertEqual(query(third.cluster/"agent.sqlite3","SELECT attempt_id,local_id FROM execution_inbox WHERE job_id=?",
                                   group["job_id"]),[(group["attempt_id"],group["local_id"])])
            # Node 1 imported the c4 model trained on node 3; the copy in its runs folder is the same file.
            imported = event["imported"]
            copied = first.state / "runs" / "cluster" / imported["asset_id"][:32] / "best.pt"
            self.assertEqual(sha256(copied.read_bytes()).hexdigest(), imported["sha256"])
            self.assertEqual(query(first.cluster/"agent.sqlite3","SELECT kind,local_id FROM cluster_imports WHERE asset_id=?",
                                   imported["asset_id"]),[("training_result","cluster/" + imported["asset_id"][:32])])
            children = {c["method"]:c for c in detail["result"]["children"]}
            self.assertEqual(set(children),{"c2","c4","c5"})
            self.assertEqual(set(group["children"]),set(children))
            for method, observed in group["children"].items():
                child = children[method]
                self.assertEqual(child["dependency_only"], method == "c2")
                self.assertEqual(child["depends_on"], None if method == "c2" else children["c2"]["local_id"])
                self.assertEqual((observed["local_id"],observed["asset_id"],observed["sha256"]),
                                 (child["local_id"],child["result_asset_id"],child["checkpoint_sha256"]))
                self.assertTrue(query(first.cluster/"coordinator.sqlite3","SELECT 1 FROM assets WHERE asset_id=?",observed["asset_id"]))
                model = third.state / "runs" / "web_stage9" / observed["local_id"] / (
                    "pretrain_selected.pt" if method == "c2" else "best.pt")
                self.assertEqual(sha256(model.read_bytes()).hexdigest(),observed["sha256"])
