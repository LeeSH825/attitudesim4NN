"""Four independent Windows web nodes, isolated scientific inputs and training acceptance."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
from functools import partial
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import time
import traceback
import unittest

from checks.stage0_runtime import PROJECT, generation_payload, safe_state, training_generation_payload
from checks.stage4_privacy import inspect_live_jobs
from checks.test_stage1_cluster_e2e import LOCAL, Node, wait_for
from checks.test_stage2_inventory_e2e import (
    canonical, completed, failure_evidence, instrument_node, isolate_caches, logged_tail, support_source,
)
from checks.test_stage3_transfer_e2e import PROVIDER, RATIOS, meter
from checks.test_stage4_jobs_e2e import FAULTS, JobNode, cleanup_tree

BUDGET = dict(start="raw60", batch=1, threads=1, cache_mib=16, pretrain_updates=1, passes=1, rounds=1, validate_every=1)
PROFILE = "MTI2_COMMON_SPEC"
CHECK = unittest.TestCase()


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line] if path.is_file() else []


def preflight():
    for key in ("ORBIT_STUDIO_STATE_DIR", "ORBIT_STUDIO_CLUSTER_KEY_DIR", "ORBIT_STUDIO_CLUSTER_CACHE_DIR"):
        if key in os.environ or key == "ORBIT_STUDIO_STATE_DIR":
            safe_state(os.environ.get(key))
    return safe_state(os.environ["TEMP"])


class PrivateDiagnostics(Exception):
    """A failed audit invalidates all locally collected diagnostic output."""


def audit_outputs(nodes, report, error):
    try:
        grant_hashes = set()
        for node in nodes:
            evidence = safe_state(node.temp / "secret-digests")
            if evidence.exists():
                grant_hashes.update(evidence.read_text("ascii").split())
        public = canonical(report)
        diagnostic = ("".join(traceback.format_exception(error)).encode("utf-8") if error else b"")
        if nodes:
            public_needles = set().union(*(node.needles() for node in nodes))
            # TrainingNode.inspect also checks the enrollment proofs observed by all peers.
            nodes[0].inspect(public, public_needles, "시험 보고서", grant_hashes)
            # Assertion tracebacks can legitimately name our scratch directories.
            credentials = {b"PRIVATE KEY-----", b"orbit-studio-transfer-grant/1",
                           *(s.encode() for node in nodes for s in node.secrets)}
            nodes[0].inspect(diagnostic, credentials, "실패 진단", grant_hashes)
        for node in nodes:
            node.inspect_state()
    except BaseException:
        report.clear()
        message = "비공개 값 검사를 통과하지 못해 수집한 진단을 폐기했습니다."
        report.update(passed=False, failure=message)
        raise PrivateDiagnostics(message) from None


class TrainingNode(JobNode):
    def inspect_credentials(self, payload, location):
        from checks.stage5_privacy import credential_digests, inspect_credentials
        registry = getattr(self, "_enrollment_registry", None)
        inspect_credentials(payload, credential_digests(self.peers) if registry is None else registry, location)

    def inspect(self, payload, needles, location, grant_hashes=()):
        super().inspect(payload, needles, location, grant_hashes)
        self.inspect_credentials(payload, location)

    def inspect_state(self):
        from checks.stage5_privacy import credential_digests
        self._enrollment_registry = credential_digests(self.peers)
        try:
            super().inspect_state()
        finally:
            self._enrollment_registry = None

    def raw(self, action, data=None, csrf=True):
        code, reply = super().raw(action, data, csrf)
        if action.split("?")[0].split("/")[0] in ("transfers", "cache", "provider"):
            public = canonical(reply)
            if any(field in public for field in (b'"grant":', b'"signature":', b'"challenge":')):
                raise AssertionError("전송 웹 응답에 비공개 인증 필드가 있습니다.")
            self.job_responses.add(public)
        return code, reply

    def ok(self, action, data=None):
        repeatable = data is None or action == "jobs" and isinstance(data, dict) and bool(data.get("request_id"))
        deadline = time.monotonic() + 45
        while True:
            try:
                code, reply = self.raw(action, data)
            except (TimeoutError, ConnectionError):
                if not repeatable or time.monotonic() >= deadline:
                    raise
                continue
            if 200 <= code < 300:
                return reply
            if (not repeatable or code != 503 or reply.get("reason") not in
                    ("coordinator_unreachable", "coordinator_unavailable", "submission_unconfirmed")
                    or time.monotonic() >= deadline):
                raise AssertionError(f"{self.number}번 {action} HTTP {code} {reply.get('reason')}")
            time.sleep(.25)

    def start(self, mode="on"):
        # Force termination targets this test's base-interpreter process directly.
        self.server_process = None
        Node.start(self, mode, direct_python=True)


class Network:
    def __init__(self, mode, fixture, seed, report):
        self.mode, self.fixture, self.seed, self.report = mode, fixture, seed, report
        self.nodes, self.ids, self.sources, self.oracles, self.splits = {}, {}, {}, {}, {}
        self.file_origins = {}
        self.shares = []

    def body(self, kind, asset, target=3, **settings):
        cfg = dict(BUDGET, name="A 학습", source=dict(asset_id=asset, kind=self.sources[asset][0]), profile=PROFILE)
        cfg.update({"methods": ["c4", "c5"]} if kind == "train_group" else {"mode": "raw", "features": False})
        return dict(request_id=secrets.token_hex(16), target_node_id=self.ids[target], kind=kind, params=dict(cfg, **settings))

    def finish(self, node, jid, expected="succeeded"):
        def poll():
            detail = node.ok("jobs/" + jid)
            if detail["status"] not in ("failed", "cancelled", "succeeded"):
                return None
            if detail["status"] != expected:
                a = detail["attempts"][-1] if detail["attempts"] else {}
                target = next(n for i,n in self.nodes.items() if self.ids[i] == detail["target_node_id"])
                errors = []
                for log in (target.state / "runtime/stage9").glob("*/worker.log"):
                    errors.append(failure_evidence("", log.read_bytes()[-12000:].decode("utf-8","replace")))
                raise AssertionError(f"{detail['kind']} {detail['status']} {a.get('reason')} {detail['events'][-1:]} {errors}")
            return detail
        result = wait_for("작업 종료 " + jid, poll, 930)
        self.report.setdefault("attempts", []).append({k:result[k] for k in (
            "request_id","job_id","kind","request_sha256","status","attempts","events","result")})
        return result

    def catalog(self, node, kind):
        cursor = None
        rows = []
        while True:
            url = "catalog?kind=" + kind + "&limit=200"
            page = node.ok(url + ("&cursor=" + cursor if cursor else ""))
            rows.extend(page["histories"] if kind in ("generation","training") else page["assets"])
            cursor = page["next_cursor"]
            if not cursor:
                return rows

    def prepare_input(self, seed=None):
        seed = self.seed if seed is None else seed
        fifth = self.nodes[5]
        cfg = training_generation_payload() if self.fixture == "single" else generation_payload()
        cfg["stage3"]["seed"] = seed
        if self.fixture == "single":
            key = fifth.ok("/api/jobs", dict(cfg,name="A"))["id"]
            completed(fifth,"/api/jobs/" + key)
            kind = "dataset"
            lock = read(fifth.state / "runtime/jobs" / key / "data/stage3/split_lock.json")
            CHECK.assertEqual([lock[k] for k in ("train","guard","validation_selection_ids")], [list(range(5)), [5, 8], [6, 7]])
            CHECK.assertEqual(lock["test"], [9])
            splits = {(None,i):label for label,field in (("TRAIN","train"),("VALID","validation_selection_ids"),
                      ("GUARD","guard"),("TEST","test")) for i in lock[field]}
            keys = [key]
            share = dict(scope="generation", local_id=key)
        else:
            from checks.test_stage3_transfer_e2e import PROFILES
            opts = fifth.ok("/api/options")["choices"]["stage3_sensor_model"]
            opts["profiles"] = {p:opts["profiles"][p] for p in PROFILES}
            for p in opts["profiles"].values():
                for ch in ("gyro", "mag"):
                    p[ch]["use_temperature"] = False
            del cfg["stage3"]["sensors"]
            cfg["stage3"].update(sensor_model=opts, profiles=PROFILES)
            batch = fifth.ok("/api/batches", dict(name="묶음 A", base_config=cfg, duration_s=80, window_s=80,
                              count=3, replicas=1, spacing_s=86400, ratios=RATIOS))
            key = completed(fifth, "/api/batches/" + batch["id"])["collection_id"]
            collection = fifth.ok("/api/collections/" + key)
            CHECK.assertEqual([collection["counts"][s]["groups"] for s in RATIOS], [1,1,1])
            keys = [m["id"] for m in collection["members"] if m["split"] != "TEST"]
            splits = {(m["id"], w["id"]):m["split"] for m in collection["members"] for w in m["windows"]}
            share = dict(scope="collection",local_id=key)
            kind = "collection"
        self.shares.append(share)
        fifth.ok("shares", {"selected":self.shares})
        fifth.ok("rescan", {})
        def listed():
            return next((a for a in self.catalog(self.nodes[3 if 3 in self.ids else 1], kind) if any(
                alias["origin_node_id"] == self.ids[5] and alias["local_id"] == key for alias in a["aliases"])), None)
        asset = wait_for("고정 입력 공유", listed, 120)
        oracles, deps = {}, {}
        from checks.stage5_peer import observed_dataset_oracle, test_windows_oracle
        for member in keys:
            aid, wire = observed_dataset_oracle(self, fifth, member)
            oracles[aid] = json.loads(wire)["files"]
            deps[member] = aid
        if kind == "collection":
            payload = (fifth.state / "runtime/collections" / key / "manifest.json").read_bytes()
            files = [dict(path="manifest.json",bytes=len(payload),sha256=sha256(payload).hexdigest())]
            aid = sha256(canonical(dict(format="orbit-studio-asset/1",kind=kind,schema=collection["schema"],
                                        dependencies=deps,files=files))).hexdigest()
            oracles[aid] = files
        CHECK.assertEqual(asset["asset_id"], aid)
        if "TEST" in splits.values():
            test_id, files = test_windows_oracle(fifth, kind, key, splits)
            catalog_node = self.nodes[3 if 3 in self.ids else 1]
            def listed_test():
                return next((a for a in self.catalog(catalog_node, "test_windows") if any(
                    alias["origin_node_id"] == self.ids[5] and alias["local_id"] == key
                    and alias["summary"]["source_asset_id"] == aid for alias in a["aliases"])), None)
            CHECK.assertEqual(wait_for("TEST 창 공유", listed_test, 120)["asset_id"], test_id)
            oracles[test_id] = files
        self.sources[aid], self.oracles[aid], self.splits[aid] = (kind,key), oracles, splits
        self.report.setdefault("inputs",[]).append(dict(expected_asset_id=aid,actual_asset_id=asset["asset_id"],
                    fixture=self.fixture,schema=asset["schema"],origin=self.ids[5],origin_local_id=key,
                    files=oracles,member_assets=deps))
        for i in (1,2,3):
            node = self.nodes[i]
            actual_cache = node.ok("status")["cache_dir"]
            if i in self.ids:
                cache = safe_state(actual_cache)
            else:
                CHECK.assertIsNone(actual_cache)
                cache = safe_state(node.extra_env["ORBIT_STUDIO_CLUSTER_CACHE_DIR"])
                CHECK.assertFalse(cache.exists())
            for expected_id in oracles:
                CHECK.assertFalse((cache / "objects" / expected_id).exists())
                CHECK.assertFalse((cache / "partial" / expected_id).exists())
            exact_manifests = {row["sha256"] for entries in oracles.values() for row in entries
                               if row["path"] == "manifest.json"}
            for base in (self.nodes[i].state / "data", self.nodes[i].state / "runtime/jobs"):
                for manifest in base.rglob("manifest.json"):
                    CHECK.assertNotIn(sha256(manifest.read_bytes()).hexdigest(), exact_manifests)
        (self.nodes[3].root / "selected-input.json").write_bytes(canonical({"asset":aid}))
        return aid


@contextmanager
def network(mode, fixture, seed, report, *, pending_node=None):
    parent = Path(tempfile.mkdtemp(dir=preflight(), prefix="peer-train-"))
    net = Network(mode, fixture, seed, report)
    nodes = []
    failure = None
    try:
        credentials = set()
        for i in (1,2,3,5):
            node = TrainingNode(parent,i,credentials,nodes)
            nodes.append(node)
            net.nodes[i] = node
            isolate_caches(node,support_source())
            instrument_node(node)
            node.extra_env.update(ORBIT_STUDIO_CLUSTER_RESCAN_S="3",ORBIT_STUDIO_CLUSTER_HEARTBEAT_S=".5",
                                  ORBIT_STUDIO_CLUSTER_CACHE_DIR=str(safe_state(node.cluster / "cache")))
            from checks.stage5_resource_e2e import configure
            configure(node)
            with (node.temp / "sitecustomize.py").open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(FAULTS)
                stream.write(f"\ntry:\n    from checks.stage5_hooks import install\n    install(root, {mode!r})\n"
                             "except BaseException:\n    os.write(2, b'stage5 harness instrumentation failed\\n')\n"
                             "    os._exit(74)\n")
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(TrainingNode.start,nodes))
        first = nodes[0]
        network_info = first.ok("network", dict(PROVIDER,name="학습 시험",label="1번"))
        net.ids[1] = first.ok("status")["node_id"]
        enrolled = [n for n in nodes if n.number != pending_node]
        for node in enrolled[1:]:
            entry = node.ok("join",dict(label=str(node.number),endpoint=network_info["endpoint"],
                        invite_code=first.invite()["invite_code"],ca_fingerprint=network_info["ca_fingerprint"]))
            perms = ["read","serve"] if node.number == 5 else ["read","submit","execute","serve"]
            first.ok("approve",dict(enrollment_id=entry["enrollment_id"], permissions=perms))
            net.ids[node.number] = wait_for("노드 등록",lambda: node.ok("status").get("node_id"),45)
        providers = {}
        for node in enrolled:
            provider = node.ok("provider", PROVIDER)
            CHECK.assertTrue(provider["listening"])
            providers[node.number] = provider.get("endpoint")
        roster = wait_for("4개 노드 heartbeat", lambda: (ns if len(ns := [n for n in first.ok("nodes")["nodes"]
                          if n["state"] == "online"]) == len(enrolled) else None), 45)
        roster = {node["node_id"]:node for node in roster}
        from checks.stage5_privacy import assert_observed
        assert_observed(enrolled)
        report.setdefault("networks",[]).append([dict(number=n.number,url=f"http://{LOCAL}:{n.port}",id=net.ids[n.number],
               coordinator=network_info["endpoint"],provider=providers[n.number],roles=roster[net.ids[n.number]]["permissions"],
               resources=roster[net.ids[n.number]]["capabilities"].get("resources")) for n in enrolled])
        yield net
        inspect_live_jobs(nodes)
    except BaseException as exc:
        failure = exc
        for node in nodes:
            logged_tail(node)
        raise
    finally:
        try:
            try:
                with ExitStack() as shutdown:
                    for node in reversed(nodes):
                        shutdown.callback(node.stop, force=True)
            except BaseException as exc:
                failure = exc
                raise
            finally:
                audit_outputs(nodes, report, failure)
        finally:
            try:
                cleanup_tree(parent)
            except OSError:
                raise RuntimeError("하네스의 임시 폴더를 정리하지 못했습니다.") from None


def _resource_scenario(mode, seed, evaluation_first, report):
    from checks.stage5_resource_e2e import exercise
    with network(mode, "single", seed, report) as net:
        exercise(net, report, evaluation_first=evaluation_first)


def _scenarios(mode, fixture, seed, all_faults):
    from checks.stage5_peer import control_run, peer_train
    for variant in ([fixture] if fixture else ["single","collection"]):
        yield "peer-train-" + variant, partial(peer_train, mode, variant, seed)
    for variant in ("single","collection"):
        yield "split-control-" + variant, partial(control_run, mode, variant, seed)
    if all_faults:
        from checks.stage5_fault_e2e import run_fault
        for fault in ("c2-failure","restart-c2","cancel-c4","pretrained-mismatch"):
            yield fault, partial(run_fault, mode, fault, seed)
        for evaluation_first in (True,False):
            name = "evaluation-first" if evaluation_first else "training-claim-first"
            yield name, partial(_resource_scenario, mode, seed, evaluation_first)


def run(mode, fixture, seed, report, *, all_faults=False):
    for _, execute in _scenarios(mode, fixture, seed, all_faults):
        execute(report)


def _isolated_scenario(name, execute):
    from checks.stage0_runtime import sanitize_diagnostic
    evidence = {}
    timing = {"name": name, "passed": False}
    started = time.monotonic()
    try:
        # The network context audits this scenario's evidence before the caller can merge it.
        execute(evidence)
        timing["passed"] = True
    except PrivateDiagnostics:
        evidence.clear()
        timing["failure"] = "비공개 값 검사를 통과하지 못해 수집한 진단을 폐기했습니다."
    except Exception as exc:
        timing["failure"] = sanitize_diagnostic(str(exc))
    timing["seconds"] = time.monotonic() - started
    return timing, evidence


def _run_fast_networks(scenarios, report):
    timings = report["scenarios"] = []
    pending = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            for name, execute in scenarios:
                pending.append(pool.submit(_isolated_scenario, name, execute))
            # Preserve the scenario declaration order regardless of completion order.
            for future in pending:
                timing, evidence = future.result()
                timings.append(timing)
                for key, value in evidence.items():
                    if isinstance(value, list):
                        report.setdefault(key, []).extend(value)
                    else:
                        report[key] = value
        finally:
            # On interruption, only networks already started must finish their audit and cleanup.
            for future in pending:
                future.cancel()
    failed = [f"{item['name']} · {item['failure']}" for item in timings if not item["passed"]]
    if failed:
        raise AssertionError("\n".join(failed))


def build_identifier():
    if not (PROJECT / ".git").exists():
        from stage2_web.cluster.archive_build import archive_commit
        commit = archive_commit(PROJECT)
        if not commit:
            raise ValueError("배치 사본의 빌드 식별자를 확인하지 못했습니다.")
        return {"commit": commit, "source": "git-archive", "worktree_changes_sha256": None}

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=PROJECT, stderr=subprocess.PIPE)
    commit = git("rev-parse","HEAD").decode("ascii").strip()
    tree = sha256(git("diff","--no-ext-diff","--binary","HEAD"))
    for name in sorted(git("ls-files","--others","--exclude-standard","-z").split(b"\0")):
        if name:
            tree.update(name + b"\0")
            tree.update(sha256((PROJECT/os.fsdecode(name)).read_bytes()).digest())
    return {"commit":commit, "worktree_changes_sha256":tree.hexdigest()}


def report_destination(path):
    scratch = PROJECT / ".tmp"
    destination = path.resolve()
    if (scratch.resolve() != scratch or scratch not in destination.parents or destination.is_dir()
            or destination == scratch / ".gitignore"):
        raise ValueError("--report에는 worktree .tmp 안의 보고서 파일을 지정하세요.")
    return destination


def write_report(path, report):
    temporary = None
    try:
        destination = report_destination(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination = report_destination(destination)
        # Replacing the directory entry also preserves any other hard links to a previous file.
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", newline="\n", delete=False,
                                         dir=destination.parent) as output:
            temporary = Path(output.name)
            json.dump(report, output, ensure_ascii=False, indent=2, allow_nan=False)
            output.write("\n")
        temporary.replace(destination)
    except (OSError, ValueError, RuntimeError):
        raise RuntimeError("시험 보고서를 worktree .tmp 안에 저장하지 못했습니다.") from None
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                raise RuntimeError("시험 보고서 임시 파일을 정리하지 못했습니다.") from None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("fast","real"), required=True)
    parser.add_argument("--nodes",choices=("1,2,3,5",),default="1,2,3,5")
    parser.add_argument("--scenario",choices=("all","peer-train"),default="all")
    parser.add_argument("--fixture",choices=("single","collection"))
    parser.add_argument("--seed",type=int,default=41)
    parser.add_argument("--report",type=Path)
    args = parser.parse_args(argv)
    if args.mode=="real" and not args.fixture:
        parser.error("real 모드에는 --fixture가 필요합니다.")
    report_path = None
    if args.report:
        try:
            report_path = report_destination(args.report)
        except (OSError, ValueError, RuntimeError):
            parser.error("--report에는 worktree .tmp 안의 보고서 파일을 지정하세요. .tmp/.gitignore는 보호됩니다.")
    reproduce = ["python", "-B", "-m", "checks.cluster_harness", "--mode", args.mode, "--nodes", args.nodes,
                 "--scenario", args.scenario, "--seed", str(args.seed)]
    if args.fixture:
        reproduce.extend(("--fixture", args.fixture))
    header = dict(protocol=1,input_schema="orbit-studio-asset/1",job_schema="orbit-studio-job/1",
                  python=sys.version.split()[0],
                  settings=dict(mode=args.mode,fixture=args.fixture,scenario=args.scenario,profile=PROFILE,budget=BUDGET),
                  generator="고정 합성 참값·잡음 데이터셋" if args.mode=="fast" else "Basilisk",
                  seed=args.seed,deferred=[],reproduce=reproduce)
    report = dict(header)
    start = time.monotonic()
    report["passed"] = False
    preparing = "시험 경로 검사"
    try:
        preflight()
        preparing = "빌드 식별자 확인"
        report["build"] = build_identifier()
        preparing = "Basilisk 버전 확인"
        report["basilisk"] = version("bsk")
        preparing = "Torch 버전 확인"
        report["torch"] = version("torch")
        from checks.stage7_platform import platform_info
        report["platform"] = platform_info()
        header.update({field: report[field] for field in ("build", "basilisk", "torch", "platform")})
        preparing = None
        if args.mode == "fast" and args.scenario == "all":
            _run_fast_networks(_scenarios("fast", None, args.seed, True), report)
        else:
            run(args.mode,args.fixture if args.mode=="real" else None,args.seed,report,
                all_faults=args.scenario=="all")
        report["passed"] = True
    except Exception as exc:
        from checks.stage0_runtime import sanitize_diagnostic
        if isinstance(exc, PrivateDiagnostics):
            report.clear()
            report.update(header, passed=False)
        message = (f"하네스 준비 실패 · {preparing} ({type(exc).__name__})"
                   if preparing else sanitize_diagnostic(str(exc)))
        report["failure"] = message
        raise RuntimeError(message) from None
    finally:
        report["seconds"] = time.monotonic()-start
        if not report["passed"] and "failure" not in report:
            report["failure"] = "시험이 중단되었습니다."
        if report_path:
            write_report(report_path, report)


if __name__=="__main__":
    # Scenario helpers import this module by its package name. Use the same exception types in the CLI.
    from checks.cluster_harness import main as cli_main
    cli_main()
