"""Wire contracts, receipt replay, claim fairness and bounded reconciliation."""
from copy import deepcopy
import json
import os
from pathlib import Path
import sqlite3
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from checks.stage0_runtime import safe_state
from stage2_web.cluster import db, jobs, submitter
from stage2_web.cluster.errors import ClusterError

FIXTURES = Path(__file__).with_name("fixtures") / "stage5_jobs.json"


class TrainingContracts(unittest.TestCase):
    def setUp(self):
        from checks.test_stage3_transfer_logic import check_test_paths
        check_test_paths()
        self.rows = json.loads(FIXTURES.read_bytes())

    def test_wire(self):
        for row in self.rows:
            spec = row["spec"]
            jobs.validate_spec(spec)
            self.assertEqual(jobs.request_digest(dict(reversed(spec.items()))),row["request_sha256"])
            self.assertNotEqual(jobs.request_digest(dict(spec,params=dict(spec["params"],name="새 작업"))),
                                row["request_sha256"])
            for key,value in (("origin_local_id","../a"),("manifest_sha256",False),("fingerprint","0"*63)):
                invalid = deepcopy(spec)
                invalid["params"]["source"][key] = value
                with self.assertRaises(ClusterError):
                    jobs.validate_spec(invalid)
            for key,value in (("threads",True),("cache_mib",-1),("batch",0),("file","C:/model")):
                invalid = deepcopy(spec)
                invalid["params"]["training"][key] = value
                with self.assertRaises(ClusterError):
                    jobs.validate_spec(invalid)

    def test_gate_snapshot_reaches_node_submission(self):
        from contextlib import nullcontext
        from tempfile import TemporaryDirectory
        from threading import RLock
        from unittest.mock import Mock
        from stage2_web.cluster import training_exec, training_spec

        spec = self.rows[1]["spec"]
        pinned = spec["params"]["source"]
        aid = spec["inputs"]["source"]
        source = dict(pinned, profiles=["profile"], train_windows=2, validation_windows=2, test_windows=1,
                      window_s=80, id="asset:" + aid, label="교란 자료")
        common = dict(source=dict(kind="collection", asset_id=aid), profile="profile", start="raw60",
                      pretrain_updates=1, batch=1, threads=1, cache_mib=0, passes=1, validate_every=1,
                      mag_gate="log_linear", mag_gate_training="frozen")
        with TemporaryDirectory(dir=safe_state(os.environ["TEMP"])) as tmp:
            manager = Mock(folder=Path(tmp), lock=RLock())
            resolver = Mock(spec=["lease", "lease_test_windows"])
            resolver.lease.return_value = nullcontext()
            resolver.lease_test_windows.return_value = nullcontext()
            store = SimpleNamespace(asset_resolver=resolver)
            runtime = SimpleNamespace(training=manager, store=store)
            alias = dict(pinned, local_id=pinned["origin_local_id"])
            for kind, options in (("train_single", dict(mode="frozen", features=False, rounds=1)),
                                  ("train_group", dict(methods=["c4"]))):
                with (patch.object(training_spec, "catalog_training_source", return_value=(source, alias)),
                      patch.object(training_spec, "_test_windows", return_value="d"*64)):
                    request = training_spec.snapshot(runtime, dict(kind=kind, target_node_id=spec["target_node_id"],
                                                                  params=dict(common, **options)))
                attempt = dict(spec=request, local_id="a"*32, job_id="b"*32, attempt_id="c"*32,
                               issuer_node_id=spec["target_node_id"], request_sha256=jobs.request_digest(request))
                with (patch.object(training_exec, "node_readiness", return_value={"state":"ready"}),
                      patch.object(training_exec, "_transfer", return_value=None),
                      patch.object(training_exec, "_validate_data"),
                      patch("stage2_web.stage9_sources.training_source", return_value=nullcontext((source, Path(tmp), {})))):
                    resolver.reset_mock()
                    self.assertIsNone(training_exec.prepare(runtime, attempt))
                resolver.lease.assert_called_once_with(aid, "collection")
                resolver.lease_test_windows.assert_called_once_with(request["inputs"]["test_windows"])
                called = manager.submit if kind == "train_single" else manager.create_group
                self.assertEqual(called.call_args.kwargs["cluster"]["test_windows"], "d"*64)
                payload = called.call_args.args[0]
                self.assertEqual((payload["mag_gate"], payload["mag_gate_training"]), ("log_linear", "frozen"))
                bad = deepcopy(request)
                del bad["params"]["training"]["mag_gate_training"]
                with self.assertRaises(ClusterError):
                    jobs.validate_spec(bad)

    def test_submission_receipt_and_source_errors(self):
        from tempfile import TemporaryDirectory
        from stage2_web.cluster.agent import AgentStore
        from stage2_web.cluster.training_spec import COLLECTION_ONLY
        spec = self.rows[1]["spec"]
        src = spec["params"]["source"]
        info = dict(fingerprint=src["fingerprint"],profiles=["MTI2_COMMON_SPEC"],window_s=80,
                    train_windows=1,validation_windows=1,test_windows=1)
        alias = dict(origin_node_id=src["origin_node_id"],local_id=src["origin_local_id"],display_name="A",
                     usable_for_training=True,kind="collection",summary=info)
        aid = spec["inputs"]["source"]
        asset = dict(asset_id=aid,kind="collection",aliases=[alias],usable_for_training=True)
        windows = dict(kind="test_windows", asset_id="7"*64, aliases=[dict(
            alias, kind="test_windows", summary={"source_asset_id": aid})])
        posts, pages = [], []
        def relay(path, body=None):
            if path.startswith("/v1/catalog?"):
                pages.append(path)
                return {"assets":[windows if "kind=test_windows" in path else asset],"next_cursor":None}
            self.assertEqual(path,"/v1/jobs")
            frozen = {k:v for k,v in body.items() if k not in ("request_id","protocol_version")}
            posts.append(frozen)
            return dict(job_id="e"*32,created=len(posts)==1,request_id=body["request_id"],
                        request_sha256=jobs.request_digest(dict(format=jobs.FORMAT,**frozen)))
        with TemporaryDirectory(dir=safe_state(os.environ["TEMP"])) as tmp:
            runtime = SimpleNamespace(agent=SimpleNamespace(store=AgentStore(Path(tmp)/"agent.sqlite3"),relay=relay))
            params = dict(spec["params"]["training"],start="raw60",profile="MTI2_COMMON_SPEC",methods=["c5","c4"],
                          name="A",source={"asset_id":aid,"kind":"collection"})
            body = dict(params=params,request_id="e"*32,kind="train_group",target_node_id=spec["target_node_id"])
            first = submitter.submit(runtime,body)
            self.assertEqual(submitter.submit(runtime,body)["job_id"],first["job_id"])
            self.assertEqual(posts[0],posts[1])
            self.assertEqual(posts[0]["params"]["methods"],["c4","c5"])
            self.assertEqual(len(pages),2)
            self.assertEqual(posts[0]["inputs"]["test_windows"], windows["asset_id"])
            with self.assertRaises(ClusterError) as conflict:
                submitter.submit(runtime,dict(body,params=dict(params,name="새 이름")))
            self.assertEqual(conflict.exception.status,409)
            for changes, phrase in ((dict(rounds=10),"전체 일정"),(dict(profile="other"),"센서 프로파일"),
                                     (dict(methods=["c6"],warmup=1),"warmup")):
                with self.assertRaisesRegex(ClusterError,phrase):
                    submitter.submit(runtime,dict(body,request_id="c"*32,params=dict(params,**changes)))
            frozen = dict(params,mode="raw",features=True)
            del frozen["methods"]
            with self.assertRaisesRegex(ClusterError,"FiLM"):
                submitter.submit(runtime,dict(body,kind="train_single",params=frozen,request_id="f"*32))
            alias.update(reason="collection_only",kind="dataset",usable_for_training=False)
            asset.update(kind="dataset",usable_for_training=False)
            with self.assertRaises(ClusterError) as request:
                submitter.submit(runtime,dict(body,params=dict(params,source=dict(kind="dataset",asset_id=aid)),
                                             request_id="d"*32))
            self.assertEqual((request.exception.reason,str(request.exception)),("invalid_training",COLLECTION_ONLY))

    def test_train_slot_claim_and_replay(self):
        from checks.test_stage4_ledger import JobLedgerCases
        ledger = JobLedgerCases()
        ledger.setUp()
        self.addCleanup(ledger.doCleanups)
        spec = deepcopy(self.rows[0]["spec"])
        del spec["format"]
        spec["target_node_id"] = ledger.target
        ledger.beat(kinds=["generate","train_single","train_group"])
        jid = ledger.submit(**spec)
        self.assertEqual(jid,ledger.submit(**spec))
        self.assertFalse(ledger.claim()["attempts"])  # stage 4 claim
        answer = ledger.post("claims",dict(protocol_version=1,free=dict(train=1,generate=0),cursor=0,
                             active=[],session_id=ledger.session),ledger.target)
        attempt, = answer["attempts"]
        ledger.report(attempt,dict(seq=1,state="accepted"),dict(seq=2,state="running"))
        self.assertTrue(ledger.post("jobs/"+jid+"/cancel",{"protocol_version":1})["cancel_requested"])
        ledger.report(attempt,dict(seq=3,state="cancelled"))
        self.assertEqual(ledger.get("jobs/"+jid)["status"],"cancelled")

    def test_impossible_budget_without_receiving_slot(self):
        from checks.test_stage4_ledger import JobLedgerCases
        ledger = JobLedgerCases()
        ledger.setUp()
        self.addCleanup(ledger.doCleanups)
        ledger.beat(kinds=["generate","train_single"])
        with db.transaction(ledger.path) as conn:
            data = json.loads(conn.execute("SELECT capabilities FROM nodes WHERE node_id=?",(ledger.target,)).fetchone()[0])
            data["resources"] = dict(cpu_total=2,cpu_reserved=0,memory_total_mib=512,memory_reserved_mib=0,waiting=[])
            conn.execute("UPDATE nodes SET capabilities=? WHERE node_id=?",(json.dumps(data),ledger.target))
        body = dict(self.rows[0]["spec"],target_node_id=ledger.target)
        del body["format"]
        job = ledger.get("jobs/"+ledger.submit(**body))
        self.assertEqual((job["status"],job["reason"],job["attempts"]),("failed","resource_exceeds_budget",[]))

    def test_transient_retry_budget(self):
        from stage2_web.cluster.execution import Execution
        for error, transient in ((PermissionError(),True),(sqlite3.OperationalError("database is locked"),True),
                                 (ValueError(),False),(OSError(),False)):
            if isinstance(error,PermissionError):
                error.winerror = 32
            trace = []
            execution = object.__new__(Execution)
            from threading import RLock
            execution.lock = RLock()
            execution.storage_errors = {}
            execution.rows = lambda **kw:[{"attempt_id":"x"}]
            execution.event = lambda row,state,**kw:trace.append((state,kw["reason"]))
            def fail(row):
                raise error
            execution.advance = fail
            with patch("stage2_web.cluster.execution.time.monotonic",return_value=0):
                execution.reconcile()
            if transient:
                self.assertFalse(trace)
                execution.advance = lambda row: None
                with patch("stage2_web.cluster.execution.time.monotonic",return_value=4):
                    execution.reconcile()
                self.assertFalse(trace)
                execution.advance = fail
                for second in (10,67):
                    with patch("stage2_web.cluster.execution.time.monotonic",return_value=second):
                        execution.reconcile()
            self.assertEqual(trace,[("failed","local_storage_error")])


def load_tests(loader, suite, pattern):
    from checks import stage5_executor_cases, stage5_harness_cases, stage5_privacy_cases, stage5_resource_cases, stage5_transfer_cases
    for module in (stage5_executor_cases,stage5_harness_cases,stage5_privacy_cases,stage5_resource_cases,stage5_transfer_cases):
        suite.addTests(loader.loadTestsFromModule(module))
    return suite
