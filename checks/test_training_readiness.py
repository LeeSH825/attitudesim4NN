"""학습 프로세스 준비 상태와 노드 사이에 공개되는 실패 기록을 검사한다."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from checks.stage0_runtime import safe_state
from stage2_web import stage9_jobs, training_readiness
from stage2_web.cluster import capabilities, operations, training_exec, training_spec
from stage2_web.cluster.agent import Agent, AgentStore
from stage2_web.cluster.artifact_scanners import _public_error
from stage2_web.cluster.errors import ClusterError
from stage2_web.cluster.execution import Execution
from stage2_web.cluster.inventory import Inventory
from stage2_web.cluster.result_views import public


class WorkerFailureCases(unittest.TestCase):
    def setUp(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        self.folder = Path(self.enterContext(TemporaryDirectory(dir=os.environ["TEMP"])))
        self.store = SimpleNamespace(folder=self.folder)
        self.manager = stage9_jobs.TrainingJobs(self.store, self.folder / "output", start=False)
        self.manager.readiness = training_readiness.TrainingReadiness()
        self.addCleanup(self.manager.close)
        self.source = dict(kind="dataset", id="input", label="입력", profiles=["common"], test_windows=1)
        self.enterContext(patch.object(stage9_jobs, "training_source",
            side_effect=lambda *a, **kw: nullcontext((self.source, self.folder, {}))))
        self.torch = self.folder / "torch"
        self.torch.mkdir()
        self.enterContext(patch.dict(os.environ, PYTHONPATH=str(self.folder)))

    def submit(self, clustered=True):
        options = dict(name="학습", start="raw60", source_kind="dataset", source_id="input", profile="common", mode="sensor",
                       features=False, pretrain_updates=1, threads=1, cache_mib=0, batch=1)
        cluster = dict(attempt_id=uuid4().hex, request_sha256="a" * 64) if clustered else None
        return self.manager.submit(options, job_id=uuid4().hex, cluster=cluster)["id"]

    def assert_published_failure(self, key, expected):
        agent = SimpleNamespace(store=AgentStore(self.folder / "agent.db"))
        agent.store.update(node_id=str(uuid4()))
        inventory = Inventory(agent, self.store, self.manager, state_root=self.folder)
        runtime = SimpleNamespace(agent=agent, inventory=inventory, training=self.manager)
        attempt = dict(local_id=key, updated_at=0, spec=dict(kind="train_single", params=dict(training={}), inputs={"source": "a" * 64}))
        training_exec.publish(runtime, attempt)
        inventory.scan([("training", key)])
        item = inventory.lookup_item("training", key)
        self.assertEqual(item["history"]["error"], expected)
        event = training_exec.publish(runtime, attempt)
        self.assertEqual(event["result"]["run"]["error"], expected)
        training_spec.validate_result("train_single", event["result"], "failed")
        for doc in (event, item, self.manager.records[key]):
            serialized = json.dumps(doc)
            self.assertNotIn("worker.log", serialized)
            self.assertNotIn("worker_log", serialized)
            self.assertNotIn("c10.dll", serialized)
        self.assertEqual(public(_public_error(expected)), expected)

    def test_dll_failure_blocks_further_training_and_publishes_only_codes(self):
        (self.torch / "__init__.py").write_text(
            'raise OSError(None, "[WinError 1114] C:/private/c10.dll", None, 1114)', encoding="utf8")
        key = self.submit()
        self.manager._run(key)
        row = self.manager.get(key)
        expected = "torch_dll_failed · OSError · exit_1"
        self.assertEqual(row["error"], expected)
        self.assertEqual((row["error_cause"], row["error_exception"], row["exit_code"]),
                         ("torch_dll_failed", "OSError", 1))
        self.assertEqual(self.manager.readiness.ensure(), dict(state="unavailable", cause="torch_dll_failed"))
        log = self.manager.folder / key / "worker.log"
        self.assertEqual(row["worker_log"], str(log))
        self.assertTrue(log.is_file())
        self.assert_published_failure(key, expected)

        local = self.submit(clustered=False)
        self.manager._run(local)
        detail = json.loads((self.manager.folder / local / "error.json").read_bytes())
        self.assertIn("c10.dll", detail["error"])
        self.assertEqual(self.manager.get(local)["error"], detail["error"])

    def test_worker_without_error_file_reports_only_exit_code(self):
        (self.torch / "__init__.py").write_text("import os\nos._exit(19)\n", encoding="utf8")
        key = self.submit()
        self.manager._run(key)
        row = self.manager.get(key)
        self.assertEqual((row["error"], row["error_cause"], row["error_exception"], row["exit_code"]),
                         ("exit_19", None, None, 19))
        self.assert_published_failure(key, "exit_19")

    def test_worker_error_after_successful_import_has_no_import_cause(self):
        from stage2_web import stage9_worker
        with patch.object(stage9_worker, "load_training", return_value=(None, None, None, None)):
            with self.assertRaises(FileNotFoundError):
                stage9_worker.run(self.folder)
        failure = json.loads((self.folder / "error.json").read_bytes())
        self.assertEqual(failure["exception"], "FileNotFoundError")
        self.assertNotIn("cause", failure)

    def test_input_failure_before_worker_uses_safe_message_or_exception(self):
        for message, expected in (("C:/private/input", "FileNotFoundError"), ("입력 확인 실패", "입력 확인 실패")):
            with self.subTest(expected=expected):
                key = self.submit()
                with patch.object(stage9_jobs, "training_source", side_effect=FileNotFoundError(message)):
                    self.manager._run(key)
                row = self.manager.get(key)
                self.assertEqual((row["error"], row["error_exception"]), (expected, "FileNotFoundError"))
                self.assertIsNone(row["exit_code"])
                self.assertNotIn("worker_log", row)

    def test_error_filter_keeps_exception_prefix_and_hides_private_values(self):
        self.assertEqual(_public_error("OSError: 입력 없음"), "OSError: 입력 없음")
        for detail in (r"C:\private\model", "C:/private/model", "/home/user", "x" * 40, "token=private"):
            self.assertEqual(_public_error(detail), "local_error")


def wait_for_check(readiness, timeout=185):
    deadline = time.monotonic() + timeout
    while (state := readiness.snapshot())["state"] == "checking":
        if time.monotonic() >= deadline:
            raise AssertionError("학습 환경 확인이 끝나지 않았습니다.")
        time.sleep(.02)
    return state


class ProbeCases(unittest.TestCase):
    def test_import_cause_handles_windows_codes_and_torch_submodules(self):
        for code in (126, 1114):
            error = OSError("localized message")
            error.winerror = code
            self.assertEqual(training_readiness.import_cause(error), "torch_dll_failed")
        for message in ("DLL load failed", "[WinError 126]", "[WinError 1114]"):
            self.assertEqual(training_readiness.import_cause(OSError(message)), "torch_dll_failed")
        self.assertEqual(training_readiness.import_cause(ModuleNotFoundError(name="torch.nn")), "torch_missing")
        self.assertEqual(training_readiness.import_cause(ModuleNotFoundError(name="torchvision")), "torch_import_failed")

    def test_real_process_with_shadow_torch(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        cases = [
            ('raise OSError(None, "[WinError 1114] c10.dll", None, 1114)', "torch_dll_failed", 180),
            ('raise ModuleNotFoundError(name="torch")', "torch_missing", 180),
            ('raise ImportError("other dependency")', "torch_import_failed", 180),
            ("import os\nos._exit(3)", "check_failed", 180),
            ("import time\ntime.sleep(60)", "check_timeout", .4),
        ]
        for code, cause, timeout in cases:
            with self.subTest(cause=cause), TemporaryDirectory(dir=os.environ["TEMP"]) as folder:
                torch = Path(folder) / "torch"
                torch.mkdir()
                (torch / "__init__.py").write_text(code, encoding="utf8")
                with patch.dict(os.environ, PYTHONPATH=folder):
                    readiness = training_readiness.TrainingReadiness(timeout=timeout)
                    self.assertEqual(readiness.snapshot(), {"state": "unchecked"})
                    readiness.ensure()
                    self.assertEqual(wait_for_check(readiness), {"state": "unavailable", "cause": cause})
                    self.assertEqual(readiness.ensure(), readiness.snapshot())

    def test_installed_training_dependencies(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        readiness = training_readiness.TrainingReadiness()
        readiness.ensure()
        self.assertEqual(wait_for_check(readiness), {"state": "ready"})

    def test_concurrent_calls_launch_one_worker_like_process(self):
        entered, release = Event(), Event()
        def probe(argv, **kwargs):
            entered.set()
            release.wait(10)
            return subprocess.CompletedProcess(argv, 0, stdout=b'{"ok":true}')

        readiness = training_readiness.TrainingReadiness()
        with patch.object(subprocess, "run", side_effect=probe) as run:
            with ThreadPoolExecutor(8) as pool:
                results = list(pool.map(lambda _: readiness.ensure(), range(16)))
            self.assertTrue(entered.wait(10))
            self.assertEqual(results, [{"state": "checking"}] * 16)
            release.set()
            self.assertEqual(wait_for_check(readiness), {"state": "ready"})
            self.assertEqual(readiness.ensure(), {"state": "ready"})
            run.assert_called_once()
            self.assertEqual(run.call_args.args[0], [sys.executable, "-B", "-m", "stage2_web.training_readiness"])
            args = run.call_args.kwargs
            self.assertEqual(args["cwd"], Path(__file__).resolve().parents[1])
            self.assertEqual(args["stdin"], subprocess.DEVNULL)
            self.assertTrue(args["capture_output"])
            self.assertEqual(args["creationflags"], getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.assertEqual(args["timeout"], 180)
            for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                self.assertEqual(args["env"][key], "1")


def healthy_capabilities():
    return dict(protocol_version=1, app_version="test", job_kinds=["generate", "generate_batch", "train_single", "train_group",
                                                                  "evaluate_valid", "evaluate_model", "evaluate_test", "collection"],
                slots={"generate": {"total": 1, "used": 0}, "train": {"total": 1, "used": 0}},
                evaluation={"used": 0, "reserved": 0}, cpu_count=4, cpu_percent=12.5,
                memory_available=32, disk_free=64, reference_data={"state": "ready", "reason": ""})


def failed_capabilities():
    return dict(healthy_capabilities(), job_kinds=["generate", "generate_batch", "collection"],
                training={"state": "unavailable", "reason": "torch_dll_failed"})


class NodeReadinessCases(unittest.TestCase):
    def setUp(self):
        self.readiness = Mock()
        self.training = SimpleNamespace(readiness=self.readiness, training_busy=lambda: False)
        # Storage folders are resolved from the store folder since v1.1.3.
        self.store = SimpleNamespace(generation_busy=lambda: False, experiments=None,
                                     folder=safe_state(os.environ["TEMP"]))
        self.runtime = SimpleNamespace(store=self.store, training=self.training, agent=None, coordinator=None,
                                       transfers=Mock())

    def set_status(self, state):
        status = {"state": state}
        if state == "unavailable":
            status["cause"] = "torch_dll_failed"
        self.readiness.ensure.return_value = self.readiness.snapshot.return_value = status

    def control_metrics(self):
        self.enterContext(patch.object(capabilities, "_version", return_value="test"))
        self.enterContext(patch.object(capabilities, "_reference_data", return_value={"state": "ready", "reason": ""}))
        self.enterContext(patch.object(capabilities, "_evaluation", return_value={"used": 0, "reserved": 0}))
        self.enterContext(patch("psutil.cpu_count", return_value=4))
        self.enterContext(patch("psutil.cpu_percent", return_value=12.5))
        self.enterContext(patch("psutil.virtual_memory", return_value=SimpleNamespace(available=32)))
        self.enterContext(patch("shutil.disk_usage", return_value=SimpleNamespace(free=64)))

    def test_capability_contents_and_local_job_kinds(self):
        self.control_metrics()
        for state in ("unchecked", "checking", "ready", "unavailable"):
            with self.subTest(state=state):
                self.set_status(state)
                expected = failed_capabilities() if state == "unavailable" else healthy_capabilities()
                actual = capabilities.collect(self.store, self.training)
                self.assertEqual(actual, expected)
                if state != "unavailable":
                    self.assertEqual(json.dumps(actual), json.dumps(expected))
                self.assertEqual(operations.local_status(self.runtime, {})["job_kinds"], expected["job_kinds"])

    def test_unjoined_node_and_closed_startup_do_not_start_probe(self):
        from stage2_web.cluster.runtime import Runtime
        self.control_metrics()
        self.set_status("unchecked")
        self.store.folder = safe_state(os.environ["TEMP"])
        runtime = Runtime(SimpleNamespace(key_dir=None), self.store, self.training)
        self.assertEqual(runtime.collect(), healthy_capabilities())
        operations.local_status(runtime, {})
        for state in ("blocked", "starting"):
            self.store.startup = SimpleNamespace(state=state)
            self.assertEqual(capabilities.collect(self.store, self.training), healthy_capabilities())
            self.assertEqual(training_exec.prepare(self.runtime, {})["reason"], "training_check")
        self.readiness.ensure.assert_not_called()
        self.runtime.transfers.request.assert_not_called()
        self.store.startup.state = "open"
        with patch.object(runtime, "in_network", return_value=True):
            runtime.collect()
        self.readiness.ensure.assert_called_once()

    def test_prepare_gates_input_transfers(self):
        for state in ("unchecked", "checking"):
            self.set_status(state)
            self.assertEqual(training_exec.prepare(self.runtime, {}),
                             {"phase": "input_check", "stage": "waiting", "reason": "training_check"})
        self.set_status("unavailable")
        with self.assertRaises(ClusterError) as caught:
            training_exec.prepare(self.runtime, {})
        self.assertEqual(caught.exception.reason, "training_unavailable")
        self.assertEqual(caught.exception.details, {"cause": "torch_dll_failed"})
        self.runtime.transfers.request.assert_not_called()

    def test_claim_keeps_generation_slot_when_training_is_unavailable(self):
        with TemporaryDirectory(dir=safe_state(os.environ["TEMP"])) as folder:
            reply = {"attempts": [], "stale": [], "cancels": [], "cursor": 0}
            self.runtime.agent = SimpleNamespace(store=AgentStore(Path(folder)/"agent.db"), session_id=uuid4().hex,
                                                 relay=Mock(return_value=reply))
            self.store.resources = SimpleNamespace(available=lambda *_: True)
            execution = Execution(self.runtime)
            for state, slots in (("ready", 1), ("checking", 1), ("unavailable", 0)):
                self.set_status(state)
                execution.claim()
                self.assertEqual(self.runtime.agent.relay.call_args.args[1]["free"], {"generate": 1, "train": slots})


class HeartbeatCases(unittest.TestCase):
    def test_agent_only_sends_negotiated_training_extension(self):
        with TemporaryDirectory(dir=safe_state(os.environ["TEMP"])) as folder:
            caps = failed_capabilities()
            agent = Agent(Path(folder), Path(folder)/"keys", lambda: caps)
            with patch.object(agent.store, "accept_witness"), patch.object(agent, "_request") as send:
                for supported, expected_on_wire in ((False, False), (True, False), (False, True), (False, False)):
                    send.return_value = {"permissions": []}
                    if supported:
                        send.return_value["accepts_capabilities"] = ["training"]
                    agent._heartbeat(agent.store.read())
                    wire = send.call_args.args[2]["capabilities"]
                    expected = failed_capabilities()
                    if not expected_on_wire:
                        del expected["training"]
                    self.assertEqual(wire, expected)
                    self.assertEqual(agent.store.read().get("accepts_capabilities", []), ["training"] if supported else [])

    def test_unavailable_target_names_training_cause_for_evaluated_training(self):
        from checks.test_stage4_ledger import JobLedgerCases
        from checks.test_stage5_training_logic import FIXTURES
        ledger = JobLedgerCases()
        self.addCleanup(ledger.doCleanups)
        ledger.setUp()
        ledger.post("heartbeat", dict(protocol_version=1, app_version="test", capabilities=failed_capabilities(),
                    session_id=ledger.session, witness=None), ledger.target)
        # The evaluation kinds disappear together with PyTorch; the cause shown must be the training one.
        request = dict(json.loads(FIXTURES.read_bytes())[0]["spec"], target_node_id=ledger.target)
        del request["format"]
        request["params"]["training"]["evaluate_valid"] = True
        job = ledger.get("jobs/" + ledger.submit(**request))
        self.assertEqual((job["status"], job["wait_reason"]), ("queued", "target_training_unavailable"))

    def test_unavailable_target_waits_and_can_resume_after_recovery(self):
        from checks.test_stage4_ledger import JobLedgerCases
        from checks.test_stage5_training_logic import FIXTURES
        ledger = JobLedgerCases()
        self.addCleanup(ledger.doCleanups)
        ledger.setUp()
        def heartbeat(caps):
            return ledger.post("heartbeat", dict(protocol_version=1, app_version="test", capabilities=caps,
                               session_id=ledger.session, witness=None), ledger.target)

        caps = failed_capabilities()
        self.assertEqual(heartbeat(caps)["accepts_capabilities"], ["training"])
        invalid_reports = [None, [], {"state": "ready", "reason": "ok"}, {"state": "unavailable"},
                           dict(caps["training"], extra=False)]
        invalid_reports.extend(dict(caps["training"], reason=value) for value in
                               ("", 3, "1code", "x" * 65, "bad/code", "code:1", "Error"))
        for invalid in invalid_reports:
            with self.subTest(invalid=invalid):
                ledger.reject("invalid_request", 400, heartbeat, dict(caps, training=invalid))

        request = dict(json.loads(FIXTURES.read_bytes())[0]["spec"], target_node_id=ledger.target)
        del request["format"]
        jid = ledger.submit(**request)
        job = ledger.get("jobs/" + jid)
        self.assertEqual((job["status"], job["wait_reason"], job["attempts"]),
                         ("queued", "target_training_unavailable", []))
        target = next(node for node in ledger.get("nodes")["nodes"] if node["node_id"] == ledger.target)
        self.assertEqual(target["train_wait_reason"], "target_training_unavailable")
        claim = dict(protocol_version=1, session_id=ledger.session, free={"generate": 0, "train": 1}, cursor=0, active=[])
        self.assertEqual(ledger.post("claims", claim, ledger.target)["attempts"], [])
        generation = ledger.submit(request_id=uuid4().hex)
        response = ledger.post("claims", dict(claim, free={"generate": 1, "train": 1}), ledger.target)
        generated, = response["attempts"]
        self.assertEqual(generated["job_id"], generation)
        ledger.report(generated, {"seq": 1, "state": "accepted"})
        claim["cursor"] = response["cursor"]
        heartbeat(healthy_capabilities())
        attempt, = ledger.post("claims", claim, ledger.target)["attempts"]
        self.assertEqual(attempt["job_id"], jid)
        ledger.report(attempt, {"seq": 1, "state": "accepted"}, {"seq": 2, "state": "failed",
                      "reason": "training_unavailable", "summary": {"cause": "torch_dll_failed"}})
        self.assertEqual(ledger.get("jobs/" + jid)["attempts"][0]["cause"], "torch_dll_failed")
