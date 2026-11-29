"""FIFO scheduling, process ownership and heartbeat checks for stage 5."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from checks.stage0_runtime import safe_state
from checks.test_stage1_cluster_e2e import wait_for
from checks.test_stage3_transfer_logic import check_test_paths
from stage2_web.cluster.resources import (
    ReservationCancelled, ResourceExceedsBudget, ResourceLedger, ResourceUnavailable,
)


class ResourceCases(unittest.TestCase):
    def setUp(self):
        check_test_paths()

    def test_fifo_head_blocks_small_claim_and_explains_owner(self):
        ledger = ResourceLedger(3, 4096)
        release = Event()
        self.addCleanup(release.set)
        large_id, small_id, held_id = "1" * 32, "2" * 32, "3" * 32
        order = []

        def reserve(key, cpu):
            with ledger.reserve("training", key, cpu, 1024):
                order.append(key)
                if key == large_id:
                    self.assertTrue(release.wait(8))

        with ThreadPoolExecutor(2) as pool:
            with ledger.reserve("evaluation", held_id, 2, 1024):
                large = pool.submit(reserve, large_id, 3)
                first = wait_for("먼저 온 학습", lambda: ledger.waiting_for(large_id), 5)
                self.assertEqual(first, {"kind": "training", "local_id": large_id, "cpu_needed": 3,
                                         "memory_needed_mib": 1024, "cpu_free": 1, "memory_free_mib": 3072,
                                         "holders": [{"kind": "evaluation", "local_id": held_id}]})
                small = pool.submit(reserve, small_id, 1)
                wait_for("뒤의 학습", lambda: ledger.waiting_for(small_id), 5)
                self.assertFalse(ledger.available(1, 1024))
                self.assertEqual(order, [])
                from stage2_web.cluster.coordinator import _resource_capacity
                _resource_capacity(ledger.heartbeat())
            wait_for("첫 학습 실행", lambda: bool(order), 5)
            self.assertEqual(order, [large_id])
            release.set()
            large.result(5)
            small.result(5)
        self.assertEqual(order, [large_id, small_id])
        self.assertTrue(ledger.available(3, 4096))

    def test_both_budgets_cancel_timeout_and_exception_release(self):
        ledger = ResourceLedger(2, 1024)
        for limits in ((3, 1), (1, 1025)):
            with self.assertRaises(ResourceExceedsBudget), ledger.reserve("generate", "g", *limits):
                self.fail("전체 예산 초과")
        with ledger.reserve("evaluation", "e", 1, 600):
            with self.assertRaises(ResourceUnavailable), ledger.reserve("training", "t", 1, 425, timeout=.02):
                self.fail("메모리 예산 초과")
            cancelled = Event()
            with ThreadPoolExecutor(1) as pool:
                def request():
                    with ledger.reserve("training", "t", 1, 425, cancelled=cancelled.is_set):
                        self.fail("취소된 요청")
                future = pool.submit(request)
                wait_for("메모리 대기", lambda: ledger.waiting_for("t"), 3)
                cancelled.set()
                with self.assertRaises(ReservationCancelled):
                    future.result(3)
            self.assertEqual(ledger.heartbeat()["waiting"], [])
            with self.assertRaisesRegex(RuntimeError, "고장"), ledger.reserve("training", "t", 1, 424):
                self.assertEqual(ledger.heartbeat()["cpu_reserved"], 2)
                raise RuntimeError("고장")
            self.assertEqual(ledger.heartbeat()["memory_reserved_mib"], 600)
        self.assertTrue(ledger.available(2, 1024))

    def test_sensor_replay_budget_timeout_and_shared_lock(self):
        from threading import Lock
        ledger, lock = ResourceLedger(1, 1024), Lock()
        with patch("stage2_web.cluster.resources.REPLAY_TIMEOUT_S", .025):
            with ledger.reserve("evaluation", "e", 1, 512), self.assertRaises(ResourceUnavailable):
                with ledger.replay(lock, "s"):
                    self.fail("평가 워커의 CPU가 사용 중입니다.")
            self.assertFalse(lock.locked())
            with lock, self.assertRaises(ResourceUnavailable), ledger.replay(lock, "s"):
                self.fail("다른 센서 재평가가 실행 중입니다.")
            with ledger.replay(lock, "s"):
                self.assertTrue(lock.locked())
                self.assertEqual(ledger.heartbeat()["memory_reserved_mib"], 512)
            self.assertTrue(ledger.available(1, 1024))

    def test_budget_settings(self):
        keys = {"ORBIT_STUDIO_CLUSTER_CPU_BUDGET": "2", "ORBIT_STUDIO_CLUSTER_MEMORY_BUDGET_MIB": "1536"}
        with patch.dict(os.environ, keys):
            self.assertEqual(ResourceLedger.from_environment().heartbeat(), {
                "cpu_total": 2, "memory_total_mib": 1536, "cpu_reserved": 0, "memory_reserved_mib": 0, "waiting": []})
            for value in ("0", "-1", "2.1", "invalid"):
                with self.subTest(value=value), patch.dict(os.environ, ORBIT_STUDIO_CLUSTER_CPU_BUDGET=value):
                    with self.assertRaises(ValueError):
                        ResourceLedger.from_environment()

    def test_generation_keeps_budget_until_own_child_exits(self):
        from stage2_web.runs import RunStore
        ledger = ResourceLedger(2, 2048)
        real_popen = subprocess.Popen
        with ExitStack() as cleanup:
            directory = safe_state(cleanup.enter_context(TemporaryDirectory(dir=os.environ["TEMP"])))
            release = directory / "release"
            # RunStore's worker still launches a real child. Limit its work to reading a release marker.
            child_code = ("import sys,time; from pathlib import Path; p=Path(sys.argv[1]); "
                          "exec('for _ in range(1500):\\n if p.exists(): break\\n time.sleep(.02)')")
            processes = []

            def worker(command, **kwargs):
                args = [sys.executable, "-B", "-c", child_code, str(release)]
                proc = real_popen(args, **kwargs)
                processes.append(proc)
                return proc

            store = RunStore(directory / "runtime", resources=ledger)
            cleanup.callback(store.close)
            cleanup.callback(release.touch)
            cleanup.enter_context(patch("stage2_web.runs.subprocess.Popen", worker))
            key = store.submit("예약", {}, {"orbit_source": "elements", "duration_s": 2,
                                          "attitude": {"model": "test"}})["id"]
            wait_for("생성 자식 실행", lambda: len(processes), 5)
            self.assertIsNone(processes[0].poll())
            self.assertEqual(ledger.status()["holders"], [{"kind": "generate", "local_id": key}])
            self.assertFalse(ledger.available(2, 1024))
            release.touch()
            wait_for("자원 반환", lambda: ledger.available(2, 2048), 5)
            self.assertEqual(processes[0].poll(), 0)

    def test_disabled_generation_never_enters_ledger(self):
        from types import SimpleNamespace
        from stage2_web.runs import RunStore
        with ExitStack() as cleanup:
            directory = safe_state(cleanup.enter_context(TemporaryDirectory(dir=os.environ["TEMP"])))
            call = cleanup.enter_context(patch.object(ResourceLedger, "reserve", side_effect=AssertionError))
            cleanup.enter_context(patch("stage2_web.runs.subprocess.Popen",
                                        return_value=SimpleNamespace(wait=lambda: 0, poll=lambda: 0)))
            store = RunStore(directory / "runtime")
            cleanup.callback(store.close)
            key = store.submit("로컬", {}, {"orbit_source": "elements", "duration_s": 2,
                                         "attitude": {"model": "test"}})["id"]
            wait_for("로컬 생성 종료", lambda: store.get(key, summary=False)["status"] == "done", 5)
            call.assert_not_called()
