"""Fast CLI scheduling and independent file observations, without starting servers."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event, Lock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from checks.cluster_harness import PrivateDiagnostics, _run_fast_networks, _scenarios, preflight
from checks.stage5_peer import observed_dataset_oracle
from checks.test_stage2_inventory_e2e import dataset_oracle


class FastNetworkScheduling(unittest.TestCase):
    def test_bounded_independent_evidence_and_failures(self):
        plan = [name for name, _ in _scenarios("fast", None, 41, True)]
        self.assertEqual(len(plan), 10)
        self.assertEqual(len(set(plan)), 10)
        barrier = Barrier(2, timeout=5)
        second_finished = Event()
        lock = Lock()
        running = maximum = 0
        visited = []
        def scenario(index, evidence):
            nonlocal running, maximum
            with lock:
                running += 1
                maximum = max(maximum, running)
                visited.append(index)
            try:
                self.assertFalse(evidence)
                evidence["observed"] = [index]
                if index < 2:
                    barrier.wait()
                if index == 0:
                    self.assertTrue(second_finished.wait(5))
                if index == 1:
                    second_finished.set()
                    raise ValueError("시나리오 실패")
                if index == 2:
                    evidence["discarded"] = "invalid observations"
                    raise PrivateDiagnostics("감사 실패")
            finally:
                with lock:
                    running -= 1
        report = {}
        with self.assertRaisesRegex(AssertionError, "시나리오 실패"):
            _run_fast_networks([(name, partial(scenario, i)) for i, name in enumerate(plan)], report)
        self.assertCountEqual(visited, range(10))
        self.assertEqual((running, maximum), (0, 2))
        self.assertNotIn("discarded", report)
        self.assertEqual(report["observed"], [i for i in range(10) if i != 2])
        self.assertEqual([row["name"] for row in report["scenarios"]], plan)
        self.assertEqual([row["passed"] for row in report["scenarios"]], [i not in (1, 2) for i in range(10)])
        self.assertTrue(all(row["seconds"] >= 0 for row in report["scenarios"]))

    def test_concurrent_origin_oracles_do_not_change_path_read_bytes(self):
        with TemporaryDirectory(dir=preflight()) as temp:
            base = Path(temp)
            nodes = []
            for member in ("one", "two"):
                state = base / member
                cluster = state / "runtime/cluster"
                directory = state / "runtime/jobs" / member / "data/stage3"
                directory.mkdir(parents=True)
                (directory / "manifest.json").write_bytes(json.dumps({"records": [], "schema": member}).encode())
                provenance = cluster / "exports/dataset" / member / "provenance.json"
                provenance.parent.mkdir(parents=True)
                provenance.write_bytes(b"{}")
                nodes.append((SimpleNamespace(file_origins={}), SimpleNamespace(state=state, cluster=cluster), member))
            rendezvous = Barrier(2, timeout=5)
            read_bytes = Path.read_bytes
            def interleaved(node, member):
                rendezvous.wait()
                self.assertIs(Path.read_bytes, read_bytes)
                return dataset_oracle(node, member)
            with patch("checks.test_stage2_inventory_e2e.dataset_oracle", interleaved):
                with ThreadPoolExecutor(2) as pool:
                    outputs = list(pool.map(lambda entry: observed_dataset_oracle(*entry), nodes))
            self.assertNotEqual(outputs[0][0], outputs[1][0])
            for (net, _, member), (asset, _) in zip(nodes, outputs):
                self.assertEqual(list(net.file_origins), [asset])
                self.assertEqual(net.file_origins[asset], (
                    member, {}, {"manifest.json": 2, "orbit_export/provenance.json": 1}))
