"""Real four-node generation, transfer, training, restart and resource contention."""
import unittest

from checks.cluster_harness import network, run
from checks.stage5_fault_e2e import run_fault
from checks.stage5_resource_e2e import exercise


class TrainingProcesses(unittest.TestCase):
    def test_single(self):
        run("real","single",41,{})

    def test_collection(self):
        run("real","collection",41,{})

    def test_c2_failure(self):
        run_fault("real","c2-failure",41,{})

    def test_interrupted_c2(self):
        run_fault("real","restart-c2",41,{})

    def test_cancel_c4(self):
        run_fault("real","cancel-c4",41,{})

    def test_wrong_pretrained_input(self):
        run_fault("real","pretrained-mismatch",41,{})

    def test_evaluation_first(self):
        with network("real","single",41,{}) as net:
            exercise(net,{},evaluation_first=True)

    def test_training_claim_first(self):
        with network("real","single",41,{}) as net:
            exercise(net,{},evaluation_first=False)
