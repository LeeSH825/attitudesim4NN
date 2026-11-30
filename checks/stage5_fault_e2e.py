"""Faults during Stage 9 execution on a four-process loopback network."""
import json
from pathlib import Path
import unittest

import psutil

from checks.test_stage1_cluster_e2e import wait_for


def starts(node):
    path = node.root / "training-starts.jsonl"
    if not path.is_file():
        return []
    # A worker may be appending its first observation.
    data = path.read_bytes()
    return [json.loads(line) for line in data.split(b"\n")[:-1] if line]


def _worker(node, method):
    return wait_for("학습 워커 시작", lambda: next(
        (row for row in starts(node) if row["method"] == method), None), 900)


def _group(net, aid, methods):
    node = net.nodes[3]
    return node.ok("jobs", net.body("train_group", aid, target=3, methods=methods))["job_id"]


def _children(detail):
    return {child["method"]: child for child in detail["result"]["children"]}


def _c2_failure(net, aid, check):
    node = net.nodes[3]
    (node.root / "fail-c2").touch()
    jid = _group(net, aid, ["c3", "c4", "c5"])
    detail = net.finish(node, jid, expected="failed")
    check.assertEqual(detail["attempts"][-1]["reason"], "training_failed")
    results = _children(detail)
    check.assertEqual(set(results), {"c2", "c3", "c4", "c5"})
    check.assertEqual(results["c2"]["status"], "failed")
    check.assertEqual(results["c3"]["status"], "done")
    check.assertTrue(results["c3"]["result_asset_id"])
    for method in ("c4", "c5"):
        check.assertEqual(results[method]["status"], "failed")
        check.assertEqual(results[method]["error"], "공통 센서 사전학습이 완료되지 않았습니다.")
    check.assertEqual([r["method"] for r in starts(node)], ["c2", "c3"])
    return detail


def _restart_c2(net, aid, check):
    node = net.nodes[3]
    hold = node.root / "hold-c2"
    hold.touch()
    jid = _group(net, aid, ["c4", "c5"])
    record = _worker(node, "c2")
    # Both PIDs come from the test's own launch/observation. Keep creation time
    # through psutil.Process so PID reuse does not impersonate this child.
    worker = psutil.Process(record["pid"])
    server = psutil.Process(node.server_pid())
    check.assertIn(worker, server.children(recursive=True))
    node.stop(force=True)
    wait_for("강제 종료 후 C2 종료", lambda: not worker.is_running(), 20)
    hold.unlink()
    node.start()
    detail = net.finish(net.nodes[1], jid, expected="failed")
    results = _children(detail)
    check.assertEqual([r["local_id"] for r in starts(node)], [record["local_id"]])
    check.assertEqual(results["c2"]["local_id"], record["local_id"])
    check.assertEqual(results["c2"]["status"], "failed")
    check.assertIn("서버가 학습 중 종료", results["c2"]["error"])
    for method in ("c4", "c5"):
        check.assertEqual((results[method]["status"], results[method]["error"]),
                          ("failed", "공통 센서 사전학습이 완료되지 않았습니다."))
    return detail


def _cancel_c4(net, aid, check):
    from checks.cluster_harness import BUDGET

    node = net.nodes[3]
    hold = node.root / "hold-c4"
    hold.touch()
    jid = _group(net, aid, ["c4", "c5"])
    record = _worker(node, "c4")
    worker = psutil.Process(record["pid"])
    check.assertIn(worker, psutil.Process(node.server_pid()).children(recursive=True))
    resources = node.ok("status")["resources"]
    check.assertIn({"kind": "training", "local_id": record["local_id"]}, resources["holders"])
    check.assertGreaterEqual(resources["cpu_reserved"], BUDGET["threads"])
    check.assertTrue(worker.is_running())
    node.ok("jobs/" + jid + "/cancel", {})
    detail = net.finish(node, jid, expected="cancelled")
    check.assertFalse(worker.is_running())
    resources = node.ok("status")["resources"]
    check.assertEqual((resources["cpu_reserved"], resources["memory_reserved_mib"]), (0, 0))
    children = _children(detail)
    check.assertEqual(children["c2"]["status"], "done")
    check.assertTrue(children["c2"]["result_asset_id"])
    check.assertEqual((children["c4"]["status"], children["c5"]["status"]), ("cancelled", "cancelled"))
    check.assertEqual([r["method"] for r in starts(node)], ["c2", "c4"])
    hold.unlink()
    completed = _group(net, aid, ["c4", "c5"])
    good = net.finish(node, completed)
    reply = node.ok("jobs/" + completed + "/cancel", {})
    check.assertEqual(reply["status"], "succeeded")
    after = node.ok("jobs/" + completed)
    check.assertEqual(after["status"], "succeeded")
    check.assertEqual(after["result"], good["result"])
    return detail


def _pretrained_mismatch(net, aid, check, seed):
    other = net.prepare_input(seed=seed+1)
    check.assertNotEqual(other, aid)
    target, issuer = net.nodes[3], net.nodes[1]
    jid = issuer.ok("jobs", net.body("train_single", other, target=3, mode="sensor",
                                     features=False, pretrain_updates=1))["job_id"]
    model = net.finish(issuer, jid)["result"]["run"]
    check.assertTrue(model["result_asset_id"])
    before = starts(target)
    local = target.ok("/api/stage9")
    pretrained = dict(asset_id=model["result_asset_id"], sha256=model["checkpoint_sha256"])
    # Publication and local catalog synchronization have separate delivery cursors.
    def submit():
        code, reply = issuer.raw("jobs", body)
        if code == 400 and reply.get("reason") == "invalid_training":
            return None
        check.assertEqual(code, 202, reply.get("reason"))
        return reply["job_id"]
    body = net.body("train_single", aid, target=3, mode="frozen", features=False, pretrained=pretrained)
    jid = wait_for("모델 자산이 포함된 학습 제출", submit, 60)
    detail = net.finish(issuer, jid, expected="failed")
    check.assertEqual(detail["attempts"][-1]["reason"], "pretrained_mismatch")
    check.assertEqual(starts(target), before)
    check.assertEqual(target.ok("/api/stage9").get("jobs"), local.get("jobs"))
    return detail


def run_fault(mode, scenario, seed, report):
    from checks.cluster_harness import network

    check = unittest.TestCase()
    with network(mode, "single", seed, report) as net:
        aid = net.prepare_input()
        if scenario == "pretrained-mismatch":
            return _pretrained_mismatch(net, aid, check, seed)
        run = {"c2-failure": _c2_failure, "restart-c2": _restart_c2, "cancel-c4": _cancel_c4}[scenario]
        return run(net, aid, check)
