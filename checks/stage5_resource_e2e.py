"""Run a real two-worker local evaluation before and after the remote training claim."""

import json
from urllib.parse import urlencode

from checks.stage0_runtime import generation_payload, safe_state
from checks.test_stage1_cluster_e2e import wait_for
from checks.test_stage2_inventory_e2e import completed
from checks.test_stage3_transfer_logic import check_test_paths


# Installed only in node 3's isolated child processes.
_HOOK = r"""
import json, os, sys, time
from pathlib import Path
_resource_node = Path(os.environ["ORBIT_TEST_NODE_ROOT"])
def _resource_gate(name):
    marker = _resource_node / name
    deadline = time.monotonic() + 240
    while marker.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("예산 경합 시험의 해제 시간이 초과되었습니다.")
        time.sleep(.04)

if "stage2_web.experiment_worker" in sys.orig_argv:
    import psutil
    process = psutil.Process()
    (_resource_node / ("evaluation-pid-" + str(process.pid))).write_text(str(process.create_time()), "ascii")
    _resource_gate("hold-evaluation")

if "stage2_web.server" in sys.orig_argv:
    from stage2_web.cluster.transfer import TransferManager
    _resource_prepare = TransferManager._prepare
    def _gated_resource_input(self, *args, **kwargs):
        _resource_gate("hold-training-input")
        return _resource_prepare(self, *args, **kwargs)
    TransferManager._prepare = _gated_resource_input

    def _resource_worker_start(event, args):
        if event != "subprocess.Popen":
            return
        argv = args[1] if isinstance(args[1], str) else " ".join(map(str, args[1]))
        if "-m stage2_web.stage9_worker" not in argv:
            return
        import psutil
        alive = []
        for marker in _resource_node.glob("evaluation-pid-*"):
            pid = int(marker.name.rsplit("-", 1)[1])
            try:
                if psutil.Process(pid).create_time() == float(marker.read_text("ascii")):
                    alive.append(pid)
            except psutil.NoSuchProcess:
                pass
        with (_resource_node / "training-after-evaluation.jsonl").open("a", encoding="ascii") as log:
            print(json.dumps({"evaluation_alive": alive}), file=log)
    sys.addaudithook(_resource_worker_start)
"""


def configure(node):
    if node.number == 3:
        check_test_paths()
        for path in (node.temp, node.state, node.keys):
            safe_state(path)
        node.extra_env["ORBIT_STUDIO_CLUSTER_CPU_BUDGET"] = "2"
        with (node.temp / "sitecustomize.py").open("a", encoding="utf-8", newline="\n") as setup:
            setup.write(_HOOK)


def _evaluation_payload(node):
    source = generation_payload()
    source.update(name="예산 검증 · 평가 입력", duration_s=160, epoch_utc_iso="2026-10-12T02:03:38Z")
    source["stage3"].update(window_policy="scenario_group")
    local = node.ok("/api/jobs", source)["id"]
    completed(node, "/api/jobs/" + local)
    collection = node.ok("/api/collections", {"name": "평가 두 창", "dataset_ids": [local],
                                               "ratios": {"TRAIN": 0, "VALID": 0, "TEST": 100}})
    profile = "MTI2_COMMON_SPEC"
    matrix = node.ok("/api/experiments/matrix?" + urlencode({"gyro_profile": profile, "mag_profile": profile}))
    raw = next(c for c in matrix["conditions"] if c["id"] == "mekf-direct-raw")
    payload = {"name": "CPU 2개 평가", "collection_id": collection["id"], "split": "TEST", "workers": 2,
               "raw_noise": {k: {"mode": "dataset"} for k in ("gyro", "mag")},
               "conditions": [raw], "reference_id": raw["id"]}
    preview = node.ok("/api/experiments/preview", payload)
    if preview["window_count"] < 2 or preview["workers"] != 2:
        raise AssertionError("대조 평가가 독립 창 워커 2개를 요청해야 합니다.")
    return payload


def exercise(net, report, *, evaluation_first):
    """Network must have configure() installed before start, and use a new single fixture."""
    check_test_paths()
    first, node = net.nodes[1], net.nodes[3]
    asset = net.prepare_input()
    payload = _evaluation_payload(node)
    marker = safe_state(node.root / "hold-evaluation")
    input_gate = safe_state(node.root / "hold-training-input")
    starts = safe_state(node.root / "training-after-evaluation.jsonl")
    body = net.body("train_single", asset, target=3, mode="raw", features=False)
    target_id = net.ids[3]

    def observed_node():
        return next(row for row in first.ok("nodes")["nodes"] if row["node_id"] == target_id)

    def running_evaluation():
        row = observed_node()
        caps = row["capabilities"] or {}
        r = caps.get("resources") or {}
        return row if (row["state"] == "online"
                       and (not evaluation_first or row["train_wait_reason"] == "target_resources")
                       and r.get("cpu_total") == r.get("cpu_reserved") == 2 and r.get("memory_reserved_mib") == 1024
                       and caps.get("evaluation") == {"used": 2, "reserved": 2}
                       and len(list(node.root.glob("evaluation-pid-*"))) == 2) else None

    def submit():
        return first.ok("jobs", body)["job_id"]

    marker.touch()
    try:
        if not evaluation_first:
            input_gate.touch()
            jid = submit()
            def waiting_input():
                return any(e.get("phase") == "input_transfer" for e in first.ok("jobs/" + jid)["events"])
            wait_for("수령 뒤 입력 전송 대기", waiting_input, 120)
        experiment = node.ok("/api/experiments", payload)["id"]
        observed = wait_for("두 평가 워커의 사용 · 예약 heartbeat", running_evaluation, 120)
        if evaluation_first:
            jid = submit()

            def queued():
                job = first.ok("jobs/" + jid)
                return job if (job["status"] == "queued" and job["wait_reason"] == "target_resources"
                               and not job["attempts"]) else None
            waiting = wait_for("수령 전 계산 예산 대기", queued, 60)
        else:
            input_gate.unlink()
            def local_wait():
                return next((e for e in reversed(first.ok("jobs/" + jid)["events"])
                             if e.get("state") == "preparing" and e.get("phase") == "local_queue"
                             and e.get("reason") == "resource_wait"), None)
            waiting = wait_for("수령 후 계산 예산 대기", local_wait, 180)
            reason = waiting["summary"]
            if (reason["cpu_needed"] != 1 or reason["cpu_free"] != 0 or
                    {"kind": "evaluation", "local_id": experiment} not in reason["holders"]):
                raise AssertionError("대기 보고에 필요한 CPU, 여유 CPU 또는 점유 평가 ID가 없습니다.")
            wait_for("대상 노드의 장부 대기 표시", lambda: node.ok("status")["resources"]["waiting"], 20)
        if starts.exists():
            raise AssertionError("평가가 전체 예산을 예약하는 동안 학습 프로세스가 시작되었습니다.")
    finally:
        marker.unlink(missing_ok=True)
        input_gate.unlink(missing_ok=True)
    evaluated = completed(node, "/api/experiments/" + experiment)
    result = net.finish(first, jid)
    if evaluated.get("failed") or result["status"] != "succeeded":
        raise AssertionError("예산 반환 뒤 평가와 학습의 완료를 확인할 수 없습니다.")
    started = [json.loads(line) for line in starts.read_text("ascii").splitlines()] if starts.exists() else []
    if started != [{"evaluation_alive": []}]:
        raise AssertionError("평가 자식들이 모두 종료된 뒤 학습이 정확히 한 번 시작되어야 합니다.")
    def released():
        resources = node.ok("status")["resources"]
        return (resources["cpu_reserved"] == resources["memory_reserved_mib"] == 0
                and not resources["holders"] and not resources["waiting"])
    wait_for("예약 전량 반환", released, 30)
    report.setdefault("resource_contention", []).append({
        "order": "evaluation_first" if evaluation_first else "claim_first", "experiment_id": experiment,
        "job_id": jid, "request_id": body["request_id"], "capabilities": observed["capabilities"],
        "wait_reason": "target_resources" if evaluation_first else waiting["reason"],
        "training_starts": len(started), "evaluation_workers_alive_at_training_start": 0,
    })
