"""Run an isolated, loopback-only Orbit Studio preview until interrupted."""
import argparse
from contextlib import contextmanager, ExitStack
import os
from pathlib import Path
import secrets
import tempfile
from time import sleep
from unittest.mock import patch

from checks.stage0_runtime import PROJECT, LANE_ROOT, _scratch, generation_payload, safe_state
from checks.test_stage1_cluster_e2e import LOCAL, Node, wait_for
from checks.test_stage2_inventory_e2e import instrument_node, isolate_caches, support_source
from checks.test_stage4_jobs_e2e import cleanup_tree


RESERVED_PORTS = {8012, 8439, 8443, 8444}
LOOPBACK = {"bind_host": LOCAL, "advertise_host": LOCAL, "port": 0}


def port_number(value):
    port = int(value)
    if port in RESERVED_PORTS or not 0 <= port <= 65535:
        raise ValueError("미리보기 전용 빈 포트를 지정하세요.")
    return port


class Preview:
    def __init__(self, root):
        self.root = root
        self.nodes = {}
        self.job = None
        self.target = None

    def add(self, stack, number, port=0, mode=None):
        node = Node(self.root, number, set())
        isolate_caches(node, support_source())
        instrument_node(node)
        node.extra_env["ORBIT_STUDIO_CLUSTER_CACHE_DIR"] = str(node.cluster / "cache")
        stack.callback(node.stop)
        node.start(mode, port=port, direct_python=True, separate_console_group=True)
        self.nodes[number] = node
        return node

    def populate(self, stack):
        first = self.nodes[1]
        info = first.ok("network", dict(LOOPBACK, name="도움말 미리보기", label="조정자"))
        second = self.add(stack, 2)
        third = self.add(stack, 3)
        for node, label in ((second, "실행 노드"), (third, "승인 대기 PC")):
            request = node.ok("join", dict(label=label, endpoint=info["endpoint"],
                              ca_fingerprint=info["ca_fingerprint"], invite_code=first.invite()["invite_code"]))
            if node is second:
                first.ok("approve", {"enrollment_id": request["enrollment_id"],
                                     "permissions": ["read", "execute", "serve"]})
        self.target = wait_for("에이전트 승인", lambda: second.ok("status").get("node_id"), 45)
        second.ok("provider", LOOPBACK)
        wait_for("실행 노드 연결", lambda: any(row["node_id"] == self.target and row["state"] == "online"
                 for row in first.ok("nodes")["nodes"]), 45)
        # One sensor window gives us a result to open and a small dataset to transfer.
        document = generation_payload()
        document.update(duration_s=80, stage3=dict(document["stage3"], window_policy="scenario_group"))
        first_job = first.ok("jobs", dict(request_id=secrets.token_hex(16), target_node_id=self.target,
                             kind="generate", params=dict(name="센서 예제 생성", document=document)))
        self.job = first_job["job_id"]

        def finished():
            job = first.ok("jobs/" + self.job)
            if job["status"] in {"failed", "cancelled", "unknown"}:
                raise RuntimeError("미리보기 생성 작업을 완료하지 못했습니다.")
            return job if job["status"] == "succeeded" else None

        job = wait_for("미리보기 생성 작업", finished, 240)
        asset = job["result"]["assets"]["dataset"]
        wait_for("공유 목록 게시", lambda: any(row["asset_id"] == asset for row in
                 first.ok("catalog?kind=dataset")["assets"]), 60)
        first.ok("transfers", {"asset_id": asset})
        wait_for("검증 사본 수신", lambda: any(row["asset_id"] == asset and row["state"] == "verified"
                 for row in first.ok("cache")["items"]), 120)


@contextmanager
def preview(port=0, *, empty=False, keep=False, mode=None):
    port = port_number(port)
    scratch = PROJECT / ".tmp"
    parent = scratch if _scratch() == scratch else LANE_ROOT
    if scratch.resolve() != scratch or parent.resolve() != parent:
        raise ValueError("작업 트리의 임시 폴더를 확인하세요.")
    parent.mkdir(exist_ok=True, parents=True)
    with ExitStack() as stack:
        root = safe_state(Path(tempfile.mkdtemp(prefix="stage8-preview-", dir=parent)))
        if not keep:
            # Chromium이 마지막 로그 핸들을 닫을 때까지 시험 전용 폴더의 정리를 재시도한다.
            stack.callback(cleanup_tree, root)
        temp = root / "temp"
        temp.mkdir()
        env = dict.fromkeys(("TEMP", "TMP", "TMPDIR"), str(temp))
        env.update(ORBIT_STUDIO_STATE_DIR=str(root / "state"),
                   BSK_SUPPORT_DATA_CACHE=str(_scratch() / "bsk-support"),
                   MPLCONFIGDIR=str(temp / "mpl"), TORCH_HOME=str(temp / "torch"))
        stack.enter_context(patch.dict(os.environ, env))
        for key in ("ORBIT_STUDIO_CLUSTER_MODE", "ORBIT_STUDIO_INSTALL_ROOT", "ORBIT_STUDIO_CLUSTER_KEY_DIR",
                    "ORBIT_STUDIO_CLUSTER_CACHE_DIR", "ORBIT_STAGE6_HEARTBEATS", "ORBIT_STAGE6_SHOTS"):
            os.environ.pop(key, None)
        safe_state(root)
        sample = Preview(root)
        sample.add(stack, 1, port=port, mode=mode)
        if not empty:
            sample.populate(stack)
        yield sample


def main():
    parser = argparse.ArgumentParser(description="임시 노드 네트워크 미리보기")
    parser.add_argument("--port", type=port_number, default=0)
    parser.add_argument("--empty", action="store_true")
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args()
    try:
        with preview(args.port, empty=args.empty, keep=args.keep) as sample:
            node = sample.nodes[1]
            print(f"http://{LOCAL}:{node.port}/#cluster", flush=True)
            print(node.keys / "operator-login.txt", flush=True)
            while True:
                sleep(0.5)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
