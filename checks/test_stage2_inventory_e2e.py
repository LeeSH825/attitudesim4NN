"""서로의 파일시스템에 접근하지 않는 네 로컬 웹 서버의 공유 목록 검증."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from checks.stage0_runtime import training_generation_payload
from checks.stage0_runtime import _scratch, generation_payload, safe_state, sanitize_diagnostic
from checks.test_stage1_cluster_e2e import LOCAL, Node, http, safe_reason, wait_for


SUPPORT_FILES = ("EphemerisData/de430.bsp", "EphemerisData/naif0012.tls", "EphemerisData/de-403-masses.tpc",
                 "EphemerisData/pck00010.tpc", "LocalGravData/GGM03S-J2-only.txt", "MagneticField/WMM2025.COF")


def support_source():
    """The Basilisk files fetched by checks.stage0_ci support-data (CI) or the stage 0 scratch cache."""
    configured = os.environ.get("BSK_SUPPORT_DATA_CACHE")
    root = safe_state(configured) if configured else _scratch() / "bsk-support"
    missing = [name for name in SUPPORT_FILES if not (root / "supportData" / name).is_file()]
    if missing:
        raise AssertionError("Basilisk 지원 자료가 시험 캐시에 없습니다. 네트워크가 되는 셸에서 BSK_SUPPORT_DATA_CACHE를 "
                             ".tmp 아래로 지정하고 checks.stage0_ci support-data를 먼저 실행하세요: " + ", ".join(missing))
    return root


def isolate_caches(node, source):
    """Give the node private Basilisk, Torch and Matplotlib caches instead of the user's profile caches."""
    cache = safe_state(node.root / "bsk-support")
    for name in SUPPORT_FILES:
        target = cache / "supportData" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source / "supportData" / name, target)  # The node replaces, never edits, its cache files.
        except OSError:
            shutil.copyfile(source / "supportData" / name, target)
    caches = {"BSK_SUPPORT_DATA_CACHE": cache, "TORCH_HOME": node.root / "torch-cache",
              "MPLCONFIGDIR": node.root / "mpl-cache"}
    for path in caches.values():
        safe_state(path).mkdir(parents=True, exist_ok=True)
    node.extra_env = {key: str(path) for key, path in caches.items()}


def instrument_node(node):
    # sitecustomize is already installed by the stage 1 harness in this child's private TEMP.
    with (node.temp / "sitecustomize.py").open("a", encoding="utf-8") as setup:
        setup.write("""
import sys
def loopback_only(event, args):
    if event == "socket.connect" and args[1][0] != "127.0.0.1":
        raise OSError("Loopback required")
    if event == "socket.getaddrinfo" and args[0] not in ("127.0.0.1", "localhost", None):
        raise OSError("Loopback required")
sys.addaudithook(loopback_only)
""")
        if node.number == 3:
            setup.write("""
import http.client
original_read = http.client.HTTPResponse.read
def measure_response(response, *args, **kwargs):
    data = original_read(response, *args, **kwargs)
    if data:
        category = "control" if response.headers.get_content_type() == "application/json" else "payload"
        with (temp / "received-bytes").open("a", encoding="ascii") as report:
            report.write(f"{category} {len(data)}\\n")
    return data
http.client.HTTPResponse.read = measure_response
""")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def dataset_oracle(node, job_id):
    root = node.state / "runtime" / "jobs" / job_id / "data" / "stage3"
    manifest = json.loads((root / "manifest.json").read_bytes())
    paths = {name: root / name for name in ("manifest.json", "profiles.json", "protocol.json", "split_lock.json")
             if (root / name).is_file()}
    for row in manifest["records"]:
        if row.get("split") in ("GUARD", "TEST"):
            continue
        for rel in [row["truth"], row["field"], *(v["path"] for v in row["profiles"].values())]:
            paths[rel] = root / rel
        receipt = f"windows/{row['id']:04d}/receipt.json"
        if (root / receipt).exists():
            paths[receipt] = root / receipt
    paths["orbit_export/provenance.json"] = node.cluster / "exports" / "dataset" / job_id / "provenance.json"
    rows = []
    for name, path in sorted(paths.items()):
        payload = path.read_bytes()
        rows.append(dict(path=name, bytes=len(payload), sha256=sha256(payload).hexdigest()))
    wire = canonical(dict(format="orbit-studio-asset/1", kind="dataset", schema=manifest["schema"],
                          dependencies={}, files=rows))
    return sha256(wire).hexdigest(), wire


FRAME = re.compile(r'File "(?:[^"\r\n]*[\\/])?([^"\\/\r\n]+)", line (\d+), in ([^\s\r\n]+)')
# A job or batch record keeps str(exc), which has no class name: "[WinError 5] ...: 'a' -> 'b'".
OS_ERROR = re.compile(r"(?:\b([A-Za-z_]+(?:Error|Exception)): )?\[(?:WinError|Errno) (\d+)\]([^\r\n]*)")


def failure_evidence(error, log_text):
    """Keep frames as '<basename>:<line> <function>', OS error numbers and the basenames of the files they name."""
    frames = [f"{name}:{line} {function}" for name, line, function in FRAME.findall(log_text)]
    os_errors = []
    for kind, number, rest in OS_ERROR.findall(error + "\n" + log_text):
        names = [re.split(r"[\\/]+", quoted.rstrip("\\/"))[-1] for quoted in re.findall(r"'([^'\r\n]*)'", rest)]
        entry = f"{kind or 'OSError'} WinError {number}" + (" " + " -> ".join(n for n in names if n) if names else "")
        if entry not in os_errors:
            os_errors.append(entry)
    evidence = "; ".join(os_errors) + (" | frames " + " < ".join(reversed(frames[-12:])) if frames else "")
    # Basenames could still equal the account or machine name. Replace those like the stage 0 log filter.
    return sanitize_diagnostic(evidence)


def completed(node, path):
    deadline = time.monotonic() + 150
    while time.monotonic() < deadline:
        record = node.ok(path)
        if record["status"] in ("failed", "cancelled"):
            key = path.rsplit("/", 1)[-1]
            folder = node.state / "runtime" / ("stage9" if path.startswith("/api/stage9/") else "jobs") / key
            log = folder / "worker.log"
            if path.startswith("/api/batches/") and not log.is_file():
                # A batch runs its members as jobs; the newest member log holds the failing frames.
                logs = sorted((node.state / "runtime" / "jobs").glob("*/worker.log"), key=lambda f: f.stat().st_mtime)
                log = logs[-1] if logs else log
            tail = log.read_bytes()[-16384:].decode("utf-8", "replace") if log.is_file() else ""
            # Retain exception types and OS return codes only, including worker startup failures.
            diagnostic = str(record.get("error", "")) + "\n" + tail
            causes = re.findall(r"WinError \d+|\b[A-Za-z_]+(?:Error|Exception)\b|코드 -?\d+", diagnostic)
            evidence = failure_evidence(str(record.get("error", "")), tail)
            raise AssertionError(f"{node.number}번 로컬 작업 상태 {record['status']} ({', '.join(causes)})"
                                 + (f" [{evidence}]" if evidence else ""))
        if record["status"] == "done":
            return record
        time.sleep(.3)
    raise AssertionError(f"{node.number}번 로컬 작업 완료 시간 초과")


def logged_tail(node):
    safe = []
    for raw in node.logs[-18:]:
        line = raw.decode("utf-8", "replace").strip()
        if re.fullmatch(r"cluster (GET|POST) /(?:v1/[a-z/]+|unknown) [1-5][0-9]{2}", line):
            safe.append(line)
        elif match := re.search(r'"(GET|POST|DELETE) /api/[^"]*" (\d{3})', line):
            safe.append("웹 " + " ".join(match.groups()))
        elif match := re.search(r'File ".*[/\\]([a-zA-Z_]+\.py)", line (\d+)', line):
            safe.append(" ".join(match.groups()))
        else:
            safe.append("[비공개]")
    print(f"{node.number}번 로그 꼬리 " + " | ".join(safe), file=sys.stderr)
    evidence = failure_evidence("", b"".join(node.logs[-400:]).decode("utf-8", "replace"))
    if evidence:
        print(f"{node.number}번 서버 오류 {evidence}", file=sys.stderr)


class InventoryProcessesTest(unittest.TestCase):
    def test_real_generation_and_training_catalog(self):
        safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        if "ORBIT_STUDIO_CLUSTER_KEY_DIR" in os.environ:
            safe_state(os.environ["ORBIT_STUDIO_CLUSTER_KEY_DIR"])
        source = support_source()
        parent = Path(tempfile.mkdtemp(prefix="stage2-e2e-", dir=safe_state(os.environ["TEMP"])))
        secrets = set()
        nodes = [Node(parent, i, secrets) for i in (1, 2, 3, 5)]
        try:
            for node in nodes:
                isolate_caches(node, source)
                instrument_node(node)
            with patch.dict(os.environ, ORBIT_STUDIO_CLUSTER_RESCAN_S="2"):
                self.exercise(*nodes)
        except BaseException:
            for node in nodes:
                logged_tail(node)
            raise
        finally:
            for node in nodes:
                node.stop(force=True)
            for attempt in range(50):
                try:
                    shutil.rmtree(parent)
                    break
                except OSError:
                    if attempt == 49:
                        raise
                    time.sleep(.1)

    def exercise(self, first, second, third, fifth):
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(Node.start, (first, third, fifth)))
        settings = first.ok("network", dict(name="목록 시험", label="1번", advertise_host=LOCAL,
                                              bind_host=LOCAL, port=0))

        def enroll(node, perms):
            req = node.ok("join", dict(label=f"{node.number}번", invite_code=first.invite()["invite_code"],
                                       endpoint=settings["endpoint"], ca_fingerprint=settings["ca_fingerprint"]))
            first.ok("approve", dict(enrollment_id=req["enrollment_id"], permissions=perms))
            return wait_for("등록", lambda: node.ok("status").get("node_id"), 20)

        third_id = enroll(third, ["read"])
        fifth_id = enroll(fifth, ["read", "serve"])
        gen = training_generation_payload()
        key = fifth.ok("/api/jobs", dict(gen, name="A"))["id"]
        completed(fifth, "/api/jobs/" + key)
        directory = fifth.state / "runtime" / "jobs" / key
        lock = json.loads((directory / "data/stage3/split_lock.json").read_bytes())
        self.assertEqual([lock[k] for k in ("train", "guard", "validation_selection_ids")],
                         [list(range(5)), [5, 8], [6, 7]])
        self.assertEqual(lock["test"], [9])
        self.assertFalse(second.process)
        copy = second.state / "runtime/jobs" / key
        shutil.copytree(directory, copy)
        job = dict(start="raw60", source_kind="dataset", source_id=key, profile="MTI2_COMMON_SPEC", batch=1, passes=1,
                   threads=1, cache_mib=16, rounds=1, validate_every=1, mode="raw", features=False)
        train = fifth.ok("/api/stage9/jobs", dict(job, name="A 학습"))["id"]
        cancelled = fifth.ok("/api/stage9/jobs", dict(job, name="취소 이력"))["id"]
        fifth.ok("/api/stage9/jobs/" + cancelled + "/cancel", {})
        completed(fifth, "/api/stage9/jobs/" + train)
        hidden = fifth.ok("/api/jobs", {"truth": {"gyro_rate_hz": 10, "mag_rate_hz": 1}, "name": "B", "duration_s": 2, "orbit_source": "elements"})["id"]
        member_ids = []
        for day in (10, 11):
            member = dict(gen, duration_s=80, epoch_utc_iso=f"2026-10-{day}T02:03:38Z",
                          stage3=dict(gen["stage3"], window_policy="scenario_group"), name=f"시나리오 {day}")
            member_ids.append(fifth.ok("/api/jobs", member)["id"])
        completed(fifth, "/api/jobs/" + hidden)
        for member in member_ids:
            completed(fifth, "/api/jobs/" + member)
        second.start()
        second_id = enroll(second, ["read", "serve"])
        other = second.ok("/api/jobs", dict(gen, name="A", stage3=dict(gen["stage3"], seed=42)))["id"]
        selected = [{"scope": "generation", "local_id": key}, {"scope": "training"}, {"scope": "collection"}]
        fifth.ok("shares", {"selected": selected})
        second.ok("shares", {"selected": [{"scope": "generation", "local_id": i} for i in (key, other)]})
        code, error = fifth.raw("rescan", {}, csrf=False)
        self.assertEqual((code, safe_reason(error)), (403, "csrf_failed"))
        completed(second, "/api/jobs/" + other)
        collection = fifth.ok("/api/collections", dict(name="고정 묶음", dataset_ids=member_ids,
                              ratios={"TRAIN": 50, "VALID": 50, "TEST": 0}))["id"]
        fifth.ok("rescan", {})
        second.ok("rescan", {})

        def aliases(a):
            return {x["local_id"] for x in a["aliases"]}

        def ready(node):
            data = node.ok("catalog?limit=200")
            same = next((a for a in data["assets"] if a["kind"] == "dataset" and key in aliases(a)), None)
            runs = {x["local_run_id"]: x for x in data["histories"]}
            if (same and len(same["replicas"]) == 2 and runs.get(train, {}).get("result_asset_id")
                    and runs.get(cancelled, {}).get("status") == "cancelled"
                    and any(a["kind"] == "collection" and collection in aliases(a) for a in data["assets"])
                    and any(a["kind"] == "dataset" and other in aliases(a) for a in data["assets"])):
                return data, same, runs
        reference = None
        for node in (first, second, third):
            data, same, runs = wait_for(f"{node.number}번 목록 수렴", lambda: ready(node), 45)
            oracle_id, wire = dataset_oracle(fifth, key)
            self.assertEqual(same["asset_id"], oracle_id)
            self.assertEqual((fifth.cluster / "exports/manifests" / (oracle_id + ".json")).read_bytes(), wire)
            self.assertEqual({r["node_id"] for r in same["replicas"]}, {second_id, fifth_id})
            different = next(a for a in data["assets"] if a["kind"] == "dataset" and other in aliases(a))
            self.assertNotEqual(different["asset_id"], oracle_id)
            self.assertEqual({x["display_name"] for x in different["aliases"] + same["aliases"]}, {"A"})
            self.assertNotIn(hidden, json.dumps(data))
            record = runs[train]
            self.assertEqual((record["origin_node_id"], record["status"], record["mode"]), (fifth_id, "done", "raw"))
            self.assertEqual((record["input"]["id"], record["input"]["asset_id"]), (key, oracle_id))
            identity = {k: record[k] for k in ("origin_node_id", "local_run_id", "mode", "status", "input", "result_asset_id")}
            if reference:
                self.assertEqual(identity, reference)
            reference = identity
            self.assertEqual(len(next(a for a in data["assets"] if a["kind"] == "collection")["dependencies"]), 2)
            self.assertFalse(any(str(n.root) in json.dumps(data, ensure_ascii=False).replace("\\\\", "\\")
                                 for n in (first, second, third, fifth)))
            self.assertFalse(any(s.encode() in canonical(data) for s in fifth.secrets))
        payloads = [p for p in third.state.rglob("*") if p.is_file() and
                    (p.suffix.lower() in (".npz", ".pt") or p.name == "results.zip" or "objects" in p.parts)]
        self.assertEqual(sum(p.stat().st_size for p in payloads), 0)
        self.assertEqual(len(payloads), 0)
        received = {"control": 0, "payload": 0}
        for line in (third.temp / "received-bytes").read_text(encoding="ascii").splitlines():
            kind, nbytes = line.split()
            received[kind] += int(nbytes)
        self.assertGreater(received["control"], 0)
        self.assertEqual(received["payload"], 0)

        def replicas(node):
            row = next(a for a in node.ok("catalog?kind=dataset")["assets"] if a["asset_id"] == oracle_id)
            return {r["node_id"]: r for r in row["replicas"]}

        fifth.stop(force=True)
        for node in (first, third):
            last = replicas(node)[fifth_id]["last_seen"]
            wait_for("오프라인", lambda: replicas(node)[fifth_id]["node_state"] == "offline", 15)
            self.assertEqual(replicas(node)[fifth_id]["last_seen"], last)
        fifth.start()
        wait_for("재접속", lambda: replicas(first)[fifth_id]["node_state"] == "online", 15)
        self.assertEqual(len(replicas(first)), 2)
        def remove():
            return http(HTTPConnection(LOCAL, second.port, timeout=10), "DELETE", "/api/jobs/" + key)[:2]
        code, response = remove()
        if code == 409:
            code, response = wait_for("기록 읽기 완료", lambda: (r if (r := remove())[0] != 409 else None))
        self.assertEqual(code, 200)
        self.assertFalse(copy.exists())
        fifth.ok("shares", {"selected": [*selected, {"scope": "training", "local_id": cancelled, "enabled": False}]})
        for node in (first, third):
            wait_for("확정 삭제", lambda: set(replicas(node)) == {fifth_id}, 20)
            wait_for("공유 해제", lambda: all(x["local_run_id"] != cancelled
                     for x in node.ok("catalog?kind=training")["histories"]), 20)
        self.assertEqual(fifth.ok("/api/stage9/jobs/" + cancelled)["status"], "cancelled")
        first.ok("permissions", {"node_id": third_id, "permissions": []})
        status, refusal = third.raw("catalog")
        self.assertEqual((status, safe_reason(refusal)), (403, "permission_denied"))
        first.ok("permissions", {"node_id": third_id, "permissions": ["read"]})
        self.assertEqual(third.raw("catalog")[0], 200)
        for node in (second, third, fifth, first):
            node.stop()
        for node in (first, second, third, fifth):
            needles = {s.encode() for s in node.secrets} | {b"PRIVATE KEY-----"}
            for other_node in (first, second, third, fifth):
                if node is not other_node:
                    path = str(other_node.root)
                    needles.update(x.encode() for x in (path, path.replace("\\", "/"), path.replace("\\", "\\\\")))
            self.assertFalse(any(v in b"".join(node.logs) for v in needles), "로그에 비공개 값이 남았습니다.")
            for path in node.root.rglob("*"):
                if path.is_file() and not path.is_relative_to(node.keys):
                    with path.open("rb") as stream:
                        suffix = b""
                        overlap = max(map(len, needles))
                        for block in iter(lambda: stream.read(1024 * 1024), b""):
                            data = suffix + block
                            self.assertFalse(any(v in data for v in needles), "상태 파일에 비공개 값이 남았습니다.")
                            suffix = data[-overlap:]


if __name__ == "__main__":
    unittest.main()
