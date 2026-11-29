"""Run outside CI to time 2,000 verify round trips and a 2,000-file end-to-end transfer."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import threading
import time
from types import SimpleNamespace

from cryptography.hazmat.primitives import hashes

from checks.stage0_runtime import safe_state
from checks.stage3_provider_cases import ProviderCases
from stage2_web.cluster import artifacts, db, ledger, pki
from stage2_web.cluster.cache import VerifiedCache
from stage2_web.cluster.transfer import TransferManager


def asset(network, count):
    from checks.stage3_cache_cases import scientific_files
    from stage2_web.cluster.artifact_scanners import _dataset_path

    source = network.inv
    name = "project-600s"
    _, contents = scientific_files(source, "a" * 32)
    root = _dataset_path(source, name)
    contents.update({f"samples/{i:05}.bin": i.to_bytes(32, "little") for i in range(count - len(contents))})
    rows = []
    for filename, value in contents.items():
        location = (source.exports / "dataset" / name / "provenance.json"
                    if filename == "orbit_export/provenance.json" else root / filename)
        location.parent.mkdir(parents=True, exist_ok=True)
        location.write_bytes(value)
        rows.append(dict(path=filename, bytes=len(value), sha256=source.hash_file(location)))
    data = artifacts.asset_manifest("dataset", "bee-profile-data-v1", rows)
    aid = sha256(data).hexdigest()
    (source.exports / "manifests" / (aid + ".json")).write_bytes(data)
    item = dict(kind="dataset", local_id=name, display_name=name, availability="confirmed",
                asset={"asset_id": aid, "kind": "dataset"})
    with db.transaction(source.path) as conn:
        conn.execute("INSERT INTO inventory_items VALUES('dataset',?,1,?,?)", (name, aid, json.dumps(item)))
    network.seed_asset(aid, "dataset", {})
    size = sum(r["bytes"] for r in rows)
    with db.transaction(network.co.path) as conn:
        conn.execute("UPDATE assets SET bytes=?,file_count=? WHERE asset_id=?", (size, len(rows), aid))
    return aid, len(rows), size


def run(samples, file_count):
    safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
    network = ProviderCases()
    try:
        network.setUp()
        network.co.clock = time.time
        network.co.interval = 10
        network.service.clock = time.time
        stop = threading.Event()
        def heartbeat():
            while not stop.wait(5):
                network.agent.tick()
        thread = threading.Thread(target=heartbeat, daemon=True)
        thread.start()
        network.addCleanup(thread.join, 10)
        network.addCleanup(stop.set)
        cert = pki.load_cert(network.peer.store.read()["certificate"]).fingerprint(hashes.SHA256()).hex()
        deadline = 0
        latencies = []
        for _ in range(samples):
            if time.time() + 2 >= deadline:
                grant = network.plan()[-1]["grant"]
                deadline = grant["expires_at"]
                request = dict(protocol_version=1, grant_id=grant["grant_id"], asset_id=network.aid,
                               grant_sha256=sha256(ledger.canonical_json(grant)).hexdigest(),
                               recipient_certificate_sha256=cert)
            start = time.perf_counter()
            reply = network.agent.relay("/v1/transfers/verify", request)
            latencies.append(1000 * (time.perf_counter() - start))
            if reply["state"] != "valid":
                raise RuntimeError("전송권 검증 실패")
        ordered = sorted(latencies)
        result = dict(verify_count=len(ordered), rtt_ms=dict(min=ordered[0], median=median(ordered),
                      p95=ordered[(95*len(ordered)-1)//100], p99=ordered[(99*len(ordered)-1)//100], max=ordered[-1]))
        aid, n, size = asset(network, file_count)
        receiver = SimpleNamespace(folder=safe_state(network.root / "receiver"))
        cache = VerifiedCache(receiver, network.peer, None, network.peer.keys, root=safe_state(network.root / "cache"))
        cache.start()
        manager = TransferManager(network.peer, cache, 1)
        manager.start()
        network.addCleanup(manager.close)
        start = time.perf_counter()
        request_id = manager.request(aid)
        while time.perf_counter() - start < 3600:
            item = manager.get_request(request_id)
            if item["state"] == "verified":
                break
            if item["state"] == "failed":
                raise RuntimeError("측정용 전송 실패 " + str(item["reason"]))
            time.sleep(.1)
        else:
            raise TimeoutError("전송 시간 초과")
        elapsed = time.perf_counter() - start
        with cache.lease(aid, "dataset"):
            pass
        result.update(files=n, payload_bytes=size, elapsed_s=elapsed, files_per_s=n/elapsed,
                      projected_20000_s=20000*elapsed/n)
    finally:
        if not network.doCleanups() or (hasattr(network, "root") and network.root.exists()):
            raise RuntimeError("측정용 연결·임시 루트 정리를 완료하지 못했습니다.")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--files", type=int, default=2000)
    args = parser.parse_args()
    if args.samples < 1 or args.files < 32:
        parser.error("positive samples and at least 32 files required")
    run(args.samples, args.files)
