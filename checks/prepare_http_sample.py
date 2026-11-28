"""Build sample-600s through the installed web generation path for HTTP tests."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

from checks.stage0_runtime import generation_payload, live_server, safe_state


def prepare(state):
    state = safe_state(state)
    if state.exists() and any(state.iterdir()):
        raise ValueError("HTTP 예제 준비에는 빈 임시 상태 폴더가 필요합니다.")
    with live_server(state) as api:
        status, job = api.request("POST", "/api/jobs", generation_payload(sample=True))
        if status != 202:
            raise RuntimeError(f"HTTP 예제 생성 요청 실패 (HTTP {status})")
        api.wait(f"/api/jobs/{job['id']}")
    source = state / "runtime" / "jobs" / job["id"] / "data" / "stage3"
    sample = state / "data" / "stage3_sample" / "window_600s"
    shutil.copytree(source, sample)
    manifest_bytes = (sample / "manifest.json").read_bytes()
    split_hash = hashlib.sha256((sample / "split_lock.json").read_bytes()).hexdigest()
    manifest = json.loads(manifest_bytes)
    if (manifest["status"] != "READY" or manifest["window_policy"] != "scenario_group"
            or manifest["duration_s"] != 600 or manifest["window_s"] != 600
            or len(manifest["records"]) != 1 or split_hash != manifest["split_sha256"]):
        raise ValueError("600초 READY 예제의 창 또는 분할 해시가 일치하지 않습니다.")
    return {"manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "split_sha256": split_hash, "windows": len(manifest["records"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", type=Path, help="empty temporary state directory")
    started = time.monotonic()
    result = prepare(parser.parse_args().state)
    print(json.dumps({**result, "seconds": round(time.monotonic() - started, 2)}, sort_keys=True))
