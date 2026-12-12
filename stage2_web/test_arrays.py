"""등록된 TEST 요약에 해당하는 그래프 자료를 명시적 요청으로 가져온다."""

from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from threading import Lock

from srcs.configs.paths import layout_for
from .cluster import imports
from .cluster.cache_validation import confined, file_digest, test_output_hashes, tree_files
from .cluster.errors import ClusterError, MESSAGES
from .cluster.transfer import TransferManager
from .filter_data import saved_file
from .heldout_evaluation import _directory, _results_lock, result_folder, saved_result
from .jobs import _publish_output
from .runs import IDENTIFIER, read_json, write_json


_OFFLINE = {"no_provider", "provider_unreachable", "provider_offline", "no_replica", "provider_unavailable"}
_MISMATCH = {"hash_mismatch", "source_mismatch", "unsupported_path", "protocol_error", "asset_conflict"}
_fetch_lock = Lock()


def _update_marker(store, result):
    run_id = result["local_run_id"]
    if not re.fullmatch(r"cluster/[0-9a-f]{32}", run_id):
        raise ValueError("가져온 모델의 실행 ID를 확인하세요.")
    path = saved_file(layout_for(store).runs / run_id / "test-evaluation.json")
    if path.is_file():
        marker = read_json(path)
        if (marker.get("id") == result["id"] and marker.get("checkpoint_sha256") == result["checkpoint_sha256"]
                and marker.get("arrays") != result["arrays"]):
            write_json(path, dict(marker, arrays=result["arrays"]))


def _status(runtime, result, state, detail):
    arrays = dict(state="rejected" if state == "rejected" else "remote",
                  node_id=result["evaluated_by"]["node_id"], detail=detail)
    with _results_lock:
        if arrays != result["arrays"]:
            result = dict(result, arrays=arrays)
            write_json(result_folder(runtime.store, result["id"]) / "result.json", result)
        _update_marker(runtime.store, result)
    return dict(id=result["id"], state=state, arrays=arrays)


def _unavailable(runtime, result, reason):
    if reason == "limit_exceeded":
        return _status(runtime, result, "rejected", MESSAGES[reason])
    if reason in _MISMATCH:
        return _status(runtime, result, "rejected", "그래프 자료의 파일 목록 또는 SHA-256이 TEST 요약과 다릅니다.")
    if reason in _OFFLINE:
        node = result["evaluated_by"]["node_id"]
        try:
            nodes = runtime.action("nodes", {})["nodes"]
            name = next((row["label"] for row in nodes if row["node_id"] == node), node)
        except ClusterError:
            name = node
        detail = f"그래프 자료가 있는 노드({name})가 꺼져 있습니다"
    else:
        detail = MESSAGES.get(reason, "그래프 자료를 가져올 수 없습니다.")
    return _status(runtime, result, "unavailable", detail)


def _publish(store, result, root, origin):
    expected = test_output_hashes(result)
    files = tree_files(root)
    if origin:
        files = {p for p in files if p != "result.json" and not p.startswith("identity/")}
    if files != expected.keys():
        raise ValueError("그래프 자료의 파일 목록이 TEST 요약과 다릅니다.")
    folder = result_folder(store, result["id"])
    local = dict(result, arrays={"state": "local"})
    with TemporaryDirectory(dir=folder.parent, prefix=".arrays-") as tmp:
        staged = Path(tmp) / folder.name
        staged.mkdir()
        for name, digest in expected.items():
            path = staged / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(confined(root, name), path)
            if file_digest(path) != digest:
                raise ValueError("그래프 자료의 SHA-256이 TEST 요약과 다릅니다.")
        write_json(staged / "result.json", local)
        previous = folder.with_name(".arrays-previous-" + folder.name)
        with _results_lock:
            _publish_output(folder, previous)
            try:
                _publish_output(staged, folder)
            except BaseException:
                previous.rename(folder)
                raise
            _update_marker(store, local)
            shutil.rmtree(previous, ignore_errors=True)
    return local


def _fetch(runtime, ident):
    with _fetch_lock:
        try:
            result = saved_result(runtime.store, ident)
        except FileNotFoundError:
            raise ClusterError("not_found", 404) from None
        if result.get("state") != "complete":
            raise ClusterError("result_unavailable", 409)
        arrays = result.get("arrays", {"state": "local"})
        if arrays["state"] == "local":
            if result.get("local_run_id"):
                with _results_lock:
                    _update_marker(runtime.store, result)
            return dict(id=ident, state="available", arrays=arrays)
        summary = result["summary_asset_id"]
        try:
            asset = imports._latest_evaluation(runtime, summary, "test_evaluation_arrays")
            if not asset:
                return _status(runtime, result, "unavailable", "노드에서 게시한 그래프 자료를 찾을 수 없습니다.")
            transfer = imports._bring(runtime, dict(kind="test_evaluation_arrays", asset_id=asset,
                                                   retry=bool(arrays.get("detail"))))
            reason = transfer.get("reason")
            if reason in _OFFLINE or reason in _MISMATCH or transfer["state"] == "failed":
                return _unavailable(runtime, result, reason)
            if transfer["state"] == "transferring":
                return dict(transfer, arrays=arrays, id=ident)
            with runtime.cache.lease(asset, "test_evaluation_arrays", members=False) as (root, info, deps):
                if deps != {"test_evaluation_result": summary}:
                    return _unavailable(runtime, result, "source_mismatch")
                try:
                    local = _publish(runtime.store, result, root, info["source"] == "cluster_origin")
                except ValueError:
                    return _unavailable(runtime, result, "source_mismatch")
        except ClusterError as exc:
            return _unavailable(runtime, result, exc.reason)
        except OSError as exc:
            current = saved_result(runtime.store, ident)
            if current["arrays"]["state"] == "local":
                return dict(id=ident, state="available", arrays=current["arrays"])
            return _unavailable(runtime, current, TransferManager._io_reason(exc))
        return dict(id=ident, state="available", arrays=local["arrays"])


def fetch_arrays(runtime, body):
    if isinstance(body, dict) and set(body) == {"id"} and isinstance(body["id"], str) and IDENTIFIER.fullmatch(body["id"]):
        return _fetch(runtime, body["id"])
    if not isinstance(body, dict) or set(body) != {"all"} or body["all"] is not True:
        raise ClusterError("invalid_request")
    directory = _directory(runtime.store)
    items = []
    with _results_lock:
        for previous in directory.glob(".arrays-previous-*"):
            result_folder(runtime.store, previous.name.removeprefix(".arrays-previous-"))
        ids = sorted(p.parent.name for p in directory.glob("*/result.json") if IDENTIFIER.fullmatch(p.parent.name))
    for ident in ids:
        result = saved_result(runtime.store, ident)
        if result.get("state") == "complete" and result.get("arrays", {}).get("state", "local") != "local":
            items.append(_fetch(runtime, ident))
    states = {row["state"] for row in items}
    state = next((s for s in ("transferring", "rejected", "unavailable") if s in states), "available")
    return dict(state=state, items=items)
