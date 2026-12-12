"""원본 실행과 묶음을 원래의 파일 배치와 지문으로 공유한다."""
import json
from functools import lru_cache

from . import artifact_scanners as scan
from .artifacts import ORIGINAL_COLLECTION, ORIGINAL_RUN, UnsupportedPath
from .cache_validation import CacheValidationError, check_limits, check_npz, tree_files
from ..runs import IDENTIFIER


@lru_cache(maxsize=4096)
def _array_headers(path, signature):
    # Recheck the bounded headers whenever the inventory sees a different file.
    check_npz(path)


def scan_run(ctx, key):
    item = scan._item("original_copy", key, key, "READY")
    if not IDENTIFIER.fullmatch(key):
        return dict(item, reason="unsupported_original")
    root = scan._plain(ctx.store.jobs / key)
    try:
        job = scan._json(root / "job.json")
        if job["status"] != "done":
            return dict(item, reason="not_ready")
        item["display_name"] = job.get("name") or key
        scan._track(ctx, "original_copy", key)
        names = {"request.json", "configuration.json", "summary.json", "data/manifest.json", "data/attitude.npz"}
        if scan._exists(root / "data/wheels.npz"):
            names.add("data/wheels.npz")
        for dirname in ("data/environment", "data/stage3"):
            directory = scan._plain(root / dirname)
            names.update(dirname + "/" + p for p in tree_files(directory))
        files = []
        for name in sorted(names):
            path = root / name
            if name.endswith(".npz"):
                _array_headers(path, scan._observe(path))
            files.append(scan._file(ctx, name, path))
        check_limits(dict(kind="original_copy", schema=ORIGINAL_RUN, files=files, dependencies={}))
        hashes = {row["path"]: row["sha256"] for row in files}
        item.update(asset=scan._asset(ctx, "original_copy", ORIGINAL_RUN, files),
                    summary=dict(manifest_sha256=hashes["data/stage3/manifest.json"],
                                 split_sha256=hashes["data/stage3/split_lock.json"]))
    except FileNotFoundError:
        item["reason"] = "missing_input"
    except UnsupportedPath:
        item["reason"] = "unsupported_path"
    except CacheValidationError as exc:
        item["reason"] = exc.reason
    return item


def scan_collection(ctx, key, batch_id):
    path = ctx.layout.collections / key / "manifest.json"
    doc = scan._json(path)
    item = scan._item("original_copy", key, doc["name"], "READY")
    members = []
    if any(not IDENTIFIER.fullmatch(m["id"]) for m in doc["members"]):
        return [dict(item, reason="unsupported_original")]
    for member in doc["members"]:
        run = scan_run(ctx, member["id"])
        if run["asset"] is None:
            return [dict(item, reason=run["reason"])]
        if any(member.get(k) and run["summary"][k] != member[k] for k in ("manifest_sha256", "split_sha256")):
            return [dict(item, reason="source_mismatch")]
        members.append(run)
    deps = {run["local_id"]: run["asset"]["asset_id"] for run in members}
    files = [scan._file(ctx, "manifest.json", path)]
    summary = dict(manifest_sha256=files[0]["sha256"])
    if batch_id:
        if batch_id != doc.get("source_batch_id") or not IDENTIFIER.fullmatch(batch_id):
            return [dict(item, reason="source_mismatch")]
        record = scan._json(ctx.layout.batches / batch_id / "batch.json")
        if record["collection_id"] != key or record["id"] != batch_id or record["status"] != "done":
            return [dict(item, reason="source_mismatch")]
        export = ctx.exports / "original_copy" / key / "batch.json"
        record.pop("cluster", None)
        scan._export(export, json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False).encode())
        files.append(scan._file(ctx, "batch.json", export))
        summary["batch_id"] = batch_id
    item.update(asset=scan._asset(ctx, "original_copy", ORIGINAL_COLLECTION, files, deps), summary=summary)
    return [*members, item]
