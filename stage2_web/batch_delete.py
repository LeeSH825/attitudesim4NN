"""Check references and finish a durable request to remove a locally generated batch."""

from datetime import datetime, timezone
import json
import os
import stat

from srcs.datasets.collection_store import read_version

from . import collections, runs
from .collections import CollectionConflictError


class BatchDeleteConflict(CollectionConflictError):
    def __init__(self, result):
        super().__init__(result["blockers"][0]["name"])
        self.result = result


def _block(kind, key, name, link):
    return {"kind": kind, "id": key, "name": name, "link": link}


def _ordinary(directory):
    try:
        return (directory.is_dir() and directory.resolve() == directory and not directory.is_symlink()
                and not getattr(directory, "is_junction", lambda: False)())
    except (OSError, RuntimeError):
        return False


def _marker_ids(marker):
    if not isinstance(marker, dict) or not isinstance(marker.get("started_at"), str):
        raise ValueError("삭제 기록을 확인하세요.")
    for field in ("runs", "versions"):
        ids = marker.get(field)
        if (not isinstance(ids, list)
                or any(not isinstance(k, str) or not runs.IDENTIFIER.fullmatch(k) for k in ids)
                or len(ids) != len(set(ids))):
            raise ValueError("삭제 기록의 식별자를 확인하세요.")
    return marker["runs"], marker["versions"]


def load_markers(store):
    """Hide pending sources in a probe too, without changing any files."""
    pending = {k: r for k, r in store.batches.records.items() if "deleting" in r}
    if not pending:
        return
    store.deleting_runs.update(k for k, row in store._records.items() if row.get("batch_id") in pending)
    for record in pending.values():
        try:
            ids, versions = _marker_ids(record["deleting"])
        except ValueError:
            continue
        store.deleting_runs.update(k for k in ids if k not in store._records)
        store.deleting_versions.update(k for k in versions if not (store.layout.collections / k).exists())
    for path in store.layout.collections.glob("*/manifest.json"):
        if not runs.IDENTIFIER.fullmatch(path.parent.name) or path.resolve() != path:
            continue
        try:
            version = read_version(store.layout, path.parent.name)
        except (ValueError, OSError):
            continue
        if version.get("source_batch_id") in pending:
            store.deleting_versions.add(version["id"])


def _verify_recovery(store, key, run_ids, versions):
    # Before moving anything, verify the cut recorded before the crash still owns the sources.
    # An incomplete or damaged marker must never remove a foreign run or orphan an owned version.
    with store._lock:
        current = {k for k, row in store._records.items() if row.get("batch_id") == key}
        if not current.issubset(run_ids) or any(k in store._records and k not in current for k in run_ids):
            raise ValueError("삭제 기록과 일괄 생성의 실행이 다릅니다.")
    for path in store.layout.collections.glob("*/manifest.json"):
        if not runs.IDENTIFIER.fullmatch(path.parent.name):
            continue
        record = read_version(store.layout, path.parent.name)
        if record.get("source_batch_id") == key and record["id"] not in versions:
            raise ValueError("삭제 기록과 일괄 생성의 저장 버전이 다릅니다.")


def run_bytes(store, ids, *, pause=None):
    """Measure regular files only, without traversing symbolic links or Windows junctions.

    pause, if given, is called before each run so a background measurement can wait.
    """
    size = 0
    for key in ids:
        if pause is not None:
            pause()
        root = store.jobs / key
        if not _ordinary(root):
            return None
        pending = [root]
        try:
            while pending:
                with os.scandir(pending.pop()) as entries:
                    for entry in entries:
                        info = entry.stat(follow_symlinks=False)
                        if getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                            continue
                        if stat.S_ISDIR(info.st_mode):
                            pending.append(entry.path)
                        elif stat.S_ISREG(info.st_mode):
                            size += info.st_size
        except OSError:
            return None
    return size


def _versions(store, batch_id, run_ids):
    own = []
    blockers = []
    for path in store.layout.collections.glob("*/manifest.json"):
        key = path.parent.name
        if not runs.IDENTIFIER.fullmatch(key):
            continue
        try:
            version = read_version(store.layout, key)
        except FileNotFoundError:
            continue  # A different, previously marked deletion completed this rename.
        if version.get("source_batch_id") == batch_id:
            own.append({k: version[k] for k in ("id", "name", "version")})
        elif any(member["id"] in run_ids for member in version["members"]):
            name = f"{version['name']} · v{version['version']}"
            blockers.append(_block("version", key, name, f"#collections/version/{key}"))
    return sorted(own, key=lambda v: v["id"]), blockers


def _training(store, run_ids, version_ids):
    blockers = {}
    with store.training.lock:
        groups = store.training.groups
        for is_group, records in ((True, groups), (False, store.training.records)):
            for key, row in records.items():
                source, request = row.get("source") or {}, row.get("request") or {}
                kind = source.get("kind") or request.get("source_kind")
                source_id = source.get("id") or request.get("source_id")
                if kind == "collection" and source_id in version_ids:
                    link = f"#filter/collection/{source_id}"
                elif kind == "dataset" and source_id in run_ids:
                    link = f"#filter/{source_id}"
                else:
                    continue
                group_id = key if is_group else row.get("group_id")
                if group_id in groups:
                    key = group_id
                    row = groups[group_id]
                    link = f"#filters/group/{key}"
                blockers[key] = _block("training", key, row.get("name") or key, link)
    return list(blockers.values())


def _references(store, key, run_ids):
    versions, blockers = _versions(store, key, run_ids)
    version_ids = {v["id"] for v in versions}
    blockers.extend(_training(store, run_ids, version_ids))
    if version_ids:
        with store.experiments.lock:
            rows = store.experiments.db.execute("""
                SELECT id, json_extract(spec, '$.name') AS name FROM experiments
                WHERE json_extract(spec, '$.collection_id') IN (SELECT value FROM json_each(?))
                """, (json.dumps(sorted(version_ids)),)).fetchall()
        blockers.extend(_block("experiment", row["id"], row["name"], f"#experiments/run/{row['id']}") for row in rows)
    shared = 0
    if getattr(store, "inventory", None) is not None or getattr(store, "cluster_runtime", None) is not None:
        from .cluster.inventory import batch_references
        shared, remote = batch_references(store, run_ids, version_ids)
        blockers.extend(remote)
    return versions, version_ids, blockers, shared


def _inspect(store, key, delete):
    manager = store.batches
    link = f"#collections/batch/{key}"
    with manager.lock:
        record = manager._record(key)
        if store.recovering_deletions:
            return _busy_result(store, key, "파일을 정리하는 중입니다. 잠시 후 다시 시도하세요."), None
        if "deleting" in record:
            if key in store.active_deletions:
                return _busy_result(store, key, "삭제 중인 묶음입니다"), None
            if "cluster" in record:
                return _busy_result(store, key, "다른 PC가 맡긴 묶음", kind="remote_batch"), None
            try:
                run_ids, version_ids = _marker_ids(record["deleting"])
            except ValueError as exc:
                return _busy_result(store, key, str(exc)), None
            if delete:
                store.active_deletions.add(key)
                store.failed_deletions.discard(key)
            return dict(can_delete=True, resuming=True, message="삭제를 마치지 못했습니다. 다시 시도하세요.",
                        runs=len(run_ids), bytes=None, versions=[{"id": k} for k in version_ids],
                        shared=0, blockers=[]), None
    while True:
        with store._lock:
            run_ids = {k for k, row in store._records.items() if row.get("batch_id") == key}
        # A registration cannot publish a reference during this scan. No manager lock is held
        # across manifest reads, training inspection or SQL. Generation may still advance.
        versions, version_ids, blockers, shared = _references(store, key, run_ids)
        with manager.lock, store._lock:
            record = manager._record(key)
            if store.recovering_deletions:
                return _busy_result(store, key, "파일을 정리하는 중입니다. 잠시 후 다시 시도하세요."), None
            members = {k: row["status"] for k, row in store._records.items() if row.get("batch_id") == key}
            if run_ids != members.keys():
                continue
            if "cluster" in record:
                blockers.append(_block("remote_batch", key, "다른 PC가 맡긴 묶음", link))
            if (record["status"] not in ("done", "failed", "cancelled")
                    or any(s in ("queued", "running") for s in members.values())):
                name = "먼저 생성 중단을 누르세요" if record["status"] == "paused" else "생성 중인 일괄 생성 데이터입니다."
                blockers.append(_block("generating", key, name, link))
            if any(store._readers[k] for k in run_ids) or any(store._collection_readers[k] for k in version_ids):
                blockers.append(_block("reading", key, "자료를 읽는 중입니다. 잠시 후 다시 시도하세요.", link))
            if delete and not blockers:
                marker = dict(started_at=datetime.now(timezone.utc).isoformat(),
                              runs=sorted(run_ids), versions=sorted(version_ids))
                manager._save(dict(record, deleting=marker))
                store.active_deletions.add(key)
                store.deleting_runs.update(run_ids)
                store.deleting_versions.update(version_ids)
        return dict(can_delete=not blockers, runs=len(run_ids), bytes=None,
                    versions=versions, shared=shared, blockers=blockers), run_ids


def _resume_version(layout, owner, key):
    for folder in (".deleting-" + key, key):
        path = layout.collections / folder / "manifest.json"
        try:
            if path.resolve() == path and path.is_file():
                row = runs.read_json(path)
                if row.get("id") == key and row.get("source_batch_id") == owner:
                    return {field: row[field] for field in ("id", "name", "version")}
        except (OSError, ValueError, KeyError, AttributeError):
            continue
    return {"id": key, "name": None, "version": None}


def _busy_result(store, key, message, *, kind="reading"):
    # Neither the run nor the batch lock may extend the registration timeout. Their key
    # snapshots are informational only; an exclusive check repeats everything before a write.
    count = sum(row.get("batch_id") == key for row in store._records.copy().values())
    return dict(can_delete=False, runs=count, bytes=None, versions=[], shared=0,
                blockers=[_block(kind, key, message, f"#collections/batch/{key}")])


def check_delete(store, batch_id, *, delete=False):
    # The gate precedes all manager locks. The batch, training and experiment managers
    # are inspected separately. BatchManager.lock -> RunStore._lock and TrainingJobs.lock
    # -> cache.lock -> RunStore._lock are the existing nested orders. Read leases and the
    # final reader check/marker share RunStore._lock; it never precedes a manager lock.
    measured_ids = None
    with store.deletion_check() as ready:
        if not ready:
            if not isinstance(batch_id, str) or batch_id not in store.batches.records:
                raise FileNotFoundError("일괄 생성 기록을 찾을 수 없습니다.")
            result = _busy_result(store, batch_id, "다른 등록 요청을 처리하는 중입니다. 잠시 후 다시 시도하세요.")
        else:
            result, measured_ids = _inspect(store, batch_id, delete)
    if measured_ids is not None and (not delete or not result["can_delete"]):
        result["bytes"] = run_bytes(store, measured_ids)
    if not delete:
        if result.get("resuming"):
            result["versions"] = [_resume_version(store.layout, batch_id, row["id"]) for row in result["versions"]]
        return result
    if not result["can_delete"]:
        raise BatchDeleteConflict(result)
    try:
        pending = _finish(store, batch_id, recovering=result.get("resuming", False), background=True)
    except (OSError, ValueError, KeyError, TypeError, runs.RunBusyError) as exc:
        with store.batches.lock:
            if batch_id in store.batches.records:
                store.failed_deletions.add(batch_id)
        result.update(can_delete=False, blockers=[_block("reading", batch_id, "파일을 정리하는 중입니다. 잠시 후 다시 시도하세요.",
                                                         f"#collections/batch/{batch_id}")])
        raise BatchDeleteConflict(result) from exc
    finally:
        with store.batches.lock:
            store.active_deletions.discard(batch_id)
    response = dict(id=batch_id, deleted_runs=result["runs"], deleted_versions=len(result["versions"]))
    if pending:
        response["cleanup_pending"] = True
    return response


def _quarantine(parent, key):
    source, target = parent / key, parent / (".deleting-" + key)
    if source.resolve() != source or target.resolve() != target:
        raise ValueError("삭제할 자료의 저장 경로를 확인하세요.")
    if source.exists():
        if not _ordinary(source) or target.exists():
            raise ValueError("이전 삭제 작업이 남아 있습니다.")
        source.rename(target)
    return target


def _finish(store, key, *, recovering=False, background=False):
    manager = store.batches
    with manager.lock:
        marker = manager.records[key]["deleting"]
    run_ids, version_ids = _marker_ids(marker)
    if recovering:
        if "cluster" in manager.records[key]:
            raise ValueError("다른 PC가 맡긴 묶음")
        _verify_recovery(store, key, set(run_ids), set(version_ids))
    targets = []
    cleanup_started = False
    with store._lock:
        store._batch_cleanup += 1
    try:
        for version in version_ids:
            root = store.layout.collections
            # The name/version pair can be issued again after a crash. Its new owner must survive recovery.
            if (root / version).exists() and read_version(store.layout, version).get("source_batch_id") != key:
                targets.append(root / (".deleting-" + version))
                continue
            targets.append(_quarantine(root, version))
            with collections._LISTED_LOCK:
                collections._LISTED.pop(root / version / "manifest.json", None)
        for job in run_ids:
            targets.append(store._rename_run(job, batch_id=key))
        with manager.lock, store._lock:
            targets.append(_quarantine(manager.folder, key))
            del manager.records[key]
            manager.withheld.discard(key)
            manager._sizes.pop(key, None)
            manager._pending_sizes.pop(key, None)
            store.failed_deletions.discard(key)
            store.deleting_runs.difference_update(run_ids)
            store.deleting_versions.difference_update(version_ids)
        _notify(store, run_ids, version_ids)
        cleanup_started = True
        if background:
            try:
                store._cleanup_pool.submit(_purge_targets, store, targets)
                return False
            except RuntimeError:
                pass  # The store is closing. Finish the committed cleanup before returning.
        return _purge_targets(store, targets)
    finally:
        if not cleanup_started:
            with store._lock:
                store._batch_cleanup -= 1


def _purge_targets(store, targets):
    pending = False
    try:
        for path in targets:
            if path.exists() and not store._purge(path):
                pending = True
    except OSError:
        pending = True
    finally:
        with store._lock:
            store._pending_cleanup |= pending
            store._batch_cleanup -= 1
    return pending


def _notify(store, run_ids, version_ids):
    items = [("generation", job) for job in run_ids] + [("collection", version) for version in version_ids]
    runs.inventory_changed_many(store, items)


def _quarantines(layout):
    for root in (layout.collections, layout.jobs, layout.batches):
        for path in root.glob(".deleting-*"):
            if runs.IDENTIFIER.fullmatch(path.name[len(".deleting-"):]) and _ordinary(path):
                yield path


def deletion_on_disk(layout):
    if next(_quarantines(layout), None) is not None:
        return True
    for path in layout.batches.glob("*/batch.json"):
        if runs.IDENTIFIER.fullmatch(path.parent.name) and path.resolve() == path and "deleting" in runs.read_json(path):
            return True
    return False


def recover_deletions(store):
    manager = store.batches
    with manager.lock:
        if store.recovering_deletions:
            return
        store.recovering_deletions = True
        existing = [key for key, record in manager.records.items()
                    if "deleting" in record and key not in store.active_deletions]
        store.failed_deletions.difference_update(existing)
        # A live request can already own quarantines when cluster startup reconciles.
        with store._lock:
            sweep = not (store.active_deletions or store._batch_cleanup)
    try:
        for key in existing:
            try:
                _finish(store, key, recovering=True)
            except (OSError, ValueError, KeyError, TypeError, runs.RunBusyError):
                with manager.lock:
                    store.failed_deletions.add(key)
        if sweep:
            _purge_orphans(store)
    finally:
        with manager.lock:
            store.recovering_deletions = False


def _purge_orphans(store):
    manager = store.batches
    protected = set()
    with manager.lock:
        for key in store.failed_deletions:
            try:
                ids, versions = _marker_ids(manager.records[key]["deleting"])
            except ValueError:
                return  # Preserve the evidence for an unreadable marker.
            protected.add((manager.folder, key))
            protected.update((store.jobs, job) for job in ids)
            protected.update((store.layout.collections, version) for version in versions)
    pending = False
    for path in _quarantines(store.layout):
        key = path.name[len(".deleting-"):]
        if (path.parent, key) in protected:
            continue
        try:
            if path.parent == manager.folder:
                manifest = path / "batch.json"
                if manifest.is_file() and manifest.resolve() == manifest:
                    record = runs.read_json(manifest)
                    if record.get("id") == key and "deleting" in record:
                        _notify(store, *_marker_ids(record["deleting"]))
            if not store._purge(path):
                pending = True
        except (OSError, ValueError):
            pending = True
    with store._lock:
        store._pending_cleanup = pending
