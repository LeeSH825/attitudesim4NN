"""검증한 시나리오를 기존 실행 큐에 공급하고 완료된 배치를 묶음 버전으로 확정한다."""

from collections import defaultdict
from datetime import datetime, timezone
from itertools import chain
import math
import re
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock, Thread
from uuid import NAMESPACE_URL, uuid4, uuid5

from srcs.configs.paths import layout_for
from srcs.datasets.collection_split import fingerprint
from srcs.datasets.metadata import sha256_file

from .batch_plan import build_batch_plan, edge_digests
from .collections import CollectionConflictError, create_collection
from .runs import IDENTIFIER, read_json, write_json


PAGE_SIZE = 20
_MISSING = "원본 실행을 찾을 수 없습니다."
_STAGED = ".preview-"
_STAGED_HOURS = 12
_STAGED_KEEP = 3
_TOKEN = re.compile(r"[0-9a-f]{64}")


def _request_digest(payload):
    return fingerprint({k: v for k, v in payload.items() if k not in ("request_id", "preview_token")})


def _utc_now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _identifier(value):
    return isinstance(value, str) and IDENTIFIER.fullmatch(value)


def _job_id(record, index, attempt=None):
    """Members run in order, so each run ID follows from the batch, the index and the attempt."""
    if attempt is None:
        override = record.get("ids", {}).get(str(index))
        if override:
            return override
        attempt = record["attempts"].get(str(index), 0)
    return uuid5(NAMESPACE_URL, f"stage2-batch:{record['id']}:{index}:{attempt}").hex


def _member_name(record, index):
    if record["plan"].get("gracefo_replay"):
        return f"{record['name']} · 실현 {index + 1}"
    scenario, replica = divmod(index, record["plan"]["replicas"])
    return f"{record['name']} · {scenario + 1:03d}-{replica + 1:02d}"


def _member_indices(record, runs):
    """Resolve current, retried and upgraded members once per batch."""
    if not runs:
        return {}
    indices = {}
    # An upgraded children list can end in an empty slot after a retry. The
    # previous attempt still belongs to that slot, even beyond the current cursor.
    cursor = record["next"]
    retried = {int(k) for field in ("attempts", "ids") for k in record.get(field, {}) if int(k) >= cursor}
    slots = range(cursor)
    for index in chain(slots, retried):
        indices[_job_id(record, index)] = index
        for attempt in range(record["attempts"].get(str(index), 0)):
            indices[_job_id(record, index, attempt)] = index
    # Retrying an upgraded batch discarded its former explicit ID. Its run still
    # carries the original scenario/replica name, assigned by _submit_member.
    missing = runs.keys() - indices.keys()
    if missing:
        names = {_member_name(record, i): i for i in chain(slots, retried)}
        indices.update((key, names[runs[key]]) for key in missing if runs[key] in names)
    return {key: indices[key] for key in runs if key in indices}


def _order(row):
    instant = datetime.fromisoformat(row["created_at"])
    if instant.tzinfo is None:
        instant = instant.replace(tzinfo=timezone.utc)
    return instant.astimezone(timezone.utc), row["id"]


def _upgrade(record, states):
    """Convert a record that listed every member's run ID into the compact form.

    The list grew with the batch and was rewritten after every member. The compact form keeps
    the next member to submit, the members to submit again, the failed members and the member
    that is running. states holds the member runs' records as the store opened them.
    """
    if "children" not in record:
        return record
    children = record["children"]
    compact = {key: value for key, value in record.items() if key != "children"}
    submitted = max((i for i, key in enumerate(children) if key), default=-1) + 1
    active, failed = None, []
    for index, key in enumerate(children[:submitted]):
        state = states.get(key) if key else None
        if not key:
            continue
        if state is None or state["status"] == "failed":
            failed.append(index)
        elif state["status"] in ("queued", "running"):
            active = index
    compact.update(next=submitted, redo=[i for i in range(submitted) if not children[i]], failed=failed,
                   active=active)
    overrides = {str(i): key for i, key in enumerate(children) if key and key != _job_id(compact, i)}
    if overrides:
        compact["ids"] = overrides
    return compact


def _rename(source, target):
    # Windows can briefly refuse to rename a folder that a scanner or indexer has open.
    for delay in (0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2):
        try:
            source.rename(target)
            return
        except PermissionError:
            time.sleep(delay)
    source.rename(target)


class _SizeStopped(Exception):
    """The manager is closing while a background size measurement waits."""


class BatchManager:
    def __init__(self, store):
        self.store = store
        self.folder = layout_for(store).batches
        if self.folder.resolve() != self.folder:
            raise ValueError("일괄 생성 저장 폴더의 경로를 확인하세요.")
        self.lock = Lock()
        self.records = {}
        self._sizes = {}
        self._pending_sizes = {}
        self._size_thread = None
        self.withheld = set()
        self.closing = False
        self.thread = Thread(target=self._consume, name="scenario-batches", daemon=True)
        for path in self.folder.glob("*/batch.json"):
            if _identifier(path.parent.name) and path.resolve() == path:
                record = read_json(path)
                if record["id"] == path.parent.name:
                    states = store.batch_job_states([key for key in record.get("children", []) if key])
                    self.records[record["id"]] = _upgrade(record, states)

    def start(self):
        self.thread.start()

    def close(self):
        with self.lock:
            self.closing = True
        self.store.jobs_changed.set()
        if self.thread.is_alive():
            self.thread.join()
        size_thread = self._size_thread
        if size_thread:
            size_thread.join()

    def _record(self, batch_id):
        if not _identifier(batch_id) or batch_id not in self.records:
            raise FileNotFoundError("일괄 생성 기록을 찾을 수 없습니다.")
        return self.records[batch_id]

    def _save(self, record):
        write_json(self.folder / record["id"] / "batch.json", record)
        self.records[record["id"]] = record

    def _state(self, record, index):
        key = _job_id(record, index)
        return key, self.store.batch_job_states([key]).get(key)

    def _counts(self, record):
        total = record["plan"]["total_runs"]
        active = record["active"]
        failed = len(record["failed"])
        counts = dict.fromkeys(("pending", "queued", "running", "done", "failed"), 0)
        counts["pending"] = total - record["next"] + len(record["redo"])
        counts["done"] = record["next"] - len(record["redo"]) - failed - (active is not None)
        counts["failed"] = failed
        if active is not None:
            _, state = self._state(record, active)
            counts[state["status"] if state else "failed"] += 1
        counts["total"] = total
        return counts

    def _rows(self, record, indices):
        redo = set(record["redo"])
        keys = {i: _job_id(record, i) for i in indices if i < record["next"] and i not in redo}
        states = self.store.batch_job_states(list(keys.values()))
        for index in indices:
            scenario, replica = divmod(index, record["plan"]["replicas"])
            key = keys.get(index)
            state = states.get(key, {}) if key else {}
            status = state.get("status", "failed" if key else "pending")
            yield {"id": key, "scenario_index": scenario + 1, "replica_index": replica + 1,
                   "name": _member_name(record, index), "status": status,
                   "error": state.get("error", _MISSING if key and not state else None),
                   "interrupted": state.get("interrupted", False),
                   "sensor_seed": record["plan"]["sensor_seed"] + (0 if record["plan"].get("gracefo_replay") else index)}

    def _view(self, record, *, detail, page=0):
        summary = {k: record[k] for k in ("id", "name", "status", "error", "created_at", "collection_id")}
        summary.update(counts=self._counts(record), estimated_split_groups=record["plan"]["estimated_split_groups"],
                       remote="cluster" in record, withheld=record["id"] in self.withheld)
        summary.update(cluster="cluster" in record, plan_summary={
            k: record["plan"].get(k) for k in ("count", "replicas", "total_runs", "duration_s", "window_s")})
        if "deleting" in record:
            summary["deleting"] = True
        if detail:
            total = record["plan"]["total_runs"]
            pages = max(1, math.ceil(total / PAGE_SIZE))
            page = min(max(0, page), pages - 1)
            indices = range(page * PAGE_SIZE, min(total, (page + 1) * PAGE_SIZE))
            summary.update(plan=record["plan"], jobs=list(self._rows(record, indices)),
                           page={"index": page, "size": PAGE_SIZE, "pages": pages})
        return summary

    def _members(self):
        members = defaultdict(dict)
        with self.store._lock:
            for key, row in self.store._records.items():
                batch_id = row.get("batch_id")
                if batch_id in self.records:
                    members[batch_id][key] = row["name"]
        return members

    def source_members(self):
        with self.lock:
            members = self._members()
            return {key: (row["name"], _member_indices(row, members[key]))
                    for key, row in self.records.items() if "deleting" not in row}

    def history(self, limit=None):
        with self.lock:
            rows = [(row, "batch") for key, row in self.records.items()
                    if "deleting" not in row or key in self.store.failed_deletions]
            with self.store._lock:
                rows.extend((row, "job") for row in self.store._records.values()
                            if row.get("batch_id") not in self.records)
            rows.sort(key=lambda pair: _order(pair[0]), reverse=True)
            page = [(kind, self._view(row, detail=False) if kind == "batch" else row["id"])
                    for row, kind in rows[:limit]]
        entries = []
        for kind, value in page:
            if kind == "job":
                try:
                    value = self.store.get(value, summary=False)
                except (KeyError, CollectionConflictError):
                    continue
            entries.append({**value, "kind": kind})
        return {"entries": entries, "total": len(rows)}

    def _measure_sizes(self):
        from .batch_delete import run_bytes
        while True:
            with self.lock:
                if self.closing or not self._pending_sizes:
                    self._size_thread = None
                    return
                key, ids = self._pending_sizes.popitem()
            # The dataset screen asks for the source list at the same time. That list reads every
            # run and is the slow request, so stop between runs while one is in progress.
            waiting = getattr(self.store, "wait_for_source_listings", None)

            def pause():
                if waiting is not None:
                    waiting(lambda: self.closing)
                if self.closing:
                    raise _SizeStopped

            try:
                size = run_bytes(self.store, ids, pause=pause)
            except _SizeStopped:
                continue  # The loop ends on closing.
            except OSError:
                size = None
            with self.lock:
                if self._sizes.get(key) == (ids, None):
                    self._sizes[key] = (ids, size)

    def list(self):
        with self.lock:
            members = self._members()
            result = []
            for record in sorted(self.records.values(), key=_order, reverse=True):
                key = record["id"]
                deleting = "deleting" in record
                if deleting and key not in self.store.failed_deletions:
                    continue
                size = None
                if not deleting and record["status"] in ("done", "failed", "cancelled"):
                    ids = frozenset(members[key])
                    if self._sizes.get(key, (None,))[0] != ids:
                        self._sizes[key] = (ids, None)
                        self._pending_sizes[key] = ids
                    size = self._sizes[key][1]
                result.append({**self._view(record, detail=False), "bytes": size, "deleting": deleting})
            if self._pending_sizes and self._size_thread is None and not self.closing:
                self._size_thread = Thread(target=self._measure_sizes, name="batch-sizes", daemon=True)
                self._size_thread.start()
            return result

    def get(self, batch_id, page=0, *, member=None):
        with self.lock:
            record = self._record(batch_id)
            if "deleting" in record:
                raise FileNotFoundError("일괄 생성 기록을 찾을 수 없습니다.")
            if member is None:
                return self._view(record, detail=True, page=page)
            run = self.store.batch_job_states([member]).get(member)
            matching = {member: run["name"]} if run and run.get("batch_id") == batch_id else {}
            index = _member_indices(record, matching).get(member)
            if index is None:
                raise FileNotFoundError("이 일괄 생성 데이터의 실행을 찾을 수 없습니다.")
            return {**self._view(record, detail=True, page=index // PAGE_SIZE), "member_index": index}

    def busy(self):
        """A queued or running batch holds this PC's generation slot between its members."""
        with self.lock:
            return any(r["status"] in ("queued", "running") and key not in self.withheld
                       for key, r in self.records.items())

    def withhold_cluster(self, confirmed):
        """Hold batches made for remote jobs until the node confirms they are still its own."""
        with self.lock:
            self.withheld = {key for key, r in self.records.items() if "cluster" in r and key not in confirmed}

    def resume_cluster(self, local_ids):
        with self.lock:
            self.withheld.difference_update(local_ids)
        self.store.jobs_changed.set()

    def find_cluster(self, local_id):
        """The batch a node created for a remote job, with its counts."""
        if not _identifier(local_id):
            raise ValueError("실행 식별자를 확인하세요.")
        with self.lock:
            record = self.records.get(local_id)
            return None if record is None else {**record, "counts": self._counts(record)}

    def cancel(self, local_id):
        """Stop submitting members. A member that is already running finishes on its own."""
        with self.lock:
            record = self.records.get(local_id)
            if record is None or record["status"] not in ("queued", "running", "paused"):
                return False
            if record.get("publishing"):
                return False
            record = {**record, "status": "cancelled", "error": "원격 요청으로 취소되었습니다."}
            self._save(record)
        self._cancel_queued_member(record)
        self.store.jobs_changed.set()
        return True

    def _cancel_queued_member(self, record):
        # A member still waiting in the run queue would otherwise start after the cancel.
        if record["active"] is not None:
            key = _job_id(record, record["active"])
            if not self.store.cancel_queued(key) and record["plan"].get("gracefo_replay"):
                with self.store.read_record(key) as member:
                    if member["status"] == "running":
                        (self.store.jobs / key / "cancel-replay").touch()

    def _repeat_request(self, batch_id, request_digest):
        existing = self.records.get(batch_id)
        if existing is not None:
            if existing["request_digest"] != request_digest:
                raise CollectionConflictError("같은 요청 ID로 다른 생성 설정이 등록되었습니다.")
            return self._view(existing, detail=True)

    def _trim_previews(self, keep=_STAGED_KEEP):
        # A kept preview holds one configuration per scenario; keep only the newest few.
        cutoff = time.time() - _STAGED_HOURS * 3600
        kept = []
        for path in self.folder.glob(_STAGED + "*"):
            try:
                kept.append((path.stat().st_mtime, path))
            except OSError:
                continue
        kept.sort(reverse=True)
        for position, (mtime, path) in enumerate(kept):
            if position >= keep or mtime < cutoff:
                shutil.rmtree(path, ignore_errors=True)

    def preview(self, payload, **catalog_paths):
        """Validate every scenario and keep the configurations, so creating the batch reuses them.

        Building one configuration per scenario is the slow part of a large batch.
        """
        self.folder.mkdir(exist_ok=True)
        self._trim_previews(keep=_STAGED_KEEP - 1)
        with TemporaryDirectory(prefix=".planning-", dir=self.folder) as temp:
            directory = Path(temp) / "plan"
            directory.mkdir()
            plan = build_batch_plan(self.store, payload, directory=directory, **catalog_paths)
            write_json(directory / "preview.json", {"request_digest": _request_digest(payload), "plan": plan})
            target = self.folder / (_STAGED + plan["preview_token"])
            if not target.exists():
                try:
                    _rename(directory, target)
                except OSError:
                    pass  # Kept by a concurrent preview of the same request.
        return plan

    def _saved_preview(self, payload, request_digest, catalog_paths):
        token = payload.get("preview_token")
        if not isinstance(token, str) or not _TOKEN.fullmatch(token):
            return None
        directory = self.folder / (_STAGED + token)
        try:
            saved = read_json(directory / "preview.json")
        except (OSError, ValueError):
            return None
        if saved.get("request_digest") != request_digest or saved["plan"].get("preview_token") != token:
            return None
        # The settings files or the TLE history may have changed since the preview; then build again.
        try:
            if saved["plan"].get("edge_digests") != edge_digests(self.store, payload, **catalog_paths):
                return None
        except ValueError:
            return None
        return directory, saved

    def staged_plan(self, payload, **catalog_paths):
        """The plan a preview of exactly this request built, if it is kept and still current."""
        saved = self._saved_preview(payload, _request_digest(payload), catalog_paths)
        return saved[1]["plan"] if saved else None

    def _staged(self, payload, request_digest, catalog_paths):
        found = self._saved_preview(payload, request_digest, catalog_paths)
        if not found:
            return None
        directory, saved = found
        if shutil.disk_usage(self.folder).free < saved["plan"]["estimated_bytes"]:
            raise ValueError("예상 결과 크기가 저장소의 남은 공간보다 큽니다. 실행 수 또는 길이를 줄여 주세요.")
        return directory, saved["plan"]

    def create(self, payload, *, cluster=None, replay=False, **catalog_paths):
        if not isinstance(payload, dict):
            raise ValueError("일괄 생성 설정이 필요합니다.")
        if replay:
            from .gracefo_jobs import replay_choice
            replay_choice(payload)
        batch_id = payload.get("request_id", uuid4().hex)
        if not _identifier(batch_id):
            raise ValueError("요청 ID는 32자리 소문자 16진수여야 합니다.")
        request_digest = _request_digest({**payload, "kind": "gracefo_replay"}) if replay else _request_digest(payload)
        with self.lock:
            existing = self._repeat_request(batch_id, request_digest)
        if existing:
            return existing
        self.folder.mkdir(exist_ok=True)
        with TemporaryDirectory(prefix=".planning-", dir=self.folder) as temp:
            directory = Path(temp) / batch_id
            staged = None if replay else self._staged(payload, request_digest, catalog_paths)
            if staged:
                try:
                    _rename(staged[0], directory)
                    (directory / "preview.json").unlink()
                except OSError:
                    staged = None  # Another request took this preview first.
                    shutil.rmtree(directory, ignore_errors=True)
                else:
                    plan = staged[1]
            if not staged:
                directory.mkdir()
                if replay:
                    from .gracefo_jobs import replay_plan
                    plan = replay_plan(self.store, payload)
                else:
                    plan = build_batch_plan(self.store, payload, directory=directory, **catalog_paths)
            if not plan["name"]:
                raise ValueError("저장할 데이터셋 묶음의 이름을 입력하세요.")
            if not plan["can_create"]:
                raise ValueError(" ".join(plan["warnings"]))
            if "preview_token" in payload and payload["preview_token"] != plan["preview_token"]:
                raise CollectionConflictError("미리보기 이후 생성 기준이 바뀌었습니다. 다시 미리보세요.")
            record = {"id": batch_id, "name": plan["name"], "request_digest": request_digest,
                      "created_at": _utc_now(), "status": "queued", "collection_id": None, "error": None,
                      "plan": plan, "next": 0, "redo": [], "failed": [], "active": None, "attempts": {}}
            if cluster is not None:
                record["cluster"] = dict(cluster)
            write_json(directory / "batch.json", record)
            with self.lock:
                existing = self._repeat_request(batch_id, request_digest)
                if existing:
                    return existing
                _rename(directory, self.folder / batch_id)
                self.records[batch_id] = record
                response = self._view(record, detail=True)
        self.store.jobs_changed.set()
        return response

    def transition(self, batch_id, action):
        with self.lock:
            record = self._record(batch_id)
            if "deleting" in record:
                raise CollectionConflictError("삭제 중인 묶음입니다")
            state = record["status"]
            target = {"pause": "paused", "resume": "running", "retry": "running", "cancel": "cancelled"}[action]
            if state == target:
                return self._view(record, detail=True)
            allowed = {"pause": ("running", "queued"), "resume": ("paused",), "retry": ("failed",),
                       "cancel": ("running", "queued", "paused", "failed")}
            if action == "retry" and state == "cancelled" and record["plan"].get("gracefo_replay"):
                if record["active"] is not None:
                    _, member = self._state(record, record["active"])
                    if member and member["status"] in ("queued", "running"):
                        raise CollectionConflictError("실행 중인 합성 작업이 중단된 뒤 다시 시도하세요.")
                allowed[action] = (*allowed[action], "cancelled")
            if state not in allowed[action]:
                raise CollectionConflictError("현재 상태에서는 요청한 일괄 생성 작업을 수행할 수 없습니다.")
            if action == "retry":
                record = self._reset_failed(record)
            if record.get("publishing"):
                raise CollectionConflictError("데이터셋 버전을 확정 중입니다.")
            record = {**record, "status": target, "error": None}
            self._save(record)
            # Asking on this PC to go on runs the batch here, even if it was made for a remote job
            # this node no longer holds.
            self.withheld.discard(batch_id)
            result = self._view(record, detail=True)
        if action == "cancel":
            self._cancel_queued_member(record)
        elif action in ("resume", "retry"):
            self.store.resume_cluster({batch_id})  # also releases a member the store held with it
        self.store.jobs_changed.set()
        return result

    @staticmethod
    def _redo(record, indices):
        attempts = record["attempts"].copy()
        for index in indices:
            attempts[str(index)] = attempts.get(str(index), 0) + 1
        ids = {k: v for k, v in record.get("ids", {}).items() if int(k) not in indices}
        return {**record, "attempts": attempts, "ids": ids, "redo": sorted(set(record["redo"]).union(indices)),
                "failed": [i for i in record["failed"] if i not in indices],
                "active": None if record["active"] in indices else record["active"]}

    def _reset_failed(self, record):
        indices = list(record["failed"])
        if record["active"] is not None:
            _, state = self._state(record, record["active"])
            if not state or state["status"] == "failed":
                indices.append(record["active"])
        return self._redo(record, indices)

    def _submit_member(self, record, index):
        plan = record["plan"]
        if shutil.disk_usage(self.folder).free < plan["estimated_bytes"] // plan["total_runs"]:
            raise ValueError("다음 실행을 저장할 공간이 부족합니다. 공간을 확보한 뒤 다시 시도하세요.")
        directory = self.folder / record["id"]
        if plan.get("gracefo_replay"):
            cfg = {**plan["configuration"], "gracefo_replay_source": plan["source_id"]}
            request = {k: plan[k] for k in ("gracefo_replay", "source_id", "profile", "source_manifest_sha256", "no_temperature_terms")}
            if "disturbances" in plan:
                request["disturbances"] = plan["disturbances"]
            request.update(seed=plan["sensor_seed"], realization=index + 1)
        else:
            scenario, _ = divmod(index, plan["replicas"])
            cfg = read_json(directory / f"scenario-{scenario}.json")
            request = read_json(directory / "template.json")
            if plan["upload_id"] and sha256_file(self.store.upload_path(plan["upload_id"])) != plan["external_sha256"]:
                raise CollectionConflictError("등록한 외부 궤적 파일이 변경되었습니다.")
            seed = plan["sensor_seed"] + index
            request.update(epoch_utc_iso=cfg["epoch_utc_iso"])
            cfg["stage3"]["seed"] = request["stage3"]["seed"] = seed
        name = _member_name(record, index)
        request["name"] = name
        self.store.submit(name, request, cfg, job_id=_job_id(record, index), batch_id=record["id"])
        if record["redo"] and record["redo"][0] == index:
            record = {**record, "redo": record["redo"][1:]}
        else:
            record = {**record, "next": index + 1}
        self._save({**record, "status": "running", "active": index})

    def _unfinished(self, record):
        """Check every member once before publishing. Members may be deleted from the history."""
        failed, interrupted, running = [], [], []
        total = record["plan"]["total_runs"]
        for start in range(0, total, 4096):
            keys = {i: _job_id(record, i) for i in range(start, min(total, start + 4096))}
            states = self.store.batch_job_states(list(keys.values()))
            for index, key in keys.items():
                state = states.get(key)
                if state and state["status"] == "done":
                    continue
                if state and state["status"] in ("queued", "running"):
                    # An older record could leave a member in flight besides the tracked one.
                    running.append(index)
                    continue
                (interrupted if state and state.get("interrupted") else failed).append(index)
        return failed, interrupted, running

    def _advance(self, batch_id):
        with self.lock:
            record = self.records.get(batch_id)
            if record is None or "deleting" in record:
                return
            if self.closing or record["status"] not in ("queued", "running") or batch_id in self.withheld:
                return
            active = record["active"]
            if active is not None:
                _, state = self._state(record, active)
                status = state["status"] if state else "failed"
                if status in ("queued", "running"):
                    return
                if status == "failed" and not (state and state.get("interrupted")):
                    raise ValueError(f"{_member_name(record, active)} · {state.get('error') if state else _MISSING}")
                record = self._redo(record, [active]) if status == "failed" else {**record, "active": None}
                self._save(record)
            if record["redo"]:
                return self._submit_member(record, record["redo"][0])
            if record["next"] < record["plan"]["total_runs"]:
                return self._submit_member(record, record["next"])
            failed, interrupted, running = self._unfinished(record)
            if running:
                self._save({**record, "active": running[0]})
                return
            if interrupted:
                record = self._redo(record, interrupted)
                self._save(record)
                return self._submit_member(record, record["redo"][0])
            if failed:
                self._save({**record, "failed": failed})
                rows = next(self._rows(record, [failed[0]]))
                raise ValueError(f"{rows['name']} · {rows['error'] or _MISSING}")
            if record["plan"].get("gracefo_replay"):
                self._save({**record, "status": "done"})
                return
            record = {**record, "publishing": True}
            self._save(record)
        plan = record["plan"]
        dataset_ids = [_job_id(record, i) for i in range(plan["total_runs"])]
        version = create_collection(self.store, {"name": record["name"], "dataset_ids": dataset_ids,
                                    "ratios": plan["ratios"], "seed": plan["split_seed"],
                                    "split_order": plan.get("split_order", "seeded"),
                                    "group_overlaps": plan["group_overlaps"]}, source_batch_id=batch_id)
        with self.lock:
            self._save({**self.records[batch_id], "publishing": False, "status": "done", "collection_id": version["id"]})

    def _consume(self):
        while True:
            self.store.jobs_changed.clear()
            with self.lock:
                if self.closing:
                    return
                ids = tuple(self.records)
            for batch_id in ids:
                try:
                    self._advance(batch_id)
                except Exception as exc:
                    with self.lock:
                        record = self.records.get(batch_id)
                        if record is None or "deleting" in record:
                            continue
                        failed = {**record, "status": "failed", "publishing": False, "error": str(exc)}
                        try:
                            self._save(failed)
                        except OSError as save_error:
                            # 공간이 소진되어 실패 기록까지 쓸 수 없으면 디스크 복구 후 같은 항목을 재시도한다.
                            self.records[batch_id] = {**failed, "error": f"{exc} (진행 상태 저장 실패: {save_error})"}
            self.store.jobs_changed.wait()


def preview_batch(store, payload, **catalog_paths):
    return store.batches.preview(payload, **catalog_paths)


def create_batch(store, payload, **catalog_paths):
    return store.batches.create(payload, **catalog_paths)


def list_batches(store):
    return store.batches.list()


def get_batch(store, batch_id, page=0):
    return store.batches.get(batch_id, page)


def pause_batch(store, batch_id):
    return store.batches.transition(batch_id, "pause")


def resume_batch(store, batch_id):
    return store.batches.transition(batch_id, "resume")


def retry_batch(store, batch_id):
    return store.batches.transition(batch_id, "retry")


def cancel_batch(store, batch_id):
    return store.batches.transition(batch_id, "cancel")
