"""검증한 시나리오를 기존 실행 큐에 공급하고 완료된 배치를 묶음 버전으로 확정한다."""

from datetime import datetime, timezone
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock, Thread
from uuid import NAMESPACE_URL, uuid4, uuid5

from srcs.datasets.collection_split import fingerprint
from srcs.datasets.metadata import sha256_file

from .batch_plan import build_batch_plan
from .collections import CollectionConflictError, create_collection
from .runs import IDENTIFIER, read_json, write_json


def _utc_now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _identifier(value):
    return isinstance(value, str) and IDENTIFIER.fullmatch(value)


class BatchManager:
    def __init__(self, store):
        self.store = store
        self.folder = store.folder / "batches"
        if self.folder.resolve() != self.folder:
            raise ValueError("일괄 생성 저장 폴더의 경로를 확인하세요.")
        self.lock = Lock()
        self.records = {}
        self.closing = False
        self.thread = Thread(target=self._consume, name="scenario-batches", daemon=True)
        for path in self.folder.glob("*/batch.json"):
            if _identifier(path.parent.name) and path.resolve() == path:
                record = read_json(path)
                if record["id"] == path.parent.name:
                    self.records[record["id"]] = record

    def start(self):
        self.thread.start()

    def close(self):
        with self.lock:
            self.closing = True
        self.store.jobs_changed.set()
        if self.thread.is_alive():
            self.thread.join()

    def _record(self, batch_id):
        if not _identifier(batch_id) or batch_id not in self.records:
            raise FileNotFoundError("일괄 생성 기록을 찾을 수 없습니다.")
        return self.records[batch_id]

    def _save(self, record):
        write_json(self.folder / record["id"] / "batch.json", record)
        self.records[record["id"]] = record

    def _jobs(self, record):
        states = self.store.batch_job_states(record["children"])
        replicas = record["plan"]["replicas"]
        for index, job_id in enumerate(record["children"]):
            scenario, replica = divmod(index, replicas)
            state = states.get(job_id, {})
            status = state.get("status", "failed" if job_id else "pending")
            yield {"id": job_id, "scenario_index": scenario + 1, "replica_index": replica + 1,
                   "name": f"{record['name']} · {scenario + 1:03d}-{replica + 1:02d}",
                   "status": status, "error": state.get("error", "원본 실행을 찾을 수 없습니다." if job_id and not state else None),
                   "interrupted": state.get("interrupted", False),
                   "sensor_seed": record["plan"]["sensor_seed"] + index}

    def _view(self, record, *, detail):
        jobs = list(self._jobs(record))
        counts = dict.fromkeys(("pending", "queued", "running", "done", "failed"), 0)
        for job in jobs:
            counts[job["status"]] += 1
        counts["total"] = len(jobs)
        summary = {k: record[k] for k in ("id", "name", "status", "error", "created_at", "collection_id")}
        summary.update(counts=counts, estimated_split_groups=record["plan"]["estimated_split_groups"])
        if detail:
            summary.update(jobs=jobs, plan=record["plan"])
        return summary

    def list(self):
        with self.lock:
            return [self._view(r, detail=False) for r in
                    sorted(self.records.values(), key=lambda r: r["created_at"], reverse=True)]

    def get(self, batch_id):
        with self.lock:
            return self._view(self._record(batch_id), detail=True)

    def _repeat_request(self, batch_id, request_digest):
        existing = self.records.get(batch_id)
        if existing is not None:
            if existing["request_digest"] != request_digest:
                raise CollectionConflictError("같은 요청 ID로 다른 생성 설정이 등록되었습니다.")
            return self._view(existing, detail=True)

    def create(self, payload, **catalog_paths):
        if not isinstance(payload, dict):
            raise ValueError("일괄 생성 설정이 필요합니다.")
        batch_id = payload.get("request_id", uuid4().hex)
        if not _identifier(batch_id):
            raise ValueError("요청 ID는 32자리 소문자 16진수여야 합니다.")
        request_digest = fingerprint({k: v for k, v in payload.items() if k not in ("request_id", "preview_token")})
        with self.lock:
            existing = self._repeat_request(batch_id, request_digest)
        if existing:
            return existing
        self.folder.mkdir(exist_ok=True)
        with TemporaryDirectory(prefix=".planning-", dir=self.folder) as temp:
            directory = Path(temp) / batch_id
            directory.mkdir()
            plan = build_batch_plan(self.store, payload, directory=directory, **catalog_paths)
            if not plan["name"]:
                raise ValueError("저장할 데이터셋 묶음의 이름을 입력하세요.")
            if not plan["can_create"]:
                raise ValueError(" ".join(plan["warnings"]))
            if "preview_token" in payload and payload["preview_token"] != plan["preview_token"]:
                raise CollectionConflictError("미리보기 이후 생성 기준이 바뀌었습니다. 다시 미리보세요.")
            record = {"id": batch_id, "name": plan["name"], "request_digest": request_digest,
                      "created_at": _utc_now(), "status": "queued", "collection_id": None, "error": None,
                      "plan": plan, "children": [None] * plan["total_runs"], "attempts": {}}
            write_json(directory / "batch.json", record)
            with self.lock:
                existing = self._repeat_request(batch_id, request_digest)
                if existing:
                    return existing
                directory.rename(self.folder / batch_id)
                self.records[batch_id] = record
                response = self._view(record, detail=True)
        self.store.jobs_changed.set()
        return response

    def transition(self, batch_id, action):
        with self.lock:
            record = self._record(batch_id)
            state = record["status"]
            target = {"pause": "paused", "resume": "running", "retry": "running"}[action]
            if state == target:
                return self._view(record, detail=True)
            allowed = {"pause": ("running", "queued"), "resume": ("paused",), "retry": ("failed",)}
            if state not in allowed[action]:
                raise CollectionConflictError("현재 상태에서는 요청한 일괄 생성 작업을 수행할 수 없습니다.")
            if action == "retry":
                record = self._reset_failed(record)
            if record.get("publishing"):
                raise CollectionConflictError("데이터셋 버전을 확정 중입니다.")
            record = {**record, "status": target, "error": None}
            self._save(record)
            result = self._view(record, detail=True)
        self.store.jobs_changed.set()
        return result

    def _reset_failed(self, record, *, interrupted_only=False):
        children = record["children"].copy()
        attempts = record["attempts"].copy()
        for i, job in enumerate(self._jobs(record)):
            if job["status"] == "failed" and (not interrupted_only or job["interrupted"]):
                attempts[str(i)] = attempts.get(str(i), 0) + 1
                children[i] = None
        return {**record, "children": children, "attempts": attempts}

    def _submit_member(self, record, index):
        plan = record["plan"]
        if shutil.disk_usage(self.folder).free < plan["estimated_bytes"] // plan["total_runs"]:
            raise ValueError("다음 실행을 저장할 공간이 부족합니다. 공간을 확보한 뒤 다시 시도하세요.")
        directory = self.folder / record["id"]
        scenario, replica = divmod(index, plan["replicas"])
        cfg = read_json(directory / f"scenario-{scenario}.json")
        request = read_json(directory / "template.json")
        if plan["upload_id"] and sha256_file(self.store.upload_path(plan["upload_id"])) != plan["external_sha256"]:
            raise CollectionConflictError("등록한 외부 궤적 파일이 변경되었습니다.")
        seed = plan["sensor_seed"] + index
        request.update(epoch_utc_iso=cfg["epoch_utc_iso"])
        cfg["stage3"]["seed"] = request["stage3"]["seed"] = seed
        name = f"{record['name']} · {scenario + 1:03d}-{replica + 1:02d}"
        request["name"] = name
        attempt = record["attempts"].get(str(index), 0)
        job_id = uuid5(NAMESPACE_URL, f"stage2-batch:{record['id']}:{index}:{attempt}").hex
        self.store.submit(name, request, cfg, job_id=job_id, batch_id=record["id"])
        children = record["children"].copy()
        children[index] = job_id
        self._save({**record, "status": "running", "children": children})

    def _advance(self, batch_id):
        with self.lock:
            record = self.records[batch_id]
            if self.closing or record["status"] not in ("queued", "running"):
                return
            jobs = list(self._jobs(record))
            if any(job["interrupted"] and job["status"] == "failed" for job in jobs):
                record = self._reset_failed(record, interrupted_only=True)
                self._save(record)
                jobs = list(self._jobs(record))
            for job in jobs:
                if job["status"] == "failed":
                    raise ValueError(f"{job['name']} · {job['error']}")
                if job["status"] in ("queued", "running"):
                    return
            if None in record["children"]:
                self._submit_member(record, record["children"].index(None))
                return
            record = {**record, "publishing": True}
            self._save(record)
        plan = record["plan"]
        version = create_collection(self.store, {"name": record["name"], "dataset_ids": record["children"],
                                    "ratios": plan["ratios"], "seed": plan["split_seed"],
                                    "split_order": plan.get("split_order", "seeded"),
                                    "group_overlaps": plan["group_overlaps"]}, source_batch_id=batch_id)
        with self.lock:
            self._save({**record, "publishing": False, "status": "done", "collection_id": version["id"]})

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
                        record = self.records[batch_id]
                        failed = {**record, "status": "failed", "publishing": False, "error": str(exc)}
                        try:
                            self._save(failed)
                        except OSError as save_error:
                            # 공간이 소진되어 실패 기록까지 쓸 수 없으면 디스크 복구 후 같은 항목을 재시도한다.
                            self.records[batch_id] = {**failed, "error": f"{exc} (진행 상태 저장 실패: {save_error})"}
            self.store.jobs_changed.wait()


def preview_batch(store, payload, **catalog_paths):
    return build_batch_plan(store, payload, **catalog_paths)


def create_batch(store, payload, **catalog_paths):
    return store.batches.create(payload, **catalog_paths)


def list_batches(store):
    return store.batches.list()


def get_batch(store, batch_id):
    return store.batches.get(batch_id)


def pause_batch(store, batch_id):
    return store.batches.transition(batch_id, "pause")


def resume_batch(store, batch_id):
    return store.batches.transition(batch_id, "resume")


def retry_batch(store, batch_id):
    return store.batches.transition(batch_id, "retry")
