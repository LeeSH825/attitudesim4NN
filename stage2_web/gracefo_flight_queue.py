"""비행 데이터 준비의 선택과 진행 상태를 생성 저장소에 보관한다."""

from contextlib import nullcontext
from copy import deepcopy
from datetime import datetime, timezone
from threading import Event, RLock
from uuid import uuid4

from .runs import IDENTIFIER, inventory_changed, read_json, write_json


STAGES = ("verify", "extract", "survey", "field", "coeff", "register")
REQUIRES = {"verify": (), "extract": ("verify",), "survey": ("extract",),
            "field": (), "coeff": ("survey", "field"), "register": ("coeff",)}
INPUT_STAGE = {
    "archives": "verify", "sha_list": "verify", "python": "verify",
    "window_seconds": "survey", "history_seconds": "survey", "quality": "survey",
    "max_gyro_gap_s": "survey", "same_time": "survey", "placement": "survey",
    "dates": "survey", "test_saturation": "survey", "field_inputs": "field", "arw": "register",
}


def _stage(status="pending"):
    return dict(status=status, progress=0, message="", result={})


def _invalidate(stages, changed):
    if not changed:
        return
    first = min(STAGES.index(name) for name in changed)
    for name in STAGES[first:]:
        if stages[name]["status"] != "pending":
            stages[name] = _stage("stale")


class FlightStopped(Exception):
    pass


class FlightManager:
    def __init__(self, store):
        self.store = store
        self.folder = store.layout.flight
        self.lock = RLock()
        self.active = {}
        self.closing = False
        self.records = {}
        if self.folder.resolve() != self.folder:
            raise ValueError("비행 데이터 준비 저장 폴더의 경로를 확인하세요.")
        for path in self.folder.glob("*/preparation.json"):
            if not IDENTIFIER.fullmatch(path.parent.name) or path.resolve() != path:
                continue
            record = read_json(path)
            if record["id"] != path.parent.name:
                continue
            self.records[record["id"]] = record
            for state in record["stages"].values():
                if state["status"] in ("queued", "running"):
                    state.update(status="interrupted", message="앱이 종료되어 중단되었습니다. 다시 실행하세요.")
                    self._save(record)
            # A durable intent is written only after both datasets pass all checks.
            if record.get("publication"):
                try:
                    self._finish_publication(record)
                except (OSError, ValueError) as exc:
                    record["stages"]["register"].update(status="interrupted", message=f"등록을 다시 실행하세요. {exc}")
                    self._save(record)

    def _save(self, record):
        write_json(self.folder / record["id"] / "preparation.json", record)

    def _record(self, key):
        if key not in self.records:
            raise FileNotFoundError("비행 데이터 준비를 찾을 수 없습니다.")
        return self.records[key]

    def list(self):
        with self.lock:
            return [dict(id=r["id"], name=r["name"], created_at=r["created_at"])
                    for r in sorted(self.records.values(), key=lambda r: r["created_at"], reverse=True)]

    def create(self, name):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("준비 이름을 입력하세요.")
        key = uuid4().hex
        record = dict(id=key, name=name.strip(), created_at=datetime.now(timezone.utc).isoformat(),
                      inputs={}, stages={s: _stage() for s in STAGES})
        with self.lock:
            (self.folder / key).mkdir(parents=True)
            self._save(record)
            self.records[key] = record
        return deepcopy(record)

    def get(self, key):
        with self.lock:
            return deepcopy(self._record(key))

    def busy(self, *, wait=True):
        if not self.lock.acquire(blocking=wait):
            return True
        try:
            return bool(self.active)
        finally:
            self.lock.release()

    def close(self):
        with self.lock:
            self.closing = True
            for key, (stage, stop) in self.active.items():
                stop.set()
                state = self.records[key]["stages"][stage]
                if state["status"] == "queued":
                    state.update(status="interrupted", message="앱이 종료되어 중단되었습니다.")
                    self._save(self.records[key])

    def action(self, key, action, changes):
        from . import gracefo_flight as workflow
        if not isinstance(changes, dict) or changes.keys() - INPUT_STAGE.keys():
            raise ValueError("준비 입력 항목을 확인하세요.")
        with self.lock:
            record = self._record(key)
            if action == "cancel":
                if key in self.active:
                    stage, stop = self.active[key]
                    stop.set()
                    state = record["stages"][stage]
                    if state["status"] == "queued":
                        state.update(status="cancelled", message="대기 중 취소했습니다.")
                        del self.active[key]
                    else:
                        state["message"] = "진행 중인 작업을 취소하고 있습니다."
                    self._save(record)
                return deepcopy(record)
            if action not in (*STAGES, "inputs"):
                raise FileNotFoundError("요청한 준비 단계를 찾을 수 없습니다.")
            if key in self.active or self.closing:
                raise ValueError("현재 작업이 끝나거나 취소된 뒤 다시 시도하세요.")
            if record.get("publication"):
                self._finish_publication(record)
            # Validate a private candidate. An invalid submission cannot discard a good result.
            record = deepcopy(record)
            inputs, stages = record["inputs"], record["stages"]
            changed = {INPUT_STAGE[k] for k, v in changes.items() if v != inputs.get(k)}
            inputs.update(changes)
            workflow.validate_edits(changes, (self.folder, self.store.jobs))
            _invalidate(stages, changed)
            if action != "inputs":
                if any(stages[s]["status"] != "completed" for s in REQUIRES[action]):
                    raise ValueError("필요한 앞 단계의 입력과 완료 상태를 확인하세요.")
                workflow.validate_action(action, record)
                if action == "register" and stages[action]["status"] == "completed":
                    return deepcopy(record)
                if not self.store._queues_open:
                    raise ValueError("앱의 생성 대기열이 준비된 뒤 다시 시도하세요.")
                _invalidate(stages, {action})
                stages[action] = _stage("queued")
            self._save(record)
            self.records[key] = record
            if action != "inputs":
                stop = Event()
                self.active[key] = (action, stop)
                self.store._queue.put((key, action, stop))
                self.store.jobs_changed.set()
            return deepcopy(record)

    def consume(self, key, stage, stop):
        from .gracefo_flight import execute

        def check():
            if stop.is_set():
                raise FlightStopped()

        with self.lock:
            if self.active.get(key) != (stage, stop):
                return
            record = self.records[key]
            state = record["stages"][stage]

        def progress(percent, message):
            check()
            with self.lock:
                value = max(state["progress"], min(99, int(percent)))
                if (state["progress"], state["message"]) != (value, message):
                    state.update(progress=value, message=message)
                    self._save(record)

        try:
            reservation = nullcontext()
            if self.store.resources is not None:
                from .cluster.resources import GENERATION_MEMORY_MIB
                threads = 4 if stage in ("survey", "coeff") else 1
                reservation = self.store.resources.reserve("generate", key, threads, GENERATION_MEMORY_MIB,
                                                           cancelled=stop.is_set)
            with reservation:
                with self.lock:
                    check()
                    state.update(status="running", message="작업을 시작했습니다.")
                    self._save(record)
                result = execute(stage, self.folder / key, record, progress, check,
                                 lambda ids: self._publish(record, ids, check))
            with self.lock:
                if stage != "register":
                    check()
                state.update(status="completed", progress=100, message="완료", result=result)
        except Exception as exc:
            with self.lock:
                if stage == "register" and state.get("result", {}).get("jobs") and "publication" not in record:
                    state.update(status="completed", message="등록 완료. 임시 파일 정리 상태를 확인하세요.")
                elif stop.is_set():
                    state.update(status="interrupted" if self.closing else "cancelled",
                                 message="앱이 종료되어 중단되었습니다." if self.closing else "작업을 취소했습니다.")
                else:
                    state.update(status="failed", message=f"작업을 마치지 못했습니다. {exc}")
                    if stage == "field" and hasattr(exc, "hashes"):
                        state["result"] = {"hashes": exc.hashes}
        finally:
            with self.lock:
                # A queued cancellation can already have been replaced by a later attempt.
                if self.active.get(key) == (stage, stop):
                    self.active.pop(key)
                    try:
                        self._save(record)
                    except OSError as exc:
                        state.update(status="failed", message=f"준비 상태를 저장하지 못했습니다. {exc}")

    def _publish(self, record, ids, check):
        with self.lock:
            check()
            record["publication"] = ids
            self._save(record)
            self._finish_publication(record)

    def _finish_publication(self, record):
        from .jobs import _publish_output
        ids = record["publication"]
        staged = self.folder / record["id"] / "registration" / "jobs"
        with self.store.registration(), self.store._lock:
            if set(ids) != {"GF1", "GF2"} or len(set(ids.values())) != 2 or not all(
                    isinstance(key, str) and IDENTIFIER.fullmatch(key) for key in ids.values()):
                raise ValueError("등록할 두 위성의 실행 식별자를 확인하세요.")
            # Startup may have discovered the first directory of an interrupted pair.
            # Publish both to the live catalog only when both directories are readable.
            rows = {}
            for key in ids.values():
                self.store._records.pop(key, None)
            for key in ids.values():
                dest = self.store.jobs / key
                if not dest.exists():
                    _publish_output(staged / key, dest)
                rows[key] = read_json(dest / "job.json")
            record["stages"]["register"].update(status="completed", progress=100, message="완료",
                                                 result={"jobs": ids})
            del record["publication"]
            try:
                self._save(record)
            except OSError:
                record["publication"] = ids
                raise
            self.store._records.update(rows)
        for key in ids.values():
            inventory_changed(self.store, "generation", key)


def dispatch(handler, path):
    from .server import ClientError
    parts = path.strip("/").split("/")[2:]
    manager = handler.store.flight
    if parts and not IDENTIFIER.fullmatch(parts[0]):
        raise ClientError(404, "준비 식별자를 확인하세요.")
    if handler.command in ("GET", "HEAD"):
        if not parts:
            return handler._json(200, {"preparations": manager.list()})
        if len(parts) == 1:
            return handler._json(200, manager.get(parts[0]))
    if handler.command == "POST":
        body = handler._json_object()
        if not parts and body.keys() == {"name"}:
            return handler._json(201, manager.create(body["name"]))
        if len(parts) == 2:
            detail = manager.action(*parts, body)
            return handler._json(202 if parts[1] in STAGES else 200, detail)
        raise ClientError(400, "준비 이름과 요청 항목을 확인하세요.")
    raise ClientError(404, "요청한 비행 데이터 준비 주소를 찾을 수 없습니다.")
