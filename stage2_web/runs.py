"""Persist local job history and run one isolated Basilisk process at a time."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
from queue import Queue
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Condition, Event, Lock, Thread, local
from time import sleep
import traceback
from uuid import uuid4
from zipfile import BadZipFile, Path as ZipPath, ZipFile

from srcs.configs.paths import current_layout, storage_layout

from .attitude_preview import saved_attitude_preview


PROJECT = Path(__file__).resolve().parent.parent
IDENTIFIER = re.compile(r"[0-9a-f]{32}")


class RunBusyError(Exception):
    pass


@contextmanager
def own_storage(folder):
    """Keep two local servers from scheduling work against the same history."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".server.lock").open("a+b") as stream:
        stream.seek(0)
        try:
            if sys.platform == "win32":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"다른 서버가 실행 기록 폴더를 사용 중입니다. {folder}") from exc
        yield


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _settings_document(path):
    """Read one stored JSON object from the run directory or its results ZIP."""
    try:
        with path.open("rb") as stream:
            document = json.load(stream)
    except (OSError, ValueError, BadZipFile, KeyError):
        return None
    if isinstance(document, dict) and path.name == "run.json":
        document = document.get("config")
    return document if isinstance(document, dict) else None


def saved_settings(directory):
    """Return the generation-time snapshots, including runs with only archived data."""
    settings = {"configuration": None, "configuration_source": None, "request": None}

    def read_missing(root, manifest, prefix):
        if settings["request"] is None:
            settings["request"] = _settings_document(root / "request.json")
        if settings["configuration"] is None:
            for name in ("configuration.json", manifest):
                config = _settings_document(root / name)
                if config is not None:
                    settings.update(configuration=config, configuration_source=prefix + name)
                    break

    read_missing(directory, "data/environment/run.json", "")
    if settings["configuration"] is None or settings["request"] is None:
        try:
            with ZipFile(directory / "results.zip") as archive:
                read_missing(ZipPath(archive), "environment/run.json", "results.zip/")
        except (OSError, BadZipFile):
            pass
    return settings


def _utc_iso(value):
    try:
        epoch = datetime.fromisoformat(value)
        if epoch.utcoffset() is not None:
            return epoch.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    except (TypeError, ValueError, OverflowError):
        pass
    return None


def _scenario_metadata(config):
    metadata = {"epoch_utc_iso": _utc_iso(config.get("epoch_utc_iso"))}
    tle = config.get("tle")
    if config.get("orbit_source") == "tle" and isinstance(tle, dict):
        history = {key: tle[key] for key in ("history_id", "history_label", "satellite_id") if key in tle}
        if tle.get("selection") in ("nearest_each_sample", "on_tle_arrival") and "segments" in tle:
            fields = ("index", "epoch_utc", "start_s", "end_s")
            if tle["selection"] == "on_tle_arrival":
                fields += ("received_at_utc", "availability_source", "reset_s")
            segments = [
                {key: segment[key] for key in fields}
                for segment in tle["segments"]
            ]
            metadata["tle_record"] = {
                **history, "selection": tle["selection"], "record_count": len(segments), "segments": segments,
            }
            return metadata
        epoch = _utc_iso(tle.get("epoch_utc"))
        if epoch and isinstance(tle.get("selection"), str):
            metadata["tle_record"] = {**history, "selection": tle["selection"], "index": tle.get("index"),
                                      "epoch_utc": epoch}
    return metadata


def _restore_metadata(directory, record):
    """Hydrate older jobs from their saved run settings once when history opens."""
    fields = ["epoch_utc_iso"]
    if record.get("orbit_source") == "tle":
        fields.append("tle_record")
    for path in (directory / "configuration.json", directory / "data" / "environment" / "run.json"):
        if all(record.get(key) is not None for key in fields):
            break
        config = _settings_document(path)
        if config is not None:
            for key, value in _scenario_metadata(config).items():
                if record.get(key) is None:
                    record[key] = value
    record.setdefault("epoch_utc_iso", None)


def write_json(path, content):
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(content, ensure_ascii=False, allow_nan=False, indent=2,
                                 default=_json_value), encoding="utf-8")
    # A status poll may briefly have the previous progress file open on Windows (WinError 5).
    # A busy server can hold it longer than a few tens of milliseconds, so back off for about 2 s.
    for delay in (0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.6):
        try:
            staged.replace(path)
            return
        except PermissionError:
            sleep(delay)
    staged.replace(path)


def _read_progress(path):
    """Read the worker's latest progress, or None while Windows refuses to open a file being replaced."""
    for delay in (0.01, 0.02, 0.05, 0.1, 0.2):
        try:
            return read_json(path)
        except FileNotFoundError:
            return None
        except PermissionError:
            sleep(delay)
    return None  # The stored stage stays in the response until the next poll.


def _json_value(value):
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"Unsupported configuration value: {type(value).__name__}")


def inventory_changed(store, scope, local_id):
    hook = getattr(store, "inventory_hook", None)
    if hook is not None:
        try:
            hook(scope, local_id)
        except Exception:
            pass  # The local write succeeded. The periodic scan will reconcile it.


def inventory_changed_many(store, items):
    hook = getattr(store, "inventory_many_hook", None)
    if hook is not None:
        try:
            hook(items)
        except Exception:
            pass  # A periodic inventory scan also reconciles committed changes.


class RunStore:
    def __init__(self, folder, *, start=True, resources=None, layout=None):
        from .batches import BatchManager
        from .gracefo_flight_queue import FlightManager
        from .experiments import ExperimentManager
        from .stage9_jobs import TrainingJobs
        self.folder = Path(folder).resolve()
        self.layout = layout or storage_layout(self.folder)
        self.jobs = self.layout.jobs
        self.uploads = self.layout.uploads
        if self.jobs.resolve() != self.jobs:
            raise ValueError("실행 기록 폴더의 경로를 확인하세요.")
        self.jobs.mkdir(parents=True, exist_ok=True)
        self._records = {}
        self.inventory_hook = None
        self.inventory_many_hook = None
        self.deleting_runs = set()
        self.deleting_versions = set()
        self.recovering_deletions = False
        self.active_deletions = set()
        self.failed_deletions = set()
        self._collection_readers = Counter()
        self._registration_condition = Condition()
        self._registration_local = local()
        self._registrations = 0
        self._checking_deletion = False
        self._listing_condition = Condition()
        self._source_listings = 0
        self._cleanup_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="batch-cleanup")
        self._batch_cleanup = 0
        self._pending_cleanup = False
        self.asset_resolver = None
        self.resources = resources
        self._readers = Counter()
        self._lock = Lock()
        self._queue = Queue()
        self.jobs_changed = Event()
        self._process_lock = Lock()
        self._process = None
        self._closing = False
        self._queues_open = start
        self._withheld = set()
        self.startup = None
        for path in self.jobs.glob("*/job.json"):
            if not IDENTIFIER.fullmatch(path.parent.name) or path.resolve() != path:
                continue
            record = read_json(path)
            _restore_metadata(path.parent, record)
            self._records[path.parent.name] = record
            if start:
                self._recover_record(record)
        self._thread = Thread(target=self._consume, name="stage2-jobs", daemon=True)
        self.batches = BatchManager(self)
        self.flight = FlightManager(self)
        from .batch_delete import load_markers
        load_markers(self)
        if start:
            self._purge_removed()
            self._enqueue_waiting()
        self.experiments = ExperimentManager(self)
        self.training = TrainingJobs(self, self.layout.runs / "web_stage9", start=start)
        if start:
            self._start_consumers()

    def _purge_removed(self):
        from .batch_delete import recover_deletions
        recover_deletions(self)

    @contextmanager
    def registration(self):
        """Keep a source check and its durable registration together across nested calls."""
        if getattr(self._registration_local, "active", False):
            yield
            return
        with self._registration_condition:
            self._registration_condition.wait_for(lambda: not self._checking_deletion)
            self._registrations += 1
        self._registration_local.active = True
        try:
            yield
        finally:
            self._registration_local.active = False
            with self._registration_condition:
                self._registrations -= 1
                self._registration_condition.notify_all()

    @contextmanager
    def deletion_check(self):
        with self._registration_condition:
            ready = self._registration_condition.wait_for(
                lambda: not self._registrations and not self._checking_deletion, timeout=4)
            if ready:
                self._checking_deletion = True
        try:
            yield ready
        finally:
            if ready:
                with self._registration_condition:
                    self._checking_deletion = False
                    self._registration_condition.notify_all()

    @contextmanager
    def source_listing(self):
        """Mark a source list in progress. It reads every run, so background size measurement waits."""
        with self._listing_condition:
            self._source_listings += 1
        try:
            yield
        finally:
            with self._listing_condition:
                self._source_listings -= 1
                self._listing_condition.notify_all()

    def wait_for_source_listings(self, stopping):
        """Block a background measurement while a source list runs, or until stopping() is true."""
        with self._listing_condition:
            while self._source_listings and not stopping():
                self._listing_condition.wait(0.2)

    def _enqueue_waiting(self, cluster_ids=None):
        # A member of a batch made for a remote job waits with its batch until the node confirms it.
        batches = getattr(self, "batches", None)
        held = set() if cluster_ids is None or batches is None else {
            key for key, record in batches.records.items() if "cluster" in record and key not in cluster_ids}
        for record in sorted(self._records.values(), key=lambda item: item["created_at"]):
            if record["status"] == "queued" and record["id"] not in self.deleting_runs:
                key = record["id"]
                if cluster_ids is not None and (("cluster" in record and key not in cluster_ids)
                                                or record.get("batch_id") in held):
                    self._withheld.add(key)
                else:
                    self._queue.put(key)

    def resume_cluster(self, local_ids):
        """Resume only withheld reservations belonging to the confirmed original identity."""
        with self._lock:
            released = {key for key in self._withheld
                        if key in local_ids or self._records.get(key, {}).get("batch_id") in local_ids}
            for key in released:
                self._withheld.remove(key)
                if self._records.get(key, {}).get("status") == "queued":
                    self._queue.put(key)
        self.training.resume_cluster(local_ids)
        self.batches.resume_cluster(local_ids)

    def storage_busy(self, cluster, filter_requests=0, *, wait=True):
        from .cluster.storage_activity import disk_busy, live_busy
        busy = []
        active = {"queued", "running"}
        @contextmanager
        def inspect(lock, label):
            acquired = lock.acquire(blocking=wait)
            try:
                if not acquired:
                    busy.append(label + " 상태 확인 중")
                yield acquired
            finally:
                if acquired:
                    lock.release()

        with inspect(self._lock, "생성 작업") as ready:
            if ready and (self._batch_cleanup or self._pending_cleanup or self.deleting_runs or self.deleting_versions):
                busy.append("일괄 생성 데이터 삭제")
            if ready and any(job["status"] in active for job in self._records.values()):
                busy.append("생성 작업")
        with inspect(self.batches.lock, "일괄 생성") as ready:
            if ready and "일괄 생성 데이터 삭제" not in busy and any(
                    "deleting" in b for b in self.batches.records.values()):
                busy.append("일괄 생성 데이터 삭제")
            if ready and any(batch["status"] in active for batch in self.batches.records.values()):
                busy.append("일괄 생성")
        if self.flight.busy(wait=wait):
            busy.append("비행 데이터 준비")
        with inspect(self.training.lock, "학습") as ready:
            if ready and (self.training.active or any(job["status"] in active and not job.get("group_id")
                                                      for job in self.training.records.values())):
                busy.append("학습 작업")
            if ready and any(job["status"] in active for group in self.training.groups.values() for job in group["jobs"]):
                busy.append("학습 그룹")
        manager = self.experiments
        with inspect(manager.lock, "필터 분석") as ready:
            if ready and (filter_requests or manager.active_id or manager.sensor_replay_lock.locked() or
                    manager.db.execute("SELECT 1 FROM experiments WHERE status IN ('queued','running') LIMIT 1").fetchone()):
                busy.append("필터 분석")
        busy.extend(live_busy(cluster.runtime) if cluster and cluster.runtime else disk_busy(self.folder))
        return busy

    def generation_busy(self):
        with self._lock:
            busy = any(key not in self._withheld and row["status"] in ("queued", "running")
                       for key, row in self._records.items())
        # Checked outside the run lock: a batch takes its own lock before reading run states.
        return busy or self.batches.busy() or self.flight.busy()

    def _complete(self, key):
        directory = self.jobs / key
        return (directory / "summary.json").is_file() and (directory / "results.zip").is_file()

    def _recover_record(self, record):
        if record["status"] == "running":
            if self._complete(record["id"]):
                record.update(status="done", stage="done", progress=100)
            else:
                record.update(status="failed", stage="failed", interrupted=True,
                              error="이전 서버 실행이 중단되었습니다.")
            write_json(self.jobs / record["id"] / "job.json", record)

    def classify(self):
        """Observe completion evidence without recovering a record or scheduling work."""
        with self._lock:
            generation = {r["id"]: self._complete(r["id"]) for r in self._records.values()
                          if r["status"] == "running"}
        return {"generation": generation, "training": self.training.classify()}

    def reconcile(self):
        self._purge_removed()
        with self._lock:
            for record in self._records.values():
                if record["id"] not in self.deleting_runs:
                    self._recover_record(record)
        self.training.reconcile()
        # The evaluation manager commits every window in its own database. Reuse
        # that connection and lock to distinguish a fully committed run from an
        # interrupted one before start() examines its waiting queue.
        manager = self.experiments
        with manager.lock, manager.db:
            for experiment in manager.list():
                if experiment["status"] == "running":
                    complete = experiment["completed"] == experiment["total"]
                    manager.db.execute("UPDATE experiments SET status=?, error=? WHERE id=? AND status='running'",
                                       ("done" if complete else "failed",
                                        None if complete else "서버가 실험 평가 중 종료되었습니다.", experiment["id"]))

    def open_queues(self, *, cluster_ids=None):
        with self._lock:
            if self._queues_open:
                return
            self._enqueue_waiting(cluster_ids)
            self._queues_open = True
        if cluster_ids is None:
            self.training.open_queue()
        else:
            self.training.open_queue(cluster_ids=cluster_ids)
            self.batches.withhold_cluster(cluster_ids)
        self._start_consumers()

    def _start_consumers(self):
        self._thread.start()
        self.batches.start()
        self.experiments.start()

    def close(self):
        self.flight.close()
        if self.resources is not None:
            self.resources.close()
        self.training.close()
        self.batches.close()
        self._cleanup_pool.shutdown()
        self.experiments.close()
        with self._process_lock:
            self._closing = True
            if self._process is not None and self._process.poll() is None:
                self._process.terminate()
        if self._thread.is_alive():
            self._queue.put(None)
            self._thread.join()

    def upload_path(self, upload_id):
        if not isinstance(upload_id, str) or not IDENTIFIER.fullmatch(upload_id):
            raise ValueError("외부 궤도 CSV를 먼저 선택하세요.")
        path = self.uploads / (upload_id + ".npy")
        if not path.is_file():
            raise ValueError("업로드된 궤도를 찾을 수 없습니다. CSV를 다시 선택하세요.")
        return path

    def find_cluster(self, local_id):
        if not isinstance(local_id, str) or not IDENTIFIER.fullmatch(local_id):
            raise ValueError("실행 식별자를 확인하세요.")
        with self._lock:
            path = self.jobs / local_id / "job.json"
            return read_json(path) if path.is_file() else None

    def cancel_queued(self, local_id):
        with self._lock:
            record = self._records.get(local_id)
            if record is None or record["status"] != "queued":
                return False
            updated = dict(record, status="failed", stage="failed", cancelled=True,
                           error="실행 대기 중 취소되었습니다.")
            write_json(self.jobs / local_id / "job.json", updated)
            self._records[local_id] = updated
        self.jobs_changed.set()
        inventory_changed(self, "generation", local_id)
        return True

    def submit(self, name, request, cfg, *, job_id=None, batch_id=None, cluster=None):
        job_id = uuid4().hex if job_id is None else job_id
        if not isinstance(job_id, str) or not IDENTIFIER.fullmatch(job_id):
            raise ValueError("실행 식별자를 확인하세요.")
        directory = self.jobs / job_id
        record = {
            "id": job_id, "name": name, "created_at": datetime.now(timezone.utc).isoformat(),
            **_scenario_metadata(cfg),
            "duration_s": cfg["duration_s"], "orbit_source": request.get("orbit_source", cfg["orbit_source"]),
            "attitude_model": cfg["attitude"]["model"], "status": "queued", "stage": "queued", "progress": 0,
        }
        if batch_id is not None:
            record["batch_id"] = batch_id
            if cfg.get("gracefo_replay_source"):
                record["gracefo_replay_source"] = cfg["gracefo_replay_source"]
        if cluster is not None:
            record["cluster"] = dict(cluster)
        with self._lock:
            if cluster is not None and (directory / "job.json").is_file():
                existing = read_json(directory / "job.json")
                prior = existing.get("cluster", {})
                if all(prior.get(k) == cluster[k] for k in ("attempt_id", "request_sha256")):
                    return existing
                raise ValueError("같은 식별자의 분산 실행 정보가 다릅니다.")
            if job_id in self._records:
                if batch_id is not None and self._records[job_id].get("batch_id") == batch_id:
                    return dict(self._records[job_id])
                raise ValueError("같은 식별자의 실행이 이미 있습니다.")
            with TemporaryDirectory(prefix=".submitting-", dir=self.jobs) as temp:
                staged = Path(temp) / job_id
                staged.mkdir()
                write_json(staged / "request.json", request)
                write_json(staged / "configuration.json", cfg)
                write_json(staged / "job.json", record)
                from .jobs import _publish_output
                _publish_output(staged, directory)
            self._records[job_id] = record
            enqueue = self._queues_open
        if enqueue:
            self._queue.put(job_id)
        inventory_changed(self, "generation", job_id)
        return dict(record)

    def inventory_candidates(self):
        with self._lock:
            return [{key: row.get(key) for key in ("id", "name", "status")}
                    for row in self._records.values() if row["id"] not in self.deleting_runs]

    def batch_job_states(self, job_ids):
        with self._lock:
            return {key: self._records[key].copy() for key in job_ids if key in self._records}

    def count(self):
        with self._lock:
            return len(self._records)

    def list(self, limit=None):
        from .collections import CollectionConflictError
        with self._lock:
            ids = sorted((key for key in self._records if key not in self.deleting_runs),
                         key=lambda key: self._records[key]["created_at"], reverse=True)
        records = []
        for key in ids[:limit]:
            try:
                records.append(self.get(key, summary=False))
            except (KeyError, CollectionConflictError):
                # A simultaneous deletion may finish after the snapshot.
                continue
        return records

    @contextmanager
    def read_record(self, job_id):
        """Keep this run's files available until the reader closes them."""
        with self._lock:
            if job_id in self.deleting_runs:
                from .collections import CollectionConflictError
                raise CollectionConflictError("삭제 중인 묶음입니다")
            record = self._records[job_id].copy()
            self._readers[job_id] += 1
        try:
            yield record
        finally:
            with self._lock:
                self._readers[job_id] -= 1
                if not self._readers[job_id]:
                    del self._readers[job_id]

    def _purge(self, removed):
        # Only directly owned quarantine directories are eligible, including after a restart.
        try:
            if (removed.parent not in (self.jobs, self.layout.collections, self.layout.batches)
                    or not re.fullmatch(r"\.deleting-[0-9a-f]{32}", removed.name)
                    or removed.resolve() != removed or removed.is_symlink()
                    or not removed.is_dir()):
                return False
            shutil.rmtree(removed)
        except OSError:
            return False
        return True

    def _rename_run(self, job_id, *, batch_id=None):
        for delay in (0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 3.2, None):
            with self.batches.lock, self._lock:
                if not isinstance(job_id, str) or not IDENTIFIER.fullmatch(job_id):
                    raise KeyError(job_id)
                if batch_id is None:
                    record = self._records[job_id]
                    if record.get("batch_id") in self.batches.records:
                        raise RunBusyError("일괄 생성 묶음의 실행은 묶음 단위로 지웁니다.")
                    if record["status"] not in ("done", "failed"):
                        raise RunBusyError("대기 중이거나 실행 중인 기록은 작업이 끝난 뒤 삭제할 수 있습니다.")
                elif job_id in self._records and self._records[job_id].get("batch_id") != batch_id:
                    raise ValueError("일괄 생성의 실행 식별자를 확인하세요.")
                if self._readers[job_id]:
                    raise RunBusyError("실행 결과를 읽거나 다운로드하고 있습니다. 잠시 후 다시 시도하세요.")
                directory = self.jobs / job_id
                removed = self.jobs / (".deleting-" + job_id)
                if directory.resolve() != directory or removed.resolve() != removed:
                    raise ValueError("실행 기록 폴더의 경로를 확인하세요.")
                if batch_id is not None:
                    if not directory.exists():
                        self._records.pop(job_id, None)
                        return removed
                    manifest = directory / "job.json"
                    if job_id not in self._records or manifest.resolve() != manifest:
                        raise ValueError("삭제 기록과 일괄 생성의 실행이 다릅니다.")
                if removed.exists():
                    raise RunBusyError("이 기록의 이전 삭제 작업이 남아 있습니다. 서버를 다시 시작한 뒤 다시 시도하세요.")
                # The rename commits the deletion atomically, including across a server restart.
                try:
                    directory.rename(removed)
                except PermissionError as exc:
                    if (delay is None or getattr(exc, "winerror", None) not in (5, 32, 33)
                            or removed.exists() or not directory.is_dir()):
                        raise RunBusyError("실행 파일이 사용 중입니다. 잠시 후 다시 시도하세요.") from exc
                else:
                    self._records.pop(job_id, None)
                    return removed
            sleep(delay)

    def delete(self, job_id):
        removed = self._rename_run(job_id)
        result = {"id": job_id}
        if not self._purge(removed):
            with self._lock:
                self._pending_cleanup = True
            result.update(cleanup_pending=True,
                          message="기록을 삭제했습니다. 남은 결과 파일은 서버를 다시 시작할 때 정리합니다.")
        inventory_changed(self, "generation", job_id)
        return result

    def get(self, job_id, *, summary=True):
        with self.read_record(job_id) as record:
            return self._details(job_id, record, summary)

    def _details(self, job_id, record, summary):
        directory = self.jobs / job_id
        if not summary and "segments" in record.get("tle_record", {}):
            record["tle_record"] = {key: value for key, value in record["tle_record"].items() if key != "segments"}
        if record["status"] == "running" and (directory / "progress.json").is_file():
            record.update(_read_progress(directory / "progress.json") or {})
        if record["status"] == "done":
            if not record.get("imported_from") or (directory / "results.zip").is_file():
                record["download_url"] = f"/api/jobs/{job_id}/download"
            if summary:
                record["summary"] = read_json(directory / "summary.json")
                if "attitude_preview" not in record["summary"]:
                    try:
                        record["summary"]["attitude_preview"] = saved_attitude_preview(directory)
                    except (FileNotFoundError, KeyError, BadZipFile, ValueError, EOFError):
                        # The remaining result can still be viewed if the original attitude file is unavailable.
                        pass
        return record

    def _update(self, job_id, **changes):
        with self._lock:
            record = {**self._records[job_id], **changes}
            write_json(self.jobs / job_id / "job.json", record)
            self._records[job_id] = record

        inventory_changed(self, "generation", job_id)

    def _begin(self, job_id, resources):
        with self._lock:
            if job_id in self._withheld or self._records.get(job_id, {}).get("status") != "queued":
                return None
            log = resources.enter_context((self.jobs / job_id / "worker.log").open("wb"))
            stage = "sensors" if "gracefo_replay_source" in self._records[job_id] else "environment"
            record = dict(self._records[job_id], status="running", stage=stage)
            write_json(self.jobs / job_id / "job.json", record)
            self._records[job_id] = record
        inventory_changed(self, "generation", job_id)
        return log

    def _generation_cancelled(self, job_id):
        with self._lock:
            return self._closing or self._records.get(job_id, {}).get("status") != "queued"

    def _consume(self):
        while True:
            job_id = self._queue.get()
            if job_id is None:
                return
            if isinstance(job_id, tuple):
                try:
                    self.flight.consume(*job_id)
                finally:
                    self._queue.task_done()
                    self.jobs_changed.set()
                continue
            directory = self.jobs / job_id
            try:
                with ExitStack() as resources:
                    if self.resources is not None:
                        from .cluster.resources import GENERATION_CPU, GENERATION_MEMORY_MIB, ReservationCancelled
                        try:
                            resources.enter_context(self.resources.reserve(
                                "generate", job_id, GENERATION_CPU, GENERATION_MEMORY_MIB,
                                cancelled=lambda: self._generation_cancelled(job_id)))
                        except ReservationCancelled:
                            continue
                    with self._process_lock:
                        if self._closing:
                            return
                        log = self._begin(job_id, resources)
                        if log is None:
                            continue
                        source_id = self._records[job_id].get("gracefo_replay_source")
                        if source_id:
                            try:
                                resources.enter_context(self.read_record(source_id))
                            except KeyError:
                                raise ValueError("등록된 원본 실측 묶음을 찾을 수 없습니다.") from None
                        self._process = subprocess.Popen(
                            [sys.executable, "-B", "-m", "stage2_web.runs", str(directory)],
                            cwd=PROJECT, env=self.layout.worker_env(), stdout=log, stderr=subprocess.STDOUT,
                        )
                    try:
                        code = self._process.wait()
                    finally:
                        if self.resources is not None and self._process.poll() is None:
                            self._process.terminate()
                            self._process.wait()
                if code:
                    error_file = directory / "error.json"
                    if self._closing:
                        error = "서버를 종료하여 진행 중인 계산이 중단되었습니다."
                    elif error_file.exists():
                        error = read_json(error_file)["error"]
                    else:
                        error = f"계산 프로세스가 종료되었습니다 (코드 {code}). worker.log를 확인하세요."
                    self._update(job_id, status="failed", stage="failed", error=error, interrupted=self._closing)
                else:
                    self._update(job_id, status="done", stage="done", progress=100)
            except Exception as exc:
                try:
                    failure = {}
                    if getattr(exc, "reason", None) == "resource_exceeds_budget" and "cluster" in self._records[job_id]:
                        failure["reason"] = exc.reason
                    self._update(job_id, status="failed", stage="failed", error=str(exc), **failure)
                except OSError as save_error:
                    # 디스크의 마지막 체크포인트를 유지하며 현재 프로세스에는 실패를 알린다.
                    with self._lock:
                        self._records[job_id] = {**self._records[job_id], "status": "failed", "stage": "failed",
                                                 "error": f"{exc} (실행 상태 저장 실패: {save_error})"}
            finally:
                with self._process_lock:
                    self._process = None
                self._queue.task_done()
                self.jobs_changed.set()


def _worker(directory):
    from .jobs import run_job
    import numpy as np

    cfg = read_json(directory / "configuration.json")
    request = read_json(directory / "request.json")
    external_states = None
    if request.get("orbit_source") == "external":
        upload_id = request["upload_id"]
        if not IDENTIFIER.fullmatch(upload_id):
            raise ValueError("잘못된 궤도 업로드 ID입니다.")
        data = np.load(current_layout().uploads / (upload_id + ".npy"),
                       mmap_mode="r", allow_pickle=False)
        external_states = data[:, :3], data[:, 3:]

    def report(stage, progress):
        try:
            write_json(directory / "progress.json", {"stage": stage, "progress": int(progress)})
        except PermissionError:
            pass  # Status polls kept the previous file open for the whole backoff. The next report replaces it.

    if cfg.get("gracefo_replay_source"):
        from .gracefo_jobs import run_replay
        summary = run_replay(directory, request, report)
    else:
        from srcs.configs.truth import LEGACY_RATES, resolve_truth_config

        truth = cfg.get("truth", {})
        if isinstance(truth, dict) and {"gyro_rate_hz", "mag_rate_hz"}.isdisjoint(truth):
            cfg["truth"] = dict(truth, gyro_rate_hz=LEGACY_RATES.gyro, mag_rate_hz=LEGACY_RATES.mag)
        cfg["truth"] = resolve_truth_config(cfg)
        summary = run_job(directory, cfg, external_states, report)
    write_json(directory / "summary.json", summary)


if __name__ == "__main__":
    run_directory = Path(sys.argv[1])
    try:
        _worker(run_directory)
    except Exception as exc:
        write_json(run_directory / "error.json", {"error": str(exc) or type(exc).__name__})
        traceback.print_exc()
        sys.exit(1)
