"""Local HTTP entry points for the Orbit Studio web app."""

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import shutil
from socket import SOMAXCONN
import sys
from threading import RLock
from tempfile import TemporaryFile
from io import TextIOWrapper
from urllib.parse import parse_qs, unquote, urlsplit

from srcs.configs.ground_stations import (
    GROUND_STATION_CATALOG_PATH, DuplicateGroundStationError, add_ground_station_profile, load_ground_station_catalog,
)
from srcs.configs.paths import RUNTIME_DIR, set_layout
from srcs.training.options import FIELDS, WEB_FIELDS
from srcs.configs.spacecraft import (
    SPACECRAFT_CATALOG_PATH, DuplicateSpacecraftError, add_spacecraft_profile, load_spacecraft_catalog,
)

from .attitude_preview import saved_attitude_preview
from .batch_delete import BatchDeleteConflict, check_delete
from .batches import (cancel_batch, create_batch, get_batch, list_batches, pause_batch, preview_batch, resume_batch,
                      retry_batch)
from .cluster.config import read_cluster_settings
from .cluster.resources import ResourceUnavailable
from .collections import (
    CollectionConflictError, collection_display, create_collection, experiment_list_display, get_collection, list_collections,
    list_sources, preview_collection, read_collection, verify_member, verify_window_inputs,
)
from .configuration import add_released_spacecraft, options
from .experiment_limits import worker_limits
from .experiment_metrics import matrix_response, ci_group_reason, summarize
from .experiment_view import (
    attitude_curves, gyro_estimate_curves, mag_estimate_curves, window_gyro_reference, window_mag_reference,
    window_truth, write_experiment_csv,
)
from .filter_analysis import analyze_window, filter_settings
from .filter_data import MeasuredTestLocked, dataset_details, list_datasets, open_dataset, prepare_window
from .filter_options import filter_options, parse_filter_config
from .runs import IDENTIFIER, RunBusyError, RunStore, own_storage, saved_settings
from .release_updates import ReleaseUpdates
from .stage9_jobs import GROUP_METHODS, preview_group_payload
from .training_index import write_training_index
from .stage9_sources import training_source, training_sources
from .submissions import create_training_group, submit_generation, submit_training
from .tle_server import get_tle_server, set_tle_server
from .tle_sync import DailyTleSync
from .uploads import MAX_UPLOAD_BYTES, store_csv


APP_DIR = Path(__file__).resolve().parent
STATIC = APP_DIR / "static"


def _without_local_paths(value):
    """화면으로 보내는 JSON에서 result_path를 뺀다.

    TEST 평가 기록의 result_path는 이 PC의 절대 경로다. 화면은 이 값을 쓰지 않고,
    서버 안의 코드와 저장된 결과 파일에는 그대로 남는다.
    """
    if isinstance(value, dict):
        return {k: _without_local_paths(v) for k, v in value.items() if k != "result_path"}
    if isinstance(value, (list, tuple)):
        return [_without_local_paths(v) for v in value]
    return value


class ClientError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, store, catalog_path=SPACECRAFT_CATALOG_PATH,
                 ground_station_catalog_path=GROUND_STATION_CATALOG_PATH, updates=None, cluster=None,
                 tle_sync=None, storage=None, **kwargs):
        self.store = store
        self.catalog_path = catalog_path
        self.ground_station_catalog_path = ground_station_catalog_path
        self.updates = updates
        self.cluster = cluster
        self.tle_sync = tle_sync
        self.storage = storage
        super().__init__(*args, **kwargs)

    def _json(self, status, data, *, cookie=None):
        body = json.dumps(_without_local_paths(data), ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        if cookie:
            self.send_header("Set-Cookie", cookie)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def log_request(self, code="-", size="-"):
        if getattr(self, "path", "").startswith("/api/cluster/"):
            self.log_message("%s /api/cluster/ %s", self.command, code)
        else:
            super().log_request(code, size)

    def _length(self, maximum):
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            raise ClientError(411, "전송할 데이터 크기가 필요합니다.") from None
        if length > maximum:
            raise ClientError(413, f"파일 또는 요청 크기는 {maximum // (1024 * 1024)} MiB까지 허용됩니다.")
        if length <= 0:
            raise ClientError(400, "전송할 데이터가 비어 있습니다.")
        self.body_consumed = True  # The caller reads the whole body.
        return length

    def _discard_body(self):
        """Read a request body the route did not use before the connection closes.

        Closing a socket with unread data resets the connection, so the client can lose the
        response already sent (WinError 10053/10054 on Windows). Larger bodies are left alone.
        """
        if getattr(self, "body_consumed", False) or self.command not in ("POST", "PUT", "PATCH", "DELETE"):
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except (TypeError, ValueError):
            return
        if not 0 < length <= 1024 * 1024:
            return
        try:
            self.connection.settimeout(5)
            self.rfile.read(length)
        except (OSError, ValueError):
            pass  # The client went away; the connection closes either way.

    def _file(self, path, *, download_name=None):
        if not path.is_file():
            raise ClientError(404, "파일을 찾을 수 없습니다.")
        with path.open("rb") as stream:
            self.send_response(200)
            web_types = {".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
                         ".html": "text/html; charset=utf-8"}
            mime = web_types.get(path.suffix) or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            self.send_header("Content-Type", mime)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(path.stat().st_size))
            if download_name:
                self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
            self.end_headers()
            if self.command != "HEAD":
                shutil.copyfileobj(stream, self.wfile, 256 * 1024)

    def _json_object(self):
        if self.headers.get_content_type() != "application/json":
            raise ClientError(415, "설정은 JSON으로 전송하세요.")
        try:
            document = json.loads(self.rfile.read(self._length(1024 * 1024)).decode("utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ClientError(400, "UTF-8 JSON 형식으로 설정을 입력하세요.") from None
        if not isinstance(document, dict):
            raise ClientError(400, "설정은 JSON 객체여야 합니다.")
        if "confirm_test" in document:
            raise ClientError(400, "TEST 평가는 선정된 체크포인트로 실행합니다. 개봉 확인 칸은 사용하지 않습니다.")
        return document

    def _submit(self):
        record = submit_generation(self.store, self._json_object(), self.catalog_path, self.ground_station_catalog_path)
        self._json(202, record)

    def _route(self):
        port = self.server.server_port
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if self.headers.get("Host", "").lower() not in hosts:
            raise ClientError(403, "로컬 서버 주소로 접속하세요.")
        url = urlsplit(self.path)
        path = unquote(url.path)
        if path.startswith("/api/cluster/"):
            from .cluster.web import dispatch
            return dispatch(self, self.cluster, path[len("/api/cluster/"):])
        if self.command in ("POST", "DELETE"):
            origin = self.headers.get("Origin")
            if origin is not None and origin.lower() not in {f"http://{host}" for host in hosts}:
                raise ClientError(403, "같은 로컬 페이지에서 요청하세요.")
        if path in ("/api/storage", "/api/storage/plan", "/api/storage/cancel", "/api/restart"):
            return self._storage_request(path)
        if getattr(self.server, "restarting", False) and self.command in ("POST", "DELETE"):
            raise ClientError(409, "앱이 다시 시작되는 중입니다.")
        startup = getattr(self.store, "startup", None)
        if startup and startup.state == "blocked":
            queues = ("/api/jobs", "/api/batches", "/api/stage9/jobs", "/api/stage9/groups", "/api/experiments")
            queue_record = any(path.startswith(queue + "/") for queue in queues)
            change = path.rsplit("/", 1)[-1] in ("cancel", "pause", "resume", "retry")
            if ((self.command == "POST" and (path in queues or (queue_record and change)))
                    or (self.command == "DELETE" and queue_record)):
                raise ClientError(503, startup.status()["error"])
        if path == "/api/updates" or path.startswith("/api/updates/"):
            return self._update_request(path)
        if path == "/api/tle-server":
            if self.command in ("GET", "HEAD"):
                return self._json(200, get_tle_server())
            if self.command == "POST":
                if self.headers.get("Origin", "").lower() != "http://" + self.headers["Host"].lower():
                    raise ClientError(403, "TLE 서버 설정은 현재 열려 있는 Orbit Studio에서 변경하세요.")
                body = self._json_object()
                if body.keys() != {"server_url"}:
                    raise ClientError(400, "TLE 서버 주소 설정 형식을 확인하세요.")
                return self._json(200, set_tle_server(body["server_url"]))
        if path.startswith("/api/filter/"):
            if path in ("/api/filter/run", "/api/filter/internals") and self.command == "POST" and self.storage:
                with self.server.storage_lock:
                    if self.server.restarting:
                        raise ClientError(409, "앱이 다시 시작되는 중입니다.")
                    self.server.filter_requests += 1
                try:
                    self._filter_request(path, url.query)
                finally:
                    with self.server.storage_lock:
                        self.server.filter_requests -= 1
            else:
                self._filter_request(path, url.query)
            return
        if path == "/api/stage9" or path.startswith("/api/stage9/"):
            self._stage9_request(path, url.query)
            return
        if path == "/api/experiments" or path.startswith("/api/experiments/"):
            self._experiment_request(path, url.query)
            return
        if path == "/api/collections" or path.startswith("/api/collections/"):
            self._collection_request(path)
            return
        if path.startswith("/api/datasets/") and self.command in ("GET", "HEAD"):
            from .disturbance_views import asset_response
            return asset_response(self, path, url.query)
        if path == "/api/batches" or path.startswith("/api/batches/"):
            self._batch_request(path, url.query)
            return
        if path == "/api/gracefo-flight" or path.startswith("/api/gracefo-flight/"):
            from .gracefo_flight_queue import dispatch
            return dispatch(self, path)
        if self.command == "DELETE":
            prefix = "/api/jobs/"
            job_id = path.removeprefix(prefix)
            if not path.startswith(prefix) or not IDENTIFIER.fullmatch(job_id):
                raise ClientError(404, "요청한 실행 기록을 찾을 수 없습니다.")
            try:
                result = self.store.delete(job_id)
            except KeyError:
                raise ClientError(404, "실행 기록을 찾을 수 없습니다.") from None
            except RunBusyError as exc:
                raise ClientError(409, str(exc)) from None
            self._json(200, result)
            return
        if self.command == "POST":
            if path == "/api/ground-stations":
                try:
                    station = add_ground_station_profile(self._json_object(), path=self.ground_station_catalog_path)
                except DuplicateGroundStationError as exc:
                    raise ClientError(409, str(exc)) from None
                self._json(201, station)
                return
            if path == "/api/spacecraft":
                try:
                    vehicle = add_spacecraft_profile(self._json_object(), path=self.catalog_path)
                except DuplicateSpacecraftError as exc:
                    raise ClientError(409, str(exc)) from None
                self._json(201, vehicle)
                return
            if path == "/api/disturbances/preview":
                from .disturbance_views import preview
                return self._json(200, preview(self.store, self._json_object(), self.catalog_path,
                                               self.ground_station_catalog_path))
            if path == "/api/jobs":
                self._submit()
                return
            if path == "/api/uploads":
                result = store_csv(self.rfile, self._length(MAX_UPLOAD_BYTES), self.store.uploads)
                self._json(201, result)
                return
        elif path == "/api/tle-sync":
            self._json(200, self.tle_sync.status() if self.tle_sync else {})
            return
        elif path == "/api/options":
            sync_status = self.tle_sync.status() if self.tle_sync else None
            presets = options(catalog_path=self.catalog_path, ground_station_catalog_path=self.ground_station_catalog_path)
            if sync_status is not None:
                presets["tle_sync"] = sync_status
            self._json(200, presets)
            return
        elif path == "/api/ground-stations":
            self._json(200, load_ground_station_catalog(self.ground_station_catalog_path))
            return
        elif path == "/api/spacecraft":
            self._json(200, load_spacecraft_catalog(self.catalog_path))
            return
        elif path in ("/api/jobs", "/api/history"):
            limit = parse_qs(url.query, max_num_fields=2).get("limit", [None])[0]
            if limit is not None and (not limit.isdigit() or not 0 < int(limit) <= 100000):
                raise ClientError(400, "목록 개수를 확인하세요.")
            if path == "/api/history":
                self._json(200, self.store.batches.history(int(limit) if limit else None))
            elif limit is None:
                self._json(200, {"jobs": self.store.list()})
            else:
                self._json(200, {"jobs": self.store.list(int(limit)), "total": self.store.count()})
            return
        elif path.startswith("/api/jobs/"):
            parts = path.split("/")
            if len(parts) in (4, 5) and IDENTIFIER.fullmatch(parts[3]):
                try:
                    if len(parts) == 4:
                        job = self.store.get(parts[3])
                        if job.get("batch_id"):
                            batches = self.store.batches
                            with batches.lock:
                                batch = batches.records.get(job["batch_id"])
                                if batch and "deleting" not in batch:
                                    job["batch_name"] = batch["name"]
                        self._json(200, job)
                        return
                    with self.store.read_record(parts[3]) as job:
                        self._job_file(parts[3], job, parts[4], url.query)
                    return
                except KeyError:
                    raise ClientError(404, "실행 기록을 찾을 수 없습니다.") from None
        elif not path.startswith("/api/"):
            relative = path.removeprefix("/static/") if path.startswith("/static/") else path.lstrip("/")
            if ":" in relative or "\\" in relative or ".." in Path(relative).parts:
                raise ClientError(404, "파일을 찾을 수 없습니다.")
            file = (STATIC / (relative or "index.html")).resolve()
            if file.is_relative_to(STATIC):
                self._file(file)
                return
        raise ClientError(404, "요청한 주소를 찾을 수 없습니다.")

    def _storage_busy(self, *, wait=True):
        if not self.server.storage_lock.acquire(blocking=wait):
            return ["저장 위치 요청 처리 중"]
        try:
            requests = list(self.server.submissions)
            filters = self.server.filter_requests
        finally:
            self.server.storage_lock.release()
        return list(dict.fromkeys([*self.store.storage_busy(self.cluster, filters, wait=wait), *requests]))

    @contextmanager
    def _submitting(self):
        label = None
        path = unquote(urlsplit(self.path).path)
        if (self.storage and self.command in ("GET", "HEAD") and path.startswith("/api/experiments/")
                and path.endswith("/internals")):
            label = "필터 내부 값 계산"
        if self.storage and self.command == "DELETE":
            parts = urlsplit(self.path).path.split("/")
            if len(parts) == 4 and parts[:3] == ["", "api", "batches"] and IDENTIFIER.fullmatch(parts[3]):
                label = "일괄 생성 데이터 삭제"
                path = self.path
        if self.storage and self.command == "POST":
            path = urlsplit(self.path).path
            if path == "/api/gracefo-flight" or path.startswith("/api/gracefo-flight/"):
                label = "비행 데이터 준비"
            for prefix, name in (("/api/cluster/transfers", "자료 전송"), ("/api/cluster/jobs", "원격 작업"),
                                 ("/api/cluster/cache/settings", "캐시 정리"), ("/api/cluster/cache/remove", "캐시 정리"),
                                 ("/api/cluster/import", "자료 가져오기"), ("/api/cluster/import/remove", "자료 가져오기"),
                                 ("/api/cluster/test_arrays", "TEST 그래프 자료 가져오기"),
                                 ("/api/jobs", "생성 작업"), ("/api/uploads", "궤적 업로드"),
                                 ("/api/batches", "일괄 생성"), ("/api/batches/gracefo-replay", "같은 구간 합성 생성"),
                                 ("/api/stage9/jobs", "학습 작업"),
                                 ("/api/stage9/groups", "학습 그룹"), ("/api/experiments", "필터 분석"),
                                 ("/api/collections", "데이터셋 묶음")):
                if path == prefix or path.startswith(prefix + "/") and path.endswith(("/resume", "/retry")):
                    label = name
                    break
        if label is None:
            yield
            return
        with self.server.storage_lock:
            if self.server.restarting and not path.startswith("/api/cluster/"):
                raise ClientError(409, "앱이 다시 시작되는 중입니다.")
            self.server.submissions[label] += 1
        try:
            yield
        finally:
            with self.server.storage_lock:
                self.server.submissions[label] -= 1
                if self.server.submissions[label] == 0:
                    del self.server.submissions[label]

    def _storage_request(self, path):
        if self.storage is None:
            raise ClientError(404, "저장 위치 설정을 열 수 없습니다.")
        restart = ("launcher" if os.environ.get("ORBIT_STUDIO_INSTALL_ROOT") else
                   "systemd" if os.environ.get("INVOCATION_ID") else None)
        if self.command in ("GET", "HEAD") and path == "/api/storage":
            busy = self._storage_busy(wait=False)
            return self._json(200, dict(self.storage.status(), busy=busy, restart=restart))
        if self.command != "POST":
            raise ClientError(405, "이 저장 위치 요청 방식을 사용할 수 없습니다.")
        if self.headers.get("Origin", "").lower() != "http://" + self.headers["Host"].lower():
            raise ClientError(403, "저장 위치는 현재 열려 있는 Orbit Studio에서 변경하세요.")
        body = self._json_object()
        if path in ("/api/restart", "/api/storage/cancel") and body:
            raise ClientError(400, "빈 JSON 객체를 보내세요.")
        if path == "/api/storage/plan":
            return self._json(200, self.storage.plan(body))
        with self.server.storage_lock:
            if self.server.restarting:
                raise ClientError(409, "앱이 다시 시작되는 중입니다.")
            busy = self._storage_busy()
            if busy and path != "/api/storage/cancel":
                return self._json(409, {"error": "남은 작업이 있습니다.", "busy": busy})
            if path == "/api/restart":
                if not restart:
                    raise ClientError(409, "앱을 닫고 다시 시작하면 옮깁니다.")
                self.server.restarting = True
                if self.cluster:
                    with self.cluster.requests:
                        self.cluster.closing = True
                try:
                    self._json(202, {"restart": restart})
                    self.wfile.flush()
                finally:
                    self.server.shutdown()
                return
            result = self.storage.save(body) if path == "/api/storage" else self.storage.cancel()
            self._json(200, dict(result, busy=busy, restart=restart))

    def _update_request(self, path):
        if self.command in ("HEAD", "GET") and path == "/api/updates":
            return self._json(200, self.updates.status() if self.updates else {"enabled": False})
        if self.command == "POST" and path in ("/api/updates/check", "/api/updates/request"):
            expected_origin = "http://" + self.headers["Host"].lower()
            if self.headers.get("Origin", "").lower() != expected_origin:
                raise ClientError(403, "업데이트는 현재 열려 있는 Orbit Studio에서 요청하세요.")
            if not self.updates or not self.updates.root:
                raise ClientError(404, "GitHub Release로 설치한 앱에서 업데이트할 수 있습니다.")
            body = self._json_object()
            if path == "/api/updates/check" and not body:
                return self._json(200, self.updates.status(refresh=True))
            if path == "/api/updates/request" and body.keys() == {"tag"} and isinstance(body["tag"], str):
                try:
                    result = self.updates.request(body["tag"])
                except ValueError as exc:
                    raise ClientError(409, str(exc)) from None
                return self._json(202, result)
            raise ClientError(400, "업데이트 요청 형식을 확인하세요.")
        raise ClientError(404, "요청한 업데이트 주소를 찾을 수 없습니다.")

    def _batch_request(self, path, query=""):
        parts = path.strip("/").split("/")
        if self.command in ("GET", "HEAD"):
            if len(parts) == 2:
                return self._json(200, {"batches": list_batches(self.store)})
            if len(parts) == 3 and IDENTIFIER.fullmatch(parts[2]):
                params = parse_qs(query, keep_blank_values=True, max_num_fields=2)
                if "member" in params:
                    member = params["member"]
                    if "page" in params or len(member) != 1 or not IDENTIFIER.fullmatch(member[0]):
                        raise ClientError(400, "실행 ID 하나 또는 목록 쪽 번호를 지정하세요.")
                    return self._json(200, self.store.batches.get(parts[2], member=member[0]))
                page = parse_qs(query, max_num_fields=2).get("page", ["0"])[0]
                if not page.isdigit() or len(page) > 9:
                    raise ClientError(400, "목록 쪽 번호를 확인하세요.")
                return self._json(200, get_batch(self.store, parts[2], int(page)))
            if len(parts) == 4 and IDENTIFIER.fullmatch(parts[2]) and parts[3] == "delete-check":
                return self._json(200, check_delete(self.store, parts[2]))
        elif self.command == "DELETE" and len(parts) == 3 and IDENTIFIER.fullmatch(parts[2]):
            try:
                result = check_delete(self.store, parts[2], delete=True)
            except BatchDeleteConflict as exc:
                return self._json(409, {**exc.result, "error": str(exc)})
            return self._json(200, result)
        elif self.command == "POST":
            catalogs = {"catalog_path": self.catalog_path, "ground_station_catalog_path": self.ground_station_catalog_path}
            if path == "/api/batches/preview":
                return self._json(200, preview_batch(self.store, self._json_object(), **catalogs))
            if path == "/api/batches/gracefo-replay":
                return self._json(202, self.store.batches.create(self._json_object(), replay=True))
            if path == "/api/batches":
                return self._json(202, create_batch(self.store, self._json_object(), **catalogs))
            actions = {"pause": pause_batch, "resume": resume_batch, "retry": retry_batch, "cancel": cancel_batch}
            if len(parts) == 4 and IDENTIFIER.fullmatch(parts[2]) and parts[3] in actions:
                return self._json(200, actions[parts[3]](self.store, parts[2]))
        raise ClientError(404, "요청한 일괄 생성 주소를 찾을 수 없습니다.")

    def _training_index(self, collection_id):
        with read_collection(self.store, collection_id) as collection:
            self._csv(f"training-index-{collection_id}.csv", write_training_index, self.store, collection)

    def _csv(self, filename, write, *args):
        with TemporaryFile("w+b") as buffer:
            # 원본이 없으면 부분 CSV 대신 오류를 보낸다. 긴 목록은 디스크에 순차 기록한다.
            with TextIOWrapper(buffer, encoding="utf-8-sig", newline="") as stream:
                write(stream, *args)
                stream.flush()
                size = buffer.tell()
                buffer.seek(0)
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(size))
                self.end_headers()
                if self.command != "HEAD":
                    shutil.copyfileobj(buffer, self.wfile)

    def _experiment_request(self, path, query):
        manager = self.store.experiments
        parts = path.strip("/").split("/")
        values = parse_qs(query, keep_blank_values=True, max_num_fields=12)
        if any(len(v) != 1 for v in values.values()):
            raise ValueError("실험 조회 항목마다 값 하나를 지정하세요.")
        params = {k: v[0] for k, v in values.items()}
        read = self.command in ("GET", "HEAD")
        if len(parts) == 2:
            if read:
                return self._json(200, {"experiments": experiment_list_display(self.store, manager.list())})
            if self.command == "POST":
                payload = self._json_object()
                with self.store.registration():
                    experiment = manager.create(payload)
                return self._json(202, experiment)
        if read and path == "/api/experiments/train-noise-reference":
            from .evaluation_noise import noise_reference
            return self._json(200, noise_reference(self.store, params))
        if read and path == "/api/experiments/matrix":
            group = self.store.training.get_group(params["group_id"]) if "group_id" in params else None
            matrix = matrix_response(params, training_group=group, rule_plans=manager.rule_plans)
            from .experiment_metrics import condition_scale_description
            descriptions = {c["id"]: condition_scale_description(c) for c in matrix["conditions"]}
            return self._json(200, {**matrix, "scale_descriptions": descriptions, "worker_limits": worker_limits()})
        if read and path in ("/api/experiments/gracefo-pairs", "/api/experiments/gracefo-pairs.csv"):
            from .gracefo_pairs import compare_pairs, pair_choices, write_pairs_csv
            if path.endswith(".csv"):
                return self._csv("gracefo-test-pairs.csv", write_pairs_csv, compare_pairs(self.store, params))
            return self._json(200, compare_pairs(self.store, params) if params else pair_choices(self.store))
        if self.command == "POST" and path == "/api/experiments/preview":
            return self._json(200, manager.preview(self._json_object()))
        if len(parts) not in (3, 4) or not IDENTIFIER.fullmatch(parts[2]):
            raise ClientError(404, "요청한 실험 주소를 찾을 수 없습니다.")
        experiment_id = parts[2]
        action = parts[3] if len(parts) == 4 else None
        if self.command == "DELETE" and action is None:
            from .filter_internals import delete_internals
            with manager.lock:
                delete_internals(self.store, experiment_id)
                removed = manager.delete(experiment_id)
            return self._json(200, removed)
        if self.command == "POST" and action in ("pause", "resume", "retry"):
            return self._json(200, manager.transition(experiment_id, action))
        if not read:
            raise ClientError(405, "이 실험 요청 방식을 사용할 수 없습니다.")
        experiment = manager.get(experiment_id)
        if action is None:
            from .experiment_metrics import condition_scale_description
            conditions = [{**item, "scale_description": condition_scale_description(item)}
                          for item in experiment["conditions"]]
            return self._json(200, {**experiment, "conditions": conditions})
        if action in ("comparison", "comparison-summary", "comparison-summary.csv"):
            from .experiment_comparison import comparison_metadata, comparison_summary, write_summary_csv
            if action == "comparison":
                return self._json(200, comparison_metadata(self.store, experiment))
            summary = comparison_summary(self.store, experiment, params)
            if action.endswith(".csv"):
                return self._csv(f"comparison-{experiment_id}.csv", write_summary_csv, summary)
            return self._json(200, summary)
        if action in ("truth", "trace", "gyro", "mag", "internals", "comparison-curves"):
            dataset_id = params.get("dataset_id", "")
            window = params.get("window_id", "")
            if not dataset_id or not window.isdecimal():
                raise ValueError("저장된 데이터셋과 시간창 번호를 선택하세요.")
            if action == "comparison-curves":
                from .comparison_curves import comparison_curves
                return self._json(200, comparison_curves(self.store, experiment, dataset_id, int(window), params))
            if action == "truth":
                return self._json(200, window_truth(self.store, experiment, dataset_id, int(window)))
            if action == "internals":
                from .filter_internals import experiment_internals
                hidden = params.get("hidden", "false")
                if not params.get("condition_id") or hidden not in ("true", "false"):
                    raise ValueError("실험 조건과 은닉 상태 표시 여부를 확인하세요.")
                return self._json(200, experiment_internals(manager, experiment_id, dataset_id, int(window),
                                                            params["condition_id"], hidden=hidden == "true"))
            if action == "mag":
                condition_id = params.get("condition_id")
                if condition_id is None:
                    return self._json(200, window_mag_reference(self.store, experiment, dataset_id, int(window)))
                arrays = manager.mag_trace(experiment, dataset_id, int(window), condition_id)
                return self._json(200, mag_estimate_curves(arrays))
            if action == "gyro":
                condition_id = params.get("condition_id")
                if condition_id is None:
                    return self._json(200, window_gyro_reference(self.store, experiment, dataset_id, int(window)))
                arrays = manager.gyro_trace(experiment, dataset_id, int(window), condition_id, include_attitude=True)
                return self._json(200, gyro_estimate_curves(arrays))
            trace = manager.trace(experiment_id, dataset_id, int(window), params.get("condition_id", ""))
            return self._json(200, attitude_curves(trace))
        if action in ("results", "scenarios.csv", "windows.csv"):
            reference = params.get("reference_id", experiment["reference_id"])
            if reference not in {c["id"] for c in experiment["conditions"]}:
                raise ValueError("선택한 실험에 포함된 기준 조건을 지정하세요.")
            rows = manager.rows(experiment_id)
            if action == "windows.csv":
                return self._csv(f"windows-{experiment_id}.csv", write_experiment_csv, experiment, rows, "windows", reference)
            if "ci_unavailable_reason" in experiment:
                ci_reason = experiment["ci_unavailable_reason"]
            else:
                ci_reason = ci_group_reason(get_collection(self.store, experiment["collection_id"]), experiment["split"])
            report = summarize(rows, experiment["conditions"], reference, ci_unavailable_reason=ci_reason)
            if action == "scenarios.csv":
                return self._csv(f"scenarios-{experiment_id}.csv", write_experiment_csv, experiment,
                                 report["scenarios"], "scenarios", reference)
            # Per-window hashes/configuration are retained in the export. The report
            # only needs identifiers, stratification values, diagnostics and scores.
            plot_fields = ("dataset_id", "dataset_label", "window_id", "condition_id", "scenario_id",
                           "group_id", "sensor_seed", "start_s", "end_s", "gyro_profile", "mag_profile",
                           "window_s", "spacecraft", "attitude_model", "status", "error", "metrics")
            visible = [{key: row.get(key) for key in plot_fields} for row in rows]
            return self._json(200, {**report, "rows": visible})
        raise ClientError(404, "요청한 실험 결과를 찾을 수 없습니다.")

    def _stage9_request(self, path, query):
        manager = self.store.training
        read = self.command in ("GET", "HEAD")
        if path.startswith("/api/stage9/runs/") and path.endswith("/test-evaluation"):
            from .heldout_evaluation import evaluate_run, latest
            identifier = path[len("/api/stage9/runs/"):-len("/test-evaluation")]
            if read:
                return self._json(200, latest(manager, identifier))
            if self.command == "POST":
                body = self._json_object()
                if set(body) != {"checkpoint_sha256"} or not isinstance(body["checkpoint_sha256"], str):
                    raise ValueError("TEST 평가에 사용할 선택 체크포인트의 SHA-256을 지정하세요.")
                return self._json(200, evaluate_run(manager, identifier, body["checkpoint_sha256"]))
        if read and path.startswith("/api/stage9/test-evaluations/"):
            from .heldout_evaluation import saved_result
            return self._json(200, saved_result(self.store, path.removeprefix("/api/stage9/test-evaluations/")))
        if path == "/api/stage9/test-evaluations":
            from .heldout_evaluation import evaluate, preview
            if read:
                params = parse_qs(query, keep_blank_values=True, max_num_fields=2)
                if set(params) == {"dataset_id"} and len(params["dataset_id"]) == 1:
                    return self._json(200, preview(manager, params["dataset_id"][0]))
                if set(params) == {"source_kind", "source_id"} and all(len(v) == 1 for v in params.values()):
                    return self._json(200, preview(manager, params["source_id"][0], params["source_kind"][0]))
                raise ValueError("TEST 평가에 쓸 묶음을 선택하세요.")
            if self.command == "POST":
                return self._json(200, evaluate(manager, self._json_object()))
        if read and path.startswith("/api/stage9/runs/") and path.endswith("/evaluation-window"):
            from .model_evaluation import evaluation_window
            identifier = path[len("/api/stage9/runs/"):-len("/evaluation-window")]
            params = parse_qs(query, keep_blank_values=True, max_num_fields=1)
            index = params.get("index", ["0"])[0]
            if params.keys() - {"index"} or not index.isdecimal():
                raise ValueError("VALID 평가 결과의 창을 선택하세요.")
            return self._json(200, evaluation_window(manager, identifier, int(index)))
        if read and path.startswith("/api/stage9/runs/") and path.endswith("/gyro-correction"):
            from .gyro_correction import run_view, window_series
            identifier = path[len("/api/stage9/runs/"):-len("/gyro-correction")]
            params = parse_qs(query, keep_blank_values=True, max_num_fields=1)
            if not params:
                return self._json(200, run_view(manager, identifier))
            index = params.get("window", [""])[0]
            if params.keys() - {"window"} or not index.isdecimal():
                raise ValueError("TEST 평가 결과의 창을 선택하세요.")
            return self._json(200, window_series(manager, identifier, int(index)))
        if read and path.startswith("/api/stage9/runs/") and path.endswith("/curve"):
            from .training_curves import MAX_POINTS, run_curve
            identifier = path[len("/api/stage9/runs/"):-len("/curve")]
            params = parse_qs(query, keep_blank_values=True, max_num_fields=1)
            points = params.get("max_points", [str(MAX_POINTS)])[0]
            if params.keys() - {"max_points"} or not points.isdecimal():
                raise ValueError("곡선의 최대 표본 수를 정수로 지정하세요.")
            return self._json(200, run_curve(self.store, identifier, max_points=int(points)))
        if read and path == "/api/stage9/options":
            defaults = {key: None if key == "start" else FIELDS[key][0]
                        for key in WEB_FIELDS if key not in ("gyro_dt_input", "initial_state", "gyro_cnn_scale_deg_s", "attitude_scale_deg")}
            return self._json(200, {"defaults": defaults})
        if read and path == "/api/stage9":
            from .training_curves import imported_curve_runs
            return self._json(200, {"sources": training_sources(self.store), "jobs": manager.list(),
                                    "imported_runs": imported_curve_runs(self.store),
                                    "cpu_count": worker_limits()["max_workers"]})
        if read and path == "/api/stage9/sources":
            return self._json(200, {"sources": training_sources(self.store), "cpu_count": worker_limits()["max_workers"]})
        if read and path == "/api/stage9/source":
            params = parse_qs(query, keep_blank_values=True, max_num_fields=3)
            include = params.pop("include_pretrained", ["true"])
            if include not in (["true"], ["false"]):
                raise ValueError("include_pretrained에는 true 또는 false를 지정하세요.")
            if set(params) != {"kind", "id"} or any(len(v) != 1 for v in params.values()):
                raise ValueError("학습할 데이터셋 또는 묶음 버전을 선택하세요.")
            with training_source(self.store, params["kind"][0], params["id"][0], gate_metadata=True, describe=True) as (source, _, _):
                if include == ["false"]:
                    return self._json(200, source)
                candidates = filter_options()["stage9_runs"]
                reusable = [r for r in candidates if r["kind"] == "sensor" and r["profile"] in source["profiles"]
                            and ((source["kind"] == "dataset" and r.get("manifest_sha256") == source["manifest_sha256"]
                                  and r.get("split_sha256") == source["split_sha256"])
                                 or (r.get("training_source") or {}).get("fingerprint") == source["fingerprint"])]
                return self._json(200, dict(source, pretrained=reusable))
        if self.command == "POST" and path == "/api/stage9/evaluations":
            request = self._json_object()
            if set(request) - {"run_id", "threads", "force"} or not {"run_id", "threads"} <= request.keys():
                raise ValueError("평가할 실행과 CPU 스레드 수를 지정하세요.")
            return self._json(202, manager.submit_evaluation(**request))
        if self.command == "POST" and path == "/api/stage9/jobs":
            return self._json(202, submit_training(self.store, self._json_object()))
        if path == "/api/stage9/groups/expand" and self.command == "POST":
            runtime = self.cluster.runtime if self.cluster is not None else None
            return self._json(200, preview_group_payload(self.store, self._json_object(), cluster=runtime))
        if path == "/api/stage9/groups":
            if read:
                return self._json(200, {"groups": manager.list_groups(), "methods": GROUP_METHODS})
            if self.command == "POST":
                return self._json(202, create_training_group(self.store, self._json_object()))
        parts = path.strip("/").split("/")
        if len(parts) in (4, 5) and parts[:3] == ["api", "stage9", "groups"] and IDENTIFIER.fullmatch(parts[3]):
            if read and len(parts) == 4:
                return self._json(200, manager.get_group(parts[3]))
            if self.command == "POST" and parts[4:] == ["cancel"]:
                return self._json(200, manager.cancel_group(parts[3]))
        if len(parts) in (4, 5) and parts[:3] == ["api", "stage9", "jobs"] and IDENTIFIER.fullmatch(parts[3]):
            if read and len(parts) == 4:
                return self._json(200, manager.get(parts[3]))
            if self.command == "POST" and parts[4:] == ["cancel"]:
                return self._json(200, manager.cancel(parts[3]))
        raise ClientError(404, "학습 작업을 찾을 수 없습니다.")

    def _collection_request(self, path):
        if self.command in ("GET", "HEAD"):
            if path == "/api/collections":
                return self._json(200, {"collections": list_collections(self.store)})
            if path == "/api/collections/sources":
                return self._json(200, {"sources": list_sources(self.store)})
            collection_id = path.removeprefix("/api/collections/")
            if collection_id.endswith("/training-index.csv"):
                return self._training_index(collection_id.removesuffix("/training-index.csv"))
            if IDENTIFIER.fullmatch(collection_id):
                return self._json(200, collection_display(self.store, get_collection(self.store, collection_id)))
        elif self.command == "POST":
            if path == "/api/collections/preview":
                return self._json(200, preview_collection(self.store, self._json_object(), display=True))
            if path == "/api/collections":
                return self._json(201, create_collection(self.store, self._json_object(), display=True))
        raise ClientError(404, "요청한 데이터셋 관리 주소를 찾을 수 없습니다.")

    def _filter_request(self, path, query):
        read_only = self.command in ("GET", "HEAD")
        if read_only and path == "/api/filter/datasets":
            self._json(200, {"datasets": list_datasets(self.store), "options": filter_options()})
            return
        detail = read_only and path.startswith("/api/filter/datasets/")
        if read_only:
            values = parse_qs(query, keep_blank_values=True, max_num_fields=24)
            if any(len(items) != 1 for items in values.values()):
                raise ClientError(400, "조회할 설정값을 각 항목에 하나씩 지정하세요.")
            params = {key: items[0] for key, items in values.items()}
        metrics_only = False
        if detail:
            dataset_id = path.removeprefix("/api/filter/datasets/")
        elif read_only and path == "/api/filter/settings":
            if "initial_state" in params:
                try:
                    params["initial_state"] = json.loads(params["initial_state"])
                except ValueError:
                    raise ClientError(400, "초기 상태의 네 수치 항목을 확인하세요.") from None
            if "window" in params:
                if not params["window"].isdecimal():
                    raise ClientError(400, "저장된 창 번호를 선택하세요.")
                params["window"] = int(params["window"])
            dataset_id = params.get("dataset")
        elif self.command == "POST" and path in ("/api/filter/run", "/api/filter/internals"):
            params = self._json_object()
            if path == "/api/filter/internals":
                hidden = params.pop("hidden", False)
                if type(hidden) is not bool:
                    raise ClientError(400, "hidden에는 true 또는 false를 지정하세요.")
            else:
                metrics_only = params.pop("metrics_only", False)
                if type(metrics_only) is not bool:
                    raise ClientError(400, "metrics_only에는 true 또는 false를 지정하세요.")
            if type(params.get("window")) is not int:
                raise ClientError(400, "저장된 창 번호를 선택하세요.")
            dataset_id = params.get("dataset")
        else:
            raise ClientError(404, "요청한 필터 주소를 찾을 수 없습니다.")

        if not isinstance(dataset_id, str):
            raise ClientError(400, "데이터셋을 선택하세요.")
        collection = None
        if "collection_id" in params or "split" in params:
            collection_id = params.pop("collection_id", None)
            split = params.pop("split", None)
            if not isinstance(collection_id, str) or not IDENTIFIER.fullmatch(collection_id):
                raise ClientError(400, "저장한 데이터셋 묶음 버전을 선택하세요.")
            if split not in ("TRAIN", "VALID", "TEST"):
                raise ClientError(400, "묶음에서 TRAIN, VALID, TEST 중 하나를 선택하세요.")
            if not detail and type(params.get("window")) is not int:
                raise ClientError(400, "선택한 분할에 속한 창 번호를 지정하세요.")
            collection = get_collection(self.store, collection_id)
        try:
            with open_dataset(self.store, dataset_id) as (root, manifest, info):
                if collection is not None:
                    member = verify_member(collection, dataset_id, manifest, root,
                                           window_id=params.get("window"), split=split)
                if detail:
                    result = dataset_details(info, manifest, root)
                    if "gracefo" in result:
                        from .heldout_evaluation import opened_history
                        result["gracefo"]["test_openings"] = opened_history(self.store, root)
                    if collection is not None:
                        result["windows"] = [
                            {**window, "split": split, "label":
                             f"{window['id']:04d} · {window['start_s']:,}–{window['end_s']:,}초 · {split}"}
                            for window in member["windows"]
                        ]
                else:
                    config = parse_filter_config(params, manifest["window_s"], manifest=manifest)
                    if collection is not None and not read_only:
                        verify_window_inputs(root, manifest, params["window"], config.gyro.profile, config.mag.profile)
                    folder, manifest = prepare_window(root, manifest, config.gyro.profile, params.get("window"),
                                                      mag_profile=config.mag.profile)
                    if read_only:
                        result = filter_settings(manifest, config=config)
                        if "profile" in params and not config.calibrated and not result["available"]:
                            raise ValueError(result["unavailable_reason"])
                    elif path == "/api/filter/internals":
                        from .filter_internals import workbench_internals
                        result = workbench_internals(folder, manifest, config, hidden=hidden, store=self.store)
                    else:
                        result = analyze_window(folder, manifest, config=config, metrics_only=metrics_only)
                        if not metrics_only:
                            from .disturbance_views import window_overlays
                            row = next(r for r in manifest["records"] if r["id"] == params["window"])
                            profiles = {"gyro": config.gyro.profile, "mag": config.mag.profile}
                            result["overlays"] = window_overlays(self.store, dataset_id, manifest, row, profiles, root=root)
                if collection is not None:
                    result.update(collection_id=collection_id, split=split)
        except FileNotFoundError:
            raise ClientError(404, "선택한 센서 데이터셋 또는 저장 파일을 찾을 수 없습니다.") from None
        except MeasuredTestLocked:
            raise
        except PermissionError:
            raise ClientError(403, "워크벤치가 선택한 센서 데이터 파일을 읽을 권한이 없습니다.") from None
        self._json(200, result)

    def _job_file(self, job_id, job, kind, query):
        if kind == "settings":
            settings = saved_settings(self.store.jobs / job_id)
            if settings["configuration"] is None and settings["request"] is None:
                raise ClientError(404, "이 실행에 저장된 생성 설정이 없습니다.")
            self._json(200, settings)
        elif kind in ("disturbances.json", "disturbances.csv", "disturbances.zip", "disturbance-window"):
            if job["status"] != "done":
                raise ClientError(409, "생성이 끝난 후 센서 교란을 조회할 수 있습니다.")
            from .disturbance_views import result_response
            result_response(self, self.store.jobs / job_id / "data" / "stage3", kind, query)
        elif kind == "attitude-preview":
            if job["status"] != "done":
                raise ClientError(409, "자세 생성이 끝난 후 구간을 조회할 수 있습니다.")
            params = parse_qs(query, keep_blank_values=True, max_num_fields=2)
            if set(params) != {"start_s", "end_s"} or any(len(values) != 1 for values in params.values()):
                raise ClientError(400, "조회할 구간의 시작 초와 종료 초를 지정하세요.")
            start, end = float(params["start_s"][0]), float(params["end_s"][0])
            if not 0 <= start < end <= job["duration_s"]:
                raise ClientError(400, "시나리오 기간 안에서 시작 초보다 큰 종료 초를 지정하세요.")
            try:
                preview = saved_attitude_preview(self.store.jobs / job_id, start, end)
            except FileNotFoundError:
                raise ClientError(404, "이 실행의 자세 파일을 찾을 수 없습니다.") from None
            self._json(200, preview)
        elif kind == "download":
            if job["status"] != "done":
                raise ClientError(409, "생성이 끝난 후 결과를 받을 수 있습니다.")
            self._file(self.store.jobs / job_id / "results.zip", download_name=f"stage2-{job_id[:12]}.zip")
        else:
            raise ClientError(404, "요청한 주소를 찾을 수 없습니다.")

    def do_GET(self):
        self.body_consumed = False
        try:
            with self._submitting():
                self._route()
        except ClientError as exc:
            self._json(exc.status, {"error": str(exc)})
        except MeasuredTestLocked as exc:
            self._json(403, {"error": str(exc)})
        except CollectionConflictError as exc:
            self._json(409, {"error": str(exc)})
        except ResourceUnavailable as exc:
            self._json(503, {"error": str(exc)})
        except FileNotFoundError as exc:
            self._json(404, {"error": str(exc)})
        except (ValueError, TypeError, OverflowError, IndexError, KeyError) as exc:
            self._json(400, {"error": str(exc)})
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            pass
        except Exception:
            self.server.handle_error(self.request, self.client_address)
            self._json(500, {"error": "서버에서 요청을 처리하지 못했습니다. 서버 로그를 확인하세요."})
        finally:
            self._discard_body()

    do_POST = do_HEAD = do_DELETE = do_GET


class _AppServer(ThreadingHTTPServer):
    # Chromium opens several connections while loading the page's scripts and styles.
    request_queue_size = SOMAXCONN
    # On Windows SO_REUSEADDR lets a second program bind the same port and receive its connections.
    allow_reuse_address = os.name != "nt"

    def __init__(self, *args, **kwargs):
        self.restarting = False
        self.storage_lock = RLock()
        self.filter_requests = 0
        self.submissions = Counter()
        super().__init__(*args, **kwargs)


def main():
    parser = argparse.ArgumentParser(description="BEE-1012 시나리오 데이터 생성 웹앱")
    parser.add_argument("--port", type=int, default=8012)
    parser.add_argument("--data-dir", type=Path, default=RUNTIME_DIR)
    parser.add_argument("--preflight", action="store_true", help="사전 검사 서버의 로컬 상태 응답을 확인하고 종료")
    args = parser.parse_args()
    if args.preflight:
        from .cluster.preflight import serve
        return serve(args.data_dir)
    try:
        settings = read_cluster_settings(args.data_dir)
        if settings.enabled:
            from .cluster.resources import ResourceLedger
            resources = ResourceLedger.from_environment()
    except ValueError as exc:
        parser.error(str(exc))
    from .storage import StorageSettings, StorageStartupError
    server = _AppServer(("127.0.0.1", args.port), Handler, bind_and_activate=False)
    try:
        with server, ExitStack() as cleanup:
            server.server_bind()
            server.server_activate()
            try:
                cleanup.enter_context(own_storage(args.data_dir))
                storage = StorageSettings(args.data_dir.resolve())
                cleanup.callback(storage.close)
                layout = storage.start()
            except StorageStartupError as exc:
                print(exc, file=sys.stderr)
                return 1
            except OSError as exc:
                print(f"저장 위치를 준비할 수 없습니다: {exc.filename or args.data_dir}", file=sys.stderr)
                return 1
            set_layout(layout)
            try:
                # Catalogs seeded by an earlier release do not list spacecraft added later.
                add_released_spacecraft()
            except (OSError, ValueError) as exc:
                print(f"새 버전의 위성 물성을 위성 목록에 더하지 못했습니다: {exc}", file=sys.stderr)
            if settings.enabled and any((layout.generation, layout.training, layout.analysis)):
                settings = read_cluster_settings(args.data_dir)
            startup = cluster = None
            if settings.enabled:
                from .cluster.ownership import Startup
                startup = Startup()
                startup.mark("storage_lock")
                startup.check_storage(args.data_dir, keys_available=settings.key_dir is not None)
                store = RunStore(args.data_dir, start=False, resources=resources, layout=layout)
                store.startup = startup
                startup.mark("run_store")
            else:
                store = RunStore(args.data_dir, layout=layout)
            cleanup.callback(store.close)
            updates = ReleaseUpdates(os.environ.get("ORBIT_STUDIO_INSTALL_ROOT"))
            if settings.enabled:
                from .cluster.web import LocalCluster
                cluster = LocalCluster(settings, store, server.server_port)
                cleanup.callback(cluster.close)
                cleanup.callback(startup.close)
                startup.start(store, cluster.runtime)
            tle_sync = DailyTleSync()
            cleanup.callback(tle_sync.close)
            server.RequestHandlerClass = partial(Handler, store=store, updates=updates, cluster=cluster,
                                                 tle_sync=tle_sync, storage=storage)
            print(f"Orbit Studio: http://127.0.0.1:{server.server_port}/", flush=True)
            tle_sync.start()
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
    except Exception:
        if not server.restarting:
            raise
        print("다시 시작을 준비하며 일부 자원을 정리하지 못했습니다.", flush=True)
    return 75 if server.restarting else 0


if __name__ == "__main__":
    raise SystemExit(main())
