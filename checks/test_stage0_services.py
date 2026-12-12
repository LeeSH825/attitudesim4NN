r"""0단계 HTTP 제출 계약과 이전 로컬 ID의 읽기·복구 회귀 시험.

작업 트리 루트에서 실행하는 PowerShell 예시

    $env:TEMP = Join-Path $PWD '.tmp\fast-temp'
    $env:TMP = $env:TEMP
    $env:TMPDIR = $env:TEMP
    New-Item -ItemType Directory -Force $env:TEMP | Out-Null
    $env:ORBIT_STUDIO_STATE_DIR = Join-Path $PWD ('.tmp\fast-' + [guid]::NewGuid().ToString('N'))
    # 별도 worktree에서 실행할 때는 원래 저장소의 가상환경 절대 경로를 쓴다.
    $py = (Resolve-Path '.\.venv\Scripts\python.exe').Path
    & $py -B -m unittest checks.test_stage0_services checks.test_stage0_cluster
"""

from functools import partial
from hashlib import sha256
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from stage2_web.experiment_limits import worker_limits


FIXTURES = Path(__file__).resolve().parent / "fixtures"
DONE, FAILED, INTERRUPTED, TRAINING, GROUP = (c * 32 for c in "12345")
JOB_URL = "/api/jobs"
TRAIN_URL = "/api/stage9/jobs"
GROUP_URL = "/api/stage9/groups"
LEGACY_URLS = (
    JOB_URL, *(f"{JOB_URL}/{job}" for job in (DONE, FAILED, INTERRUPTED)),
    f"{JOB_URL}/{DONE}/settings", f"{JOB_URL}/{DONE}/download", f"{JOB_URL}/{FAILED}/download",
    "/api/stage9", f"{TRAIN_URL}/{TRAINING}", GROUP_URL, f"{GROUP_URL}/{GROUP}",
)


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")


class ServiceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from checks.stage0_runtime import check_runtime_paths, safe_state

        # Catalogs can be initialized on import. Validate the imported state before opening a store.
        cls.state = safe_state(os.environ.get("ORBIT_STUDIO_STATE_DIR"))
        check_runtime_paths(cls.state)

    def setUp(self):
        from stage2_web.runs import RunStore
        from stage2_web.server import Handler

        self.state.mkdir(exist_ok=True, parents=True)
        temp = TemporaryDirectory(dir=self.state)
        self.addCleanup(temp.cleanup)
        runtime = Path(temp.name) / "runtime"
        shutil.copytree(FIXTURES / "stage0_legacy_state" / "runtime", runtime)
        # Do not start either native worker. Real managers still validate, persist, and queue every submission.
        self.enterContext(patch.object(RunStore, "_consume", return_value=None))
        self.enterContext(patch("stage2_web.stage9_jobs.ThreadPoolExecutor.submit"))
        self.store = RunStore(runtime)
        self.addCleanup(self.store.close)
        server = self.enterContext(ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, store=self.store)))
        self.port = server.server_port
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)

    def send(self, method, path, body=b"", headers=None):
        connection = HTTPConnection("127.0.0.1", self.port, timeout=5)
        headers = headers or {}
        try:
            # putrequest lets a test omit Content-Length (request() would add one).
            connection.putrequest(method, path, skip_host="Host" in headers)
            for key, value in headers.items():
                connection.putheader(key, value)
            connection.endheaders(body)
            response = connection.getresponse()
            return response.status, response.read()
        finally:
            connection.close()

    def post(self, path, payload, **headers):
        body = json_bytes(payload)
        status, response = self.send("POST", path, body,
                                     {"Content-Type": "application/json", "Content-Length": str(len(body)), **headers})
        return status, json.loads(response)

    def test_previous_records(self):
        # Complete response bodies captured from 625a6e6. The ZIP is compared as bytes via SHA-256.
        expected = json.loads((FIXTURES / "stage0_legacy_http.json").read_bytes())
        self.assertEqual(set(expected), set(LEGACY_URLS))
        for url in LEGACY_URLS:
            with self.subTest(url=url):
                status, body = self.send("GET", url)
                snapshot = expected[url]
                self.assertEqual(status, snapshot["status"])
                if "zip_sha256" in snapshot:
                    self.assertEqual(sha256(body).hexdigest(), snapshot["zip_sha256"])
                else:
                    response = snapshot["json"]
                    if url == "/api/stage9":
                        # This store predates imported training-curve assets.
                        response = {**response, "imported_runs": [], "cpu_count": worker_limits()["max_workers"]}
                    self.assertEqual(body, json_bytes(response))
        recovered = json.loads((self.store.jobs / INTERRUPTED / "job.json").read_bytes())
        self.assertTrue(recovered["interrupted"])
        self.assertEqual((recovered["status"], recovered["stage"]), ("failed", "failed"))

    def test_generation(self):
        from stage2_web.configuration import build_config
        from stage2_web.runs import _json_value

        settings = {"truth": {"gyro_rate_hz": 10, "mag_rate_hz": 1}, "orbit_source": "elements", "duration_s": 4}
        document = {"name": "  시험 생성  ", "upload_id": None, **settings}
        status, record = self.post(JOB_URL, document)
        self.assertEqual(status, 202)
        self.assertRegex(record["id"], r"^[0-9a-f]{32}$")
        self.assertEqual(record["name"], "시험 생성")
        self.assertEqual((record["status"], record["stage"], record["progress"]), ("queued", "queued", 0))
        config = build_config(settings)
        self.assertEqual((record["duration_s"], record["orbit_source"], record["attitude_model"]),
                         (4, "elements", config["attitude"]["model"]))
        root = self.store.jobs / record["id"]
        self.assertEqual(json.loads((root / "job.json").read_bytes()), record)
        self.assertEqual(json.loads((root / "request.json").read_bytes()), document)
        self.assertEqual(json.loads((root / "configuration.json").read_bytes()),
                         json.loads(json.dumps(config, default=_json_value)))

    def test_external_upload(self):
        import numpy as np

        upload = "a" * 32
        self.store.uploads.mkdir(exist_ok=True)
        states = np.tile([7_000_000., 0., 0., 0., 7_500., 0.], (5, 1))
        np.save(self.store.uploads / (upload + ".npy"), states)
        document = {"truth": {"gyro_rate_hz": 10, "mag_rate_hz": 1}, "name": "CSV", "orbit_source": "external", "upload_id": upload}
        status, record = self.post(JOB_URL, document)
        self.assertEqual(status, 202)
        self.assertEqual((record["duration_s"], record["orbit_source"]), (4, "external"))
        root = self.store.jobs / record["id"]
        self.assertEqual(json.loads((root / "request.json").read_bytes()), document)
        self.assertEqual(self.post(JOB_URL, {**document, "duration_s": 5}),
                         (400, {"error": "선택한 CSV의 시간 범위에 맞춰 실행 시간을 4초로 설정하세요."}))

    def test_http_validation(self):
        cases = [
            ("415", b"{}", {"Content-Type": "text/plain"}, 415, "설정은 JSON으로 전송하세요."),
            ("broken", b"{", {"Content-Length": "1"}, 400, "UTF-8 JSON 형식으로 설정을 입력하세요."),
            ("array", b"[]", {"Content-Length": "2"}, 400, "설정은 JSON 객체여야 합니다."),
            ("length", b"", {}, 411, "전송할 데이터 크기가 필요합니다."),
            ("large", b"", {"Content-Length": str(1024**2 + 1)}, 413, "파일 또는 요청 크기는 1 MiB까지 허용됩니다."),
            ("origin", b"", {"Origin": "https://example.invalid"}, 403, "같은 로컬 페이지에서 요청하세요."),
            ("host", b"", {"Host": "example.invalid"}, 403, "로컬 서버 주소로 접속하세요."),
        ]
        for name, body, headers, code, message in cases:
            with self.subTest(name=name):
                response = self.send("POST", JOB_URL, body, {"Content-Type": "application/json", **headers})
                self.assertEqual(response, (code, json_bytes({"error": message})))
        for document, message in [
            ({"name": "a" * 129}, "실행 이름은 128자 이내의 문자열이어야 합니다."),
            ({"orbit_source": "elements", "upload_id": "a" * 32}, "궤도 CSV를 사용하려면 외부 궤도 모드를 선택하세요."),
            ({"orbit_source": "external"}, "외부 궤도 CSV를 먼저 선택하세요."),
        ]:
            with self.subTest(message=message):
                self.assertEqual(self.post(JOB_URL, document), (400, {"error": message}))

    def ready_training_input(self):
        root = self.store.jobs / DONE / "data" / "stage3"
        root.mkdir(parents=True)
        profile = "MTI2_COMMON_SPEC"
        splits = {"train": list(range(5)), "guard": [5], "valid": [6, 7], "test": [8],
                  "validation_selection_ids": [6, 7], "window_policy": "beacon"}
        records = [{"id": i, "split": split, "start_s": i * 80, "end_s": (i + 1) * 80}
                   for split, ids in [("TRAIN", splits["train"]), ("GUARD", [5]), ("VAL", [6, 7]), ("TEST", [8])] for i in ids]
        (root / "split_lock.json").write_bytes(json_bytes(splits))
        manifest = {"schema": "bee-profile-data-v1", "status": "READY", "window_s": 80,
                    "records": records, "profile_sigmas": {profile: {}},
                    "split_sha256": sha256((root / "split_lock.json").read_bytes()).hexdigest()}
        (root / "manifest.json").write_bytes(json_bytes(manifest))
        return dict(name="학습", start="raw60", source_kind="dataset", source_id=DONE, profile=profile, batch=1,
                    threads=1, cache_mib=16, passes=1, rounds=1, validate_every=1)

    def test_training_requests(self):
        payload = self.ready_training_input()
        for url in (TRAIN_URL, GROUP_URL):
            with self.subTest(url=url):
                self.assertEqual(self.post(url, {**payload, "source_id": "a" * 32}), (404, {"error": ""}))
        status, job = self.post(TRAIN_URL, {**payload, "mode": "raw", "features": False})
        self.assertEqual(status, 202)
        self.assertEqual(job["status"], "queued")
        self.assertEqual((job["source"]["train_windows"], job["source"]["validation_windows"]), (5, 2))
        root = self.store.jobs / DONE / "data" / "stage3"
        self.assertEqual(job["source"]["manifest_sha256"], sha256((root / "manifest.json").read_bytes()).hexdigest())
        group_body = {**payload, "methods": ["c4", "c5"], "pretrain_updates": 1, "request_id": "e" * 32}
        self.assertEqual(self.post(GROUP_URL, {**group_body, "methods": ["c4", "other"]}),
                         (400, {"error": "비교 학습할 기법을 하나 이상 중복 없이 선택하세요."}))
        status, group = self.post(GROUP_URL, group_body)
        self.assertEqual(status, 202)
        self.assertEqual([job["method"] for job in group["jobs"]], ["c2", "c4", "c5"])
        self.assertEqual(self.post(GROUP_URL, group_body), (202, group))
        self.assertEqual(self.post(GROUP_URL, {**group_body, "methods": ["c3"]}),
                         (409, {"error": "이미 저장한 학습 요청 ID의 기법, 설정 또는 입력이 다릅니다."}))


    def test_direct_service_contracts(self):
        from srcs.configs.ground_stations import GROUND_STATION_CATALOG_PATH
        from srcs.configs.spacecraft import SPACECRAFT_CATALOG_PATH
        from stage2_web.collections import CollectionConflictError
        from stage2_web.submissions import create_training_group, submit_generation, submit_training

        def generation(document):
            return submit_generation(self.store, document, SPACECRAFT_CATALOG_PATH, GROUND_STATION_CATALOG_PATH)

        def stable(record):
            record = record.copy()
            key = record.pop("id")
            self.assertRegex(key, r"^[0-9a-f]{32}$")
            self.assertTrue(record.pop("created_at"))
            if "run_id" in record:
                self.assertEqual(record.pop("run_id"), "web_stage9/" + key)
            return record

        payload = {"truth": {"gyro_rate_hz": 10, "mag_rate_hz": 1}, "name": "  비교  ", "upload_id": None, "orbit_source": "elements", "duration_s": 4}
        original = payload.copy()
        direct = generation(payload)
        self.assertEqual(payload, original)
        status, http = self.post(JOB_URL, original)
        self.assertEqual(status, 202)
        self.assertEqual(stable(direct), stable(http))
        for file in ("request.json", "configuration.json"):
            self.assertEqual((self.store.jobs / direct["id"] / file).read_bytes(),
                             (self.store.jobs / http["id"] / file).read_bytes())

        inputs = self.ready_training_input()
        single = {**inputs, "mode": "raw", "features": False}
        status, http = self.post(TRAIN_URL, single)
        self.assertEqual(status, 202)
        self.assertEqual(stable(submit_training(self.store, single)), stable(http))
        group = {**inputs, "methods": ["c4", "c5"], "pretrain_updates": 1, "request_id": "e" * 32}
        direct = create_training_group(self.store, group)
        self.assertEqual(self.post(GROUP_URL, group), (202, direct))
        cases = [
            (generation, JOB_URL, {"name": "a" * 129}, ValueError, 400),
            (generation, JOB_URL, {"orbit_source": "external"}, ValueError, 400),
            (partial(submit_training, self.store), TRAIN_URL, {**single, "source_id": "f" * 32}, FileNotFoundError, 404),
            (partial(create_training_group, self.store), GROUP_URL, {**group, "methods": []}, ValueError, 400),
            (partial(create_training_group, self.store), GROUP_URL, {**group, "methods": ["c3"]},
             CollectionConflictError, 409),
        ]
        for submit, route, document, error, code in cases:
            with self.subTest(route=route, error=error.__name__):
                with self.assertRaises(error) as raised:
                    submit(document)
                self.assertIs(type(raised.exception), error)
                self.assertEqual(self.post(route, document), (code, {"error": str(raised.exception)}))


if __name__ == "__main__":
    unittest.main()

