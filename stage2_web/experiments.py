"""고정한 센서 데이터에서 필터 조합을 평가하고 창별 결과와 시계열을 저장한다."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from io import BytesIO
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import sqlite3
from threading import Event, Lock, RLock, Thread
from uuid import uuid4

import numpy as np

from srcs.datasets.collection_split import fingerprint
from srcs.configs.paths import RUNTIME_DIR, layout_for, set_layout, storage_layout
from srcs.datasets.metadata import sha256_file
from srcs.datasets.windows import profile_filename

from .collections import CollectionConflictError, get_collection, verify_member
from .experiment_test import experiment_inputs, preview_clock
from .evaluation_noise import resolve_noise
from .experiment_limits import parse_worker_count, worker_limits
from .experiment_metrics import ci_group_reason, describe_recorded_condition
from .experiment_rule import RuleGatePlans, rule_eligible
from .experiment_worker import EvaluationProcess, WorkerExited
from .filter_analysis import _checkpoint_path, filter_settings
from .filter_data import open_dataset, recorded_start_metadata, require_recorded_start
from .filter_options import DEFAULT_GYRO_SIGMA_RAD_S, DEFAULT_MAG_SIGMA_UT, parse_filter_config
from .runs import IDENTIFIER, PROJECT, own_storage, read_json
from .stage9_checkpoints import get_stage9_run


_SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY, spec TEXT NOT NULL, status TEXT NOT NULL, error TEXT,
    completed INTEGER NOT NULL DEFAULT 0, failed INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS evaluations (
    cache_key TEXT PRIMARY KEY, metrics TEXT NOT NULL, trace BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS results (
    experiment TEXT NOT NULL, dataset TEXT NOT NULL, window INTEGER NOT NULL, condition TEXT NOT NULL,
    row_json TEXT NOT NULL, cache_key TEXT,
    PRIMARY KEY (experiment, dataset, window, condition)
);
"""


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


_ATTITUDE_FIELDS = ("time_s", "q_est_wxyz", "q_true_wxyz", "attitude_error_deg")
_GYRO_FIELDS = ("gyro_time_s", "rate_est_rad_s", "bias_time_s", "bias_est_rad_s")
_MAG_FIELDS = ("mag_used_uT", "correction_time_s", "mag_correction_uT")


def _sampled_generation(manifest):
    # 시각을 명시한 창은 같은 공칭 주기라도 관측 간격에 따라 배율이 달라질 수 있다.
    return (manifest.get("schema") == "bee-profile-data-v1"
            and ("gyro_nominal_hz" in manifest or "mag_rate_hz" in manifest))


def _implementation_hash(*, previous_grid=False, non_gracefo=False, variable_sampling=False):
    from .experiment_identity import evaluation_digest
    files = [Path(__file__), Path(__file__).with_name("filter_analysis.py"),
             Path(__file__).with_name("experiment_metrics.py"), Path(__file__).with_name("filter_options.py"),
             Path(__file__).with_name("stage9_checkpoints.py"), Path(__file__).with_name("experiment_worker.py"),
             PROJECT / "srcs/attitude/quaternion.py", PROJECT / "srcs/datasets/windows.py",
             Path(__file__).with_name("experiment_rule.py"), PROJECT / "srcs/training/rule_gate.py",
             PROJECT / "srcs/training/gain.py", PROJECT / "srcs/training/sensors.py", PROJECT / "srcs/training/data.py",
             PROJECT / "srcs/training/options.py"]
    for directory in ("filters", "sensors"):
        files.extend(sorted((PROJECT / "srcs" / directory).glob("*.py")))
    versions = {}
    for package in ("numpy", "scipy", "torch"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    sources = {}
    for path in files:
        digest = sha256_file(path)
        if not variable_sampling:
            digest = evaluation_digest(path, digest, previous_grid=previous_grid, non_gracefo=non_gracefo or previous_grid)
        if digest is not None:
            sources[path.relative_to(PROJECT).as_posix()] = digest
    return fingerprint([versions, sources])


@lru_cache(maxsize=256)
def _weight_digest(path, mtime, ctime, size):
    return sha256_file(path)


def _weights(config, *, final=False):
    if config.stage9_run:
        run = get_stage9_run(config.stage9_run, config.stage9_sha256)
        if final:
            from .heldout_evaluation import require_final_checkpoint
            require_final_checkpoint(run)
        return {f"stage9/{run.id}/{run.filename}": run.checkpoint_sha256}
    selections = {(s.profile, s.weights_set, s.model) for s in (config.gyro, config.mag) if s.model != "none"}
    if config.split_gain == "checkpoint":
        selections.add((config.split_profile, config.split_weights_set, config.split_model))
    digests = {}
    for profile, weights_set, model in sorted(selections):
        profile_filename(profile)
        path = _checkpoint_path(profile, weights_set, model)
        try:
            stat = path.stat()
            digest = _weight_digest(path, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
        except OSError:
            digest = None
        digests["/".join((weights_set, profile, model + ".pt"))] = digest
    return digests


def _conditions(payload):
    conditions = payload.get("conditions")
    if not isinstance(conditions, list) or not conditions:
        raise ValueError("비교할 필터 조건을 하나 이상 선택하세요.")
    ids = set()
    for condition in conditions:
        if not isinstance(condition, dict) or not isinstance(condition.get("config"), dict):
            raise ValueError("각 필터 조건의 설정을 확인하세요.")
        identifier, label = condition.get("id"), condition.get("label")
        if (not isinstance(identifier, str) or not identifier.strip() or identifier in ids
                or not isinstance(label, str) or not label.strip()):
            raise ValueError("조건마다 고유한 ID와 표시 이름이 필요합니다.")
        if {"dataset", "window"} & condition["config"].keys():
            raise ValueError("평가할 창은 실험의 묶음과 분할에서 선택합니다.")
        ids.add(identifier)
    if payload.get("reference_id") not in ids:
        raise ValueError("비교에 포함되는 기준 조건을 선택하세요.")
    return [{key: c[key] for key in ("id", "label", "config")} for c in conditions]


def _comparison_noise(mode, inputs, gyro, mag):
    if mode == "bundle":
        profiles = inputs["profile_sigmas"]
        return {"gyro_sigma_rad_s": profiles[gyro]["gyro_rad_s"], "mag_sigma_uT": profiles[mag]["mag_uT"]}
    if mode == "common":
        return {"gyro_sigma_rad_s": DEFAULT_GYRO_SIGMA_RAD_S, "mag_sigma_uT": DEFAULT_MAG_SIGMA_UT}
    return {}


def _raw_reference(params):
    return (params.get("baseline", "mekf") == "mekf" and not params.get("stage9_run")
            and params.get("gyro_model", "none") == params.get("mag_model", "none") == "none"
            and params.get("method", "raw_mekf") != "sensor_nn_mekf")


def _condition_noise(spec, condition, inputs, gyro, mag):
    if spec.get("raw_noise") and _raw_reference(condition["config"]):
        values = resolve_noise(spec["raw_noise"], inputs["profile_sigmas"], gyro, mag)
        return ({"gyro_sigma_rad_s": values["gyro_rad_s"], "mag_sigma_uT": values["mag_uT"]},
                {k: values[k] for k in ("gyro_source", "mag_source")})
    return _comparison_noise(spec.get("sigma_mode"), inputs, gyro, mag), {}


def _window_metadata(member, window, group_id, spec):
    return {
        "dataset_id": member["id"], "dataset_label": member["label"], "window_id": window["id"],
        "scenario_id": member["scenario_id"], "group_id": group_id, "epoch_utc": member.get("epoch_utc"),
        "window_s": member["window_s"], "start_s": window["start_s"], "end_s": window["end_s"],
        "attitude_model": member.get("attitude_model"), "spacecraft": member.get("spacecraft"),
        "manifest_sha256": member["manifest_sha256"], "protocol_sha256": member.get("protocol_sha256"),
        "collection_id": spec["collection_id"], "split": spec["split"], "common_start_s": spec["common_start_s"],
        "gyro_profile": spec["gyro_profile"], "mag_profile": spec["mag_profile"],
    }


def evaluation_reservation(manager):
    """Return reserved worker slots and whether a local evaluation is active."""
    from . import experiment_limits

    with manager.lock:
        reserved = int(manager.sensor_replay_lock.locked())
        if manager.active_id:
            try:
                spec = manager.get(manager.active_id)
            except FileNotFoundError:
                spec = None
            if spec:
                limits = experiment_limits.worker_limits()
                reserved += min(spec.get("workers", limits["default_workers"]), spec["window_count"],
                                limits["max_workers"])
        return reserved, bool(manager.active_id)


class ExperimentManager:
    """한 서버의 평가 worker. 각 창의 결과, 재사용용 배열과 진행률을 한 트랜잭션으로 확정한다."""

    def __init__(self, store):
        self.store = store
        path = layout_for(store).experiments
        if path != path.resolve():
            raise ValueError("필터 실험 저장 경로를 확인하세요.")
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(_SCHEMA)
        self.lock = RLock()
        self.sensor_replay_lock = Lock()
        self.changed = Event()
        self.closing = False
        self.worker = None
        self.active_id = None
        self.implementation = _implementation_hash()
        self.grid_implementation = _implementation_hash(previous_grid=True)
        self.non_gracefo_implementation = _implementation_hash(non_gracefo=True)
        self.sampled_implementation = _implementation_hash(variable_sampling=True)
        self.rule_plans = RuleGatePlans(store)

    def start(self, *, only=None):
        with self.lock, self.db:
            if self.worker is not None:
                raise RuntimeError("실험 worker가 이미 시작되었습니다.")
            if only is None:
                self.db.execute("UPDATE experiments SET status='queued' WHERE status='running'")
            else:
                self.get(only)
                self.db.execute("UPDATE experiments SET status='queued' WHERE status='running' AND id=?", (only,))
            self.worker = Thread(name="filter-experiments", target=self._consume, args=(only,), daemon=True)
        self.worker.start()

    def close(self):
        with self.lock:
            self.closing = True
            self.changed.set()
        if self.worker is not None and self.worker.is_alive():
            self.worker.join()
        self.db.close()

    def _plan(self, payload):
        if not isinstance(payload, dict) or payload.get("split") != "TEST":
            raise ValueError("실험 비교에는 저장한 묶음의 TEST 분할을 선택하세요.")
        workers = parse_worker_count(payload.get("workers"))
        name = payload.get("name", "")
        if not isinstance(name, str) or len(name) > 128:
            raise ValueError("실험 이름을 128자 이내로 입력하세요.")
        collection = get_collection(self.store, payload.get("collection_id"))
        split = payload["split"]
        members = [m for m in collection["members"] if m["split"] == split and m["windows"]]
        if not members:
            raise ValueError("선택한 분할에 저장된 시간창이 없습니다.")
        if any(m.get("source") == "cluster_cache" for m in members):
            raise ValueError("TEST 실험은 원본 데이터셋이 있는 PC에서 실행하세요.")
        conditions = _conditions(payload)
        if "sigma_mode" in payload:
            raise ValueError("원시 입력 MEKF의 자이로와 자력계에 데이터셋 값 또는 직접 입력을 선택하세요.")
        has_gracefo = False
        variable_sampling = False
        raw = any(_raw_reference(c["config"]) for c in conditions)
        if raw and not payload.get("raw_noise"):
            raise ValueError("원시 입력 MEKF의 자이로와 자력계 잡음을 각각 선택하세요.")
        if raw and any({"gyro_sigma_rad_s", "mag_sigma_uT"} & c["config"].keys()
                       for c in conditions if _raw_reference(c["config"])):
            raise ValueError("원시 입력 MEKF의 잡음은 선택한 출처와 함께 한 곳에서 지정하세요.")
        for condition in conditions:
            params = condition["config"]
            if "stage9_run" in params:
                run = get_stage9_run(params["stage9_run"], params.get("stage9_sha256"))
                # 등록 시의 학습 구성과 가중치를 함께 고정한다. 이후 결과 조회에는 파일이 필요 없다.
                condition["stage9"] = run.public()
                condition["stage9"].pop("start_gate_sha256", None)
                condition["config"] = {"initial": run.options.get("start", "raw60"), **params,
                                       "stage9_sha256": run.checkpoint_sha256}
                if condition["config"]["initial"] == "trusted60":
                    condition["config"].setdefault("start_gate_sha256", run.start_gate_sha256)
                if "rule_gate" in params:
                    if (not rule_eligible(condition["stage9"])
                            or condition["config"]["initial"] != run.options.get("start", "raw60")):
                        raise ValueError("규칙 배율은 보정 NN을 고정한 배율 없는 Split 모델의 학습 시작 방식에서만 쓸 수 있습니다.")
                    fitted = self.rule_plans.settings(run)
                    if params["rule_gate"] != fitted:
                        raise ValueError("규칙 배율 설정이 학습 원본에서 구한 값과 다릅니다. 조건 목록을 새로고침하세요.")
                    condition["config"]["rule_gate"] = fitted
        profile_pairs = set()
        weights = {}
        configs = {}
        for width in {m["window_s"] for m in members}:
            configs[width] = []
            for c in conditions:
                parsed = parse_filter_config(c["config"], width)
                describe_recorded_condition(c, parsed.baseline == "mekf")
                profile_filename(parsed.gyro.profile)
                profile_filename(parsed.mag.profile)
                profile_pairs.add((parsed.gyro.profile, parsed.mag.profile))
                configs[width].append(parsed)
                weights.update(_weights(parsed, final=True))
        if len(profile_pairs) != 1:
            raise ValueError("짝지은 비교에는 모든 조건에 동일한 자이로·자력계 입력 프로파일이 필요합니다.")
        gyro, mag = profile_pairs.pop()
        common_start = max(c.tracking_start_s for c in configs[members[0]["window_s"]])
        warnings = {}
        previous_grid = all(not ({"gyro_cnn_scale_deg_s", "attitude_scale_deg"}
                                 & (c["config"].keys() | c.get("stage9", {}).get("options", {}).keys()))
                            for c in conditions)
        available_by_condition = dict.fromkeys((c["id"] for c in conditions), 0)
        recorded_starts = {c["config"]["initial"] for c in conditions if "initial_state" in c["config"]}
        for member in members:
            count = len(member["windows"])
            allowed_starts = None
            try:
                with open_dataset(self.store, member["id"]) as (root, manifest, source):
                    if source.get("source") == "cluster_cache":
                        raise ValueError("TEST 실험은 원본 데이터셋이 있는 PC에서 실행하세요.")
                    if (manifest.get("schema") == "bee-profile-data-v2"
                            and manifest.get("satellite") in ("GF1", "GF2")
                            and manifest.get("data_kind") in ("실측", "합성")):
                        has_gracefo = True
                    if _sampled_generation(manifest):
                        variable_sampling = True
                        previous_grid = False
                    elif manifest.get("schema") == "bee-profile-data-v2":
                        previous_grid = False
                    if recorded_starts:
                        allowed_starts = recorded_start_metadata([manifest]).get("recorded_starts", ())
                    verify_member(collection, member["id"], manifest, root, split=split)
                    manifest = preview_clock(root, manifest)
                    if raw:
                        resolve_noise(payload["raw_noise"], manifest["profile_sigmas"], gyro, mag)
                    for condition, cfg in zip(conditions, configs[member["window_s"]]):
                        if raw or manifest.get("schema") == "bee-profile-data-v2":
                            noise, _ = _condition_noise(payload, condition, manifest, gyro, mag)
                            cfg = parse_filter_config({**condition["config"], **noise}, member["window_s"], manifest=manifest)
                        if manifest.get("schema") != "bee-profile-data-v2" and not {"gyro_rate_hz", "mag_rate_hz"} <= manifest.keys():
                            available_by_condition[condition["id"]] += count
                            continue
                        reason = filter_settings(manifest, config=cfg)["unavailable_reason"]
                        if reason:
                            warnings[reason] = warnings.get(reason, 0) + count
                        else:
                            available_by_condition[condition["id"]] += count
            except (OSError, ValueError, KeyError) as exc:
                previous_grid = False
                reason = str(exc) or "확정한 원본 데이터셋을 열 수 없습니다."
                warnings[reason] = warnings.get(reason, 0) + count * len(conditions)
            if allowed_starts is not None:
                for start in recorded_starts:
                    require_recorded_start(start, allowed_starts)
        implementation = self.implementation if has_gracefo else self.non_gracefo_implementation
        if variable_sampling:
            implementation = self.sampled_implementation
        count = sum(len(m["windows"]) for m in members)
        return {
            "name": name.strip() or f"{collection['name']} · {split}", "collection_id": collection["id"],
            "collection_name": collection["name"], "collection_version": collection["version"],
            "collection_sha256": fingerprint(collection),
            "implementation_sha256": self.grid_implementation if previous_grid else implementation,
            "group_overlaps": collection.get("group_overlaps"), "split_rule": collection.get("split_rule"),
            "ci_unavailable_reason": ci_group_reason(collection, split),
            "split": split, "conditions": conditions, "reference_id": payload["reference_id"],
            "gyro_profile": gyro, "mag_profile": mag, "common_start_s": common_start, "window_count": count,
            "condition_count": len(conditions), "total": count * len(conditions),
            "available_total": sum(available_by_condition.values()), "available_by_condition": available_by_condition,
            "warnings": [*collection.get("warnings", ()), *(f"{reason} ({n}개 평가)" for reason, n in warnings.items())],
            "checkpoint_sha256": weights, "workers": workers,
            **({"raw_noise": payload["raw_noise"]} if raw else {}),
            **({"window_common_start": True} if any(c["config"].get("initial") == "trusted60"
                                                    for c in conditions) else {}),
        }

    def preview(self, payload):
        return self._plan(payload)

    def create(self, payload):
        spec = self._plan(payload)
        if not spec["available_total"]:
            raise ValueError("실행 가능한 조건이 없습니다. " + " ".join(spec["warnings"]))
        identifier = payload.get("request_id", uuid4().hex)
        if not isinstance(identifier, str) or not IDENTIFIER.fullmatch(identifier):
            raise ValueError("실험 요청 ID는 소문자 16진수 32자리여야 합니다.")
        digest = fingerprint(spec)
        with self.lock, self.db:
            existing = self.db.execute("SELECT spec FROM experiments WHERE id=?", (identifier,)).fetchone()
            if existing:
                if json.loads(existing["spec"])["request_sha256"] != digest:
                    raise CollectionConflictError("이미 저장한 실험 ID의 조건 또는 입력이 다릅니다.")
            else:
                if self.active_id == identifier:
                    raise CollectionConflictError("이 요청 ID의 이전 실험이 종료되는 중입니다.")
                spec.update(request_sha256=digest, created_at=datetime.now(timezone.utc).isoformat())
                self.db.execute("INSERT INTO experiments(id,spec,status) VALUES (?,?,'queued')", (identifier, _json(spec)))
            response = self.get(identifier)
        self.changed.set()
        return response

    @staticmethod
    def _record(record):
        return {**json.loads(record["spec"]), **{k: record[k] for k in ("id", "status", "completed", "failed", "error")}}

    def list(self):
        with self.lock:
            return [dict(row) for row in self.db.execute("""
                SELECT id, status, completed, failed, error, json_extract(spec, '$.name') AS name,
                       json_extract(spec, '$.created_at') AS created_at, json_extract(spec, '$.split') AS split,
                       json_extract(spec, '$.collection_id') AS collection_id,
                       json_extract(spec, '$.window_count') AS window_count,
                       json_extract(spec, '$.condition_count') AS condition_count, json_extract(spec, '$.total') AS total
                FROM experiments ORDER BY rowid DESC""")]

    def get(self, identifier):
        with self.lock:
            record = self.db.execute("SELECT * FROM experiments WHERE id=?", (identifier,)).fetchone()
            if record is None:
                raise FileNotFoundError("저장된 필터 실험을 찾을 수 없습니다.")
            return self._record(record)

    def delete(self, identifier):
        with self.lock, self.db:
            removed = self.db.execute("DELETE FROM experiments WHERE id=?", (identifier,))
            if not removed.rowcount:
                raise FileNotFoundError("저장된 필터 실험을 찾을 수 없습니다.")
            # 다른 실험이 참조하는 시계열과 지표는 같은 캐시 키를 공유한다.
            self.db.execute("""
                DELETE FROM evaluations WHERE cache_key IN (
                    SELECT cache_key FROM results WHERE experiment=? AND cache_key IS NOT NULL
                    EXCEPT
                    SELECT cache_key FROM results WHERE experiment<>? AND cache_key IS NOT NULL
                )""", (identifier, identifier))
            self.db.execute("DELETE FROM results WHERE experiment=?", (identifier,))
        self.changed.set()
        return {"id": identifier}

    def transition(self, identifier, action):
        with self.lock, self.db:
            spec = self.get(identifier)
            status = spec["status"]
            if action == "pause" and status in ("queued", "running", "paused"):
                target = "paused"
            elif action == "resume" and status in ("paused", "queued", "running"):
                target = "queued" if status == "paused" else status
            elif action == "retry" and (status == "failed" or (status == "done" and spec["failed"])):
                self.db.execute("DELETE FROM results WHERE experiment=? AND cache_key IS NULL", (identifier,))
                self.db.execute("UPDATE experiments SET completed=completed-failed, failed=0 WHERE id=?", (identifier,))
                target = "queued"
            else:
                raise CollectionConflictError("현재 상태에서 요청한 필터 실험 작업을 수행할 수 없습니다.")
            self.db.execute("UPDATE experiments SET status=?, error=NULL WHERE id=?", (target, identifier))
            result = self.get(identifier)
        self.changed.set()
        return result

    def rows(self, identifier, *, dataset=None, condition=None, windows=None):
        with self.lock:
            self.get(identifier)
            if windows is not None:
                return [json.loads(row[0]) for row in self.db.execute("""
                    SELECT row_json FROM results WHERE experiment=? AND dataset=? AND condition=?
                      AND window IN (SELECT value FROM json_each(?)) ORDER BY window
                    """, (identifier, dataset, condition, _json(sorted(windows))))]
            return [json.loads(row[0]) for row in self.db.execute(
                "SELECT row_json FROM results WHERE experiment=? ORDER BY dataset,window,condition", (identifier,))]

    def _trace_row(self, identifier, dataset_id, window_id, condition_id):
        with self.lock:
            row = self.db.execute("""
                SELECT e.trace, r.cache_key, r.row_json FROM results r JOIN evaluations e ON r.cache_key=e.cache_key
                WHERE r.experiment=? AND r.dataset=? AND r.window=? AND r.condition=?
            """, (identifier, dataset_id, window_id, condition_id)).fetchone()
        if row is None:
            raise FileNotFoundError("이 조건의 창에서 완료된 자세 시계열을 찾을 수 없습니다.")
        return row

    def trace(self, identifier, dataset_id, window_id, condition_id):
        row = self._trace_row(identifier, dataset_id, window_id, condition_id)
        with np.load(BytesIO(row["trace"]), allow_pickle=False) as arrays:
            return {k: arrays[k] for k in _ATTITUDE_FIELDS}

    def gyro_trace(self, spec, dataset_id, window_id, condition_id, *, include_attitude=False):
        fields = (*_GYRO_FIELDS, "time_s", "q_est_wxyz") if include_attitude else _GYRO_FIELDS
        return self._sensor_trace(spec, dataset_id, window_id, condition_id, fields)

    def mag_trace(self, spec, dataset_id, window_id, condition_id):
        return self._sensor_trace(spec, dataset_id, window_id, condition_id, (*_MAG_FIELDS, "time_s", "q_est_wxyz"))

    def _sensor_trace(self, spec, dataset_id, window_id, condition_id, fields):
        key = (spec["id"], dataset_id, window_id, condition_id)

        def saved_fields(blob):
            with np.load(BytesIO(blob), allow_pickle=False) as saved:
                if all(k in saved.files for k in fields):
                    return {k: saved[k] for k in fields}
            return None

        row = self._trace_row(*key)
        diagnostics = saved_fields(row["trace"])
        if diagnostics is not None:
            return diagnostics
        # Fill all missing sensor fields in one verified replay, including gyro-only legacy traces.
        ledger = getattr(self.store, "resources", None)
        with ledger.replay(self.sensor_replay_lock, spec["id"]) if ledger else self.sensor_replay_lock:
            row = self._trace_row(*key)
            diagnostics = saved_fields(row["trace"])
            if diagnostics is not None:
                return diagnostics
            result = json.loads(row["row_json"])
            condition = next(c for c in spec["conditions"] if c["id"] == condition_id)
            config = parse_filter_config(condition["config"], result["window_s"])
            weights = result["checkpoint_sha256"]
            if _weights(config) != weights:
                raise CollectionConflictError("평가 당시의 가중치와 달라 센서 시계열을 복원할 수 없습니다.")
            collection = get_collection(self.store, spec["collection_id"])
            with open_dataset(self.store, dataset_id) as (root, manifest, _):
                folder, inputs = experiment_inputs(self.store, spec, collection, dataset_id, root, manifest, window_id)
                with closing(EvaluationProcess(self.implementation)) as evaluator:
                    _, replay = evaluator.evaluate(folder, inputs, {**condition["config"], **result.get("filter_sigmas", {})},
                                                   result["common_start_s"],
                                                   needs_torch=config.calibrated or config.baseline == "split_kalmannet")
            if _weights(config) != weights:
                raise CollectionConflictError("센서 시계열 복원 중 가중치가 변경되었습니다.")
            with np.load(BytesIO(row["trace"]), allow_pickle=False) as old, np.load(BytesIO(replay), allow_pickle=False) as new:
                q, previous = new["q_est_wxyz"], old["q_est_wxyz"]
                if q.shape != previous.shape or not np.array_equal(old["time_s"], new["time_s"]):
                    raise CollectionConflictError("복원한 자세 시계열의 크기 또는 시각이 평가 기록과 다릅니다.")
                sign = np.where(np.einsum("ij,ij->i", q, previous) < 0, -1, 1)
                if not np.allclose(q * sign[:, None], previous, rtol=0, atol=1e-8, equal_nan=config.initial == "trusted60"):
                    raise CollectionConflictError("복원한 자세가 평가 기록과 달라 센서 시계열을 표시할 수 없습니다.")
                combined = {k: old[k] for k in old.files}
                for k in (*_GYRO_FIELDS, *_MAG_FIELDS):
                    if k not in combined:
                        combined[k] = new[k]
                packed = BytesIO()
                np.savez_compressed(packed, **combined)
            with self.lock, self.db:
                self.db.execute("UPDATE evaluations SET trace=? WHERE cache_key=?", (packed.getvalue(), row["cache_key"]))
            return {k: combined[k] for k in fields}

    def _running(self, identifier):
        with self.lock:
            return not self.closing and self.db.execute(
                "SELECT 1 FROM experiments WHERE id=? AND status='running'", (identifier,)).fetchone() is not None

    def _consume(self, only):
        while True:
            self.changed.clear()
            with self.lock, self.db:
                if self.closing:
                    return
                item = self.db.execute("""SELECT id FROM experiments WHERE status='queued' AND (? IS NULL OR id=?)
                                          ORDER BY rowid LIMIT 1""", (only, only)).fetchone()
                if item:
                    identifier = item["id"]
                    self.active_id = identifier
                    self.db.execute("UPDATE experiments SET status='running' WHERE id=?", (identifier,))
            if not item:
                self.changed.wait()
                continue
            try:
                spec = self.get(identifier)
                self._run(spec)
                with self.lock, self.db:
                    self.db.execute("""UPDATE experiments SET status='done'
                                       WHERE id=? AND status='running' AND completed=?""",
                                    (identifier, spec["total"]))
            except Exception as exc:
                with self.lock, self.db:
                    self.db.execute("UPDATE experiments SET status='failed',error=? WHERE id=? AND status='running'",
                                    (str(exc) or type(exc).__name__, identifier))
            finally:
                with self.lock:
                    self.active_id = None

    def _run(self, spec):
        identifier = spec["id"]
        collection = get_collection(self.store, spec["collection_id"])
        if (fingerprint(collection) != spec["collection_sha256"]
                or spec["implementation_sha256"] not in (self.implementation, self.grid_implementation,
                                                         self.non_gracefo_implementation, self.sampled_implementation)):
            raise CollectionConflictError("실험 등록 후 데이터셋 버전 또는 필터 구현이 변경되었습니다. 새 실험으로 평가하세요.")
        if spec["implementation_sha256"] != self.sampled_implementation:
            for member in collection["members"]:
                if member["split"] == spec["split"] and member["windows"]:
                    with open_dataset(self.store, member["id"]) as (_, manifest, _):
                        if _sampled_generation(manifest):
                            raise CollectionConflictError("현재 표본 주기로 새 실험을 등록하세요.")
                        if (spec["implementation_sha256"] != self.implementation and manifest.get("schema") == "bee-profile-data-v2"
                                and manifest.get("satellite") in ("GF1", "GF2") and manifest.get("data_kind") in ("실측", "합성")):
                            raise CollectionConflictError("GRACE-FO 필터 잡음을 명시하여 새 실험으로 평가하세요.")
                        if (spec["implementation_sha256"] == self.grid_implementation
                                and (manifest.get("schema") == "bee-profile-data-v2" or "gyro_nominal_hz" in manifest)):
                            raise CollectionConflictError("관측 시각을 쓰는 필터 구현이 바뀌었습니다. 새 실험으로 평가하세요.")
        if spec["split"] == "TEST":
            for condition in spec["conditions"]:
                cfg = parse_filter_config(condition["config"], next(m["window_s"] for m in collection["members"] if m["split"] == "TEST"))
                if any(not v or spec["checkpoint_sha256"].get(k) != v for k, v in _weights(cfg, final=True).items()):
                    raise CollectionConflictError("TEST 평가 전에 고정한 체크포인트를 확인하세요.")
        with self.lock:
            finished = set(map(tuple, self.db.execute(
                "SELECT dataset,window,condition FROM results WHERE experiment=?", (identifier,))))
        groups = {d: g["id"] for g in collection["groups"] for d in g["dataset_ids"]}

        def pending_windows():
            for member in collection["members"]:
                if member["split"] == spec["split"]:
                    for window in member["windows"]:
                        pending = [c for c in spec["conditions"] if
                                   (member["id"], window["id"], c["id"]) not in finished]
                        if pending:
                            yield member, window, pending

        tasks = pending_windows()
        task_lock = Lock()
        stop = Event()

        def run_lane():
            evaluator = EvaluationProcess(self.implementation)
            dataset = None
            try:
                with ExitStack() as lease:
                    while not stop.is_set() and self._running(identifier):
                        with task_lock:
                            task = next(tasks, None)
                        if task is None:
                            return
                        member, window, pending = task
                        if member["id"] != dataset:
                            lease.close()
                            dataset = member["id"]
                            source = problem = None
                            try:
                                root, manifest, _ = lease.enter_context(open_dataset(self.store, dataset))
                                verify_member(collection, dataset, manifest, root, split=spec["split"])
                                source = root, manifest, {r["id"]: r for r in manifest["records"]}
                            except (OSError, ValueError, KeyError) as exc:
                                problem = str(exc) or "확정한 원본 데이터셋을 읽을 수 없습니다."
                        meta = _window_metadata(member, window, groups[dataset], spec)
                        self._run_window(spec, meta, pending, source, problem, evaluator, stop, collection)
            except BaseException:
                stop.set()
                raise
            finally:
                evaluator.close()

        limits = worker_limits()
        count = min(spec.get("workers", limits["default_workers"]), limits["max_workers"], spec["window_count"])
        with ExitStack() as workers:
            ledger = getattr(self.store, "resources", None)
            if ledger is not None:
                from .cluster.resources import EVALUATION_MEMORY_PER_WORKER_MIB
                workers.enter_context(ledger.reserve("evaluation", identifier, count,
                                                     count * EVALUATION_MEMORY_PER_WORKER_MIB,
                                                     cancelled=lambda: not self._running(identifier)))
            lanes = workers.enter_context(ThreadPoolExecutor(max_workers=count, thread_name_prefix="filter-window"))
            futures = [lanes.submit(run_lane) for _ in range(count)]
            for future in futures:
                future.result()

    def _run_window(self, spec, meta, pending, source, problem, evaluator, stop, collection):
        if source is not None:
            root, manifest, records = source
            try:
                gyro, mag = spec["gyro_profile"], spec["mag_profile"]
                window_id = meta["window_id"]
                original = records[window_id]
                meta.update(sensor_seed=manifest.get("seed"), truth_sha256=original.get("truth_sha256"),
                            field_sha256=original.get("field_sha256"),
                            sensor_sha256={p: original["profiles"].get(p, {}).get("sha256") for p in (gyro, mag)})
                folder, inputs = experiment_inputs(self.store, spec, collection, meta["dataset_id"], root, manifest, window_id)
                if spec.get("window_common_start"):
                    starts = [meta["common_start_s"]]
                    for condition in spec["conditions"]:
                        if condition["config"].get("initial") == "trusted60":
                            noise, _ = _condition_noise(spec, condition, inputs, gyro, mag)
                            params = {**condition["config"], **noise}
                            state, _ = evaluator.evaluate(folder, inputs, params, None, needs_torch=True)
                            starts.append(state["tracking_start_s"])
                    meta["common_start_s"] = max(starts)
            except (OSError, ValueError, KeyError) as exc:
                problem = str(exc) or "창의 원본 입력을 읽을 수 없습니다."
        for condition in pending:
            if stop.is_set() or not self._running(spec["id"]):
                return
            row = {**meta, "condition_id": condition["id"], "status": "failed", "metrics": {}, "error": problem}
            if not problem:
                try:
                    noise, origin = _condition_noise(spec, condition, inputs, gyro, mag)
                    if noise:
                        row["filter_sigmas"] = noise
                    if origin:
                        row["filter_noise_source"] = origin
                    self._evaluate(spec, row, condition, folder, inputs, evaluator)
                except (WorkerExited, sqlite3.Error):
                    raise
                except Exception as exc:
                    row.update(status="failed", metrics={}, error=str(exc) or type(exc).__name__)
                else:
                    continue
            self._commit(spec["id"], row, None, None)

    def _evaluate(self, spec, row, condition, folder, inputs, evaluator):
        params = {**condition["config"], **row.get("filter_sigmas", {})}
        config = parse_filter_config(params, row["window_s"], manifest=inputs)
        weights = _weights(config)
        row["checkpoint_sha256"] = weights
        if any(digest != spec["checkpoint_sha256"].get(key) for key, digest in weights.items()):
            raise CollectionConflictError("등록 후 체크포인트가 변경되었습니다. 새 실험으로 평가하세요.")
        source = {k: row[k] for k in ("truth_sha256", "field_sha256", "sensor_sha256", "window_s", "protocol_sha256")}
        if config.stage9_run or inputs.get("schema") == "bee-profile-data-v2":
            if config.gyro_sigma_rad_s is None:
                source["gyro_sigma_rad_s"] = inputs["profile_sigmas"][config.gyro.profile]["gyro_rad_s"]
            if config.mag_sigma_uT is None:
                source["mag_sigma_uT"] = inputs["profile_sigmas"][config.mag.profile]["mag_uT"]
        key = fingerprint([spec["implementation_sha256"], source, inputs["gyro_rate_hz"], inputs["mag_rate_hz"],
                           config.document(), weights, row["common_start_s"]])
        if spec["split"] == "TEST":
            key = fingerprint(["TEST", row["dataset_id"], row["window_id"], key])
        with self.lock:
            previous = self.db.execute("SELECT metrics FROM evaluations WHERE cache_key=?", (key,)).fetchone()
            if previous:
                # Keep the cache lookup and the new reference atomic with respect to experiment deletion.
                row.update(status="done", metrics=json.loads(previous[0]), cached=True)
                self._commit(spec["id"], row, key, None)
                return
        metrics, trace = evaluator.evaluate(folder, inputs, params, row["common_start_s"],
                                            needs_torch=config.calibrated or config.baseline == "split_kalmannet")
        if weights != _weights(config):
            raise CollectionConflictError("계산 중 체크포인트가 변경되었습니다. 새 실험으로 평가하세요.")
        row.update(status="done", metrics=metrics, cached=False)
        self._commit(spec["id"], row, key, trace)

    def _commit(self, identifier, row, key, trace):
        with self.lock, self.db:
            if not self.db.execute("SELECT 1 FROM experiments WHERE id=?", (identifier,)).fetchone():
                return  # The user deleted this experiment while the last condition was computing.
            if trace is not None:
                inserted = self.db.execute("INSERT OR IGNORE INTO evaluations VALUES(?,?,?)",
                                           (key, _json(row["metrics"]), trace))
                if not inserted.rowcount:
                    previous = self.db.execute("SELECT metrics FROM evaluations WHERE cache_key=?", (key,)).fetchone()
                    row.update(metrics=json.loads(previous[0]), cached=True)
            self.db.execute("INSERT INTO results VALUES(?,?,?,?,?,?)",
                            (identifier, row["dataset_id"], row["window_id"], row["condition_id"], _json(row), key))
            self.db.execute("UPDATE experiments SET completed=completed+1, failed=failed+? WHERE id=?",
                            (int(row["status"] == "failed"), identifier))


class _OfflineSources:
    """own_storage가 실행 기록을 보호하는 동안 완료된 원본만 찾아본다."""

    def __init__(self, folder, layout=None):
        self.folder = Path(folder).resolve()
        self.layout = layout or storage_layout(self.folder)
        self.jobs = self.layout.jobs

    @contextmanager
    def read_record(self, identifier):
        path = self.jobs / identifier / "job.json"
        if not IDENTIFIER.fullmatch(identifier) or path.resolve() != path:
            raise FileNotFoundError("실행 기록 경로를 확인하세요.")
        yield read_json(path)


def main():
    import argparse
    from time import sleep

    parser = argparse.ArgumentParser(description="저장한 묶음에서 필터 조합을 브라우저 없이 평가합니다.")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("spec", nargs="?", type=Path, help="웹 실험 등록과 같은 형식의 UTF-8 JSON")
    choice.add_argument("--resume", metavar="ID", help="저장된 실험을 이어서 평가")
    parser.add_argument("--data-dir", type=Path, default=RUNTIME_DIR)
    args = parser.parse_args()
    with own_storage(args.data_dir):
        from .storage import StorageSettings
        layout = StorageSettings(args.data_dir).active_layout()
        set_layout(layout)
        manager = ExperimentManager(_OfflineSources(args.data_dir, layout))
        try:
            experiment = manager.get(args.resume) if args.resume else manager.create(read_json(args.spec))
            identifier = experiment["id"]
            print(f"실험 {identifier} · {experiment['total']}개 평가", flush=True)
            if experiment["status"] == "paused":
                manager.transition(identifier, "resume")
            elif args.resume and (experiment["status"] == "failed" or
                                  (experiment["status"] == "done" and experiment["failed"])):
                manager.transition(identifier, "retry")
            manager.start(only=identifier)
            try:
                while manager.get(identifier)["status"] in ("running", "queued"):
                    sleep(0.25)
            except KeyboardInterrupt:
                if manager.get(identifier)["status"] in ("running", "queued"):
                    manager.transition(identifier, "pause")
                raise
            result = manager.get(identifier)
            print(_json({k: result[k] for k in ("id", "status", "completed", "failed", "error")}))
            return int(result["status"] != "done" or result["failed"] > 0)
        finally:
            manager.close()


if __name__ == "__main__":
    raise SystemExit(main())
