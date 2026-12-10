"""Validate existing models and publish their independently completed evaluations."""

from contextlib import ExitStack, nullcontext
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile, TemporaryDirectory
from uuid import uuid4

from srcs.configs.paths import layout_for
from srcs.datasets.metadata import sha256_file
from srcs.training.options import RECORDED_STARTS, SCALE_FIELDS, recorded_scales, scale_usage, initial_state_record, validate_initial_state
from .jobs import _publish_output
from .runs import IDENTIFIER, inventory_changed, write_json
from .stage9_checkpoints import inspect_checkpoint
from .stage9_sources import matches_collection_fingerprint, training_source


def model_folder(manager, run_id):
    parts = run_id.split("/") if isinstance(run_id, str) else []
    if len(parts) != 2 or parts[0] not in ("web_stage9", "cluster") or not IDENTIFIER.fullmatch(parts[1]):
        raise ValueError("평가할 학습 실행을 선택하세요.")
    root = manager.output if parts[0] == "web_stage9" else layout_for(manager.store).runs / "cluster"
    directory = root / parts[1]
    if directory.resolve() != directory:
        raise ValueError("학습 실행의 저장 경로를 확인하세요.")
    return directory


def evaluation_window(manager, run_id, index):
    """VALID 목록과 선택한 창의 추적 표본을 결과 파일에서 읽는다."""
    import numpy as np
    from .filter_data import saved_file

    directory = model_folder(manager, run_id) / "evaluation"
    result = json.loads(saved_file(directory / "result.json").read_bytes())
    if result.get("state") != "complete" or result.get("options", {}).get("start") != "trusted60":
        raise ValueError("믿을 초 시작으로 평가를 마친 실행을 선택하세요.")
    windows = [dict(id=i, start_s=t, fallback_all=f) for i, t, f in zip(
        result["window_ids"], result["tracking_start_s"], result["fallback_all"], strict=True)]
    if not 0 <= index < len(windows):
        raise ValueError("VALID 평가 결과의 창을 선택하세요.")
    first = result.get("tracking_start_index", result["tracking_start_s"])[index]
    with np.load(saved_file(directory / "attitude.npz"), allow_pickle=False) as data:
        error = data["split_err_deg"][index]
        q = data["split_q_wxyz"][index]
    return dict(windows=windows, fallback_windows=result["fallback_windows"],
                error_deg=[None] * first + error[first:].tolist(),
                q_wxyz=[None] * first + q[first:].tolist())


def model(manager, run_id, expected):
    folder = model_folder(manager, run_id)
    return inspect_checkpoint(folder, identifier=run_id, web=run_id.startswith("web_stage9/"),
                              expected_sha256=expected)


def pinned_model(manager, job):
    request = job["request"]
    selected = model(manager, job["run_id"], request["checkpoint_sha256"])
    identity = (selected.manifest_sha256, selected.split_sha256, (selected.training_source or {}).get("fingerprint"))
    if identity != (request["manifest_sha256"], request["split_sha256"], request["fingerprint"]):
        raise ValueError("평가를 기다리는 동안 모델의 입력 지문이 변경되었습니다.")
    options = getattr(selected, "options", {})
    if recorded_scales(request) != recorded_scales(options):
        raise ValueError("평가 요청의 자이로 CNN 출력 크기 또는 자세 단위 D가 모델과 다릅니다.")
    start = options.get("start")
    if start in RECORDED_STARTS or request.get("start") in RECORDED_STARTS:
        if start != request.get("start") or options.get("initial_state") != request.get("initial_state"):
            raise ValueError("평가 요청의 시작 방식 또는 초기 상태가 모델과 다릅니다.")
    return selected


def matches_recorded_start(doc, request):
    options = doc.get("options", {})
    if not isinstance(options, dict):
        return False
    try:
        if recorded_scales(request) != recorded_scales(options):
            return False
    except ValueError:
        return False
    start = request.get("start")
    if start not in RECORDED_STARTS:
        return options.get("start") not in RECORDED_STARTS and "initial_state" not in options and "initial_state" not in doc
    if options.get("start") != start:
        return False
    try:
        expected = initial_state_record(start, request.get("initial_state"),
                                        uses_covariance=request.get("mode", doc.get("method")) == "sensor")
        return (validate_initial_state(start, options.get("initial_state")) == expected["initial_state"]
                and validate_initial_state(start, doc.get("initial_state")) == expected["initial_state"]
                and all(doc.get(key) == expected[key] for key in ("initial_state_usage", "attitude_source")))
    except ValueError:
        return False


def _files(directory, request):
    import numpy as np
    from .cluster.cache_validation import check_npz
    from .valid_evaluation import selection_digest

    if directory != directory.resolve():
        raise ValueError("평가 결과의 저장 경로를 확인하세요.")
    marker = directory / "result.json"
    if marker != marker.resolve():
        raise ValueError("평가 결과의 저장 경로를 확인하세요.")
    payload = marker.read_bytes()
    doc = json.loads(payload)
    if not isinstance(doc, dict) or doc.get("state") != "complete" or any(
            doc.get(k) != request[k] for k in ("checkpoint_sha256", "manifest_sha256", "split_sha256", "fingerprint")):
        raise ValueError("평가 결과의 모델 또는 입력 지문이 다릅니다.")
    if not matches_recorded_start(doc, request):
        raise ValueError("평가 결과의 시작 방식 또는 초기 상태가 모델과 다릅니다.")
    if not isinstance(doc.get("evaluated_by"), dict) or not isinstance(doc.get("window_ids"), list) or not doc["window_ids"]:
        raise ValueError("평가 결과의 창 목록과 평가 위치를 확인하세요.")
    ids = doc["window_ids"]
    if (doc.get("windows") != len(ids) or doc.get("source_kind") not in ("dataset", "collection")
            or any(not isinstance(doc.get(k), list) or len(doc[k]) != len(ids) for k in ("dataset_ids", "epochs"))):
        raise ValueError("평가 결과의 창 식별자를 확인하세요.")
    rows = {i: dict(dataset_id=dataset, epoch_utc=epoch) for i, dataset, epoch in zip(
        ids, doc["dataset_ids"], doc["epochs"], strict=True)}
    if (len(rows) != len(ids) or doc.get("selection_sha256") != selection_digest(ids, rows, dict(
            fingerprint=doc["fingerprint"], kind=doc["source_kind"]))):
        raise ValueError("평가 결과의 창 선택 지문이 다릅니다.")
    arrays = doc.get("output_sha256")
    if not isinstance(arrays, dict) or set(arrays) not in ({"attitude.npz"}, {"attitude.npz", "sensor.npz"}):
        raise ValueError("평가 결과의 배열 목록을 확인하세요.")
    for name, digest in arrays.items():
        path = directory / name
        if path != path.resolve() or sha256_file(path) != digest:
            raise ValueError("평가 결과 파일의 해시가 다릅니다.")
        check_npz(path)
        with np.load(path, allow_pickle=False) as stored:
            if any(stored[k].tolist() != doc[k] for k in ("window_ids", "dataset_ids", "epochs")):
                raise ValueError("평가 배열과 창 식별자가 다릅니다.")
            if name == "attitude.npz":
                for lane in ("split", "mekf"):
                    field = lane + "_err_deg"
                    value = doc.get(lane + "_rms_deg")
                    if field in stored:
                        errors = stored[field]
                        mean = np.mean
                        if lane == "split" and doc.get("options", {}).get("start") == "trusted60":
                            times = doc.get("tracking_start_s")
                            indices = doc.get("tracking_start_index", times)
                            mag_hz = doc.get("mag_rate_hz", 1)
                            if (not isinstance(times, list) or len(times) != len(ids)
                                    or any(type(t) not in (int, float) or not np.isfinite(t) or t <= 0 for t in times)
                                    or stored["tracking_start_s"].tolist() != times
                                    or not isinstance(indices, list) or len(indices) != len(ids)
                                    or ("tracking_start_index" in doc
                                        and stored["tracking_start_index"].tolist() != indices)
                                    or type(mag_hz) is not int or mag_hz < 1
                                    or errors.ndim != 2 or len(errors) != len(indices)
                                    or any(type(t) is not int or not 60 * mag_hz <= t <= 300 * mag_hz or t % (10 * mag_hz) or t >= len(e)
                                           or not np.isnan(e[:t]).all() or not np.isfinite(e[t:]).all()
                                           for t, e in zip(indices, errors))):
                                raise ValueError("창별 시작 시각과 자세 추적 구간이 다릅니다.")
                            flags = doc.get("fallback_all")
                            if (not isinstance(flags, list) or len(flags) != len(ids)
                                    or any(type(flag) is not bool for flag in flags)
                                    or sum(flags) != doc.get("fallback_windows")
                                    or stored["fallback_all"].tolist() != flags):
                                raise ValueError("모든 초로 시작한 창의 평가 기록이 다릅니다.")
                            mean = np.nanmean
                        if (errors.ndim != 2 or len(errors) != len(ids) or value is None
                                or not np.isclose(value, np.sqrt(mean(np.square(errors), axis=1)).mean(),
                                                  rtol=1e-12, atol=0)):
                            raise ValueError("평가 요약과 자세 오차 배열이 다릅니다.")
                    elif value is not None:
                        raise ValueError("평가 요약의 자세 오차 배열이 없습니다.")
                primary = doc.get("split_rms_deg") if "split_err_deg" in stored else doc.get("mekf_rms_deg")
                if primary is None or doc.get("rms_deg") != primary:
                    raise ValueError("평가 요약의 대표 자세 오차가 다릅니다.")
    return {**arrays, "result.json": sha256(payload).hexdigest()}


def matches(directory, request):
    try:
        _files(directory, request)
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def copy_result(source, target, request):
    _copy_files(source, target, _files(source, request))


def _copy_files(source, target, hashes):
    if target.resolve() != target:
        raise ValueError("평가 결과의 저장 경로를 확인하세요.")
    target.mkdir(parents=True, exist_ok=True)
    for name, digest in hashes.items():
        with NamedTemporaryFile(dir=target, delete=False) as tmp:
            staged = Path(tmp.name)
        try:
            with (source / name).open("rb") as stream, staged.open("wb") as out:
                copyfileobj(stream, out)
            if sha256_file(staged) != digest:
                raise ValueError("복사 중 평가 결과 파일이 변경되었습니다.")
            staged.replace(target / name)
        finally:
            staged.unlink(missing_ok=True)
    if "sensor.npz" not in hashes:
        (target / "sensor.npz").unlink(missing_ok=True)


def preserve_training_evaluation(manager, run_id, request):
    """Keep the automatic evaluation's original asset available when the run gets a new result."""
    if not run_id.startswith("web_stage9/"):
        return
    source = model_folder(manager, run_id) / "evaluation"
    key = run_id.split("/")[1]
    job = manager.records.get(key) or {}
    if not job.get("request", {}).get("evaluate_valid") or job.get("evaluation", {}).get("state") != "complete":
        return
    archive = manager.folder / key / "evaluation"
    if archive.resolve() != archive:
        raise ValueError("이전 평가 결과의 저장 경로를 확인하세요.")
    if archive.is_dir():
        return
    archive.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix=".preserving-", dir=archive.parent) as temporary:
        staged = Path(temporary) / "evaluation"
        try:
            hashes = _files(source, request)
        except (FileNotFoundError, ValueError, KeyError, TypeError):
            # A missing or corrupt original cannot be served under the identity of its replacement.
            staged.mkdir()
            write_json(staged / "result.json", {"state": "failed", "error": "기존 평가 결과의 무결성을 확인할 수 없습니다."})
        else:
            _copy_files(source, staged, hashes)
        _publish_output(staged, archive)
    inventory_changed(manager.store, "training", key)


def publish_result(source, target, request):
    # Build the whole replacement on the model filesystem before touching its old result.
    if target.resolve() != target:
        raise ValueError("평가 결과의 저장 경로를 확인하세요.")
    with TemporaryDirectory(prefix=".evaluating-", dir=target.parent) as tmp:
        directory = Path(tmp)
        replacement = directory / "complete"
        copy_result(source, replacement, request)
        if target.exists():
            known = {"result.json", "attitude.npz", "sensor.npz", "attitude.partial", "sensor.partial"}
            for path in target.iterdir():
                if path.resolve() != path or not path.is_file() or (
                        path.name not in known and not path.match(".result.json.*.tmp")):
                    raise ValueError("평가 폴더에 기존 결과 외의 파일이 있습니다.")
            old = directory / "prior"
            target.rename(old)
            try:
                _publish_output(replacement, target)
            except BaseException:
                old.rename(target)
                raise
        else:
            _publish_output(replacement, target)


def _source(store, expected, kind, key):
    if kind != expected.get("kind") or not isinstance(key, str):
        raise ValueError("모델의 원본 학습 자료를 선택하세요.")
    try:
        with training_source(store, kind, key, evaluation_fingerprint=expected.get("fingerprint")) as (source, _, _):
            if source["fingerprint"] == expected.get("fingerprint"):
                return source
    except (FileNotFoundError, KeyError):
        pass
    if kind == "collection":
        from .collections import get_collection, list_collections
        for entry in list_collections(store):
            doc = get_collection(store, entry["id"])
            if matches_collection_fingerprint(store, doc, expected.get("fingerprint")):
                with training_source(store, kind, doc["id"], evaluation_fingerprint=expected["fingerprint"]) as (source, _, _):
                    if source["fingerprint"] == expected["fingerprint"]:
                        return source
    raise ValueError("모델과 일치하는 원본 학습 자료를 찾을 수 없습니다.")


def submit(manager, run_id, **settings):
    with getattr(manager.store, "registration", nullcontext)():
        return _submit(manager, run_id, **settings)


def _submit(manager, run_id, *, threads, force=False, source_kind=None, source_id=None, model_asset=None,
           checkpoint_sha256=None, job_id=None, cluster=None):
    if type(threads) is not int or threads < 1 or type(force) is not bool:
        raise ValueError("평가 스레드 수와 다시 평가할지 확인하세요.")
    key = job_id if job_id is not None else uuid4().hex
    if not isinstance(key, str) or not IDENTIFIER.fullmatch(key):
        raise ValueError("평가 작업 ID를 확인하세요.")
    run = model(manager, run_id, checkpoint_sha256)
    recorded = run.training_source or {}
    kind = source_kind or recorded.get("kind")
    source_key = source_id or recorded.get("id")
    request = dict(threads=threads, cache_mib=128, evaluate_valid=True, force=force, mode=run.kind,
                   profile=run.profile, model_asset=model_asset, checkpoint_sha256=run.checkpoint_sha256,
                   fingerprint=recorded.get("fingerprint"), manifest_sha256=run.manifest_sha256, split_sha256=run.split_sha256)
    options = getattr(run, "options", {})
    request.update({key: options[key] for key in SCALE_FIELDS if key in options})
    if any(key in options for key in SCALE_FIELDS):
        request["scale_usage"] = scale_usage(uses_cnn=(run.kind == "sensor" or run.sensor_nn) and options.get("gyro_nn") != "affine",
                                             uses_gain=run.kind != "sensor", fields=options)
    if options.get("start") in RECORDED_STARTS:
        request.update(start=options["start"], **initial_state_record(options["start"], options["initial_state"],
                                                                      uses_covariance=run.kind == "sensor"))
        if "gyro_nn" in options:
            request["gyro_nn"] = options["gyro_nn"]
    output = model_folder(manager, run_id) / "evaluation"
    with manager.lock, ExitStack() as pins:
        if job_id is not None and key in manager.records:
            existing = manager.records[key]
            if cluster:
                manager._check_attempt(existing, cluster)
            if existing.get("kind") != "evaluate_model" or existing["run_id"] != run_id:
                raise ValueError("이미 저장된 평가 작업의 모델이 다릅니다.")
            return manager.get(key)
        if manager.closing:
            raise ValueError("서버가 종료 중입니다.")
        if run_id.startswith("web_stage9/"):
            original = manager.records.get(run_id.split("/")[1])
            if original is not None and original["status"] != "done":
                raise ValueError("학습이 완료된 실행을 선택하세요.")
        last = manager.model_evaluations.get(run_id)
        previous = manager.records.get(last) if not force and cluster is None else None
        if previous and previous["request"]["checkpoint_sha256"] == run.checkpoint_sha256:
            if previous["status"] in ("running", "queued"):
                return manager.get(last)
        reuse = not force and matches(output, request)
        if (reuse and previous and previous["status"] == "done"
                and matches(manager._evaluation_directory(last), request)
                and sha256_file(output / "result.json") == sha256_file(manager._evaluation_directory(last) / "result.json")):
            return manager.get(last)
        source = dict(recorded, kind=kind, id=source_key) if reuse else _source(manager.store, recorded, kind, source_key)
        request.update(source_kind=source["kind"], source_id=source["id"])
        job = dict(id=key, name=run.label, run_id=run_id, kind="evaluate_model", status="queued", request=request,
                   source=source, evaluation=dict(state="queued", done=0, total=0), created_at=datetime.now(timezone.utc).isoformat())
        if cluster:
            job["cluster"] = dict(cluster)
        if not cluster and not reuse and source.get("asset_id"):
            resolver = getattr(manager.store, "asset_resolver", None)
            if resolver is None:
                raise ValueError("원본 학습 자료를 확인할 수 없습니다.")
            pins.enter_context(resolver.lease(source["asset_id"], source["kind"]))
            if model_asset:
                pins.enter_context(resolver.lease(model_asset, "training_result"))
        with TemporaryDirectory(prefix=".submitting-", dir=manager.folder) as temporary:
            staged = Path(temporary) / key
            staged.mkdir()
            if reuse:
                copy_result(output, staged / "evaluation", request)
                job.update(status="done", evaluation=manager._summary_at(staged / "evaluation"))
            write_json(staged / "job.json", job)
            _publish_output(staged, manager.folder / key)
        manager.records[key] = job
        manager.model_evaluations[run_id] = key
        inventory_changed(manager.store, "training", key)
        if not cluster and not reuse and source.get("asset_id"):
            manager.retain_inputs(key, pins)
        if not reuse and manager.pool is not None:
            manager.pool.submit(manager._run, key)
        return manager.get(key)
