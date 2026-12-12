"""선정된 가중치로 원본 자료의 TEST를 평가하고 파일을 열기 전에 개봉을 기록한다."""

from contextlib import ExitStack, contextmanager, nullcontext
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from threading import Lock, RLock
from time import monotonic
from uuid import uuid4

from srcs.configs.paths import layout_for
from srcs.datasets.gracefo_synth import _locked_records
from srcs.datasets.metadata import sha256_file
from srcs.datasets.windows import profile_filename
from .filter_data import (dataset_candidates, open_dataset, recorded_start_metadata, saved_file,
                          validate_input_profiles)
from .collections import CollectionConflictError, list_collections, read_collection, verify_member
from .stage9_sources import matches_collection_fingerprint, matches_collection_metadata
from .model_evaluation import model
from .runs import IDENTIFIER, read_json, write_json

_journal_lock = Lock()
_evaluation_lock = RLock()
_results_lock = RLock()


def _directory(store):
    return saved_file(layout_for(store).runtime / "test-evaluations")


def result_folder(store, key):
    if not isinstance(key, str) or not IDENTIFIER.fullmatch(key):
        raise ValueError("저장된 TEST 평가를 선택하세요.")
    folder = saved_file(_directory(store) / key)
    previous = saved_file(folder.with_name(".arrays-previous-" + key))
    with _results_lock:
        if previous.exists():
            if folder.exists():
                shutil.rmtree(previous)
            else:
                previous.rename(folder)
    return folder


def test_arrays_folder(store, test_id):
    """창별 그래프 자료가 모두 게시된 결과 폴더를 연다."""
    with _results_lock:
        result = saved_result(store, test_id)
        if result.get("state") != "complete" or result.get("arrays", {}).get("state", "local") != "local":
            raise ValueError(result.get("arrays", {}).get("detail") or "그래프 자료를 먼저 가져오세요.")
        return result_folder(store, test_id)


def _read_history(store, digest):
    journal = saved_file(_directory(store) / "openings.jsonl")
    with _journal_lock:
        if not journal.exists():
            return []
        with journal.open(encoding="utf-8") as stream:
            return [row for line in stream if (row := json.loads(line))["manifest_sha256"] == digest
                    or digest in row.get("member_manifests", {}).values()]


def opened_history(store, root, digest=None):
    records = _read_history(store, digest or sha256_file(saved_file(root / "manifest.json")))
    fields = ("id", "opened_at", "run_id", "checkpoint_sha256", "result_path", "collection_id", "window_id",
              "evaluated_by", "received_at")
    history = [{key: row[key] for key in fields if key in row} for row in records]
    for row in history:
        try:
            result = saved_result(store, row["id"])
        except (FileNotFoundError, ValueError, KeyError):
            continue
        if result.get("state") == "complete":
            row["arrays"] = result["arrays"]
    return history


def saved_result(store, key):
    with _results_lock:
        result = read_json(saved_file(result_folder(store, key) / "result.json"))
    if result.get("state") == "complete":
        result.setdefault("arrays", {"state": "local"})
    return result


def _append_opening(directory, record):
    directory.mkdir(parents=True, exist_ok=True)
    line = (json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    with _journal_lock, saved_file(directory / "openings.jsonl").open("ab") as stream:
        stream.write(line)
        stream.flush()
        os.fsync(stream.fileno())


def _bundle(root, manifest):
    lock_bytes = saved_file(root / "split_lock.json").read_bytes()
    if manifest.get("split_sha256") and sha256(lock_bytes).hexdigest() != manifest["split_sha256"]:
        raise ValueError("TEST 고정 분할의 SHA-256이 묶음 기록과 다릅니다.")
    lock = json.loads(lock_bytes)
    if manifest.get("schema") == "bee-profile-data-v2":
        _locked_records(manifest, lock)
    ids = lock["test"]
    rows = {r["id"]: r for r in manifest["records"] if r["split"] == "TEST"}
    if len(ids) != len(set(ids)) or set(ids) != set(rows):
        raise ValueError("TEST 창 번호와 묶음의 고정 분할 기록이 다릅니다.")
    return [rows[i] for i in ids]


def _collection_member(doc, member, root, manifest):
    dataset = member["id"]
    verify_member(doc, dataset, manifest, root, split="TEST")
    rows = {r["id"]: r for r in manifest["records"]}
    chosen = []
    for window in member["windows"]:
        row = rows[window["id"]]
        if (row["split"] == "GUARD" or (row["start_s"], row["end_s"]) !=
                (window["start_s"], window["end_s"])):
            raise ValueError("선택한 TEST 창의 경계와 원본 저장 기록이 다릅니다.")
        chosen.append(row)
    return dataset, root, manifest, chosen, member["epoch_utc"]


def _cached_member_folder(root, member):
    from .cluster.artifacts import validate_path

    dataset = validate_path(member["id"])
    if "/" in dataset:
        raise ValueError("TEST 멤버 경로를 확인하세요.")
    return saved_file(root / "members" / dataset)


def _cached_test_members(root, doc):
    members = []
    for member in doc["members"]:
        if member["split"] == "TEST":
            folder = _cached_member_folder(root, member)
            part = _collection_member(doc, member, folder, read_json(saved_file(folder / "manifest.json")))
            if part[3]:
                members.append(part)
    return members


@contextmanager
def _source(store, kind, key):
    # TEST 배열은 원본 자료가 있는 앱에서만 읽는다.
    with ExitStack() as pins:
        if kind == "dataset":
            root, manifest, info = pins.enter_context(open_dataset(store, key))
            if info.get("source") == "cluster_cache":
                raise ValueError("TEST 평가는 원본 데이터가 있는 컴퓨터에서 실행하세요.")
            rows = _bundle(root, manifest)
            digest = sha256_file(saved_file(root / "manifest.json"))
            name = manifest.get("name") or info["label"]
            members = [(key, root, manifest, rows, read_json(root / "split_lock.json").get("epoch_utc"))]
        elif kind == "collection":
            doc = pins.enter_context(read_collection(store, key))
            name = doc["name"]
            digest = sha256_file(saved_file(layout_for(store).collections / key / "manifest.json"))
            members = []
            for member in doc["members"]:
                if member["split"] != "TEST":
                    continue
                dataset = member["id"]
                root, manifest, info = pins.enter_context(open_dataset(store, dataset))
                if info.get("source") == "cluster_cache":
                    raise ValueError("TEST 평가는 원본 데이터가 있는 컴퓨터에서 실행하세요.")
                part = _collection_member(doc, member, root, manifest)
                if part[3]:
                    members.append(part)
        else:
            raise ValueError("TEST 평가를 할 데이터 또는 묶음 버전을 선택하세요.")
        if not any(rows for _, _, _, rows, _ in members):
            raise ValueError("이 데이터에는 TEST 창이 없어 최종 평가를 할 수 없습니다.")
        yield name, digest, members


@contextmanager
def cached_source(test_root, source, *, source_root=None):
    root = saved_file(Path(test_root))
    key = source["origin_local_id"]
    if source["kind"] == "dataset":
        path = saved_file(root / "manifest.json")
        digest = sha256_file(path)
        lock = saved_file(root / "split_lock.json")
        if digest != source["manifest_sha256"] or sha256_file(lock) != source["split_sha256"]:
            raise ValueError("노드 TEST 자료의 해시가 학습 원본과 다릅니다.")
        manifest = read_json(path)
        name = manifest.get("name") or source.get("label") or key
        members = [(key, root, manifest, _bundle(root, manifest), read_json(lock).get("epoch_utc"))]
    elif source["kind"] == "collection":
        path = saved_file(root / "collection.json")
        digest = sha256_file(path)
        if digest != sha256_file(saved_file(Path(source_root) / "manifest.json")):
            raise ValueError("노드 TEST 묶음이 학습에 사용한 묶음과 다릅니다.")
        doc = read_json(path)
        name, members = doc["name"], _cached_test_members(root, doc)
    else:
        raise ValueError("TEST 자료 종류를 확인하세요.")
    if not any(part[3] for part in members):
        raise ValueError("이 데이터에는 TEST 창이 없어 최종 평가를 할 수 없습니다.")
    yield name, digest, members


def preview(manager, dataset_id, kind="dataset"):
    with _source(manager.store, kind, dataset_id) as (name, digest, members):
        manifests = [m for _, _, m, _, _ in members]
        frequencies = {m.get("gyro_nominal_hz", 10) for m in manifests}
        profiles = set.intersection(*(set(m["profile_sigmas"]) for m in manifests))
        models = []
        for prefix, folder in (("web_stage9", manager.output), ("cluster", layout_for(manager.store).runs / "cluster")):
            for cfg in sorted(folder.glob("*/config.json")):
                if not IDENTIFIER.fullmatch(cfg.parent.name):
                    continue
                try:
                    run = model(manager, prefix + "/" + cfg.parent.name, None)
                except ValueError:
                    continue
                if frequencies == {run.gyro_nominal_hz}:
                    models.append(dict(run_id=run.id, label=run.label, checkpoint_sha256=run.checkpoint_sha256))
        return dict(manifest_sha256=digest, windows=sum(len(m[3]) for m in members), models=models,
                    profiles=sorted(profiles), openings=opened_history(manager.store, None, digest),
                    **recorded_start_metadata(manifests))


def _test_data(root, manifest, rows, profile, directory):
    """확정한 TEST 행만 노출하는 로컬 평가용 메타데이터 투영."""
    from srcs.training.data import TrainingData

    selected = {r["id"]: r for r in rows}

    class TestWindows(TrainingData):
        def _window_source(self, window_id):
            return selected[window_id], root

    ids = list(selected)
    lock = dict(train=[], valid=[], test=ids, guard=[], validation_selection_ids=[], window_s=manifest["window_s"])
    write_json(directory / "split_lock.json", lock)
    write_json(directory / "manifest.json", dict(manifest, records=rows,
                split_sha256=sha256_file(directory / "split_lock.json")))
    ds = TestWindows(directory, profile, cache_mib=0)
    if ds.mag_rate_hz == 1 and "gyro_nominal_hz" in manifest:
        from srcs.training.data import _verified_arrays
        first = rows[0]["profiles"][profile]
        ds.window_s = len(_verified_arrays(root, first["path"], first["sha256"], ("mag_t_s",))["mag_t_s"])
    # 창 하나의 추적 구간을 여러 번 자를 때 원본을 매번 다시 읽지 않는다.
    sample = max(ids, key=lambda i: selected[i].get("gyro_samples", 0))
    if manifest.get("schema") == "bee-profile-data-v2":
        size = ds._measured_cache_bytes(sample)
    else:
        size = sum(getattr(v, "nbytes", 0) for v in ds._read_window(sample).values())
    ds.cache_windows = min(len(ids), max(1, (128 << 20) // max(1, size)))
    ds._cached_window = lru_cache(maxsize=ds.cache_windows)(ds._read_window)
    return ds


def _check_paths(root, rows, profile):
    for row in rows:
        folder = Path("windows") / f"{row['id']:04d}"
        entries = ((row["truth"], "truth.npz"), (row["field"], "field_reference.npz"),
                   (row["profiles"][profile]["path"], profile_filename(profile)))
        for relative, name in entries:
            if relative != (folder / name).as_posix():
                raise ValueError("TEST 창의 파일 위치가 창 번호 및 프로파일과 다릅니다.")
            saved_file(root / relative)



def _require_final_selection(folder, best_round):
    if best_round is None or (folder / "web_result.json").is_file():
        # 센서 전용 파일은 사전학습과 검증이 모두 끝난 뒤 한 번 저장한다.
        return
    error = "학습이 끝나고 마지막 VALID 기록에서 체크포인트 선정이 확인된 실행을 선택하세요."
    try:
        lock = folder / ".training.lock"
        if lock.exists():
            with saved_file(lock).open("rb") as stream:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBRLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
        config = json.loads(saved_file(folder / "config.json").read_bytes())
        final, chosen, minimum = None, None, None
        with saved_file(folder / "validation.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                final = row["round"]
                if row["eligible"] and (minimum is None or row["mean_rms_deg"] < minimum):
                    chosen, minimum = final, row["mean_rms_deg"]
        if final != config["rounds"] or chosen != best_round:
            raise ValueError(error)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(error) from exc


def require_final_checkpoint(run):
    _require_final_selection(run.path.parent, run.best_round)
    return run


def _trained(manager, run_id, digest=None):
    job = manager.records.get(run_id.split("/")[-1], {}) if isinstance(run_id, str) else {}
    if isinstance(run_id, str) and run_id.startswith("web_stage9/") and job and job.get("status") != "done":
        raise ValueError("학습이 끝나고 체크포인트가 선정된 실행을 선택하세요.")
    if isinstance(run_id, str) and not run_id.startswith(("web_stage9/", "cluster/")):
        from .stage9_checkpoints import inspect_checkpoint
        parts = run_id.split("/")
        for part in parts:
            profile_filename(part)
        folder = saved_file(layout_for(manager.store).runs.joinpath(*parts))
        run = inspect_checkpoint(folder, identifier=run_id, web=False, expected_sha256=digest)
    else:
        run = model(manager, run_id, digest)
    return require_final_checkpoint(run)


class _OriginalUnavailable(ValueError):
    pass


def _origin(manager, run):
    recorded = run.training_source or {}
    if recorded.get("kind") == "collection":
        for item in list_collections(manager.store):
            with read_collection(manager.store, item["id"]) as doc:
                if matches_collection_fingerprint(manager.store, doc, recorded.get("fingerprint")):
                    path = saved_file(layout_for(manager.store).collections / item["id"] / "manifest.json")
                    return "collection", item["id"], sha256_file(path)
    else:
        for root, info, _ in dataset_candidates(manager.store):
            file = saved_file(root / "manifest.json")
            if file.is_file() and sha256_file(file) == run.manifest_sha256:
                if sha256_file(saved_file(root / "split_lock.json")) == run.split_sha256:
                    return "dataset", info["id"], run.manifest_sha256
    raise _OriginalUnavailable("체크포인트와 일치하는 원본 자료가 이 컴퓨터에 없습니다.")


def _model_parts(run):
    import torch
    from srcs.training.options import checkpoint_options, options_for_record
    from srcs.filters.split_gain import load_gain
    from srcs.sensors.calibration import load_sensor

    payload = run.path.read_bytes()
    if sha256(payload).hexdigest() != run.checkpoint_sha256:
        raise ValueError("선택한 체크포인트가 변경됐습니다. 모델을 다시 선택하세요.")
    saved = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
    cfg = read_json(saved_file(run.path.parent / "config.json"))
    options = checkpoint_options(saved, config=cfg)
    gain = load_gain(BytesIO(payload), allow_mag_gate=True, allow_diagnostic=True) if run.kind == "split" else None
    sensor = load_sensor(BytesIO(payload)) if run.sensor_nn else None
    record = options_for_record(options, config=cfg)
    return saved, cfg, dict(record, start=options["start"]), gain, sensor


def _summary(result):
    fields = ("id", "state", "split", "run_id", "checkpoint_sha256", "windows", "opened_at",
              "result_path", "rms_deg", "split_rms_deg", "mekf_rms_deg", "error", "fallback", "arrays")
    summary = {k: result[k] for k in fields if k in result}
    if result.get("state") == "complete":
        summary.setdefault("arrays", {"state": "local"})
    if result.get("evaluated_by"):
        summary["node_id"] = result["evaluated_by"]["node_id"]
    return summary


def latest(manager, run_id):
    run = _trained(manager, run_id)
    marker = saved_file(run.path.parent / "test-evaluation.json")
    empty = dict(state="missing", split="TEST", checkpoint_sha256=run.checkpoint_sha256)
    if not marker.is_file():
        if run_id.startswith("web_stage9/"):
            state = manager.records.get(run_id.split("/")[-1], {}).get("test_evaluation", {})
            if state.get("state") in ("queued", "running"):
                return dict(empty, state=state["state"])
        return empty
    status = read_json(marker)
    if status.get("checkpoint_sha256") != run.checkpoint_sha256:
        return empty
    if run_id.startswith("cluster/") and status.get("node_id") and status.get("state") == "complete":
        # 결과 폴더를 게시한 직후 앱이 종료됐으면 조회할 때 모델 표식도 갱신한다.
        with _results_lock:
            status = read_json(marker)
            if status.get("checkpoint_sha256") != run.checkpoint_sha256:
                return empty
            if status.get("state") == "complete" and status.get("node_id"):
                result = saved_result(manager.store, status["id"])
                if (result.get("local_run_id") == run_id and result["checkpoint_sha256"] == run.checkpoint_sha256
                        and status.get("arrays") != result["arrays"]):
                    status = dict(status, arrays=result["arrays"])
                    write_json(marker, status)
    if status.get("state") == "complete":
        status.setdefault("arrays", {"state": "local"})
    return status


@contextmanager
def _cpu_budget():
    import torch
    before = torch.get_num_threads()
    if before > 4:
        torch.set_num_threads(4)
    try:
        yield
    finally:
        if before > 4:
            torch.set_num_threads(before)


def _inputs(request, run, saved, options, members, *, check_paths=True):
    from srcs.training.options import RECORDED_STARTS, validate_checkpoint_timing
    from .evaluation_noise import resolve_noise

    inputs, windows = [], []
    for dataset, root, manifest, rows, epoch in members:
        profiles = manifest["profile_sigmas"]
        profile = request.get("profile") or (run.profile if run and run.profile in profiles else
                                             next(iter(profiles)) if len(profiles) == 1 else None)
        if profile not in profiles:
            raise ValueError("TEST 평가에 사용할 센서 프로파일을 선택하세요.")
        validate_input_profiles(manifest, profile, profile)
        if run:
            validate_checkpoint_timing(saved, manifest.get("gyro_nominal_hz", 10), options.get("gyro_dt_input"))
        start = options["start"]
        if start in RECORDED_STARTS and start not in recorded_start_metadata([manifest]).get("recorded_starts", []):
            raise ValueError("이 자료에서는 선택한 시작 자세를 사용할 수 없습니다.")
        noise = profiles[profile] if run else resolve_noise(request.get("raw_noise"), profiles, profile, profile)
        if check_paths:
            _check_paths(root, rows, profile)
        inputs.append((dataset, root, manifest, rows, epoch, profile, noise))
        windows.append([r["id"] for r in rows])
    identity = dict(member_manifests={m[0]: sha256_file(m[1] / "manifest.json") for m in inputs},
                    windows=sum(map(len, windows)), noise_by_dataset={m[0]: m[6] for m in inputs},
                    profile=inputs[0][5])
    if len(inputs) == 1:
        identity.update(profile_sigmas=inputs[0][6], split_sha256=sha256_file(inputs[0][1] / "split_lock.json"))
        identity.update({k: inputs[0][2][k] for k in ("data_kind", "satellite") if k in inputs[0][2]})
    return inputs, windows, identity


def _calculate(request, run, kind, key, digest, *, source, directory, marker=None, progress=None,
               evaluated_by=None, fallback=None):
    import torch
    from srcs.training.data import with_dt_input
    from srcs.training.options import RECORDED_STARTS, validate_initial_state
    from .valid_evaluation import _measure

    started = monotonic()
    if run:
        saved, cfg, options, gain, sensor = _model_parts(run)
        start = options["start"]
    else:
        start = request.get("start")
        if start not in {"direct", "raw60", *RECORDED_STARTS}:
            raise ValueError("원시 입력 MEKF에 사용할 시작 방식을 선택하세요.")
        initial = validate_initial_state(start, request.get("initial_state"))
        options = {"start": start}
        if initial is not None:
            options["initial_state"] = initial
        cfg, saved, gain, sensor = {}, {}, None, None

    with source as (name, actual, members):
        if digest != actual:
            raise ValueError("선택한 자료가 변경됐습니다. TEST 평가 자료를 다시 선택하세요.")
        inputs, windows, identity = _inputs(request, run, saved, options, members)
        ident = uuid4().hex
        folder = directory / ident
        folder.mkdir(parents=True)
        target = folder / "result.json"
        record = dict(id=ident, split="TEST", opened_at=datetime.now(timezone.utc).isoformat(),
                      run_id=run.id if run else "raw_mekf", checkpoint_sha256=run.checkpoint_sha256 if run else None,
                      model=run.label if run else "원시 입력 MEKF", dataset_id=key, source_kind=kind, dataset_name=name,
                      manifest_sha256=digest, member_manifests=identity.pop("member_manifests"),
                      result_path=str(target), options=options, training_config=cfg, method=run.kind if run else "raw_mekf",
                      threads=torch.get_num_threads(), **identity)
        if evaluated_by:
            import numpy as np
            record["evaluated_by"] = dict(evaluated_by, numpy=np.__version__, torch=str(torch.__version__),
                                          threads=record["threads"])
            # 원격 학습 노드의 결과 파일은 홈 PC로 보내므로 이 노드의 절대 경로를 싣지 않는다.
            # 홈 PC는 받을 때 자기 결과 파일 경로를 result_path로 기록한다.
            del record["result_path"]
        if fallback is not None:
            record["fallback"] = fallback
        if not run:
            record["raw_noise"] = request["raw_noise"]
        write_json(target, dict(record, state="opened"))
        try:
            _append_opening(directory, record)
            if marker:
                write_json(marker, _summary(dict(record, state="running")))
            parts, window_ids = [], []
            if progress:
                progress(0, record["windows"])
            for n, (dataset, root, manifest, rows, epoch, profile, noise) in enumerate(inputs):
                nested = len(inputs) > 1 or (evaluated_by and kind == "collection")
                dest = folder / f"member-{n}" if nested else folder
                dest.mkdir(exist_ok=True)
                ids = windows[n]
                metadata = {r["id"]: dict(dataset_id=dataset, epoch_utc=r.get("t0_utc") or
                            (datetime.fromisoformat(epoch) + timedelta(seconds=r["start_s"])).isoformat())
                            for r in rows}
                with TemporaryDirectory(dir=folder) as tmp:
                    ds = _test_data(root, manifest, rows, profile, Path(tmp))
                    ds = with_dt_input(ds, options.get("gyro_dt_input"))
                    ds.sigmas = noise
                    stats = _measure(ds, ids, metadata, gain=gain, sensor=sensor, norm=saved["norm"] if sensor else None,
                                     folder=dest, compact=True, start=start, initial_state=options.get("initial_state"),
                                     agreement_ids=ids[:2], progress=(
                                         (lambda done, _: progress(len(window_ids) + done, record["windows"]))
                                         if progress else None))
                hashes = {p.name: sha256_file(p) for p in dest.glob("*.npz")}
                parts.append(dict(dataset_id=dataset, windows=len(ids), window_ids=ids, **stats,
                                  output_sha256=hashes, directory=dest.relative_to(folder).as_posix()))
                window_ids.extend(ids)
            if len(parts) == 1:
                stats = parts[0]
            else:
                stats = {k: sum(p[k] * p["windows"] for p in parts) / len(window_ids)
                         for k in ("rms_deg", "mekf_rms_deg", "split_rms_deg") if k in parts[0]}
                if "gyro_correction_mean_abs_deg_s" in parts[0]:
                    from .valid_evaluation import combine_correction_means
                    stats["gyro_correction_mean_abs_deg_s"] = combine_correction_means(parts)
            result = dict(record, **{k:v for k,v in stats.items() if k not in ("dataset_id", "window_ids", "windows")})
            result.update(state="complete", window_ids=window_ids, members=parts)
            if evaluated_by:
                result["evaluated_by"] = dict(record["evaluated_by"], seconds=monotonic() - started)
            write_json(target, result)
            if marker:
                write_json(marker, _summary(result))
        except Exception as exc:
            result = dict(record, state="failed", error=str(exc))
            write_json(target, result)
            if marker:
                write_json(marker, _summary(result))
            raise
        return result


def _local_result(result):
    result["arrays"] = {"state": "local"}
    write_json(Path(result["result_path"]), result)
    return result


def evaluate_standalone(dataset, out):
    """명령줄이 끝난 뒤 원본 고정 분할과 최종 체크포인트를 대조하여 출력 폴더 안에서 평가한다."""
    from .stage9_checkpoints import inspect_checkpoint

    root, out = Path(dataset).resolve(), Path(out).resolve()
    run = inspect_checkpoint(out, identifier=out.name, web=False)
    require_final_checkpoint(run)
    manifest_path = saved_file(root / "manifest.json")
    lock_path = saved_file(root / "split_lock.json")
    if sha256_file(manifest_path) != run.manifest_sha256 or sha256_file(lock_path) != run.split_sha256:
        raise ValueError("선택한 체크포인트의 원본 manifest와 고정 분할 SHA-256이 일치해야 합니다.")
    manifest, lock = read_json(manifest_path), read_json(lock_path)
    if "collection_id" in lock or "source_manifests" in manifest:
        raise ValueError("학습용 투영에서는 TEST를 열 수 없습니다. 원본 자료가 있는 앱에서 평가하세요.")
    rows = _bundle(root, manifest)
    if not rows:
        raise ValueError("이 데이터에는 TEST 창이 없어 최종 평가를 할 수 없습니다.")
    _check_paths(root, rows, run.profile)
    for row in rows:
        if any(not (root / path).is_file() for path in
               (row["truth"], row["field"], row["profiles"][run.profile]["path"])):
            raise ValueError("이 컴퓨터에는 원본 TEST 창의 파일이 없습니다.")
    key, name = run.manifest_sha256, manifest.get("name") or root.name
    source = nullcontext((name, key, [(key, root, manifest, rows, lock.get("epoch_utc"))]))
    with _evaluation_lock, _cpu_budget():
        result = _calculate({}, run, "dataset", key, key, source=source, directory=out / "test-evaluations",
                            marker=out / "test-evaluation.json")
        return _summary(_local_result(result))


def evaluate(manager, request):
    if not isinstance(request, dict):
        raise ValueError("TEST 평가 입력을 확인하세요.")
    kind = request.get("source_kind", "dataset")
    key = request.get("source_id", request.get("dataset_id"))
    digest = request.get("manifest_sha256")
    allowed = {"source_kind", "source_id", "dataset_id", "manifest_sha256", "profile"}
    raw = request.get("method") == "raw_mekf"
    allowed.update(("method", "raw_noise", "start", "initial_state") if raw else ("run_id", "checkpoint_sha256"))
    if set(request) - allowed or not isinstance(key, str) or not isinstance(digest, str):
        raise ValueError("TEST 평가할 원본 자료와 실행 조건을 확인하세요.")
    if not raw and not isinstance(request.get("checkpoint_sha256"), str):
        raise ValueError("학습이 끝난 모델의 체크포인트 SHA-256을 지정하세요.")
    run = None if raw else _trained(manager, request.get("run_id"), request["checkpoint_sha256"])
    with _evaluation_lock, _cpu_budget():
        result = _calculate(request, run, kind, key, digest, source=_source(manager.store, kind, key),
                            directory=_directory(manager.store))
        return _local_result(result)


class NodeResultMismatch(ValueError):
    """원본 PC의 결과 기록에 남길 수 있는 대조 사유."""


def _pinned_identity(root, kind, asset_id):
    from .cluster.artifacts import TEST_COLLECTION, TEST_DATASET, TEST_WINDOWS_MANIFEST, read_asset_manifest
    from .cluster.cache_validation import confined, tree_files

    try:
        wire = confined(root, TEST_WINDOWS_MANIFEST).read_bytes()
    except FileNotFoundError:
        raise NodeResultMismatch("학습 작업에 고정한 TEST 창 자산 manifest가 없습니다.") from None
    if sha256(wire).hexdigest() != asset_id:
        raise NodeResultMismatch("TEST 창 자산 manifest의 해시가 학습 작업의 자산 ID와 다릅니다.")
    try:
        manifest = read_asset_manifest(wire, expected_asset_id=asset_id)
    except (ValueError, TypeError):
        raise NodeResultMismatch("고정한 TEST 창 자산 manifest의 형식이 올바르지 않습니다.") from None
    schema = {"dataset": TEST_DATASET, "collection": TEST_COLLECTION}.get(kind)
    if manifest["kind"] != "test_windows" or manifest["schema"] != schema:
        raise NodeResultMismatch("고정한 TEST 창 자산 manifest의 종류 또는 스키마가 학습 원본과 다릅니다.")
    declared = {row["path"]: row["sha256"] for row in manifest["files"]}
    checked = {}
    for name in tree_files(root) - {TEST_WINDOWS_MANIFEST}:
        if name not in declared:
            raise NodeResultMismatch("고정한 TEST 창 자산에 없는 신원 파일이 포함되었습니다.")
        checked[name] = sha256_file(confined(root, name))
        if checked[name] != declared[name]:
            raise NodeResultMismatch("신원 파일의 해시가 고정한 TEST 창 자산의 기록과 다릅니다.")
    required = {"manifest.json", "split_lock.json"} if kind == "dataset" else {"collection.json"}
    if not required.issubset(checked):
        raise NodeResultMismatch("고정한 TEST 자료 대조에 필요한 신원 파일이 없습니다.")
    return checked


def _frozen_members(root, source, result, test_windows_id):
    from .cluster.cache_validation import collection_document

    kind, key = source["kind"], source["origin_local_id"]
    if result.get("source_kind") != kind or result.get("dataset_id") != key:
        raise NodeResultMismatch("노드 TEST 자료 종류 또는 원본 ID가 학습 작업과 다릅니다.")
    hashes = _pinned_identity(root, kind, test_windows_id)
    if kind == "dataset":
        manifest_hash = hashes["manifest.json"]
        if manifest_hash != source["manifest_sha256"] or manifest_hash != result.get("manifest_sha256"):
            raise NodeResultMismatch("노드 TEST manifest 해시가 학습 작업과 다릅니다.")
        lock = saved_file(root / "split_lock.json")
        split_hash = hashes["split_lock.json"]
        if split_hash != source["split_sha256"] or split_hash != result.get("split_sha256"):
            raise NodeResultMismatch("노드 TEST 분할 해시가 학습 작업과 다릅니다.")
        manifest = read_json(root / "manifest.json")
        return [(key, root, manifest, _bundle(root, manifest), read_json(lock).get("epoch_utc"))]
    elif kind == "collection":
        if hashes["collection.json"] != result.get("manifest_sha256"):
            raise NodeResultMismatch("노드 TEST 묶음 manifest 해시가 결과와 다릅니다.")
        doc = collection_document(root, key, filename="collection.json")
        if any(f"members/{m['id']}/manifest.json" not in hashes for m in doc["members"] if m["split"] == "TEST"):
            raise NodeResultMismatch("고정한 묶음의 TEST 멤버 manifest가 없습니다.")

        def member_schema(member):
            path = saved_file(_cached_member_folder(root, member) / "manifest.json")
            if sha256_file(path) != member["manifest_sha256"]:
                raise NodeResultMismatch("노드 TEST 묶음의 VALID 멤버 manifest 해시가 다릅니다.")
            return read_json(path).get("schema")

        match = matches_collection_metadata(doc, source["fingerprint"], member_schema, current_from_counts=True)
        if match is False:
            raise NodeResultMismatch("노드 TEST 묶음 지문이 학습 작업과 다릅니다.")
        try:
            members = _cached_test_members(root, doc)
        except CollectionConflictError as exc:
            raise NodeResultMismatch(str(exc)) from exc
        by_id = {m["id"]: m for m in doc["members"]}
        for dataset, folder, manifest, _, _ in members:
            split_hashes = {h for h in (by_id[dataset].get("split_sha256"), manifest.get("split_sha256")) if h}
            if split_hashes and split_hashes != {sha256_file(saved_file(folder / "split_lock.json"))}:
                raise NodeResultMismatch("노드 TEST 묶음 멤버의 분할 해시가 다릅니다.")
        return members
    else:
        raise NodeResultMismatch("학습 작업의 원본 자료 종류를 확인할 수 없습니다.")


def _check_node_identity(result, manager, run, root, training_spec):
    from .cluster.artifacts import is_digest

    if result.get("checkpoint_sha256") != run.checkpoint_sha256:
        raise NodeResultMismatch("노드 TEST 체크포인트가 가져온 모델과 다릅니다.")
    try:
        kind, key, digest = _origin(manager, run)
    except _OriginalUnavailable:
        spec = training_spec() if training_spec else None
        if not spec or not is_digest(spec.get("inputs", {}).get("test_windows")):
            raise NodeResultMismatch("이 모델에 대응하는 조정자의 TEST 학습 작업 명세를 찾을 수 없습니다.")
        params = spec["params"]
        source = params["source"]
        kind, key = source["kind"], source["origin_local_id"]
        profile = params["training"]["profile"] if spec["kind"] == "train_single" else params["profile"]
        if result.get("profile") != profile:
            raise NodeResultMismatch("노드 TEST 프로파일이 학습 작업과 다릅니다.")
        if result["evaluated_by"]["node_id"] != spec["target_node_id"]:
            raise NodeResultMismatch("TEST를 평가한 노드가 학습 작업과 다릅니다.")
        try:
            members = _frozen_members(root, source, result, spec["inputs"]["test_windows"])
            saved, _, options, _, _ = _model_parts(run)
            inputs, windows, identity = _inputs({}, run, saved, options, members, check_paths=False)
        except NodeResultMismatch:
            raise
        except (KeyError, TypeError, OSError, ValueError, IndexError) as exc:
            raise NodeResultMismatch("노드 TEST 신원 파일의 멤버·창·고정 기록을 확인할 수 없습니다.") from exc
        original = False
    else:
        with _source(manager.store, kind, key) as (_, actual, members):
            if actual != digest or result.get("manifest_sha256") != digest or result.get("source_kind") != kind:
                raise NodeResultMismatch("노드 TEST 자료의 manifest가 원본과 다릅니다.")
            saved, _, options, _, _ = _model_parts(run)
            inputs, windows, identity = _inputs({}, run, saved, options, members)
        original = True
    parts = result["members"]
    if not isinstance(parts, list) or any(not isinstance(part, dict) for part in parts):
        raise NodeResultMismatch("노드 TEST 멤버 기록을 확인하세요.")
    expected_ids = [m[0] for m in inputs]
    if original and kind == "dataset" and len(parts) == 1:
        # 같은 manifest를 다른 로컬 ID로 등록한 소유 PC도 받을 수 있다.
        expected_ids = [parts[0]["dataset_id"]]
        for field in ("member_manifests", "noise_by_dataset"):
            identity[field] = {expected_ids[0]: identity[field][key]}
    keys = ["profile", "windows", "member_manifests", "noise_by_dataset"]
    if kind == "dataset" or (not original and len(inputs) == 1):
        keys.append("split_sha256")
    for key in keys:
        if result.get(key) != identity[key]:
            if original:
                raise NodeResultMismatch("노드 TEST 분할·프로파일·잡음 또는 멤버 자료가 원본과 다릅니다.")
            fields = dict(profile="프로파일", windows="창 개수", member_manifests="멤버 manifest",
                          noise_by_dataset="잡음", split_sha256="분할 해시")
            raise NodeResultMismatch(f"노드 TEST {fields[key]} 값이 고정 기록과 다릅니다.")
    if ([part["dataset_id"] for part in parts] != expected_ids
            or [part["window_ids"] for part in parts] != windows
            or [part["windows"] for part in parts] != list(map(len, windows))
            or result.get("window_ids") != [i for ids in windows for i in ids]):
        raise NodeResultMismatch("노드 TEST 창 목록이 원본과 다릅니다.")


def accept_node_result(manager, run_id, root, manifest, *, summary_asset_id, training_spec=None):
    """요약 자산과 모델의 평가 조건을 대조한 뒤 받은 PC에 등록한다."""
    from .cluster.cache_validation import check_limits, check_test_result, confined, tree_files
    from .jobs import _publish_output

    with _evaluation_lock, _results_lock:
        run = _trained(manager, run_id)
        check_limits(manifest)
        hashes = {row["path"]: row["sha256"] for row in manifest["files"]}
        if tree_files(root) != hashes.keys():
            raise NodeResultMismatch("노드 TEST 결과의 파일 목록이 다릅니다.")
        raw = confined(root, "result.json").read_bytes()
        if sha256(raw).hexdigest() != hashes["result.json"]:
            raise NodeResultMismatch("노드 TEST 결과 기록의 해시가 다릅니다.")
        for name, digest in hashes.items():
            if name != "result.json" and sha256_file(confined(root, name)) != digest:
                raise NodeResultMismatch("노드 TEST 신원 파일의 해시가 다릅니다.")
        result = json.loads(raw)
        if not isinstance(result, dict):
            raise ValueError("노드 TEST 결과 기록을 확인하세요.")
        check_test_result(result, hashes)
        ident = result["id"]
        author = result["evaluated_by"]
        if (not all(isinstance(author.get(k), str) and author[k] for k in ("app_version", "numpy", "torch"))
                or type(author.get("threads")) is not int or not 1 <= author["threads"] <= 4
                or author["threads"] != result.get("threads")
                or type(author.get("seconds")) not in (int, float) or not math.isfinite(author["seconds"])
                or author["seconds"] < 0 or not isinstance(result.get("opened_at"), str)
                or datetime.fromisoformat(result["opened_at"]).tzinfo is None):
            raise NodeResultMismatch("노드 TEST 실행 환경과 개봉 기록을 확인하세요.")
        _check_node_identity(result, manager, run, root / "identity", training_spec)
        directory = _directory(manager.store)
        directory.mkdir(parents=True, exist_ok=True)
        folder = result_folder(manager.store, ident)
        target = saved_file(folder / "result.json")
        marker = saved_file(run.path.parent / "test-evaluation.json")
        received = dict(result, result_path=str(target), received_at=datetime.now(timezone.utc).isoformat(),
                        arrays=dict(state="remote", node_id=author["node_id"]),
                        summary_asset_id=summary_asset_id, local_run_id=run.id)
        if folder.exists():
            previous = read_json(target)
            if (not previous.get("received_at") or not previous.get("arrays")
                    or previous != dict(received, received_at=previous["received_at"], arrays=previous["arrays"])):
                raise ValueError("같은 ID로 다른 TEST 결과가 이미 등록되었습니다.")
            received = previous
        else:
            with TemporaryDirectory(dir=directory) as tmp:
                staged = Path(tmp) / ident
                staged.mkdir()
                write_json(staged / "result.json", received)
                _publish_output(staged, folder)
        history = _read_history(manager.store, received["manifest_sha256"])
        seen = any(entry["id"] == ident for entry in history)
        if not seen:
            fields = ("id", "split", "opened_at", "checkpoint_sha256", "manifest_sha256", "member_manifests",
                      "dataset_id", "source_kind", "result_path", "evaluated_by", "received_at")
            _append_opening(directory, dict(run_id=run.id, **{k: received[k] for k in fields}))
        summary = _summary(received)
        if not marker.exists() or read_json(marker) != summary:
            write_json(marker, summary)
        return summary


def evaluate_run(manager, run_id, digest, *, automatic=False, fallback=None):
    with _evaluation_lock:
        run = _trained(manager, run_id, digest)
        if automatic and latest(manager, run_id).get("state") == "complete":
            return latest(manager, run_id)
        marker = saved_file(run.path.parent / "test-evaluation.json")
        try:
            try:
                kind, key, manifest = _origin(manager, run)
            except _OriginalUnavailable:
                job = manager.records.get(run_id.split("/")[-1], {}) if run_id.startswith("web_stage9/") else {}
                if automatic and "cluster" in job:
                    return dict(state="awaiting_return", split="TEST", checkpoint_sha256=run.checkpoint_sha256)
                raise
            with _cpu_budget():
                result = _calculate({}, run, kind, key, manifest, source=_source(manager.store, kind, key),
                                    directory=_directory(manager.store), marker=marker, fallback=fallback)
            return _summary(_local_result(result))
        except Exception as exc:
            if isinstance(exc, _OriginalUnavailable) and not automatic and run_id.startswith("cluster/"):
                previous = latest(manager, run_id)
                if previous["state"] == "complete" or previous.get("fallback"):
                    raise ValueError(previous.get("error") or str(exc)) from exc
            failure = dict(state="failed", split="TEST", checkpoint_sha256=run.checkpoint_sha256, error=str(exc))
            if fallback is not None:
                failure["fallback"] = fallback
            write_json(marker, failure)
            if automatic:
                return failure
            raise


def returned_model(runtime, run_id, *, fallback=None):
    """소유 PC에 모델이 돌아오면 학습 완료 기록과 원본을 확인한 후 평가한다."""
    manager = getattr(runtime, "training", None)
    if manager is None:
        return
    with _evaluation_lock:
        run = _trained(manager, run_id)
        cfg = read_json(run.path.parent / "config.json")
        if "run_settings" not in cfg and fallback is None:
            return
        if latest(manager, run_id)["state"] in ("complete", "running", "queued"):
            return
        try:
            _origin(manager, run)
        except _OriginalUnavailable:
            if fallback is not None:
                write_json(run.path.parent / "test-evaluation.json",
                           dict(state="failed", split="TEST", checkpoint_sha256=run.checkpoint_sha256,
                                fallback=fallback, error="이 PC에 원본 데이터가 없어 TEST를 계산할 수 없습니다."))
            return
        except ValueError:
            return
        if "run_settings" not in cfg:
            return
        args = {"fallback": fallback} if fallback is not None else {}
        if manager.pool is None:
            evaluate_run(manager, run_id, run.checkpoint_sha256, automatic=True, **args)
        else:
            write_json(run.path.parent / "test-evaluation.json",
                       dict(state="queued", split="TEST", checkpoint_sha256=run.checkpoint_sha256, **args))
            manager.pool.submit(evaluate_run, manager, run_id, run.checkpoint_sha256, automatic=True, **args)


def resume_imports(manager):
    for marker in (layout_for(manager.store).runs / "cluster").glob("*/test-evaluation.json"):
        if IDENTIFIER.fullmatch(marker.parent.name):
            status = read_json(saved_file(marker))
            if status.get("state") in ("queued", "running") and status.get("checkpoint_sha256"):
                manager.pool.submit(evaluate_run, manager, "cluster/" + marker.parent.name,
                                    status["checkpoint_sha256"], automatic=True, fallback=status.get("fallback"))
