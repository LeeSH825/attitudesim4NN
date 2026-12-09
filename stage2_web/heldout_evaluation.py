"""명시적으로 개봉한 고정 분할의 TEST 창을 평가하고 개봉 사실을 보존한다."""

from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from threading import Lock
from uuid import uuid4

from srcs.configs.paths import layout_for
from srcs.datasets.gracefo_synth import _locked_records
from srcs.datasets.metadata import sha256_file
from srcs.datasets.windows import profile_filename
from .filter_data import open_dataset, saved_file, validate_input_profiles
from .model_evaluation import model
from .runs import IDENTIFIER, read_json, write_json

_journal_lock = Lock()


def _directory(store):
    return saved_file(layout_for(store).runtime / "test-evaluations")


def _read_history(store, digest):
    journal = saved_file(_directory(store) / "openings.jsonl")
    with _journal_lock:
        if not journal.exists():
            return []
        with journal.open(encoding="utf-8") as stream:
            return [row for line in stream if (row := json.loads(line))["manifest_sha256"] == digest]


def opened_history(store, root, digest=None):
    records = _read_history(store, digest or sha256_file(saved_file(root / "manifest.json")))
    return [{key: row[key] for key in ("id", "opened_at", "run_id", "checkpoint_sha256", "result_path")}
            for row in records]


def saved_result(store, key):
    if not IDENTIFIER.fullmatch(key):
        raise ValueError("저장된 TEST 평가를 선택하세요.")
    return read_json(saved_file(_directory(store) / key / "result.json"))


def _append_opening(store, record):
    line = (json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    with _journal_lock, saved_file(_directory(store) / "openings.jsonl").open("ab") as stream:
        stream.write(line)
        stream.flush()
        os.fsync(stream.fileno())


def _bundle(root, manifest):
    if (manifest.get("schema") != "bee-profile-data-v2" or manifest.get("satellite") not in ("GF1", "GF2")
            or manifest.get("data_kind") not in ("실측", "합성")):
        raise ValueError("TEST 평가에 쓸 GRACE-FO 실측 또는 합성 묶음을 선택하세요.")
    lock = saved_file(root / "split_lock.json").read_bytes()
    if sha256(lock).hexdigest() != manifest["split_sha256"]:
        raise ValueError("TEST 고정 분할의 SHA-256이 묶음 기록과 다릅니다.")
    lock = json.loads(lock)
    rows = [row for row in _locked_records(manifest, lock) if row["split"] == "TEST"]
    if not rows:
        raise ValueError("이 묶음에는 고정 분할에 지정된 TEST 창이 없습니다.")
    return rows


def preview(manager, dataset_id):
    with open_dataset(manager.store, dataset_id) as (root, manifest, _):
        rows = _bundle(root, manifest)
        digest = sha256_file(saved_file(root / "manifest.json"))
        history = opened_history(manager.store, root, digest)
        models = []
        for prefix, folder in (("web_stage9", manager.output), ("cluster", layout_for(manager.store).runs / "cluster")):
            for cfg in sorted(folder.glob("*/config.json")):
                key = cfg.parent.name
                if not IDENTIFIER.fullmatch(key):
                    continue
                try:
                    run = model(manager, prefix + "/" + key, None)
                except ValueError:
                    continue
                if run.gyro_nominal_hz == manifest["gyro_nominal_hz"]:
                    models.append(dict(run_id=run.id, label=run.label, checkpoint_sha256=run.checkpoint_sha256))
        return dict(manifest_sha256=digest, windows=len(rows), models=models, openings=history)


def _test_data(root, profile, selected, timing_input):
    from srcs.training.data import TrainingData, with_dt_input

    class OpenedWindows(TrainingData):
        def _window_source(self, window_id):
            if window_id not in selected:
                return super()._window_source(window_id)
            row = self._records[window_id]
            if self._splits[window_id] != "TEST" or row != selected[window_id]:
                raise ValueError("개봉한 TEST 창과 묶음의 고정 분할이 다릅니다.")
            return row, self.path

    return with_dt_input(OpenedWindows(root, profile, cache_mib=128), timing_input)


def _check_paths(root, rows, profile):
    for row in rows:
        folder = Path("windows") / f"{row['id']:04d}"
        entries = ((row["truth"], "truth.npz"), (row["field"], "field_reference.npz"),
                   (row["profiles"][profile]["path"], profile_filename(profile)))
        for relative, name in entries:
            if relative != (folder / name).as_posix():
                raise ValueError("TEST 창의 파일 위치가 창 번호 및 프로파일과 다릅니다.")
            saved_file(root / relative)


def evaluate(manager, request):
    from srcs.training.options import checkpoint_options, options_for_record, validate_checkpoint_timing
    from srcs.filters.split_gain import load_gain
    from srcs.sensors.calibration import load_sensor
    from .valid_evaluation import _measure
    import torch

    if request.get("confirm_test") is not True:
        raise ValueError("TEST 평가를 시작하려면 ‘TEST 창을 엽니다’를 확인하세요.")
    fields = {"confirm_test", "dataset_id", "manifest_sha256", "run_id", "checkpoint_sha256"}
    if set(request) != fields or any(not isinstance(request[k], str) or not request[k] for k in fields - {"confirm_test"}):
        raise ValueError("개봉할 묶음과 학습을 마친 모델 하나를 선택하세요.")
    run = model(manager, request["run_id"], request["checkpoint_sha256"])
    payload = run.path.read_bytes()
    if sha256(payload).hexdigest() != run.checkpoint_sha256:
        raise ValueError("선택한 체크포인트가 변경됐습니다. 모델을 다시 선택하세요.")
    saved = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
    cfg = read_json(saved_file(run.path.parent / "config.json"))
    options = checkpoint_options(saved, config=cfg)
    settings = options_for_record(options, config=cfg)
    gain = load_gain(BytesIO(payload), allow_mag_gate=True, allow_diagnostic=True) if run.kind == "split" else None
    sensor = load_sensor(BytesIO(payload)) if run.sensor_nn else None
    with open_dataset(manager.store, request["dataset_id"]) as (root, manifest, _):
        digest = sha256_file(saved_file(root / "manifest.json"))
        if digest != request["manifest_sha256"]:
            raise ValueError("선택한 묶음이 변경됐습니다. TEST 평가 묶음을 다시 선택하세요.")
        rows = _bundle(root, manifest)
        profiles = manifest["profile_sigmas"]
        if len(profiles) != 1:
            raise ValueError("고정된 센서 프로파일 한 개를 가진 GRACE-FO 묶음을 선택하세요.")
        profile, = profiles
        validate_input_profiles(manifest, profile, profile)
        validate_checkpoint_timing(saved, manifest["gyro_nominal_hz"], options.get("gyro_dt_input"))
        _check_paths(root, rows, profile)
        selected = {row["id"]: row for row in rows}
        ids = list(selected)
        metadata = {i: dict(dataset_id=request["dataset_id"], epoch_utc=r["t0_utc"]) for i, r in selected.items()}
        key = uuid4().hex
        folder = _directory(manager.store) / key
        folder.mkdir(parents=True)
        result_file = folder / "result.json"
        record = dict(id=key, split="TEST", opened_at=datetime.now(timezone.utc).isoformat(),
                      run_id=run.id, checkpoint_sha256=run.checkpoint_sha256, model=run.label,
                      dataset_id=request["dataset_id"], dataset_name=manifest["name"], manifest_sha256=digest,
                      split_sha256=manifest["split_sha256"], result_path=str(result_file),
                      data_kind=manifest["data_kind"], satellite=manifest["satellite"],
                      profile=profile, profile_sigmas=profiles[profile], options=settings,
                      training_config=cfg, method=run.kind, threads=torch.get_num_threads(), windows=len(ids))
        write_json(result_file, dict(record, state="opened"))
        try:
            _append_opening(manager.store, record)
            data = _test_data(root, profile, selected, options.get("gyro_dt_input"))
            stats = _measure(data, ids, metadata, gain=gain, sensor=sensor, norm=saved["norm"] if sensor else None,
                             folder=folder, compact=True, start=options["start"], initial_state=options.get("initial_state"),
                             agreement_ids=ids[:2])
            files = ["attitude.npz"] + (["sensor.npz"] if sensor else [])
            result = dict(record, state="complete", window_ids=ids, **stats,
                          output_sha256={name: sha256_file(folder / name) for name in files})
            write_json(result_file, result)
        except Exception as exc:
            write_json(result_file, dict(record, state="failed", error=str(exc)))
            raise
        return result
