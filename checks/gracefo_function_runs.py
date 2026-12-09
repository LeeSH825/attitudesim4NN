"""시험 서버의 학습·워크벤치·VALID 비교 화면과 같은 요청으로 기능을 확인한다."""

from contextlib import contextmanager
import csv
import hashlib
import json
import math
from pathlib import Path
from time import monotonic, sleep
from urllib.parse import quote, urlencode
from uuid import uuid4


STATE = dict(attitude_std_deg=[.065, .027, .010], bias_rad_s=[0., 0., 0.],
             bias_std_rad_s=math.radians(1e-4), qb_rad2_s3=0.)
SCALES = dict(gyro_cnn_scale_deg_s=[2e-4] * 3, attitude_scale_deg=.2)
RAW_MAG_SIGMA = math.sqrt(sum(v*v for v in (.3305, .6877, .1555)) / 3)
METHODS = {"C2": "sensor", "C3": "raw", "C4": "frozen"}
JOBS = "/api/stage9/jobs"
EXPERIMENTS = "/api/experiments"


@contextmanager
def _step(report, name):
    record = {"name": name, "status": "running"}
    report.setdefault("run_steps", []).append(record)
    started = monotonic()
    try:
        yield record
        record["status"] = "passed"
    except Exception as exc:
        record.update(status="failed", error=str(exc))
        raise
    finally:
        record["elapsed_s"] = monotonic() - started


def _wait(client, path, accepted, record):
    record["id"] = accepted["id"]
    while True:
        job = client.get(path + "/" + quote(accepted["id"], safe=""))
        if job["status"] == "done" and not job.get("failed"):
            return job
        if job["status"] not in ("queued", "running"):
            raise RuntimeError(f"{job['id']} 작업을 마치지 못했습니다. {job.get('error') or job['status']}")
        sleep(.5)


def _source(client, work, identifier, kind):
    detail = client.get("/api/filter/datasets/" + quote(identifier, safe=""))
    info = detail["gracefo"]
    if info["data_kind"] != kind or info["satellite"] != "GF1" or len(detail["profiles"]) != 1:
        raise ValueError("GF1 실측과 같은 구간의 단일 프로파일 합성 묶음을 지정하세요.")
    valid = [row["id"] for row in detail["windows"] if row["split"] == "VAL"]
    lock = (work / "state/runtime/jobs" / identifier / "data/stage3/split_lock.json").read_bytes()
    if not valid or sorted(valid) != sorted(json.loads(lock)["valid"]):
        raise ValueError("화면의 VAL 창 번호와 고정 분할의 전체 VAL 창을 확인하세요.")
    profile = detail["profiles"][0]
    return dict(id=identifier, kind=kind, profile=profile, valid=valid,
                split_sha256=hashlib.sha256(lock).hexdigest(), noise=info["profile_sigmas"][profile])


def _training_request(source, method, threads):
    mode = METHODS[method]
    body = dict(source_kind="dataset", source_id=source["id"], profile=source["profile"], mode=mode,
                name=f"기능 확인 · {source['kind']} · {method}", batch=1, cache_mib=128,
                threads=threads, features=False, seed=11, start="nominal", initial_state=STATE, **SCALES)
    if mode != "raw":
        body.update(gyro_nn="legacy_uncapped", mag_nn="legacy", pretrain_updates=1)
    if mode != "sensor":
        body.update(passes=1, rounds=1, validate_every=1)
    return body


def _output(work, job):
    directory = work / "state" / "runs" / job["run_id"]
    if directory.resolve() != directory or not directory.is_relative_to(work / "state" / "runs"):
        raise ValueError("시험 서버가 반환한 학습 폴더를 확인하세요.")
    return directory


def _read(path):
    return json.loads(path.read_bytes())


def _training(client, work, source, method, threads, row):
    body = _training_request(source, method, threads)
    row["request"] = body
    job = _wait(client, JOBS, client.post(JOBS, body), row)
    directory = _output(work, job)
    filename = "pretrain_selected.pt" if method == "C2" else "best.pt"
    row.update(run_id=job["run_id"], checkpoint=str(directory / filename))
    if not (directory / filename).is_file():
        raise ValueError("선택한 학습 체크포인트가 없습니다.")
    # 원래 선택이 이미 저장된 가중치의 옵션으로도 전달됐는지 별도로 대조한다.
    from srcs.training.artifacts import load_checkpoint
    from srcs.training.options import checkpoint_options
    saved = load_checkpoint(directory / filename)
    config = _read(directory / "config.json")
    configs = [config, saved["options"], job["request"], job["result"]]
    required = dict(start="nominal", initial_state=STATE, **SCALES)
    if method != "C3":
        required["gyro_nn"] = "legacy_uncapped"
        row["mag_nn"] = checkpoint_options(saved, config=config)["mag_nn"]
        if body["mag_nn"] != "legacy" or row["mag_nn"] != body["mag_nn"]:
            raise ValueError("요청과 체크포인트의 자력계 보정 방식이 기존 방식인지 확인하세요.")
    for cfg in configs:
        if any(cfg.get(k) != value for k, value in required.items()):
            raise ValueError(f"{method} 실행의 모델·시작·단위 기록이 요청과 다릅니다.")
        if cfg.get("gyro_dt_input") is not None or cfg.get("mag_gate", "none") != "none":
            raise ValueError("시간 간격 입력과 자력계 배율을 끈 실행을 확인하세요.")
    valid = source["valid"]
    if (config["selected_validation_windows"] != len(valid) or job["source"]["validation_windows"] != len(valid)
            or config["dataset"]["split_sha256"] != source["split_sha256"]
            or job["source"]["split_sha256"] != source["split_sha256"]):
        raise ValueError("모델 선택에 사용한 VAL 창 수와 고정 분할 지문을 확인하세요.")
    row["model_selection_val_windows"] = config["selected_validation_windows"]
    row["fixed_val_ids"] = valid
    if method != "C2":
        validation = [json.loads(line)["ids"] for line in (directory / "validation.jsonl").read_bytes().splitlines()]
        if not validation or any(sorted(ids) != sorted(valid) for ids in validation):
            raise ValueError("학습 중 평가에 고정 분할의 전체 VAL 창을 사용해야 합니다.")
        row["model_selection_val_ids"] = validation[-1]
    return job


def _mekf(client, source, initial, record):
    body = dict(dataset=source["id"], initial=initial, initial_state=STATE,
                gyro_profile=source["profile"], mag_profile=source["profile"], baseline="mekf",
                gyro_model="none", mag_model="none", gyro_sigma_rad_s=source["noise"]["gyro_rad_s"],
                mag_sigma_uT=RAW_MAG_SIGMA, metrics_only=True)
    record.update(windows=[], request=body)
    for window in source["valid"]:
        result = client.post("/api/filter/run", dict(body, window=window))
        if not result.get("metrics"):
            raise ValueError("원시 입력 MEKF의 VAL 결과가 없습니다.")
        record["windows"].append(window)


def _native_evaluation(client, work, job, source, threads, row, *, force=False):
    body = dict(run_id=job["run_id"], threads=threads, force=force)
    accepted = client.post("/api/stage9/evaluations", body)
    result = _wait(client, JOBS, accepted, row)
    directory = _output(work, job) / "evaluation"
    doc = _read(directory / "result.json")
    if doc["state"] != "complete" or sorted(doc["window_ids"]) != sorted(source["valid"]):
        raise ValueError("독립 평가 결과의 VAL 창 번호를 확인하세요.")
    row.update(run_id=job["run_id"], result_path=str(directory / "result.json"), windows=len(doc["window_ids"]),
               val_ids=doc["window_ids"])
    if force and result.get("evaluation", {}).get("reused"):
        raise RuntimeError("다시 계산 요청이 기존 평가를 재사용했습니다.")
    return directory


def _experiment(client, target, jobs, record):
    payload = dict(name="기능 확인 · " + target["kind"] + " VAL", dataset_ids=[target["id"]],
                   ratios={"TRAIN": 0, "VALID": 100, "TEST": 0}, seed=11, group_overlaps=True)
    preview = client.post("/api/collections/preview", payload)
    collection = client.post("/api/collections", dict(payload, preview_token=preview["preview_token"]))
    query = dict(gyro_profile=target["profile"], mag_profile=target["profile"], weights_set="600s",
                 include_stage9="true", include_rule_gate="false", sigma_mode="bundle")
    matrix = client.get(EXPERIMENTS + "/matrix?" + urlencode(query))
    by_run = {item["stage9"]["id"]: item for item in matrix["conditions"]
              if item.get("stage9") and item["config"]["initial"] == "nominal" and not item["config"].get("rule_gate")}
    selected = [by_run[j["run_id"]] for j in jobs]
    body = dict(name=payload["name"], collection_id=collection["id"], split="VALID", workers=1,
                sigma_mode="bundle", conditions=selected, reference_id=selected[0]["id"])
    plan = client.post(EXPERIMENTS + "/preview", body)
    if plan["available_total"] != len(selected) * len(target["valid"]):
        raise ValueError(f"VALID 창과 조건 중 실행할 수 없는 항목이 있습니다. {plan.get('warnings')}")
    accepted = client.post(EXPERIMENTS, dict(body, request_id=uuid4().hex))
    experiment = _wait(client, EXPERIMENTS, accepted, record)
    result = client.get(EXPERIMENTS + "/" + experiment["id"] + "/results")
    completed = {(r["window_id"], r["condition_id"]) for r in result["rows"]
                 if r["status"] == "done" and r["dataset_id"] == target["id"]}
    expected = {(w, c["id"]) for w in target["valid"] for c in selected}
    if completed != expected:
        raise ValueError("모든 VAL 창과 선택한 체크포인트의 평가 결과가 필요합니다.")
    record.update(collection_id=collection["id"], windows=len(target["valid"]), run_ids=[j["run_id"] for j in jobs])
    return experiment["id"], {item["stage9"]["id"]: item["id"] for item in selected}


def _pair_csv(client, work, source_by_kind, experiments, target_run, record):
    endpoint = EXPERIMENTS + "/gracefo-pairs"
    choices = client.get(endpoint)["choices"]
    params = dict(metric="window_rmse_deg")
    for key, kind in (("measured", "실측"), ("synthetic", "합성")):
        experiment_id, conditions = experiments[kind]
        identity = [experiment_id, source_by_kind[kind]["id"], conditions[target_run]]
        params[key] = next(c["id"] for c in choices if json.loads(c["id"]) == identity)
    query = "?" + urlencode(params)
    pairs = client.get(endpoint + query)
    if {row["window_id"] for row in pairs["rows"]} != set(source_by_kind["실측"]["valid"]):
        raise ValueError("짝 비교 행의 창 번호가 원본 VAL 분할과 다릅니다.")
    csv_path = work / "gracefo_valid_pairs.csv"
    csv_path.write_bytes(client.bytes(endpoint + ".csv" + query))
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    if [line[0] for line in rows[1:1+len(pairs["rows"])]] != [str(r["window_id"]) for r in pairs["rows"]]:
        raise ValueError("내려받은 CSV에 짝 비교의 VAL 창이 누락되었습니다.")
    record.update(csv_path=str(csv_path), windows=len(pairs["rows"]))


def _array_hashes(path):
    import numpy as np
    with np.load(path, allow_pickle=False) as file:
        result = {}
        for key in file.files:
            array = file[key]
            result[key] = (array.dtype.str, array.shape, hashlib.sha256(array.tobytes()).hexdigest())
        return result


def _check_records(work, source, method, job):
    from srcs.training.artifacts import load_checkpoint
    directory = _output(work, job)
    filename = "pretrain_selected.pt" if method == "C2" else "best.pt"
    checkpoint = load_checkpoint(directory / filename)
    docs = {"실행 기록": job, "config.json": _read(directory / "config.json"), filename: checkpoint,
            "학습 결과": _read(directory / "web_result.json"),
            "VALID 결과": _read(directory / "evaluation" / "result.json")}
    expected = dict(start="nominal", seed=11, mag_nn="legacy", mag_gate="none", **STATE, **SCALES,
                    **source["noise"], profile=source["profile"], data_kind=source["kind"])
    if method != "C3":
        expected["gyro_nn"] = "legacy_uncapped"
    report = {}
    for name, doc in docs.items():
        fields = {}
        def visit(mapping, prefix):
            for k, v in mapping.items():
                if k == "seed" and prefix not in ("", "request.", "options.", "config."):
                    continue
                if k in expected and isinstance(v, (str, list, int, float)) and v == expected[k]:
                    fields.setdefault(k, prefix + k)
                # 가중치·옵티마이저 텐서에는 설정 메타데이터가 없다.
                if isinstance(v, dict) and k not in ("gain", "sensor", "optimizers"):
                    visit(v, prefix + k + ".")
        visit(doc, "")
        report[name] = dict(present=fields, missing=sorted(expected.keys() - fields.keys()),
                            omitted_means_off=["gyro_dt_input", "mag_gate"])
        provenance = doc.get("gracefo", {})
        if isinstance(provenance, dict) and provenance.get("data_kind") == "합성" and "seed" in provenance:
            report[name]["generation_seed"] = {"field": "gracefo.seed", "value": provenance["seed"]}
    return report


def run_checks(client, work, measured_id, synthetic_id, threads, report):
    work = Path(work)
    sources = {k: _source(client, work, identifier, k) for k, identifier in (("실측", measured_id), ("합성", synthetic_id))}
    jobs = {}
    for kind, source in sources.items():
        for method in METHODS:
            with _step(report, f"{kind} {method} 학습") as row:
                jobs[kind, method] = _training(client, work, source, method, threads, row)
            if kind == "실측" and method == "C2":
                report["first_training_s"] = row["elapsed_s"]
    for kind, source in sources.items():
        for initial in ("nominal", "reference_first"):
            with _step(report, f"{kind} 원시 MEKF {initial}") as row:
                _mekf(client, source, initial, row)
    for (kind, method), job in jobs.items():
        with _step(report, f"{kind} {method} 원본 VAL 평가") as row:
            _native_evaluation(client, work, job, sources[kind], threads, row)
    experiments = {}
    for kind in sources:
        methods = METHODS if kind == "실측" else ("C3",)
        with _step(report, f"합성 모델 → {kind} VAL 실험 비교") as row:
            experiments[kind] = _experiment(client, sources[kind], [jobs["합성", m] for m in methods], row)
    with _step(report, "동일한 합성 C3 모델의 실측·합성 VAL 짝 비교") as row:
        _pair_csv(client, work, sources, experiments, jobs["합성", "C3"]["run_id"], row)
        report["paired_csv"] = row["csv_path"]
    first = jobs["실측", "C3"]
    directory = _output(work, first)
    with _step(report, "실측 C3 같은 요청으로 다시 학습") as row:
        row["compared_to"] = first["run_id"]
        repeated = _training(client, work, sources["실측"], "C3", threads, row)
        files = ("best.pt", "training.jsonl", "validation.jsonl")
        second = _output(work, repeated)
        row["identical_files"] = {name: (second / name).read_bytes() == (directory / name).read_bytes() for name in files}
        if repeated["run_id"] == first["run_id"] or not all(row["identical_files"].values()):
            raise ValueError("새 실행 ID의 C3 체크포인트 또는 학습 기록이 첫 학습과 다릅니다.")
    with _step(report, "실측 C3 VALID 강제 재계산") as row:
        row["force"] = True
        path = directory / "evaluation" / "attitude.npz"
        before = _array_hashes(path)
        _native_evaluation(client, work, first, sources["실측"], threads, row, force=True)
        row["identical_arrays"] = before == _array_hashes(path)
        if not row["identical_arrays"]:
            raise ValueError("같은 모델의 강제 재계산에서 VALID 결과 배열이 달라졌습니다.")
    with _step(report, "실행별 화면 설정 기록 대조") as row:
        row["artifacts"] = {f"{kind} {method}": _check_records(work, sources[kind], method, job)
                            for (kind, method), job in jobs.items()}
