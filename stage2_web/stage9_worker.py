"""서버와 분리한 CPU 프로세스에서 학습을 실행한다."""

import json
from pathlib import Path
import sys

from .training_readiness import import_cause, load_training


def run(directory):
    importing = True
    try:
        api = load_training()
        importing = False
        _train(directory, *api)
    except Exception as exc:
        failure = dict(error=str(exc) or type(exc).__name__, exception=type(exc).__name__)
        if importing:
            failure["cause"] = import_cause(exc)
        (directory / "error.json").write_text(json.dumps(failure, ensure_ascii=False), encoding="utf8")
        raise


def _train(directory, TrainingData, pretrain, train, option_fields):
    from srcs.datasets.metadata import write_json
    from srcs.training.options import MAG_GATE_FIELDS

    job = json.loads((directory / "worker.json").read_bytes())
    request = job["request"]
    ds = TrainingData(job["dataset"], request["profile"], cache_mib=request["cache_mib"],
                      member_roots=job["member_roots"] or None)
    ds.training_source = job["source"]
    if ds.training_source["kind"] == "dataset" and (
            ds.manifest_sha256 != ds.training_source["manifest_sha256"]
            or ds.split_sha256 != ds.training_source["split_sha256"]):
        raise ValueError("선택한 데이터셋의 manifest 또는 고정 분할이 변경되었습니다.")
    dest = Path(job["output"])
    common = {k: request[k] for k in ("threads", "batch")}
    common["options"] = option_fields(request, keep_start=True)
    common["record_web_options"] = "start" in request
    if request["mode"] == "sensor":
        pretrain(ds, dest, **common, pretrain_updates=request["pretrain_updates"])
        result = {}
    else:
        if "mag_gate_path" in job or any(k in request for k in ("mag_gate", "mag_gate_training", "mag_gate_sha256")):
            common["mag_gate"] = {k: request[k] for k in MAG_GATE_FIELDS if k in request}
            common["mag_gate_file"] = job.get("mag_gate_path")
            common["mag_gate_sha256"] = request.get("mag_gate_sha256")
            if (request.get("mag_gate") and request.get("mag_gate_training") in ("frozen", "finetune")
                    and "mag_gate_path" not in job and "mag_gate_sha256" not in request):
                common["pretrain_mag_gate"] = True
        stats = train(ds, dest, sensor_nn=request["mode"] != "raw", features=request["features"],
                      joint=request["mode"] == "joint", pretrained=job.get("pretrained_path"),
                      pretrained_sha256=request.get("pretrained_sha256"),
                      pretrain_updates=request["pretrain_updates"], **common,
                      **{k: request[k] for k in ("passes", "rounds", "warmup", "validate_every")})
        if stats["best_round"] is None:
            raise ValueError("검증에서 선택된 이득 가중치가 없습니다. warmup과 전체 라운드 수를 확인하세요.")
        result = {key: stats[key] for key in ("rounds", "best_round", "best_rms_deg")}
    config = json.loads((dest / "config.json").read_bytes())
    result.update(name=request["name"], selected_step=config["selected_step"], pretrain_updates=config["pretrain_updates"])
    if "run_settings" in config:
        result["run_settings"] = config["run_settings"]
    if getattr(ds, "requires_filter_scales", False) is True:
        result.update(gracefo=True, selected_validation_windows=config["selected_validation_windows"])
    if "start" in request:
        result.update(start=config["start"], gyro_nn=config["gyro_nn"])
    for key in ("gyro_cnn_scale_deg_s", "attitude_scale_deg", "scale_usage", "gyro_dt_input", "gyro_nominal_hz", "mag_rate_hz", "initial_state", "initial_state_usage", "attitude_source"):
        if key in config:
            result[key] = config[key]
    if job.get("record_checkpoint_sha256"):
        from srcs.datasets.metadata import sha256_file
        selected = "pretrain_selected.pt" if request["mode"] == "sensor" else "best.pt"
        from srcs.training.artifacts import load_checkpoint
        from srcs.training.options import validate_checkpoint_timing
        validate_checkpoint_timing(load_checkpoint(dest / selected), ds.gyro_nominal_hz, request.get("gyro_dt_input"))
        result["checkpoint_sha256"] = sha256_file(dest / selected)
    write_json(Path(job["result_path"]) if "result_path" in job else dest / "web_result.json", result)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
