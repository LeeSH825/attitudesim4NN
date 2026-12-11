"""Small deterministic Stage 9 worker for the fast multi-node harness."""
import json
import os
from pathlib import Path
import time


def validate(data):
    for window in data.validation_ids:
        data.window(window)


def optimize(data):
    for window in data.ids("TRAIN"):
        data.window(window)


def run(directory):
    from checks.stage0_runtime import safe_state
    from srcs.datasets.metadata import sha256_file, write_json
    from srcs.filters.split_gain import build_gain
    from srcs.sensors.calibration import build_sensor
    from srcs.training import TrainingData
    from srcs.training.data import fit_norm
    from srcs.training.options import option_fields
    import torch

    directory = safe_state(directory)
    doc = json.loads((directory / "worker.json").read_bytes())
    output = safe_state(doc["output"])
    result_path = safe_state(doc["result_path"])
    roots = {name: str(safe_state(path)) for name, path in doc["member_roots"].items()}
    data = TrainingData(safe_state(doc["dataset"]), doc["request"]["profile"], cache_mib=0, member_roots=roots or None)
    request = doc["request"]
    (directory / "stub-start.json").write_text(json.dumps({"pid": os.getpid()}), encoding="ascii")
    control = safe_state(os.environ["ORBIT_STUDIO_STATE_DIR"]).parent
    mode = request["mode"]
    method = {"sensor": "c2", "raw": "c3", "frozen": "c5" if request["features"] else "c4",
              "joint": "c7" if request["features"] else "c6"}[mode]
    if (control / ("fail-" + method)).is_file():
        raise ValueError("시험 학습 프로세스 오류")
    deadline = time.monotonic() + 90
    while (control / ("hold-" + method)).is_file() and not (directory / "release-worker").is_file():
        if time.monotonic() > deadline:
            raise TimeoutError("시험 학습 대기 시간 초과")
        time.sleep(.05)
    options = option_fields(request, keep_start=True)
    torch.manual_seed(request.get("seed", 11))
    norm = fit_norm(data, gyro_nn=options.get("gyro_nn", "legacy"), gyro_dt_input=options.get("gyro_dt_input"),
                    filter_scales=options)
    optimize(data)
    validate(data)
    output.mkdir(parents=True)
    config = dict(dataset=dict(profile=request["profile"], manifest_sha256=data.manifest_sha256,
                               split_sha256=data.split_sha256), training_source=doc["source"],
                  window_s=data.window_s, selected_validation_windows=len(data.validation_ids),
                  selected_step=None if mode == "raw" else 1,
                  pretrain_updates=request.get("pretrain_updates") or 0)
    result = dict(name=request["name"], selected_step=config["selected_step"], pretrain_updates=config["pretrain_updates"])
    if doc.get("pretrained_path"):
        config["pretrained_sha256"] = sha256_file(safe_state(doc["pretrained_path"]))
        if config["pretrained_sha256"] != request["pretrained_sha256"]:
            raise ValueError("가중치 SHA-256 불일치")
    if mode == "sensor":
        checkpoint = dict(kind="stage9_pretrained_sensor", config=config, selected_step=1, norm=norm,
                          sensor=build_sensor(norm).state_dict())
        filename = "pretrain_selected.pt"
        (output / "pretrain.jsonl").write_text('{"step":1,"validation":{"step":1,"value":0.25}}\n', encoding="ascii")
    else:
        config.update(sensor_nn=mode != "raw", features=request["features"], joint=mode == "joint",
                      rounds=request["rounds"], warmup=request["warmup"])
        gain = build_gain(norm, context=request["features"], seed=options.get("seed", 11), options=options)
        checkpoint = dict(sensor=build_sensor(norm).state_dict() if config["sensor_nn"] else None,
                          norm=norm, gain=gain.state_dict(), round=1)
        filename = "best.pt"
        result.update(best_round=1, best_rms_deg=0.25, rounds=request["rounds"])
        (output / "validation.jsonl").write_text('{"round":1,"mean_rms_deg":0.25}\n', encoding="ascii")
        (output / "training.jsonl").write_text('{"round":1}\n', encoding="ascii")
    if options:
        config.update(options)
        checkpoint["options"] = options
    write_json(output / "config.json", config)
    torch.save(checkpoint, output / filename)
    if doc.get("record_checkpoint_sha256"):
        result["checkpoint_sha256"] = sha256_file(output / filename)
    write_json(result_path, result)


if __name__ == "__main__":
    import sys
    run(Path(sys.argv[1]))
