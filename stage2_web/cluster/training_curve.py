"""Scientific values exported from completed web training logs."""
import json
import math

GATE_FILES = ("mag_gate_pretrained.pt", "mag_gate_pretrain.jsonl")

START_GATE_FILES = ("start_gate_pretrained.pt", "start_gate_pretrain.jsonl")
GATE_BUNDLES = (GATE_FILES, START_GATE_FILES)


def gate_artifacts(cfg):
    """설정에 기록된 배율 파일 묶음과 각 가중치의 해시를 확인한다."""
    bundles = {}
    if "mag_gate_file" in cfg:
        if cfg["mag_gate_file"] != GATE_FILES[0]:
            raise ValueError("실행 배율 파일 이름이 다릅니다.")
        bundles[GATE_FILES] = cfg.get("mag_gate_sha256")
    if cfg.get("start") == "trusted60" and "sensor_nn" in cfg:
        shared = cfg.get("start_gate_shared")
        files = GATE_FILES if shared else START_GATE_FILES
        digest = cfg.get("start_gate_sha256")
        if (type(shared) is not bool or cfg.get("start_gate_file") != files[0]
                or (shared and (files not in bundles or bundles[files] != digest))):
            raise ValueError("시작용 배율 파일 정보가 다릅니다.")
        bundles[files] = digest
    if any(not isinstance(digest, str) or len(digest) != 64 for digest in bundles.values()):
        raise ValueError("배율 파일 SHA-256이 필요합니다.")
    return bundles


def _numbers(row, fields):
    return {key: row[key] for key in fields if type(row.get(key)) in (float, int) and math.isfinite(row[key])}


def curve_bytes(directory, history, exists):
    curve = _numbers(history, ("selected_step", "selected_round"))
    for _, log_name in GATE_BUNDLES:
        gate_log = directory / log_name
        if exists(gate_log):
            with gate_log.open("rb") as stream:
                curve[gate_log.stem] = [_numbers(json.loads(line), ("cycle", "train_loss", "selection_loss"))
                                        for line in stream]
    for series in ("pretrain", "training", "validation"):
        points = curve[series] = []
        path = directory / (series + ".jsonl")
        if not exists(path):
            continue
        with path.open("rb") as stream:
            for line in stream:
                row = json.loads(line)
                if series == "pretrain" and "validation" in row:
                    values = _numbers(row["validation"], ("step", "value"))
                    if "value" in values:
                        values["validation"] = values.pop("value")
                elif series == "training":
                    values = _numbers(row, ("round", "loss"))
                    phases = [_numbers(p, ("objective", "att", "lg", "lm")) for p in row.get("phases", ())]
                    if phases and "objective" in phases[0]:
                        values.update(loss=phases[0]["objective"], phases=phases)
                elif series == "validation":
                    values = _numbers(row, ("round", "mean_rms_deg"))
                else:
                    values = _numbers(row, ("step", "objective", "lg", "lm"))
                if values:
                    points.append(values)
    return json.dumps(curve, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
