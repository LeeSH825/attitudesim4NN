"""Scientific values exported from completed web training logs."""
import json
import math


def _numbers(row, fields):
    return {key: row[key] for key in fields if type(row.get(key)) in (float, int) and math.isfinite(row[key])}


def curve_bytes(directory, history, exists):
    curve = _numbers(history, ("selected_step", "selected_round"))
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
