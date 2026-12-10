"""Read the scientific measurements available for one training run."""
import json
import math

from srcs.configs.paths import layout_for
from .runs import IDENTIFIER


MAX_POINTS = 4096
SERIES = ("pretrain", "training", "validation")
METRICS = ("objective", "att", "lg", "lm", "ld", "gradient_norm", "clip", "branch")


def _numbers(row, fields):
    return {k: row[k] for k in fields if type(row.get(k)) in (int, float) and math.isfinite(row[k])}


def _point(series, row):
    if series in ("mag_gate_pretrain", "start_gate_pretrain"):
        return _numbers(row, ("cycle", "train_loss", "selection_loss"))
    if series == "pretrain":
        if isinstance(row.get("validation"), dict):
            value = row["validation"]
            return {"step": value["step"], "validation": value["value"]}
        return _numbers(row, ("step", "validation", *METRICS))
    if series == "training":
        point = _numbers(row, ("round", "loss"))
        phases = []
        for phase in row.get("phases", []):
            values = _numbers(phase, METRICS)
            if phase.get("phase") in ("gain", "sensor"):
                values["phase"] = phase["phase"]
            phases.append(values)
        if phases:
            point["phases"] = phases
            if "objective" in phases[0]:
                point["loss"] = phases[0]["objective"]
        return point
    return {k: row[k] for k in ("round", "mean_rms_deg", "window_rms_deg", "eligible") if k in row}


def _rows(path):
    if not path.exists():
        return
    with path.open("rb") as stream:
        for line in stream:
            try:
                yield json.loads(line)
            except (ValueError, UnicodeDecodeError):
                if line.endswith(b"\n"):
                    raise ValueError("학습 로그의 행을 읽을 수 없습니다.") from None
                return  # The worker can be writing its final line during this request.


def _extrema(points, group):
    # Each branch and phase has its own scale. A sensor gradient spike can occur with flat gain loss.
    extrema = {}
    for i in group:
        row = points[i]
        for p, values in enumerate(row.get("phases") or [row]):
            channel = (values.get("phase", p), values.get("branch"))
            for name in ("gradient_norm", "objective", "clip", "att", "lg", "lm", "ld", "loss"):
                value = values.get(name)
                if value is None:
                    continue
                key = name, channel
                if key not in extrema:
                    extrema[key] = [value, i, value, i]
                low, _, high, _ = extrema[key]
                if value < low:
                    extrema[key][0:2] = [value, i]
                if value > high:
                    extrema[key][2:4] = [value, i]
    # Visit channels together before moving to the next quantity when the caller has a tiny budget.
    for name in ("gradient_norm", "clip", "objective", "loss", "att", "lg", "lm", "ld"):
        for (field, _), (_, low, _, high) in extrema.items():
            if field == name:
                yield from ((high, low) if field == "gradient_norm" else (low, high))


def _reduce(points, key, metric, selected, limit):
    """Keep measured extrema in time buckets, exact selections and all validation rows."""
    samples = [i for i, row in enumerate(points) if metric in row]
    if len(samples) <= limit:
        return points
    keep = {samples[0]}
    if limit > 1:
        keep.add(samples[-1])
    budget = limit - len(keep)
    buckets = max(1, budget // 16)
    for b in range(buckets):
        start, end = b * len(samples) // buckets, (b + 1) * len(samples) // buckets
        allowance = (b + 1) * budget // buckets - b * budget // buckets
        if not allowance:
            continue
        for i in _extrema(points, samples[start:end]):
            if not allowance:
                break
            if i not in keep:
                keep.add(i)
                allowance -= 1
    return [row for i, row in enumerate(points)
            if i in keep or row.get(key) == selected or "validation" in row]


def _file(directory, name):
    path = directory / name
    if path.resolve() != path:
        raise ValueError("학습 곡선의 저장 경로를 확인하세요.")
    return path


def parse_curve_asset(data):
    try:
        document = json.loads(data)
        if not all(isinstance(document[name], list) for name in SERIES):
            raise ValueError
        curve = {name: [_point(name, row) for row in document[name]] for name in SERIES}
        for name in ("mag_gate_pretrain", "start_gate_pretrain"):
            if name in document:
                curve[name] = [_point(name, row) for row in document[name]]
        curve.update(_numbers(document, ("selected_step", "selected_round")))
        return curve
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
        raise ValueError("가져온 학습 곡선의 측정값을 읽을 수 없습니다.") from None


def display_curve(curve, max_points=MAX_POINTS):
    result = dict(curve)
    for series, key, metric in (("pretrain", "step", "objective"), ("training", "round", "loss")):
        result[series] = _reduce(curve[series], key, metric, curve.get("selected_" + key), max_points)
    return result


def imported_curve_runs(store):
    from .cluster import imports
    from .stage9_checkpoints import _web_result, inspect_checkpoint

    root = layout_for(store).runs / "cluster"
    if not root.is_dir() or root.resolve() != root:
        return []
    runtime = getattr(store, "cluster_runtime", None)
    records = imports.listing(runtime)["imports"] if runtime and runtime.agent else []
    assets = {r["local_id"]: r["asset_id"] for r in records if r["kind"] == "training_result"}
    models = []
    for directory in sorted(root.iterdir()):
        if not IDENTIFIER.fullmatch(directory.name) or directory.resolve() != directory or not directory.is_dir():
            continue
        identifier = "cluster/" + directory.name
        web = (directory / "web_result.json").is_file()
        try:
            model = inspect_checkpoint(directory, identifier=identifier, web=web)
            outcome = _web_result(directory, web) or {}
            result = dict(id=identifier, name=model.label, asset_id=assets.get(identifier))
            config = json.loads(_file(directory, "config.json").read_bytes())
            if config.get("run_settings") is not None:
                result["run_settings"] = config["run_settings"]
            elif config.get("selected_validation_windows") == 16:
                result["legacy_selection"] = "16창 선택"
            if outcome.get("gracefo") is True or (model.training_source or {}).get("gracefo"):
                count = model.validation_window_count
                if type(count) is int and count > 0:
                    result["selected_validation_windows"] = count
        except ValueError:
            continue
        if getattr(model, "start_gate_sha256", None) and (directory / "evaluation/result.json").is_file():
            result["trusted_evaluation"] = True
        models.append(result)
    return models


def run_curve(store, run_id, *, max_points=MAX_POINTS):
    if type(max_points) is not int or not 1 <= max_points <= MAX_POINTS:
        raise ValueError("학습 곡선의 표본 수는 1에서 4096 사이의 정수여야 합니다.")
    parts = run_id.split("/") if isinstance(run_id, str) else []
    if len(parts) != 2 or parts[0] not in ("web_stage9", "cluster") or not IDENTIFIER.fullmatch(parts[1]):
        raise ValueError("학습 실행을 선택하세요.")
    layout = layout_for(store)
    imported = parts[0] == "cluster"
    manager = getattr(store, "training", None)
    root = layout.runs / parts[0] if imported else getattr(manager, "output", layout.runs / parts[0])
    directory = root / parts[1]
    if directory.resolve() != directory:
        raise ValueError("학습 실행의 저장 경로를 확인하세요.")
    if not directory.is_dir() and (imported or not (layout.training_jobs / parts[1] / "job.json").is_file()):
        raise FileNotFoundError("학습 실행을 찾을 수 없습니다.")
    curve = {name: [] for name in SERIES}
    if imported:
        path = _file(directory, "curve.json")
        curve["curve_available"] = path.is_file()
        if curve["curve_available"]:
            curve.update(parse_curve_asset(path.read_bytes()))
    else:
        for name in SERIES:
            curve[name] = [_point(name, row) for row in _rows(_file(directory, name + ".jsonl"))]
        for name in ("mag_gate_pretrain", "start_gate_pretrain"):
            gate_log = _file(directory, name + ".jsonl")
            if gate_log.is_file():
                curve[name] = [_point(name, row) for row in _rows(gate_log)]
        path = _file(directory, "web_result.json")
        result = json.loads(path.read_bytes()) if path.is_file() else {}
        if "selected_step" in result:
            curve["selected_step"] = result["selected_step"]
        else:
            config = _file(directory, "config.json")
            if config.is_file():
                curve.update(_numbers(json.loads(config.read_bytes()), ("selected_step",)))
        if "best_round" in result:
            curve["selected_round"] = result["best_round"]
    curve["source"] = "imported" if imported else "local"
    return display_curve(curve, max_points)
