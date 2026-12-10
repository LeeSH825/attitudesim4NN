"""Compare saved filter evaluations across seeds and disturbance settings."""

from collections import Counter, defaultdict
import csv
from datetime import timedelta
from functools import lru_cache
import json

import numpy as np

from srcs.datasets.collection_split import fingerprint
from srcs.datasets.metadata import sha256_file
from srcs.training.options import FIELDS, resolve_options
from .collections import get_collection, verify_member
from .experiment_view import RULE_CSV_KEYS, _csv_value
from .filter_data import open_dataset, saved_file
from .stage9_checkpoints import get_stage9_run


BOOTSTRAP_SAMPLES = 10000
BOOTSTRAP_SEED = 20261204
COLUMNS = ("clean_all", "clean_half", "event", "clean_event", "post", "early",
           "pass_in", "pass_out", "pass_diff", "pass_ci", "init_pass")


def _filter_config(condition):
    # A copied checkpoint can have another run identifier and the same bytes.
    cfg = {k: v for k, v in condition["config"].items() if k not in ("stage9_run", "stage9_sha256")}
    run = condition.get("stage9")
    if run:
        cfg.setdefault("initial", "raw60")
        if "profile" in run:
            for channel in ("gyro_profile", "mag_profile"):
                cfg.setdefault(channel, run["profile"])
    return cfg


def _condition_key(condition):
    digest = condition.get("stage9", {}).get("checkpoint_sha256") or condition["config"].get("stage9_sha256")
    return fingerprint([_filter_config(condition), digest])


def _conditions(spec):
    # Preserve multiplicity and allow display names and generated IDs to differ across versions.
    keyed = defaultdict(list)
    for condition in spec["conditions"]:
        keyed[_condition_key(condition)].append(condition["id"])
    return {(key, i): identifier for key, ids in keyed.items() for i, identifier in enumerate(sorted(ids))}


def _same_conditions(left, right):
    def weights(spec):
        return {k: v for k, v in spec.get("checkpoint_sha256", {}).items() if not k.startswith("stage9/")}
    return (left.get("raw_noise") == right.get("raw_noise")
            and _conditions(left).keys() == _conditions(right).keys() and weights(left) == weights(right)
            and all(left[k] == right[k] for k in ("gyro_profile", "mag_profile")))


def _training_config(run):
    # The experiment snapshot omits batch size, schedule and validation cadence.
    # Use the selected checkpoint's verified run, including its recorded config.
    try:
        model = get_stage9_run(run["id"], run["checkpoint_sha256"], recover_width=False)
        return json.loads(saved_file(model.path.with_name("config.json")).read_bytes())
    except (OSError, ValueError):
        return None


def seed_families(conditions):
    grouped = defaultdict(list)
    identities = {}
    for condition in conditions:
        run = condition.get("stage9")
        seed, gain_sigmoid, gate_form = None, False, None
        key = _condition_key(condition)
        identities[condition["id"]] = key
        if run:
            snapshot = run.get("options", {})
            cfg = _training_config(run)
            all_options = {**snapshot, **(cfg or {})}
            recorded = {k: all_options[k] for k in FIELDS if k in all_options}
            gate_form = all_options.get("mag_gate")
            opts = resolve_options(recorded, features=run["features"])
            recorded_seed = opts.pop("seed")
            gain_sigmoid = run["kind"] == "split" and opts["injection"] == "gain_sigmoid"
            # A readable checkpoint uses the training format's omitted default.
            # Without it, an absent seed in an older snapshot is genuinely unknown.
            seed = recorded_seed if cfg is not None else snapshot.get("seed")
            if cfg is not None:
                # selected_step is a validation outcome. Runtime cache and resume history are not inputs.
                ignored = FIELDS.keys() | {"selected_step", "resume_history", "cache_mib", "cache_windows"}
                if gate_form and (cfg.get("mag_gate_training") == "attitude" or cfg.get("mag_gate_file")):
                    # 실행에서 계산한 배율의 척도와 선택 결과는 시드에 따라 달라진다.
                    ignored |= {"mag_gate_scales", "mag_gate_source", "mag_gate_sha256"}
                train = {k: v for k, v in cfg.items() if k not in ignored}
                train.pop("start_gate_sha256", None)
                comparison = _filter_config(condition)
                if "start_gate_sha256" in comparison:
                    comparison.pop("start_gate_sha256")
                if "rule_gate" in comparison:
                    # 각 시드가 고정 센서로 맞춘 두 임계값은 학습의 결과다.
                    comparison["rule_gate"] = {k: v for k, v in comparison["rule_gate"].items()
                                               if k not in ("d1_uT", "d3_uT")}
                key = fingerprint([comparison, run["kind"], train, opts])
        member = dict(condition_id=condition["id"], seed=seed, gain_sigmoid=gain_sigmoid)
        if "rule_gate" in condition["config"]:
            member["rule_gate"] = True
        if gate_form and gate_form != "none":
            member["mag_gate"] = gate_form
        grouped[key].append(member)
    families, coverage = [], Counter()
    for key, members in grouped.items():
        # Even two identically configured runs of the same seed are independent checkboxes.
        by_seed = defaultdict(list)
        for member in members:
            by_seed[member["seed"]].append(member)
        for items in by_seed.values():
            items.sort(key=lambda m: (identities[m["condition_id"]], m["condition_id"]))
        for i in range(max(map(len, by_seed.values()))):
            cohort = [items[i] for items in by_seed.values() if len(items) > i]
            coverage.update(m["seed"] for m in cohort if m["seed"] is not None)
            families.append(dict(key=f"{key}-{i}", members=cohort))
    return dict(families=families, seeds=sorted(coverage),
                default_seed=min(coverage, key=lambda s: (-coverage[s], s)) if coverage else None)


@lru_cache(maxsize=4096)
def _file_hash(path, modified, changed, size):
    return sha256_file(path)


def truth_hash(folder, record):
    # Manifest records are the saved receipts. Older manifests may omit their copied digest.
    digest = record.get("truth_sha256")
    if not digest:
        receipt = saved_file(folder / "receipt.json")
        if receipt.is_file():
            digest = json.loads(receipt.read_bytes()).get("truth_sha256")
    if digest:
        return digest
    path = saved_file(folder / "truth.npz")
    stat = path.stat()
    return _file_hash(path, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)


def _dataset_label(manifest, root):
    from .disturbance_views import KINDS

    summary = manifest.get("disturbances")
    if summary is None:
        return "교란 없음"
    history = json.loads(saved_file(root / "disturbances.json").read_bytes())
    settings = history.get("settings", {})
    names = []
    for source, label in (("manual", "수동"), ("random", "무작위")):
        for row in settings.get(source, ()):
            name = f"{label} {KINDS.get(row['kind'], row['kind'])}"
            if name not in names:
                names.append(name)
    init = "초기화 60초 비움" if summary.get("init_window") == "clear" else "초기화 60초 허용"
    return " · ".join([*(names or ["센서 교란"]), init])


def _window_set(store, spec):
    from srcs.datasets.split import as_utc
    from .disturbance_views import read_overlay_records, overlays_for_row

    collection = get_collection(store, spec["collection_id"])
    windows, labels = [], set()
    profiles = {s: spec[s + "_profile"] for s in ("gyro", "mag")}
    for member in collection["members"]:
        if member["split"] != spec["split"] or not member["windows"]:
            continue
        dataset = member["id"]
        with open_dataset(store, dataset) as (root, manifest, _):
            verify_member(collection, dataset, manifest, root, split=spec["split"])
            rows = {r["id"]: r for r in manifest["records"]}
            records = read_overlay_records(store, dataset, manifest, root)
            labels.add(_dataset_label(manifest, root))
            for window in member["windows"]:
                ident = window["id"]
                row = rows[ident]
                start, end = row["start_s"], row["end_s"]
                epoch = member.get("epoch_utc")
                if epoch:
                    epoch = (as_utc(epoch) + timedelta(seconds=start)).isoformat().replace("+00:00", "Z")
                if not row.get("truth_sha256") and spec["split"] == "TEST":
                    from .experiment_test import open_test_window
                    open_test_window(store, spec, collection, dataset, root, manifest, ident)
                truth = truth_hash(root / "windows" / f"{ident:04d}", row)
                signature = fingerprint([epoch, ident, start, end, truth])
                windows.append(dict(signature=signature, dataset_id=dataset, window_id=ident, epoch_utc=epoch,
                                    start_s=start, window_s=end-start, **overlays_for_row(records, row, profiles, manifest=manifest)))
    # A collection may intentionally contain two copies of the same physical window.
    counts = Counter()
    starts = {}
    if spec.get("window_common_start"):
        for result in store.experiments.rows(spec["id"]):
            key = result["dataset_id"], result["window_id"]
            if result["status"] == "done":
                start = starts.setdefault(key, dict(common_start_s=result["common_start_s"], fallback_all=False,
                                                    fallback_conditions=[]))
                if result["metrics"].get("fallback_all"):
                    start["fallback_all"] = True
                    start["fallback_conditions"].append(result["condition_id"])
    for window in sorted(windows, key=lambda w: w["dataset_id"]):
        window.update(starts.get((window["dataset_id"], window["window_id"]), {}))
        sig = window.pop("signature")
        window["key"] = f"{sig}-{counts[sig]}"
        counts[sig] += 1
    return windows, " / ".join(sorted(labels))


def _comparison(store, spec):
    window_sets = {}
    def read_windows(experiment):
        source = (experiment["collection_id"], experiment["split"], experiment["gyro_profile"], experiment["mag_profile"],
                  experiment["id"] if experiment.get("window_common_start") else None)
        if source not in window_sets:
            window_sets[source] = _window_set(store, experiment)
        return window_sets[source]

    windows, label = read_windows(spec)
    keys = {w["key"] for w in windows}
    versions = [dict(id=spec["id"], label=label)]
    clean = None
    manager = store.experiments
    experiments = manager.list()
    for item in experiments:
        if item["id"] == spec["id"] or item.get("split", spec["split"]) != spec["split"] or item["window_count"] != len(windows):
            continue
        try:
            other = manager.get(item["id"])
            if not _same_conditions(spec, other):
                continue
            other_windows, other_label = read_windows(other)
        except (OSError, ValueError, KeyError):
            continue
        if not keys or {w["key"] for w in other_windows} != keys:
            continue
        versions.append(dict(id=other["id"], label=other_label))
        if clean is None and other_label == "교란 없음" and other["status"] == "done":
            clean = other, {w["key"]: w for w in other_windows}
    labels = Counter(v["label"] for v in versions)
    names = {v["id"]: v["name"] for v in experiments}
    for version in versions:
        if labels[version["label"]] > 1:
            version["label"] += " · " + names.get(version["id"], version["id"])
    return dict(windows=windows, versions=versions, **seed_families(spec["conditions"])), clean


def comparison_metadata(store, spec):
    return _comparison(store, spec)[0]


def _mask(times, spans):
    inside = np.zeros(times.shape, dtype=bool)
    for span in spans:
        inside |= (times >= span["start_s"]) & (times <= span["end_s"])
    return inside


def _rms(errors, mask):
    values = errors[mask & np.isfinite(errors)]
    if values.size:
        return float(np.sqrt(np.mean(np.square(values))))
    return None


def _add(group, column, value):
    if value is not None:
        group[column].append(value)


def _attitude(group, trace, window, eligible):
    times, errors = trace
    spans = window["disturbances"]
    start = window.get("common_start_s", 60)
    if not spans:
        _add(group, "clean_all", _rms(errors, times > start))
        _add(group, "clean_half", _rms(errors, times > max(window.get("common_start_s", 0), window["window_s"] / 2)))
    if any(span["start_s"] <= start for span in spans):
        _add(group, "early", _rms(errors, times > start))
    if eligible:
        _add(group, "event", _rms(errors, _mask(times, eligible)))
        after = np.zeros(times.shape, dtype=bool)
        for span in eligible:
            after |= (times > span["end_s"]) & (times <= span["end_s"] + 120)
        _add(group, "post", _rms(errors, after))


def _passes(group, trace, window, settled):
    times, errors = trace
    spans = window["passes"]
    start = window.get("common_start_s", 60)
    if any(s["start_s"] <= start and s["end_s"] >= 0 for s in spans):
        _add(group, "init_pass", _rms(errors, times > start))
    inside = _mask(times, spans)
    valid = (times >= settled) & np.isfinite(errors)
    if "common_start_s" in window:
        valid &= times > start
    on, off = valid & inside, valid & ~inside
    if min(on.sum(), off.sum()) >= 60:
        during, outside = _rms(errors, on), _rms(errors, off)
        group["pass_in"].append(during)
        group["pass_out"].append(outside)
        group["pass_diff"].append(during - outside)


def _interval(values):
    if not len(values):
        return None
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = np.empty(BOOTSTRAP_SAMPLES)
    # Bound temporary memory even for experiments containing thousands of windows.
    batch = max(1, 200000 // len(values))
    for i in range(0, BOOTSTRAP_SAMPLES, batch):
        part = means[i:i + batch]
        part[:] = rng.choice(values, size=(part.size, len(values))).mean(axis=1)
    return np.percentile(means, [2.5, 97.5]).tolist()


def summary_row(condition, windows, clean_windows, settled, read, read_clean):
    group = defaultdict(list)
    for window in windows:
        trace = read(window)
        eligible = [s for s in window["disturbances"] if s["start_s"] >= max(window.get("common_start_s", 60) + 1, settled)]
        if trace is not None:
            _attitude(group, trace, window, eligible)
        if window["disturbances"]:
            clean = clean_windows.get(window["key"])
            clean_trace = read_clean(clean) if clean else None
            if clean_trace is not None:
                times, errors = clean_trace
                _add(group, "clean_event", _rms(errors, _mask(times, eligible) & (times > clean.get("common_start_s", -1))))
                _passes(group, clean_trace, clean, settled)
        elif trace is not None:
            _passes(group, trace, window, settled)
    cells = {}
    for column in COLUMNS:
        if column == "pass_ci":
            diff = group["pass_diff"]
            cells[column] = dict(n=len(diff), value=_interval(np.asarray(diff)))
        else:
            values = group[column]
            cells[column] = dict(n=len(values), value=float(np.mean(values)) if values else None)
    row = dict(condition_id=condition["id"], label=condition["label"], **cells)
    if "initial_state" in condition:
        row.update({k: condition[k] for k in ("initial_state", "initial_state_usage", "attitude_source")})
    if condition.get("config", {}).get("initial") == "trusted60":
        row["fallback_windows"] = sum(condition["id"] in w.get("fallback_conditions", ()) for w in windows)
    if rule := condition.get("config", {}).get("rule_gate"):
        row["rule_gate"] = {key: rule[key] for key in RULE_CSV_KEYS}
    return row


def _trace_reader(manager, spec, condition):
    from io import BytesIO

    def read(window):
        try:
            row = manager._trace_row(spec["id"], window["dataset_id"], window["window_id"], condition)
        except FileNotFoundError:
            return None
        # Only decompress the two full-resolution columns needed for statistics.
        with np.load(BytesIO(row["trace"]), allow_pickle=False) as saved:
            return saved["time_s"], np.asarray(saved["attitude_error_deg"], dtype=float)
    return read


def comparison_summary(store, spec, params):
    if params.keys() - {"seed", "settled_s"}:
        raise ValueError("요약 표에는 수렴 제외 시간과 학습 시드만 지정할 수 있습니다.")
    seconds = params.get("settled_s", "900")
    if not seconds.isascii() or not seconds.isdecimal() or len(seconds) > 10:
        raise ValueError("수렴 제외 시간에는 0 이상의 정수 초를 입력하세요.")
    settled = int(seconds)
    meta, clean = _comparison(store, spec)
    seed = meta["default_seed"]
    if "seed" in params:
        if params["seed"] not in {str(s) for s in meta["seeds"]}:
            raise ValueError("이 실험에 있는 학습 시드를 선택하세요.")
        seed = int(params["seed"])
    selected = {}
    for family in meta["families"]:
        members = family["members"]
        single = len({m["seed"] for m in members}) == 1
        selected.update({m["condition_id"]: m["seed"] for m in members if single or m["seed"] == seed})
    other, clean_windows = clean or (None, {})
    pairs = {}
    if other:
        corresponding = _conditions(other)
        pairs = {ident: corresponding[key] for key, ident in _conditions(spec).items()}
    rows = []
    for condition in spec["conditions"]:
        ident = condition["id"]
        if ident in selected:
            read = _trace_reader(store.experiments, spec, ident)
            read_clean = _trace_reader(store.experiments, other, pairs[ident]) if other else None
            row = summary_row(condition, meta["windows"], clean_windows, settled, read, read_clean)
            rows.append(dict(row, condition_seed=selected[ident]))
    return dict(experiment_id=spec["id"], experiment_name=spec["name"], settled_s=settled, seed=seed,
                bootstrap_samples=BOOTSTRAP_SAMPLES, bootstrap_seed=BOOTSTRAP_SEED,
                pair_name=other["name"] if other else None, pair_id=other["id"] if other else None, rows=rows)


def write_summary_csv(stream, summary):
    metadata = {k: v for k, v in summary.items() if k != "rows"}
    keys = RULE_CSV_KEYS if any("rule_gate" in row for row in summary["rows"]) else ()
    writer = csv.writer(stream)
    writer.writerow([*metadata, "condition_id", "label", "condition_seed", "column",
                     "value_deg", "ci_low_deg", "ci_high_deg", "n", *(f"rule_{key}" for key in keys)])
    for row in summary["rows"]:
        identity = [_csv_value(v) for v in (*metadata.values(), row["condition_id"], row["label"], row.get("condition_seed"))]
        values = [row.get("rule_gate", {}).get(key) for key in keys]
        for name in COLUMNS:
            cell = row[name]
            value = cell["value"]
            lo, hi = value if isinstance(value, list) else (None, None)
            writer.writerow([*identity, name, None if name == "pass_ci" else value, lo, hi, cell["n"], *values])
