"""학습 실행의 VALID 창을 평가하고 초별 자세·센서 오차를 저장한다."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for name in ("eval", "baseline", "assemble"):
        sub = subs.add_parser(name)
        sub.add_argument("--runtime", required=True, type=Path)
        sub.add_argument("--out", required=True, type=Path)
        sub.add_argument("--collection")
        sub.add_argument("--dataset", type=Path)
        sub.add_argument("--max-windows", type=int)
        sub.add_argument("--threads", default=1, type=int)
        if name in ("eval", "assemble"):
            sub.add_argument("runs", nargs="+", type=Path)
        else:
            sub.add_argument("--profile", required=True)
    args = parser.parse_args()
    if args.threads < 1 or (args.max_windows is not None and args.max_windows < 1):
        parser.error("스레드 수와 창 수는 양수여야 합니다.")
    return args


if __name__ == "__main__":
    args = _arguments()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = str(args.threads)

import torch

from checks.compare_options_segments import prepare_segments
from stage2_web.valid_evaluation import _agreement, _measure, _method, _validation_ids, selection_digest, sensor_metrics
from srcs.datasets.collection_split import fingerprint
from srcs.datasets.metadata import sha256_file, write_json
from srcs.filters.split_gain import load_gain
from srcs.sensors.calibration import load_sensor
from srcs.training.artifacts import code_sha256
from srcs.training.data import TrainingData
from srcs.training.options import checkpoint_options, diagnostic_reason, options_for_record


def _digest(record):
    return sha256(json.dumps(record, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def _source_id(config, args):
    if config is None:
        return _digest([args.collection, str(args.dataset), str(args.runtime.resolve())])
    source = config.get("training_source") or {}
    return _digest([source.get("fingerprint"), source.get("id") if source.get("kind") == "dataset" else None,
                    config["dataset"]["manifest_sha256"], config["dataset"]["split_sha256"]])


def _incomplete(out, run):
    return out / (run.name + "-" + _digest(str(run.resolve()))[:12] + "-incomplete") / "result.json"


def _evaluate(args, run, layout=None):
    from checks.compare_options_source import check_destination, comparison_layout, evaluation_source

    layout = layout or comparison_layout(args.runtime)
    out = check_destination(args.out, layout.runtime, layout.generation, args.dataset, run)
    if run is None:
        config = None
        digest, path = None, None
        key = f"baseline-{_digest([args.profile, _source_id(None, args)])[:16]}"
    else:
        run = run.resolve()
        try:
            if run.parent.name == "web_stage9" and not (run / "web_result.json").is_file():
                raise ValueError("웹 학습의 완료 표식이 없습니다.")
            config = json.loads((run / "config.json").read_bytes())
            if not isinstance(config, dict):
                raise ValueError("학습 설정은 JSON 객체여야 합니다.")
            path = run / ("best.pt" if "sensor_nn" in config else "pretrain_selected.pt")
            payload = path.read_bytes()
            digest = sha256(payload).hexdigest()
        except Exception as exc:
            failure = _incomplete(out, run)
            failure.parent.mkdir(parents=True, exist_ok=True)
            write_json(failure, dict(state="failed", run_path=str(run), error=str(exc)))
            raise
        _incomplete(out, run).unlink(missing_ok=True)
        key = f"{run.name}-{digest[:12]}"
    folder = out / key
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / "result.json"
    metadata = dict(checkpoint_sha256=digest, run_path=str(run) if run else None,
                    evaluator_sha256=_digest([sha256_file(path) for path in (
                        Path(__file__), Path(__file__).with_name("compare_options_segments.py"),
                        Path(__file__).with_name("compare_options_source.py"),
                        Path(__file__).resolve().parents[1] / "stage2_web" / "valid_evaluation.py")]),
                    inference_code_sha256=code_sha256(), training_code_sha256=(config or {}).get("code_sha256"))
    try:
        gain = sensor = norm = None
        if config is not None:
            saved = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
            options = checkpoint_options(saved, config=config)
            profile = config["dataset"]["profile"]
            method = _method(config)
            if method != "sensor":
                gain = load_gain(BytesIO(payload), allow_diagnostic=bool(diagnostic_reason(options)))
            if not method.startswith("raw"):
                sensor = load_sensor(BytesIO(payload))
                norm = saved["norm"]
        else:
            profile, method, options = args.profile, "baseline", {}
        source_folder = out / "sources" / _source_id(config, args)
        root, members, windows, source = evaluation_source(
            layout, source_folder, config=config, collection=args.collection, dataset=args.dataset)
        input_dir = source_folder / "input"
        segments = prepare_segments(input_dir)
        ds = TrainingData(root, profile, member_roots=members, cache_mib=128)
        rows = {row["window_id"]: row for row in windows}
        ids = _validation_ids(ds, args.max_windows)
        if not ids or any(rows[i]["split"] != "VALID" for i in ids):
            raise ValueError("입력 투영에 평가할 VALID 창이 필요합니다.")
        source_fingerprint = source["fingerprint"]
        metadata.update(profile=profile, method=method, options=options_for_record(options, config=config), fingerprint=source_fingerprint,
                        source_kind=source["kind"],
                        input=str(input_dir.relative_to(out)), manifest_sha256=ds.manifest_sha256,
                        split_sha256=ds.split_sha256, window_ids=ids,
                        selection_sha256=selection_digest(ids, rows, source),
                        segments_sha256=fingerprint([segments[str(i)] for i in ids]),
                        missing_contact_metadata=[i for i in rows if not rows[i]["contact_recorded"]])
        if marker.is_file():
            old = json.loads(marker.read_bytes())
            files = {"attitude.npz", "sensor.npz"} if sensor is not None or config is None else {"attitude.npz"}
            hashes = old.get("output_sha256")
            if (old.get("state") == "complete" and all(old.get(k) == v for k, v in metadata.items())
                    and isinstance(hashes, dict) and hashes.keys() == files
                    and all((folder / k).is_file() and sha256_file(folder / k) == v for k, v in hashes.items())):
                print(f"완료된 평가를 건너뜁니다. {folder}")
                return old
        write_json(marker, dict(metadata, state="running"))
        stats = _measure(ds, ids, rows, gain=gain, sensor=sensor, norm=norm, folder=folder,
                         start=options.get("start", "raw60"), initial_state=options.get("initial_state"))
        files = ["attitude.npz"]
        if sensor is not None or config is None:
            files.append("sensor.npz")
        result = dict(metadata, **stats, state="complete", output_sha256={k: sha256_file(folder / k) for k in files})
        write_json(marker, result)
        delta = stats["agreement_max_rad"]
        agreement = "웹 경로 일치 확인 해당 없음" if delta is None else f"웹 경로 최대 차이 {delta:.3g} rad"
        print(f"{folder.name}  VALID RMS {stats['rms_deg']:.7g}°  {agreement}")
        return result
    except Exception as exc:
        write_json(marker, dict(metadata, state="failed", error=str(exc)))
        raise


def main(args):
    from checks.compare_options_source import check_destination, comparison_layout

    layout = comparison_layout(args.runtime)
    check_destination(args.out, layout.runtime, layout.generation, args.dataset, *getattr(args, "runs", []))
    torch.set_num_threads(args.threads)
    failures = 0
    for run in getattr(args, "runs", [None]):
        try:
            if getattr(args, "command", None) == "assemble":
                from checks.compare_options_assemble import assemble
                assemble(args, run, layout)
            else:
                _evaluate(args, run, layout)
        except Exception as exc:
            failures += 1
            print(f"평가 실패 ({run or args.collection}): {exc}", flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main(args))
