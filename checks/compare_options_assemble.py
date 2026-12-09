"""검증된 노드 평가를 조정자의 원본 창 및 접촉 기록과 결합한다."""

from pathlib import Path
import json

import numpy as np

from checks.compare_options_eval import _source_id
from checks.compare_options_segments import prepare_segments, selection_digest
from checks.compare_options_source import check_destination, comparison_layout, evaluation_source
from srcs.datasets.collection_split import fingerprint
from srcs.datasets.metadata import sha256_file, write_json
from srcs.training.data import TrainingData
from stage2_web.experiments import _OfflineSources
from stage2_web.filter_data import local_datasets
from stage2_web.valid_evaluation import _method, _save_arrays, _validation_ids


def dataset_path(layout, config):
    source = config["training_source"]
    if source["kind"] != "dataset":
        return None
    local = local_datasets(_OfflineSources(layout.runtime, layout))
    if source["id"] in local:
        return local[source["id"]]
    # 원격 고정 분할의 자산 ID를 조정자의 원본 지문으로 찾는다.
    candidates = [*local.values(), *(p / "data" / "stage3" for p in layout.jobs.glob("*"))]
    for directory in candidates:
        manifest = directory / "manifest.json"
        if manifest.is_file() and sha256_file(manifest) == config["dataset"]["manifest_sha256"]:
            return directory
    raise ValueError("원본 고정 분할 데이터셋을 찾을 수 없습니다.")


def read_arrays(folder, record):
    files = {"attitude.npz"}
    if not record["method"].startswith("raw"):
        files.add("sensor.npz")
    if record["state"] != "complete" or set(record["output_sha256"]) != files:
        raise ValueError("평가 완료 표식이나 파일 목록이 올바르지 않습니다.")
    result = {}
    for name in sorted(files):
        path = folder / name
        if sha256_file(path) != record["output_sha256"][name]:
            raise ValueError(f"{name}의 SHA-256이 평가 기록과 다릅니다.")
        with np.load(path, allow_pickle=False) as archive:
            result[name] = {k: archive[k] for k in archive.files}
    return result


def _with_primary(values):
    normalized = dict(values)
    if "mekf_err_deg" in values or "split_err_deg" in values:
        primary = "split_err_deg" if "split_err_deg" in values else "mekf_err_deg"
        normalized.setdefault("err_deg", values[primary])
    return normalized


def _same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def assemble(args, run, layout=None):
    layout = layout or comparison_layout(args.runtime)
    run = Path(run).resolve()
    config = json.loads((run / "config.json").read_bytes())
    dataset = args.dataset or dataset_path(layout, config)
    out = check_destination(args.out, layout.runtime, layout.generation, run, dataset)
    evaluation = run / "evaluation"
    record = json.loads((evaluation / "result.json").read_bytes())
    model = run / ("best.pt" if "sensor_nn" in config else "pretrain_selected.pt")
    digest = sha256_file(model)
    if record["checkpoint_sha256"] != digest or record["method"] != _method(config):
        raise ValueError("가져온 모델 지문이나 평가 방법이 실행 설정과 다릅니다.")
    arrays = read_arrays(evaluation, record)
    source_folder = out / "sources" / _source_id(config, args)
    root, members, windows, source = evaluation_source(
        layout, source_folder, config=config, collection=args.collection, dataset=dataset)
    ds = TrainingData(root, config["dataset"]["profile"], member_roots=members or None, cache_mib=128)
    ids = _validation_ids(ds, args.max_windows)
    rows = {r["window_id"]: r for r in windows}
    identity = dict(window_ids=ids, epochs=[rows[i]["epoch_utc"] for i in ids],
                    dataset_ids=[rows[i]["dataset_id"] for i in ids])
    expected = dict(**identity, manifest_sha256=ds.manifest_sha256, split_sha256=ds.split_sha256,
                    fingerprint=source["fingerprint"], source_kind=source["kind"],
                    selection_sha256=selection_digest(ids, rows, source))
    for key, value in expected.items():
        if record.get(key) != value:
            raise ValueError(f"평가 결과의 {key} 값이 조정자 입력 투영과 다릅니다.")
    for values in arrays.values():
        for key, value in identity.items():
            if values[key].tolist() != value:
                raise ValueError(f"평가 배열의 {key} 값이 조정자 입력 투영과 다릅니다.")
    sensor = arrays.get("sensor.npz")
    if sensor is not None and "gyro_truth_deg_s" not in sensor:
        sensor["gyro_truth_deg_s"] = np.stack([
            np.rad2deg(ds.window(i)["gyro_true_rad_s"].reshape(-1, 10, 3).mean(axis=1)) for i in ids])
    input_dir = source_folder / "input"
    segments = prepare_segments(input_dir)
    folder = out / f"{run.name}-{digest[:12]}"
    for path in sorted(out.glob("*/result.json")):
        old = json.loads(path.read_bytes())
        if old.get("state") != "complete" or old.get("checkpoint_sha256") != digest:
            continue
        previous = read_arrays(path.parent, old)
        if previous.keys() == arrays.keys():
            identical = True
            for name, values in arrays.items():
                left, right = _with_primary(values), _with_primary(previous[name])
                if left.keys() != right.keys() or any(not _same(left[k], right[k]) for k in left):
                    identical = False
                    break
            if identical:
                print(f"같은 모델의 완료된 평가를 건너뜁니다. {path.parent.name}")
                return old
        raise ValueError("같은 체크포인트로 이미 완료된 평가의 배열이 다릅니다.")
    folder.mkdir(exist_ok=True)
    marker = folder / "result.json"
    write_json(marker, dict(state="running"))
    for name, values in arrays.items():
        _save_arrays(folder, name, values, True)
    result = dict(record, input=str(input_dir.relative_to(out)), run_path=str(run),
                  segments_sha256=fingerprint([segments[str(i)] for i in ids]),
                  missing_contact_metadata=[i for i in rows if not rows[i]["contact_recorded"]],
                  output_sha256={name: sha256_file(folder / name) for name in arrays})
    write_json(marker, result)
    print(f"{folder.name}  VALID {len(ids)}창 조립 완료")
    return result
