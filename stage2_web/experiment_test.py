"""확정된 비교의 TEST 멤버·창을 확인하고 원본을 읽기 전에 이력을 남긴다."""
from datetime import datetime, timezone
from uuid import uuid4

from srcs.configs.paths import layout_for
from srcs.datasets.collection_split import fingerprint
from srcs.datasets.metadata import sha256_file
from .collections import CollectionConflictError, _verify_input_files, verify_member
from .filter_data import _prepare_input_files, saved_file
from .runs import read_json


def test_member(collection, dataset, root, manifest, window_id):
    member = verify_member(collection, dataset, manifest, root, split="TEST")
    if member.get("source") == "cluster_cache":
        raise ValueError("TEST 실험은 원본 데이터셋이 있는 PC에서 실행하세요.")
    selected = next((w for w in member["windows"] if w["id"] == window_id), None)
    row = next((r for r in manifest["records"] if r["id"] == window_id), None)
    digest = member.get("split_sha256") or manifest.get("split_sha256")
    if digest and sha256_file(saved_file(root / "split_lock.json")) != digest:
        raise CollectionConflictError("확정한 TEST 창의 분할 기록이 변경됐습니다.")
    if (row is None or selected is None or row["split"] == "GUARD"
            or manifest.get("schema") == "bee-profile-data-v2" and row["split"] != "TEST"
            or selected.get("source_split", row["split"]) != row["split"]
            or row["start_s"] != selected["start_s"] or row["end_s"] != selected["end_s"]):
        raise ValueError("확정된 TEST 분할과 창 번호·시각이 일치해야 합니다.")
    return member, row


def open_test_window(store, spec, collection, dataset, root, manifest, window_id):
    from .heldout_evaluation import _append_opening, _directory
    if spec["split"] != "TEST" or spec.get("collection_sha256") != fingerprint(collection):
        raise CollectionConflictError("확정한 TEST 비교와 묶음 지문이 다릅니다.")
    member, row = test_member(collection, dataset, root, manifest, window_id)
    weights = spec["checkpoint_sha256"]
    if any(not digest for digest in weights.values()):
        raise ValueError("TEST를 평가하려면 학습을 마친 체크포인트가 필요합니다.")
    record = dict(id=uuid4().hex, opened_at=datetime.now(timezone.utc).isoformat(), split="TEST",
                  run_id=spec["id"], model=spec["name"], checkpoint_sha256=weights,
                  dataset_id=dataset, dataset_name=member["label"], manifest_sha256=member["manifest_sha256"],
                  window_id=window_id, collection_id=collection["id"], conditions=spec["conditions"],
                  raw_noise=spec.get("raw_noise"), result_path=str(layout_for(store).experiments))
    _append_opening(_directory(store), record)
    return member, row


def experiment_inputs(store, spec, collection, dataset, root, manifest, window_id):
    from .collections import verify_window_inputs
    from .filter_data import prepare_window
    gyro, mag = spec["gyro_profile"], spec["mag_profile"]
    if spec["split"] != "TEST":
        verify_window_inputs(root, manifest, window_id, gyro, mag)
        return prepare_window(root, manifest, gyro, window_id, mag_profile=mag)
    _, row = open_test_window(store, spec, collection, dataset, root, manifest, window_id)
    _verify_input_files(root, manifest, row, gyro, mag)
    return _prepare_input_files(root, manifest, gyro, mag, row)


def preview_clock(root, manifest):
    # 계획 확인은 TEST 창 파일을 열지 않는다. 구형 창의 표본율은 실행 때 실제 배열로 확인한다.
    path = saved_file(root / "protocol.json")
    protocol = read_json(path) if path.is_file() else {}
    rates = {k: protocol[k] for k in ("gyro_rate_hz", "mag_rate_hz") if k in protocol}
    return {**manifest, **rates}
