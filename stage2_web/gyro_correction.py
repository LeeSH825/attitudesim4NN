"""학습 행렬과 CNN으로 나눈 자이로 보정량을 학습 기록 화면에 보일 값으로 읽는다.

학습 결과에서는 학습된 행렬 I + C̃를, TEST 결과에서는 두 보정량의 축별 평균 크기와
창별 시간 그래프 자료를 낸다. VALID 값은 화면에 보이지 않는다.
"""

from hashlib import sha256
from io import BytesIO

import numpy as np

from .filter_data import saved_file
from .heldout_evaluation import _trained, latest, result_folder, saved_result
from .valid_evaluation import GYRO_PARTS

MODE = "brossard"


def _matrix(run):
    import torch

    payload = run.path.read_bytes()
    if sha256(payload).hexdigest() != run.checkpoint_sha256:
        raise ValueError("선택한 체크포인트가 변경됐습니다. 모델을 다시 선택하세요.")
    saved = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
    mode = (saved.get("norm") or {}).get("gyro_nn", "legacy")
    sensor = saved.get("sensor")
    if mode != MODE or not sensor:
        return mode, None
    learned = sensor["gyro.gyro_Rot"].detach().cpu().double().numpy()
    return mode, (np.eye(3) + learned).tolist()


def _windows(result):
    members = result.get("members") or [result]
    rows = []
    for member, part in enumerate(members):
        for local, window in enumerate(part.get("window_ids", [])):
            rows.append(dict(member=member, index=local, dataset_id=part.get("dataset_id"), window_id=window))
    return rows


def run_view(manager, run_id):
    """학습된 I + C̃와 TEST 평가의 보정량 평균 크기를 낸다. 브로사드 방식이 아니면 방식만 낸다."""
    run = _trained(manager, run_id)
    mode, matrix = _matrix(run)
    view = dict(gyro_nn=mode)
    if matrix is None:
        return view
    view["matrix"] = matrix
    status = latest(manager, run_id)
    test = dict(state=status.get("state", "missing"))
    if status.get("state") == "complete":
        result = saved_result(manager.store, status["id"])
        test.update(id=result["id"], windows=result.get("windows"), arrays=result.get("arrays", {"state": "local"}),
                    mean_abs_deg_s=result.get("gyro_correction_mean_abs_deg_s"), window_list=_windows(result))
    view["test"] = test
    return view


def window_series(manager, run_id, index):
    """TEST 창 하나의 행렬·NN 보정량(°/s, 자력계 관측 구간 평균)을 이 PC의 그래프 자료에서 읽는다."""
    run = _trained(manager, run_id)
    status = latest(manager, run_id)
    if status.get("state") != "complete":
        raise ValueError("TEST 평가를 마친 모델을 선택하세요.")
    result = saved_result(manager.store, status["id"])
    if result.get("arrays", {}).get("state", "local") != "local":
        raise ValueError("그래프 자료가 이 PC에 없습니다. 먼저 그래프 자료를 가져오세요.")
    rows = _windows(result)
    if not 0 <= index < len(rows):
        raise ValueError("TEST 평가 결과의 창을 선택하세요.")
    row = rows[index]
    members = result.get("members") or [result]
    part = members[row["member"]]
    folder = result_folder(manager.store, result["id"])
    directory = part.get("directory", ".")
    path = saved_file(folder / directory / "sensor.npz") if directory != "." else saved_file(folder / "sensor.npz")
    with np.load(path, allow_pickle=False) as data:
        if not all(key in data for key in GYRO_PARTS):
            raise ValueError("이 TEST 결과에는 행렬·NN 보정량이 저장되어 있지 않습니다.")
        matrix, network = (data[key][row["index"]] for key in GYRO_PARTS)
    rate = part.get("mag_rate_hz", result.get("mag_rate_hz", 1))
    time_s = (np.arange(len(matrix)) + 1) / rate

    def plain(values):
        # JSON에는 NaN이 없으므로 값이 없는 관측은 null로 둔다.
        rows = values.astype(object)
        rows[~np.isfinite(values)] = None
        return rows.tolist()

    return dict(run_id=run.id, window=row, time_s=time_s.tolist(), matrix_deg_s=plain(matrix), nn_deg_s=plain(network))
