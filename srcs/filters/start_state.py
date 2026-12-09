"""창 시작에 기록된 두 자세와 명시한 MEKF 초기 상태를 읽는다."""

import numpy as np

if "." in __package__:
    from ..training.options import NOMINAL_UNAVAILABLE, RECORDED_STARTS, REFERENCE_UNAVAILABLE
else:
    from training.options import NOMINAL_UNAVAILABLE, RECORDED_STARTS, REFERENCE_UNAVAILABLE


def recorded_q0(window, start):
    if start not in RECORDED_STARTS:
        raise ValueError("공칭 자세 또는 기준 자세 첫 값 시작을 선택하세요.")
    if "q_nominal_start_wxyz" not in window:
        raise ValueError(NOMINAL_UNAVAILABLE)
    if start == "nominal":
        value = window["q_nominal_start_wxyz"]
    elif "q_reference_first_wxyz" in window:
        value = window["q_reference_first_wxyz"]
    else:
        history = window.get("q_true_wxyz")
        if history is None or np.ndim(history) != 2 or not len(history):
            raise ValueError(REFERENCE_UNAVAILABLE)
        value = history[0]
    q = np.asarray(value, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all() or not np.any(q):
        raise ValueError("기록된 시작 자세에는 영벡터가 아닌 유한한 쿼터니언이 필요합니다.")
    return q.copy()


def recorded_mekf_initial(window, start, record):
    values = record["initial_state"]
    attitude_variance = np.square(np.deg2rad(values["attitude_std_deg"]))
    bias_variance = values["bias_std_rad_s"] ** 2
    return dict(q0=recorded_q0(window, start), b0=np.array(values["bias_rad_s"], dtype=np.float64),
                P0=np.diag(np.r_[attitude_variance, np.repeat(bias_variance, 3)]),
                mode=start, tracking_start_s=0, **record)
