"""자력계의 같은 표본을 동체축과 J2000 관성축으로 표시한다."""

import numpy as np

from srcs.attitude.quaternion import qnormalize, rotmat


def magnetic_frames(attitude_times, q_wxyz, time_key, times, **vectors):
    """정수 초의 자기장과 해당 시각의 동체→관성 자세를 짝짓는다. 벡터 단위는 µT다."""
    attitude_times = np.asarray(attitude_times)
    times = np.asarray(times)
    quats = np.asarray(q_wxyz)
    if (attitude_times.ndim != 1 or times.ndim != 1 or quats.shape != (len(attitude_times), 4)
            or not np.isfinite(attitude_times).all() or not np.isfinite(times).all()
            or np.any(np.diff(attitude_times) <= 0) or np.any(np.diff(times) <= 0)):
        raise ValueError("자력계 표본과 자세 표본의 시간축을 확인하세요.")
    indices = np.searchsorted(attitude_times, times)
    if np.any(indices >= len(attitude_times)) or not np.array_equal(attitude_times[indices], times):
        raise ValueError("자기장을 J2000으로 변환하려면 각 표본과 같은 시각의 자세가 필요합니다.")
    rotation = rotmat(qnormalize(quats[indices]))
    body = {time_key: times.tolist()}
    inertial = {time_key: body[time_key]}
    for name, values in vectors.items():
        if values is None:
            body[name] = inertial[name] = None
            continue
        values = np.asarray(values)
        if values.shape != (len(times), 3) or not np.isfinite(values).all():
            raise ValueError("자력계 시각마다 유한한 X/Y/Z 벡터 하나가 필요합니다.")
        body[name] = values.tolist()
        inertial[name] = np.einsum("nij,nj->ni", rotation, values).tolist()
    return body, inertial
