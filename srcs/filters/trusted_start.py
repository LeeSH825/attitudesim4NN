"""믿을 수 있는 자력계 초를 골라 시작 시각의 자세와 공분산을 구한다."""

import numpy as np
from scipy.spatial.transform import Rotation

from .acquisition import InsufficientGeometryError, transport_magnetometer, wahba
from .mekf import sensor_variances

if "." in __package__:
    from ..attitude.quaternion import qmul, qnormalize, rotmat, skew
    from ..configs.stage3 import GYRO_HZ
else:
    from attitude.quaternion import qmul, qnormalize, rotmat, skew
    from configs.stage3 import GYRO_HZ


STOP_TIMES = range(60, 301, 10)


def _weight(u, x1, x3):
    logit = 2 + 4 * (u[0] + u[1] * np.log1p(x1) + u[2] * np.log1p(x3))
    with np.errstate(over="ignore"):
        return 1 / (1 + np.exp(-logit))


def initialize_trusted60(gyro, mag, B_I, sigmas, start_gate, *, gyro_t_s=None, mag_t_s=None):
    """0초부터 차례로 검사하고 멈춘 T초의 상태를 구한다. T 다음 관측은 읽지 않는다."""
    gyro_variance, mag_variance = sensor_variances(sigmas)
    u = np.asarray(start_gate["u"], dtype=np.float64)
    s1, s3, alpha, gamma, max_age = (
        float(start_gate[key]) for key in ("s1", "s3", "alpha", "gamma", "t_max"))
    if (u.shape != (3,) or not np.isfinite(u).all() or not np.isfinite([s1, s3, alpha, gamma, max_age]).all()
            or min(s1, s3, max_age) <= 0 or not 0 <= alpha <= 1 or gamma < 0):
        raise ValueError("시작용 배율에는 유한한 꼴 1 계수와 올바른 척도 및 추적 상수가 필요합니다.")
    if gyro_t_s is not None and (not len(gyro_t_s) or not 0 < gyro_t_s[0] <= 1):
        raise ValueError("첫 자이로 구간은 0초에서 시작해 1초 이내에 끝나야 합니다.")
    rate = GYRO_HZ if gyro_t_s is None else round(1 / float(gyro_t_s[0]))
    rel = np.array([1., 0., 0., 0.])
    m0 = np.empty((STOP_TIMES[-1], 3))
    fields = np.empty_like(m0)
    weights = np.empty(len(m0))
    age = 0.
    first = 0
    for stop in STOP_TIMES:
        if min(len(mag), len(B_I), len(gyro) // rate) < stop:
            raise ValueError(f"믿을 초 60개 시작에서 다음 확인 시각인 {stop}초까지 관측이 필요합니다.")
        if mag_t_s is not None and not np.array_equal(mag_t_s[first:stop], np.arange(first + 1, stop + 1)):
            raise ValueError("믿을 초 60개 시작에는 매초 한 개의 자력계 측정이 필요합니다.")
        left, right = first * rate, stop * rate
        edges = np.arange(left, right + 1) / rate
        if gyro_t_s is not None:
            actual = np.asarray(gyro_t_s[left:right], dtype=np.float64)
            if actual.shape != (right - left,) or not np.allclose(actual, edges[1:], atol=1e-12, rtol=0):
                raise ValueError("믿을 초 60개 시작에는 일정한 주파수의 자이로 표본이 필요합니다.")
            edges[1:] = actual
            if first:
                edges[0] = gyro_t_s[left - 1]
        rates = np.asarray(gyro[left:right], dtype=np.float64)
        measured = np.asarray(mag[first:stop], dtype=np.float64)
        reference = np.asarray(B_I[first:stop], dtype=np.float64)
        if (rates.shape != (right - left, 3) or measured.shape != (stop - first, 3)
                or reference.shape != measured.shape):
            raise ValueError("믿을 초 60개 시작에는 각 시각에 3축 관측 한 개가 필요합니다.")
        fields[first:stop] = reference
        if (not np.isfinite(rates).all() or not np.isfinite(measured).all()
                or not np.isfinite(fields[first:stop]).all()):
            raise ValueError("믿을 초 60개 시작에는 유한한 관측이 필요합니다.")
        for j in range(first, stop):
            i = (j - first) * rate
            rel, m0[j] = transport_magnetometer(rel, rates[i:i + rate], edges[i:i + rate + 1], measured[j - first])
        sizes = np.abs(np.linalg.norm(m0[first:stop], axis=1) - np.linalg.norm(fields[first:stop], axis=1))
        for j in range(first, stop):
            x1 = (sizes[j - first] / s1) ** 2
            if j == 0:
                weights[j] = _weight(u, x1, 0.)
                c, b = m0[0].copy(), fields[0].copy()
                continue
            r, db = m0[j] - c, fields[j] - b
            d3 = abs(np.linalg.norm(r) - np.linalg.norm(db))
            x3 = d3 ** 2 / (s3 ** 2 + (gamma * age) ** 2)
            w = weights[j] = _weight(u, x1, x3)
            c, b = c + alpha * w * r, b + alpha * w * db
            age = (1 - w) * (age + 1)
            if age >= max_age:
                c, b, age = m0[j].copy(), fields[j].copy(), 0.
        keep = weights[:stop] >= 0.5
        trusted_count = int(keep.sum())
        if trusted_count >= 60:
            break
        first = stop

    m0, fields = m0[:stop], fields[:stop]
    fallback_all = trusted_count < 2
    if not fallback_all:
        try:
            matrix = wahba(fields[keep].T @ m0[keep])
        except InsufficientGeometryError:
            fallback_all = True
    if fallback_all:
        keep[:] = True
        try:
            matrix = wahba(fields[keep].T @ m0[keep])
        except InsufficientGeometryError as exc:
            raise RuntimeError("acquisition geometry insufficient") from exc
    q0 = Rotation.from_matrix(matrix).as_quat(scalar_first=True)
    q_T = qnormalize(qmul(q0, rel))
    info = np.zeros((3, 3))
    for field in fields[keep]:
        field_cross = skew(field)
        info += (field_cross.T @ field_cross) / mag_variance
    rotation = rotmat(q_T)
    identity = np.eye(3)
    cov = np.linalg.solve(rotation.T @ info @ rotation + identity / np.deg2rad(60.)**2, identity)
    P_T = np.zeros((6, 6))
    P_T[:3, :3] = 0.5 * (cov + cov.T) + (gyro_variance / rate * stop) * identity
    P_T[3:, 3:] = gyro_variance * identity
    return {"T": stop, "q_T": q_T, "P_T": P_T, "bias_T": np.zeros(3),
            "trusted_count": trusted_count, "fallback_all": fallback_all, "w": weights[:stop].copy()}
