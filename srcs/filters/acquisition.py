"""직접 시작의 기본 자세와 처음 60초의 센서 관측을 이용한 자세 초기화."""

import numpy as np
from scipy.spatial.transform import Rotation

from .mekf import propagate_attitude, sensor_variances

if "." in __package__:
    from ..attitude.quaternion import qmul, qnormalize, rotmat, skew
    from ..configs.stage3 import GYRO_HZ
else:
    from attitude.quaternion import qmul, qnormalize, rotmat, skew
    from configs.stage3 import GYRO_HZ


# 직접 시작은 t=0에 본체 축과 관성 축이 정렬됐다고 가정한다 (w, x, y, z).
DEFAULT_INITIAL_Q_WXYZ = (1.0, 0.0, 0.0, 0.0)
RAW60_SECONDS = 60


class InsufficientGeometryError(ValueError):
    """측정한 자기장 방향들로는 초기 자세를 결정할 수 없다."""


def transport_magnetometer(rel, gyro, gyro_edges_s, m):
    """이전 상대 자세에서 자이로를 적분하고, 구간 끝의 자기장 m을 0초 본체 축으로 옮긴다."""
    rel = qnormalize(rel)
    zero_bias = np.zeros(3)
    for rate, dt in zip(gyro, np.diff(gyro_edges_s), strict=True):
        rel, _ = propagate_attitude(rel, zero_bias, rate, dt)

    m0 = rotmat(rel) @ m
    return rel, m0


def _unit_direction(vector):
    vector = np.asarray(vector, dtype=np.float64)
    length = np.linalg.norm(vector)
    if length == 0:
        raise ValueError("영벡터의 방향은 정의되지 않습니다.")
    return vector / length


def align_vector(body, inertial):
    """본체 벡터를 관성계 벡터에 맞추는 최단 회전."""
    source = _unit_direction(body)
    target = _unit_direction(inertial)
    halfway = source + target
    if np.linalg.norm(halfway) < 1e-10:
        basis = np.eye(3)[np.argmin(np.abs(source))]
        return qnormalize(np.r_[0.0, np.cross(source, basis)])
    return qnormalize(np.r_[0.5 * (halfway @ halfway), np.cross(source, halfway)])


def wahba(cross):
    """교차 행렬 Σ outer(B_I, m0)에서 초기 본체 → 관성 회전을 구한다."""
    left, singular_values, right_t = np.linalg.svd(np.asarray(cross, dtype=np.float64))
    if singular_values[1] <= max(1e-10 * singular_values[0], 1e-20):
        raise InsufficientGeometryError("초기 자세를 결정하려면 독립적인 자기장 방향 두 개가 필요합니다.")
    if np.linalg.det(left @ right_t) < 0.0:
        left[:, -1] *= -1.0
    return left @ right_t


def raw60_grid(gyro_t_s, mag_t_s):
    """첫 60초의 시각을 확인하고 자이로 경계와 주파수를 구한다."""
    if mag_t_s is not None and not np.array_equal(mag_t_s[:RAW60_SECONDS], np.arange(1, RAW60_SECONDS + 1)):
        raise ValueError("raw60에는 1초부터 60초까지 매초 한 개의 자력계 측정이 필요합니다.")
    if gyro_t_s is None:
        return np.arange(RAW60_SECONDS * GYRO_HZ + 1) / GYRO_HZ, GYRO_HZ

    if not len(gyro_t_s) or not 0 < gyro_t_s[0] <= 1:
        raise ValueError("첫 자이로 구간은 0초에서 시작해 1초 이내에 끝나야 합니다.")
    rate = round(1 / float(gyro_t_s[0]))
    count = RAW60_SECONDS * rate
    edges = np.r_[0., np.asarray(gyro_t_s[:count], dtype=np.float64)]
    if (len(edges) != count + 1 or not np.array_equal(edges[::rate], np.arange(RAW60_SECONDS + 1))
            or not np.allclose(np.diff(edges), 1 / rate)):
        raise ValueError("raw60에는 매 정수 초에 맞는 일정 주파수의 자이로 표본이 필요합니다.")
    return edges, rate


def _raw60_vectors(rows, count, name):
    vectors = np.asarray(rows[:count], dtype=np.float64)
    if vectors.shape != (count, 3) or not np.isfinite(vectors).all():
        raise ValueError(f"{name}에는 처음 60초 동안의 유한한 3축 표본 {count}개가 필요합니다.")
    return vectors


def initialize_raw60(gyro, mag, B_I, sigmas, *, gyro_t_s=None, mag_t_s=None):
    """1~60초의 자이로와 1 Hz 자기장으로 q_prefix, q60, P60, bias60을 구한다.

    자이로 시각을 생략하면 세 배열이 같은 구간을 덮고 자이로가 GYRO_HZ로
    기록됐다고 가정한다. 다른 주파수로 기록된 창은 gyro_t_s를 함께 넘긴다.
    """
    gyro_variance, mag_variance = sensor_variances(sigmas)
    if gyro_t_s is None and (len(gyro) != GYRO_HZ * len(mag) or len(B_I) != len(mag)):
        raise ValueError(
            f"시각이 없으면 같은 구간의 {GYRO_HZ} Hz 자이로와 1 Hz 자기장이 필요합니다. "
            "저장된 gyro_t_s를 전달하세요."
        )
    edges, rate = raw60_grid(gyro_t_s, mag_t_s)
    gyro = _raw60_vectors(gyro, len(edges) - 1, "gyro")
    mag = _raw60_vectors(mag, RAW60_SECONDS, "mag")
    fields = _raw60_vectors(B_I, RAW60_SECONDS, "B_I")

    rel = np.array([1.0, 0.0, 0.0, 0.0])
    cross = np.zeros((3, 3))
    info = np.zeros((3, 3))
    q_prefix = np.empty((RAW60_SECONDS, 4))
    for j in range(RAW60_SECONDS):
        start = j * rate
        stop = start + rate
        rel, m0 = transport_magnetometer(rel, gyro[start:stop], edges[start:stop + 1], mag[j])

        field = fields[j]
        cross += np.outer(field, m0)
        field_cross = skew(field)
        info += (field_cross.T @ field_cross) / mag_variance
        if j == 0:
            fallback = align_vector(m0, field)
            q0 = fallback
        else:
            try:
                q0 = Rotation.from_matrix(wahba(cross)).as_quat(scalar_first=True)
            except InsufficientGeometryError as exc:
                if j == RAW60_SECONDS - 1:
                    raise RuntimeError("acquisition geometry insufficient") from exc
                q0 = fallback
        q_prefix[j] = qnormalize(qmul(q0, rel))

    q60 = q_prefix[-1].copy()
    body_to_inertial = rotmat(q60)
    identity = np.eye(3)
    info_body = body_to_inertial.T @ info @ body_to_inertial
    attitude_cov = np.linalg.solve(info_body + identity / np.deg2rad(60.0)**2, identity)
    P60 = np.zeros((6, 6))
    P60[:3, :3] = 0.5 * (attitude_cov + attitude_cov.T) + (gyro_variance / rate * RAW60_SECONDS) * identity
    P60[3:, 3:] = gyro_variance * identity
    return {"q_prefix": q_prefix, "q60": q60, "P60": P60, "bias60": np.zeros(3)}
