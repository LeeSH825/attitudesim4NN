"""직접 시작의 기본 자세와 처음 60초의 센서 관측을 이용한 자세 초기화."""

import numpy as np
from scipy.spatial.transform import Rotation

from .mekf import propagate_attitude, sensor_variances

if "." in __package__:
    from ..attitude.quaternion import qexp, qmul, qnormalize, rotmat, skew
    from ..sensors.timing import CORRECTION, LEGACY_GYRO_HZ, window_timing
else:
    from attitude.quaternion import qexp, qmul, qnormalize, rotmat, skew
    from sensors.timing import CORRECTION, LEGACY_GYRO_HZ, window_timing


# 직접 시작은 t=0에 본체 축과 관성 축이 정렬됐다고 가정한다 (w, x, y, z).
DEFAULT_INITIAL_Q_WXYZ = (1.0, 0.0, 0.0, 0.0)
RAW60_SECONDS = 60


class InsufficientGeometryError(ValueError):
    """측정한 자기장 방향들로는 초기 자세를 결정할 수 없다."""


def mag_intervals(times, start, stop):
    """창 시작 또는 직전 관측부터 각 자력계 표본까지 흐른 초를 구한다."""
    times = np.asarray(times, dtype=np.float64)
    return np.diff(times[start:stop], prepend=times[start - 1] if start else 0.)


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


def acquisition_timing(gyro, mag, gyro_t_s, mag_t_s, gyro_nominal_hz):
    if gyro_t_s is None and mag_t_s is None:
        return window_timing({"gyro_raw_rad_s": gyro, "mag_raw_uT": mag}, gyro_nominal_hz)
    if gyro_t_s is None:
        gyro_t_s = np.arange(1, len(gyro) + 1) / LEGACY_GYRO_HZ
    if mag_t_s is None:
        mag_t_s = np.arange(1, len(mag) + 1)
    return window_timing({"gyro_t_s": gyro_t_s, "mag_t_s": mag_t_s}, gyro_nominal_hz)


def transport_pieces(rel, gyro, pieces, m):
    """갱신 사이의 자이로 조각을 구간 순서대로 적분한다."""
    rel = qnormalize(rel)
    zero_bias = np.zeros(3)
    for piece in pieces:
        if piece.kind == CORRECTION:
            rel = qnormalize(qmul(rel, qexp(piece.angle(gyro))))
        else:
            rel, _ = propagate_attitude(rel, zero_bias, piece.rate(gyro), piece.dt)
    return rel, rotmat(rel) @ m


def _raw60_vectors(rows, count, name):
    vectors = np.asarray(rows[:count], dtype=np.float64)
    if vectors.shape != (count, 3) or not np.isfinite(vectors).all():
        raise ValueError(f"{name}에는 처음 60초 동안의 유한한 3축 표본 {count}개가 필요합니다.")
    return vectors


def initialize_raw60(gyro, mag, B_I, sigmas, *, gyro_t_s=None, mag_t_s=None, gyro_nominal_hz=None, timing=None):
    """처음 60초의 자력계 관측으로 시작 자세와 공분산을 구한다."""
    gyro_variance, mag_variance = sensor_variances(sigmas)
    if timing is None:
        timing = acquisition_timing(gyro, mag, gyro_t_s, mag_t_s, gyro_nominal_hz)
    count = RAW60_SECONDS * timing.mag_rate_hz
    if len(timing.mag) < count:
        raise ValueError(f"초기 자세를 구하려면 자력계 관측이 {count}개 이상 필요합니다.")
    gyro = _raw60_vectors(gyro, timing.counts[count], "자이로")
    mag = _raw60_vectors(mag, count, "자력계")
    fields = _raw60_vectors(B_I, count, "기준장")

    rel = np.array([1.0, 0.0, 0.0, 0.0])
    cross = np.zeros((3, 3))
    info = np.zeros((3, 3))
    q_prefix = np.empty((count, 4))
    for j in range(count):
        rel, m0 = transport_pieces(rel, gyro, timing.groups[j], mag[j])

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
                if j == count - 1:
                    raise RuntimeError("서로 다른 자기장 방향이 부족해 초기 자세를 결정할 수 없습니다.") from exc
                q0 = fallback
        q_prefix[j] = qnormalize(qmul(q0, rel))

    q60 = q_prefix[-1].copy()
    body_to_inertial = rotmat(q60)
    identity = np.eye(3)
    info_body = body_to_inertial.T @ info @ body_to_inertial
    attitude_cov = np.linalg.solve(info_body + identity / np.deg2rad(60.0)**2, identity)
    P60 = np.zeros((6, 6))
    P60[:3, :3] = 0.5 * (attitude_cov + attitude_cov.T) + (gyro_variance / timing.nominal_hz * timing.mag[count - 1]) * identity
    P60[3:, 3:] = gyro_variance * identity
    initial = {"q_prefix": q_prefix, "q60": q60, "P60": P60, "bias60": np.zeros(3)}
    held = timing.prefix_hold(count, gyro)
    if held is not None:
        initial["gyro_prefix_hold"] = held
    return initial
