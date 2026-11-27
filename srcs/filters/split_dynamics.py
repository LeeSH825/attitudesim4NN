"""Split KalmanNet의 자이로 전파와 오른쪽 자세 오차 주입.

쿼터니언은 본체→관성 회전을 나타내는 (w, x, y, z) 순서다.
벡터 성분은 마지막 축에 두고, 앞쪽 축은 배치로 처리한다.
"""

import math

import torch


def qnormalize(q):
    """유한하고 영이 아닌 쿼터니언을 단위 쿼터니언으로 만든다."""
    scaled = q / q.abs().amax(dim=-1, keepdim=True)
    return scaled / torch.linalg.vector_norm(scaled, dim=-1, keepdim=True)


def qmul(a, b):
    """Hamilton 곱 a ⊗ b."""
    a, b = torch.broadcast_tensors(a, b)
    aw, av = a[..., :1], a[..., 1:]
    bw, bv = b[..., :1], b[..., 1:]
    scalar = aw * bw - (av * bv).sum(dim=-1, keepdim=True)
    vector = aw * bv + bw * av + torch.linalg.cross(av, bv, dim=-1)
    return torch.cat((scalar, vector), dim=-1)


def qconj(q):
    """단위 쿼터니언의 역회전을 나타내는 켤레를 구한다."""
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def qexp(rotation_rad):
    """회전벡터(rad)를 단위 쿼터니언으로 바꾼다."""
    half_angle = 0.5 * torch.linalg.vector_norm(rotation_rad, dim=-1, keepdim=True)
    vector = (0.5 * torch.sinc(half_angle / math.pi)) * rotation_rad
    return torch.cat((half_angle.cos(), vector), dim=-1)


def qlog(q):
    """회전각이 π 이하인 주 회전벡터(rad)를 구한다."""
    q = qnormalize(q)
    q = torch.where(q[..., :1] < 0, -q, q)
    vector = q[..., 1:]
    length = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    angle = 2 * torch.atan2(length, q[..., :1])
    # 0에서의 극한은 2이다. 선택되지 않는 나눗셈도 유한해야 역전파가 가능하다.
    small = (length < 1e-8) | (length == 0)
    safe_length = torch.where(small, 1.0, length)
    scale = torch.where(small, 2 + length.square() / 3, angle / safe_length)
    return vector * scale


def body(q, inertial_vector):
    """단위 자세 q로 관성계 벡터를 본체 좌표계로 옮긴다."""
    vector, inertial_vector = torch.broadcast_tensors(q[..., 1:], inertial_vector)
    cross = torch.linalg.cross(vector, inertial_vector, dim=-1)
    return inertial_vector - 2 * q[..., :1] * cross + 2 * torch.linalg.cross(vector, cross, dim=-1)


def skew(vector):
    """skew(a) @ b = a × b를 만족하는 행렬."""
    x, y, z = vector.unbind(dim=-1)
    zero = torch.zeros_like(x)
    entries = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1)
    return entries.reshape(*vector.shape[:-1], 3, 3)


def inject_correction(q, correction_rad):
    """본체 축 회전벡터를 오른쪽에 곱해 자세를 갱신한다."""
    return qnormalize(qmul(q, qexp(correction_rad)))


def propagate_attitude(q, gyro_rad_s, dt_s):
    """자이로 구간 평균 각속도(rad/s)로 dt_s초 전파한다.

    dt_s는 스칼라 또는 각 배치 항목의 구간 길이다.
    """
    dt = torch.as_tensor(dt_s, dtype=gyro_rad_s.dtype, device=gyro_rad_s.device)
    if dt.ndim < gyro_rad_s.ndim:
        dt = dt.unsqueeze(-1)
    return inject_correction(q, gyro_rad_s * dt)
