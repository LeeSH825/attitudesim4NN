"""Split KalmanNet의 한 자력계 갱신에서 두 가지 18차원 입력을 만든다."""

import math

import torch

from .split_dynamics import body, qconj, qlog, qmul, skew


if "." in __package__:
    from ..training.options import LEGACY_ATTITUDE_SCALE_DEG
else:
    from training.options import LEGACY_ATTITUDE_SCALE_DEG

ATTITUDE_SCALE_RAD = math.radians(LEGACY_ATTITUDE_SCALE_DEG)


def split_features(
    q_prior, previous_prior_q, previous_post_q, older_post_q,
    previous_mag, update_count, mag, field_inertial, mag_scale, attitude_scale=ATTITUDE_SCALE_RAD,
):
    """자세 특징 f1, 관측 특징 f2, 정규화된 Jacobian J와 혁신 ν를 반환한다.

    자세는 본체→관성 단위 쿼터니언(wxyz), 자기장은 µT이다. mag_scale은
    학습 데이터 |B_I|의 중앙값(µT)이다. 입력의 마지막 축은 성분이며,
    update_count는 표본당 한 성분이다. 첫 관측에서는 이력 차분을 0으로 둔다.
    """
    if update_count.shape != (*q_prior.shape[:-1], 1):
        raise ValueError("update_count must have one component per attitude")
    first = update_count == 0

    # Δ₁, Δ₂의 세 자세를 모두 현재 사전 자세에서 본 회전벡터로 표현한다.
    inverse_prior = qconj(q_prior)
    xp = qlog(qmul(inverse_prior, previous_post_q)) / attitude_scale
    xa = qlog(qmul(inverse_prior, previous_prior_q)) / attitude_scale
    xo = qlog(qmul(inverse_prior, older_post_q)) / attitude_scale
    last_update = torch.where(first, 0.0, xp - xa)
    post_change = torch.where(first, 0.0, xp - xo)

    predicted_mag = body(q_prior, field_inertial / mag_scale)
    jacobian = skew(predicted_mag) * attitude_scale
    innovation = mag / mag_scale - predicted_mag
    mag_change = torch.where(first, 0.0, (mag - previous_mag) / mag_scale)

    # 각 행을 차례대로 펴서 두 가지에 동일한 9개 Jacobian 성분을 전달한다.
    flat_jacobian = jacobian.flatten(start_dim=-2)
    f1 = torch.cat((last_update, post_change, predicted_mag, flat_jacobian), dim=-1)
    f2 = torch.cat((innovation, mag_change, predicted_mag, flat_jacobian), dim=-1)
    return f1, f2, jacobian, innovation
