"""자력계 시각 사이의 자이로 회전 증분을 텐서로 합성한다."""

import torch

from .split_dynamics import qexp, qmul, qnormalize
from .mag_gate import combine_increments

if "." in __package__:
    from ..sensors.timing import LEGACY_DT, LEGACY_GYRO_HZ, piece_rates
else:
    from sensors.timing import LEGACY_DT, LEGACY_GYRO_HZ, piece_rates


def rotation_increments(gyro, pieces=None):
    if pieces is None:
        return qexp(gyro * LEGACY_DT).reshape(len(gyro), -1, LEGACY_GYRO_HZ, 4)
    return qexp(piece_rates(gyro, pieces) * pieces["dt"].unsqueeze(-1))


def compose(increments, mask, *, normalize=True):
    """첫 조각에서 시작해 합성하고 각 행의 마지막 조각 뒤 채움을 건너뛴다."""
    result = increments[..., 0, :]
    for i, increment in enumerate(increments[..., 1:, :].unbind(dim=-2), 1):
        following = qmul(result, increment)
        if normalize:
            following = qnormalize(following)
        result = torch.where(mask[..., i, None], following, result)
    return result


def gyro_turn(gyro, pieces=None):
    increments = rotation_increments(gyro, pieces)
    if pieces is None:
        return combine_increments(increments)
    return compose(increments.detach(), pieces["mask"])
