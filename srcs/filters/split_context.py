"""센서 보정기에서 전달할 초별 특징과 창 안의 이동 통계."""

import math

import torch
from torch.nn.functional import normalize, one_hot

from .split_dynamics import body, qexp, qlog, qmul, qnormalize
from .gyro_rotation import LEGACY_DT, LEGACY_GYRO_HZ, compose, rotation_increments


_BLOCK_WIDTHS = {
    "hidden": (240, 192),
    "calibrator": (6, 7),
    "window": (5, 3),
    "physical": (3, 2),
    "oracle_vector": (3, 3),
    "oracle_magnitude": (1, 1),
    "mag_check": (0, 2),
}
_EMA_SECONDS = (10, 60)
_EMA_RATES = tuple(1 - math.exp(-1 / tau) for tau in _EMA_SECONDS)


def block_widths(source, gyro_nn):
    """특징 종류와 자이로 보정 방식에 따른 두 센서의 차원."""
    g, m = _BLOCK_WIDTHS[source]
    return (0 if gyro_nn == "affine" and source in ("hidden", "calibrator") else g), m


def tangent_confidence(q, field, log_variance):
    """예측 자기장 접평면에 제한한 정밀도 행렬에서 로그분산 두 개를 구한다."""
    scale = field.abs().amax(dim=-1, keepdim=True)
    if (scale == 0).any():
        raise ValueError("접평면 신뢰도를 구하려면 영이 아닌 관성계 기준장이 필요합니다.")
    direction = normalize(body(q, field / scale), dim=-1)
    axis = one_hot(direction.abs().argmin(dim=-1), num_classes=3).to(direction)
    first = normalize(torch.linalg.cross(direction, axis), dim=-1)
    second = torch.linalg.cross(direction, first)
    basis = torch.stack((first, second), dim=-1)
    precision = basis.transpose(-1, -2) @ ((-log_variance).exp().unsqueeze(-1) * basis)
    return -torch.linalg.eigvalsh(precision).flip((-1,)).log()


def _rotation_vector(gyro):
    increments = qexp(LEGACY_DT * gyro)
    q = qnormalize(increments[:, 0])
    for rotation in increments[:, 1:].unbind(dim=1):
        q = qnormalize(qmul(q, rotation))
    return qlog(q)


def _sample_mean(values, mask):
    if mask is None:
        return values.mean(dim=1)
    return torch.where(mask[..., None], values, 0.).sum(dim=1) / mask.sum(dim=1, keepdim=True)


def _window_values(gyro, mismatch, previous, statistics, dt, mask=None):
    if mask is None:
        x = torch.linalg.vector_norm(gyro, dim=-1).mean(dim=1, keepdim=True)
        std = gyro.std(dim=1, correction=0)
    else:
        x = _sample_mean(torch.linalg.vector_norm(gyro, dim=-1, keepdim=True), mask)
        centered = gyro - _sample_mean(gyro, mask).unsqueeze(1)
        std = _sample_mean(centered.square(), mask).sqrt()
    y = mismatch
    if previous is None or previous[2].shape[-1] == 0:
        ema_g, ema_m, history = x.expand(-1, 2), y.expand(-1, 2), y
    else:
        old_g, old_m, history = previous
        elapsed = dt.reshape(-1, 1)
        rates = torch.where(elapsed == 1, x.new_tensor(_EMA_RATES), 1 - torch.exp(-elapsed / x.new_tensor(_EMA_SECONDS)))
        ema_g, ema_m = old_g + rates * (x - old_g), old_m + rates * (y - old_m)
        history = torch.cat((history[:, -9:], y), dim=-1)
    g = torch.cat((std, x.expand(-1, 2) if statistics else ema_g), dim=-1)
    m = torch.cat((y.expand(-1, 2) if statistics else ema_m, history.std(dim=-1, correction=0, keepdim=True)), dim=-1)
    return g, m, (ema_g, ema_m, history)


def _hidden(hg, hm, second, pieces):
    if hg is None:
        return None, hm[:, second]
    if pieces is None:
        return hg[:, (second + 1) * LEGACY_GYRO_HZ - 1], hm[:, second]
    last = pieces["last_index"][:, second]
    if (last < 0).any():
        raise ValueError("자이로 은닉 특징을 사용하려면 첫 자력계 시각까지 자이로 값이 하나 이상 도착해야 합니다.")
    return hg[torch.arange(len(hg), device=hg.device), last], hm[:, second]


def context_blocks(sources, outputs, field, q, second, *, dt, labels=None, window=None, statistics=False, pieces=None):
    """현재 초의 특징을 종류별로 만들고 다음 초로 넘길 이동 통계를 돌려준다."""
    g, m = {}, {}
    mask = None
    if pieces is not None:
        needs_samples = (set(sources).intersection(("window", "oracle_vector", "oracle_magnitude"))
                         or ("calibrator" in sources and outputs.gyro_correction is not None))
        if needs_samples:
            start = pieces["first_index"][:, second, None]
            count = pieces["last_index"][:, second, None] + 1 - start
            if (count <= 0).any():
                raise ValueError("자이로 표본 통계 특징에는 자력계 관측 사이에 도착한 자이로 값이 필요합니다.")
            offsets = torch.arange(int(count.max()), device=q.device)
            mask = offsets < count
            indices = torch.where(mask, start + offsets, 0)
            rows = torch.arange(len(q), device=q.device)[:, None]

    def observations(values):
        if pieces is None:
            return values[:, LEGACY_GYRO_HZ * second:LEGACY_GYRO_HZ * (second + 1)]
        if mask is None:
            return values[:, :0]
        return values[rows, indices]
    if "hidden" in sources:
        hidden_g, m["hidden"] = _hidden(outputs.hg, outputs.hm, second, pieces)
        if hidden_g is not None:
            g["hidden"] = hidden_g

    # 보정기와 필터 자세에서 오는 기울기는 은닉 특징에만 허용한다.
    with torch.no_grad():
        gyro, mag = observations(outputs.gyro), outputs.mag[:, second]
        if "calibrator" in sources or "window" in sources:
            mismatch = (torch.linalg.vector_norm(mag, dim=-1, keepdim=True)
                        - torch.linalg.vector_norm(field, dim=-1, keepdim=True))
        if "calibrator" in sources:
            if outputs.gyro_correction is not None:
                g["calibrator"] = torch.cat((_sample_mean(observations(outputs.gyro_correction), mask),
                                             _sample_mean(observations(outputs.gyro_ratio), mask)), dim=-1)
            m["calibrator"] = torch.cat((outputs.mu[:, second], outputs.log_variance[:, second], mismatch), dim=-1)
        if "window" in sources:
            g["window"], m["window"], window = _window_values(gyro, mismatch, window, statistics, dt, mask)
        if "physical" in sources:
            if pieces is None:
                g["physical"] = _rotation_vector(gyro)
            else:
                group = {k: v[:, second:second+1] for k, v in pieces.items() if v.ndim >= 2}
                rotations = rotation_increments(outputs.gyro, group)
                g["physical"] = qlog(compose(rotations, group["mask"])[:, 0])
            m["physical"] = tangent_confidence(q, field, outputs.log_variance[:, second])
        if "oracle_vector" in sources or "oracle_magnitude" in sources:
            if labels is None or not {"gyro", "mag"}.issubset(labels):
                raise ValueError("진단용 특징을 만들려면 같은 구간의 자이로와 자력계 참값이 필요합니다.")
            dg = _sample_mean(gyro - observations(labels["gyro"]), mask)
            dm = mag - labels["mag"][:, second]
            if "oracle_vector" in sources:
                g["oracle_vector"], m["oracle_vector"] = dg, dm
            if "oracle_magnitude" in sources:
                g["oracle_magnitude"] = torch.linalg.vector_norm(dg, dim=-1, keepdim=True)
                m["oracle_magnitude"] = torch.linalg.vector_norm(dm, dim=-1, keepdim=True)
        if "mag_check" in sources:
            field_norm = torch.linalg.vector_norm(field, dim=-1)
            if (field_norm == 0).any():
                raise ValueError("자력계 검사값을 구하려면 영이 아닌 관성계 기준장이 필요합니다.")
            direction = body(q, field) / field_norm.unsqueeze(-1)
            magnitude_error = (torch.linalg.vector_norm(mag, dim=-1) - field_norm).abs()
            perpendicular = mag - (mag * direction).sum(dim=-1, keepdim=True) * direction
            direction_error = torch.linalg.vector_norm(perpendicular, dim=-1)
            m["mag_check"] = torch.stack((torch.log1p(magnitude_error), torch.log1p(direction_error)), dim=-1)
    return g, m, window


def raw_context(sources, outputs, field, q, second, *, dt, labels=None, window=None, hg=None, hm=None, pieces=None):
    """선택한 종류의 블록을 센서별로 이어 붙인다."""
    if len(sources) == 1 and sources[0] == "hidden":
        if outputs is not None:
            hg, hm = outputs.hg, outputs.hm
        xg, xm = _hidden(hg, hm, second, pieces)
        return xg if xg is not None else xm[:, :0], xm, None
    g, m, window = context_blocks(sources, outputs, field, q, second, dt=dt, labels=labels, window=window, pieces=pieces)
    xg = torch.cat([g[k] for k in sources if k in g], dim=-1) if g else field[:, :0]
    xm = torch.cat([m[k] for k in sources], dim=-1)
    return xg, xm, window
