"""센서 사전학습의 회전 증분 손실, 자력계 NLL, 특징 정규화."""

import copy
import math
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F

from .data import make_batch

if "." in __package__:
    from ..filters.split_dynamics import qconj, qexp, qlog, qmul
else:
    from filters.split_dynamics import qconj, qexp, qlog, qmul


ATTITUDE_LOSS_SCALE = math.radians(1.0) ** 2


class SensorOutputs(NamedTuple):
    """gyro, hg는 CNN 이력을 제거한 10 Hz 값이며, 나머지는 1 Hz 값이다."""

    gyro: torch.Tensor
    hg: torch.Tensor | None
    mag: torch.Tensor
    hm: torch.Tensor | None
    affine: torch.Tensor
    mu: torch.Tensor
    log_variance: torch.Tensor


def sensor_outputs(sensor, inputs, *, return_hidden=True):
    """필터와 보조 손실이 같은 센서 순전파의 결과를 사용하도록 한다."""
    gyro, hg = sensor.gyro(inputs["g"], active_start=inputs["active_start"], return_hidden=return_hidden)
    affine, mu, log_variance, hm = sensor.mag_distribution(inputs["m"], return_hidden=return_hidden)
    return SensorOutputs(gyro, hg, affine + mu, hm, affine, mu, log_variance)


def _increment_loss(truth, predicted):
    error = qlog(qmul(truth, qconj(predicted)))
    return 1e6 * F.huber_loss(error, torch.zeros_like(error), delta=0.005)


def losses_from_outputs(outputs, labels):
    """보정 gyro의 1·2초 비중첩 증분 손실과 Mag 잔차의 축별 Gaussian NLL."""
    q = labels["q"]
    batch, seconds = outputs.mag.shape[:2]
    if seconds < 1 or q.shape != (batch, seconds + 1, 4):
        raise ValueError("참값 자세는 활성 구간의 시작과 끝을 포함해야 합니다.")
    if outputs.gyro.shape != (batch, 10 * seconds, 3) or labels["mag"].shape != outputs.mag.shape:
        raise ValueError("1초당 자이로 표본 10개와 자력계 표본 1개가 필요합니다.")
    samples = qexp(0.1 * outputs.gyro.reshape(batch, seconds, 10, 3))
    increments = samples[:, :, 0]
    for sample in samples[:, :, 1:].unbind(dim=2):
        increments = qmul(increments, sample)
    lg = _increment_loss(qmul(qconj(q[:, :-1]), q[:, 1:]), increments)
    even_seconds = 2 * (seconds // 2)
    if even_seconds:
        predicted = qmul(increments[:, :even_seconds:2], increments[:, 1:even_seconds:2])
        truth = qmul(qconj(q[:, :even_seconds:2]), q[:, 2:even_seconds + 1:2])
        lg = lg + 0.5 * _increment_loss(truth, predicted)

    residual_target = labels["mag"] - outputs.affine
    log_var = outputs.log_variance
    lm = ((residual_target - outputs.mu).square() * torch.exp(-log_var)
          + log_var + 1e-4 * log_var.square()).mean()
    return lg, lm


def sensor_losses(sensor, inputs, labels):
    """하나의 미니배치에서 (gyro 보조 손실, Mag 보조 손실)을 계산한다."""
    return losses_from_outputs(sensor_outputs(sensor, inputs, return_hidden=False), labels)


def direction_loss(corrected, truth):
    """자기장 벡터 사이 각도의 평균 제곱을 rad²로 계산한다."""
    cross = torch.linalg.vector_norm(torch.linalg.cross(corrected, truth, dim=-1), dim=-1)
    dot = (corrected * truth).sum(dim=-1)
    # 영벡터의 atan2(0, 0)은 값과 기울기를 모두 0으로 둔다.
    dot = torch.where((cross == 0) & (dot == 0), torch.ones_like(dot), dot)
    return torch.atan2(cross, dot).square().mean()


def _loss_terms(outputs, labels, mag_nn):
    lg, lm = losses_from_outputs(outputs, labels)
    if mag_nn == "direction":
        return lg, lm, direction_loss(outputs.mag, labels["mag"])
    if mag_nn != "legacy":
        raise ValueError(f"알 수 없는 자력계 손실: {mag_nn}")
    return lg, lm


def check_loss_scales(scales, mag_nn):
    """선택한 자력계 손실에 맞는 척도 수를 확인한다."""
    if {"legacy": 3, "direction": 4}.get(mag_nn) != len(scales):
        raise ValueError(f"자력계 손실 {mag_nn}과 척도 {len(scales)}개의 구성이 다릅니다.")


def _context_ids(ds):
    """고르게 최대 64개의 서로 다른 TRAIN 창을 고른다."""
    ids = np.asarray(ds.ids("TRAIN"))
    if not ids.size:
        raise ValueError("센서 척도를 구하려면 TRAIN 창이 필요합니다.")
    return ids[np.linspace(0, len(ids) - 1, min(64, len(ids)), dtype=int)]


def _scales(*terms):
    if not all(torch.isfinite(value) for value in terms):
        raise FloatingPointError("센서 보조 손실의 척도가 유한하지 않습니다.")
    return (ATTITUDE_LOSS_SCALE, *(max(abs(value.item()), 1e-8) for value in terms))


@torch.no_grad()
def loss_scales(sensor, ds, *, mag_nn="legacy"):
    """사전학습 전, 고정한 TRAIN 창 가운데 처음 네 창(최대)에서 척도를 잰다."""
    sensor.eval()
    inputs, labels = make_batch(ds, _context_ids(ds)[:4], 60, 10, sensor_only=True)
    outputs = sensor_outputs(sensor, inputs, return_hidden=False)
    return _scales(*_loss_terms(outputs, labels, mag_nn))


@torch.no_grad()
def clip_gradients(parameters):
    """현재 단계의 전체 L2 노름을 10으로 제한하고, 제한 전 노름과 계수를 반환한다."""
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        raise FloatingPointError("갱신할 기울기가 없습니다.")
    peak = torch.stack([g.abs().max() for g in grads]).max().item()
    if not math.isfinite(peak):
        raise FloatingPointError("기울기가 유한하지 않습니다.")
    if peak == 0:
        return 0.0, 1.0
    norm = peak * math.sqrt(sum((g / peak).square().sum().item() for g in grads))
    if not math.isfinite(norm):
        raise FloatingPointError("기울기의 L2 노름이 유한하지 않습니다.")
    coef = min(1.0, 10.0 / max(norm, 1e-300))
    if coef < 1.0:
        for g in grads:
            g.mul_(coef)
    return norm, coef


def pretrain_sensor(sensor, ds, scales, updates=300, lr=1e-4, batch=128, *, on_record=None,
                    seed=11, mag_nn="legacy"):
    """선택 VAL에서 최선인 센서를 복원한다. 각 갱신·검증이 끝나면 on_record를 호출한다."""
    if updates < 0 or batch < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("갱신 수는 0 이상, 배치 크기와 학습률은 양수여야 합니다.")
    train_ids = ds.ids("TRAIN")
    val_ids = ds.validation_ids
    if len(train_ids) == 0 or len(val_ids) == 0 or ds.window_s < 70:
        raise ValueError("사전학습에는 70초 이상의 TRAIN과 선택 VAL 창이 필요합니다.")
    check_loss_scales(scales, mag_nn)
    _, s1, s2 = scales[:3]
    if not all(math.isfinite(s) and s > 0 for s in scales[1:]):
        raise ValueError("센서 보조 손실 척도는 유한한 양수여야 합니다.")
    sensor.eval().requires_grad_(True)
    rng = np.random.default_rng(seed + 100)
    optimizer = torch.optim.Adam(sensor.parameters(), lr=lr)

    def objective(ids, offset):
        inputs, labels = make_batch(ds, ids, offset, 10, sensor_only=True)
        outputs = sensor_outputs(sensor, inputs, return_hidden=False)
        terms = _loss_terms(outputs, labels, mag_nn)
        value = terms[0] / s1 + terms[1] / s2
        if len(terms) == 3:
            value = value + terms[2] / scales[3]
        if not torch.isfinite(value):
            raise FloatingPointError("센서 사전학습 목적이 유한하지 않습니다.")
        return value, terms

    @torch.no_grad()
    def score():
        values = [objective(val_ids[i:i + batch], 60)[0].item() for i in range(0, len(val_ids), batch)]
        return float(np.mean(values))

    records = []
    validation = [{"step": 0, "value": score()}]
    if on_record is not None:
        on_record({"validation": validation[-1]})
    best, selected_step, selected_state = math.inf, None, None
    for step in range(1, updates + 1):
        ids = rng.choice(train_ids, size=min(batch, len(train_ids)), replace=False)
        offset = int(rng.integers(0, ds.window_s - 10))
        optimizer.zero_grad(set_to_none=True)
        value, terms = objective(ids, offset)
        lg, lm = terms[:2]
        value.backward()
        norm, coef = clip_gradients(sensor.parameters())
        optimizer.step()
        records.append(dict(step=step, ids=ids.tolist(), offset=offset, objective=value.item(),
                            lg=lg.item(), lm=lm.item(), gradient_norm=norm, clip=coef))
        if len(terms) == 3:
            records[-1]["ld"] = terms[2].item()
        if on_record is not None:
            on_record(records[-1])
        if step % 50 == 0 or step == updates:
            current = score()
            validation.append({"step": step, "value": current})
            if on_record is not None:
                on_record({"validation": validation[-1]})
            if current < best:
                best, selected_step = current, step
                selected_state = copy.deepcopy(sensor.state_dict())
    if selected_state is not None:
        sensor.load_state_dict(selected_state)
    sensor.zero_grad(set_to_none=True)
    return dict(updates=updates, selected_step=selected_step, records=records, validation=validation)


@torch.no_grad()
def refit_context(gain, sensor, ds, *, mag_nn="legacy"):
    """최대 64개 TRAIN 창의 활성 특징으로 버퍼를 채우고 첫 묶음의 손실 척도를 낸다."""
    sensor.eval()
    chosen = _context_ids(ds)
    net = gain.split
    totals = [torch.zeros_like(net.gmean), torch.zeros_like(net.mmean)]
    squares = [torch.zeros_like(net.gmean), torch.zeros_like(net.mmean)]
    counts = [0, 0]
    # 이력과 중간 CNN 출력을 64창 모두에 대해 동시에 보관하지 않는다.
    for i in range(0, len(chosen), 4):
        inputs, labels = make_batch(ds, chosen[i:i + 4], 60, 10, sensor_only=True)
        outputs = sensor_outputs(sensor, inputs)
        if i == 0:
            scales = _scales(*_loss_terms(outputs, labels, mag_nn))
        for j, hidden in enumerate((outputs.hg, outputs.hm)):
            if hidden is None:
                continue
            active = hidden.flatten(0, 1)
            totals[j] += active.sum(dim=0)
            squares[j] += active.square().sum(dim=0)
            counts[j] += len(active)
    for j, (mean_buffer, scale_buffer) in enumerate(((net.gmean, net.gscale), (net.mmean, net.mscale))):
        if not counts[j]:
            continue
        mean, second = totals[j] / counts[j], squares[j] / counts[j]
        std = (second - mean.square()).clamp_min(0).sqrt()
        floor = (0.05 * second.mean().sqrt()).clamp_min(1e-3)
        mean_buffer.copy_(mean)
        scale_buffer.copy_(std.clamp_min(floor))
    return scales
