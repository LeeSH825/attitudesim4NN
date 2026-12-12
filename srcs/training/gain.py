"""10초 구간별 Split 이득·센서 교대 학습과 창 전체의 자세 검증."""

import numpy as np
import torch

from .data import acquisition_for_start, make_batch, observation_count, start_offset
from .options import validate_start_control
from .sensors import (SensorOutputs, check_loss_scales, clip_gradients, direction_loss,
                      losses_from_outputs, mean_or_zero, sensor_outputs)

if "." in __package__:
    from ..filters.mag_gate import MagGate, mag_gate_step
    from ..filters.gyro_rotation import gyro_turn
    from ..filters.split_dynamics import qconj, qlog, qmul
    from ..filters.split_filter import restore_split_state, run_split
    from ..sensors.gyro_nn import active_gyro_samples
    from ..attitude.quaternion import qangle
else:
    from filters.mag_gate import MagGate, mag_gate_step
    from filters.gyro_rotation import gyro_turn
    from filters.split_dynamics import qconj, qlog, qmul
    from filters.split_filter import restore_split_state, run_split
    from sensors.gyro_nn import active_gyro_samples
    from attitude.quaternion import qangle


SEGMENT_SECONDS = 10


def training_schedule(train_ids, batch, passes, window_s, *, seed=11, start="raw60"):
    """각 pass의 창을 한 번 섞고, 같은 창 묶음의 10초 구간을 시간순으로 낸다."""
    if batch < 1 or passes < 1:
        raise ValueError("batch와 passes는 양수여야 합니다.")
    first = start_offset(start)
    tracking_s = window_s - first
    if tracking_s <= 0 or tracking_s % SEGMENT_SECONDS:
        raise ValueError(f"{start} 뒤에 10초 단위의 학습 구간이 필요합니다.")
    for epoch in range(passes):
        order = np.random.default_rng(seed + epoch).permutation(train_ids)
        for pos in range(0, len(order), batch):
            lane = order[pos:pos + batch].tolist()
            for off_s in range(first, window_s, SEGMENT_SECONDS):
                yield lane, off_s


def make_optimizers(gain, sensor=None):
    """두 가지와 특징 경로가 Adam을 공유한다. 센서는 별도의 Adam을 쓴다."""
    opt_gain = torch.optim.Adam(gain.parameters(), lr=1e-3)
    opt_sensor = torch.optim.Adam(sensor.parameters(), lr=1e-4) if sensor is not None else None
    return opt_gain, opt_sensor


def _gain_parameters(gain, branch):
    net = gain.split
    layers = [net.l1, net.GRU1, net.l2] if branch == 0 else [net.l3, net.GRU2, net.l4]
    if net.use_context:
        layers.extend(layer for layer in (net.project_g, net.project_m, net.mod_g, net.mod_m) if layer is not None)
        if net.injection == "gain_sigmoid":
            layers.append(net.gate_m)
        if net.injection == "attention":
            layers.extend((net.query_g, net.key_g, net.value_g, net.query_m, net.key_m, net.value_m))
    parameters = [parameter for layer in layers for parameter in layer.parameters()]
    if net.use_context and net.injection == "attention":
        parameters.extend((net.lag_g, net.lag_m))
    if getattr(gain, "mag_gate", None) is not None and gain.mag_gate_training != "frozen":
        parameters.extend(gain.mag_gate.parameters())
    return parameters


def _sensor_outputs(gain, sensor, inputs):
    if sensor is None:
        return None
    net = gain.split
    return sensor_outputs(sensor, inputs, return_hidden=net.use_context and "hidden" in net.feature_sources,
                          details=net.needs_details)


@torch.no_grad()
def mag_gate_scales(sensor, ds, *, start="raw60", batch=4, quantile=0.99, floor=0.5, constants=(0.3, 0.05, 180.0)):
    """TRAIN 창에서 배율을 1로 고정해 추적한 두 검사값의 분위(처음 값 99 %)를 구한다.

    변화 척도는 크기 척도에 floor를 곱한 값보다 작아지지 않는다.

    보정 출력은 검증과 같은 방식으로 30초씩 묶어 구한다.
    """
    first = start_offset(start)
    ids = ds.ids("TRAIN")
    gate = MagGate("log_linear", constants=constants)
    samples1, samples3 = [], []
    sensor.eval()
    for pos in range(0, len(ids), batch):
        lane = ids[pos:pos + batch]
        mask = np.stack([ds.mag_disturbance_mask(i) for i in lane])
        if mask.dtype != np.bool_ or mask.shape != (len(lane), observation_count(ds, ds.window_s)):
            raise ValueError("자력계 교란 마스크에는 각 창의 측정 초별 불리언이 필요합니다.")
        state = None
        for off in range(first, ds.window_s, 30):
            seconds = min(30, ds.window_s - off)
            inputs, _ = make_batch(ds, lane, off, seconds, include_qinit=False, start_mode=start)
            outputs = sensor_outputs(sensor, inputs, return_hidden=False)
            turns = gyro_turn(outputs.gyro, pieces=inputs.get("pieces"))
            d1, d3 = [], []
            for j in range(observation_count(ds, seconds)):
                mag = outputs.mag[:, j]
                initial = torch.full((len(lane),), state is None, dtype=torch.bool)
                if state is None:
                    state = (torch.zeros_like(mag), torch.zeros_like(mag), mag.new_zeros((len(lane), 1)))
                _, size, change, _, state = mag_gate_step(
                    gate, mag, inputs["BI"][:, j], turns[:, j], state, initial, dt=inputs["mag_dt_s"][:, j], always_open=True)
                d1.append(size)
                d3.append(change)
            clean = ~mask[:, observation_count(ds, off):observation_count(ds, off + seconds)]
            if off == first:
                clean[:, 0] = False
            samples1.append(torch.stack(d1, dim=1).numpy()[clean])
            samples3.append(torch.stack(d3, dim=1).numpy()[clean])
    if not any(sample.size for sample in samples1) or not any(sample.size for sample in samples3):
        raise ValueError("자력계 배율의 두 척도를 구할 교란 없는 TRAIN 표본이 필요합니다.")
    s1 = float(np.quantile(np.concatenate(samples1), quantile))
    s3 = max(float(np.quantile(np.concatenate(samples3), quantile)), s1 * floor)
    if not np.isfinite([s1, s3]).all() or min(s1, s3) <= 0:
        raise ValueError("자력계 배율의 두 척도는 유한한 양수여야 합니다.")
    return {"s1": s1, "s3": s3}


def _advance(gain, state, inputs, outputs, labels=None, *, trace=False):
    timing = {"pieces": inputs["pieces"]} if "pieces" in inputs else {}
    if outputs is None:
        if timing:
            gyro, _ = active_gyro_samples(inputs["g"], inputs["active_start"], inputs["g_lengths"])
        else:
            gyro = inputs["g"][:, inputs["active_start"]:]
        return gain(state, gyro, inputs["m"], inputs["BI"], mag_dt_s=inputs["mag_dt_s"], trace=trace, **timing)
    return gain(state, outputs.gyro, outputs.mag, inputs["BI"], outputs.hg, outputs.hm,
                outputs=outputs, labels=labels, mag_dt_s=inputs["mag_dt_s"], trace=trace, **timing)


def _attitude_loss(posterior, truth, *, keep_mag=None):
    if keep_mag is not None:
        posterior, truth = posterior[keep_mag], truth[keep_mag]
    error = qlog(qmul(qconj(posterior), truth))
    return mean_or_zero(error.square().sum(dim=-1))


def _step(optimizer, parameters, objective):
    if not torch.isfinite(objective):
        raise FloatingPointError("학습 목적함수가 유한하지 않습니다.")
    objective.backward()
    norm, coef = clip_gradients(parameters)
    optimizer.step()
    return norm, coef


def train_round(gain, sensor, optimizers, inputs, labels, state, round_index, joint, warmup, scales,
                *, mag_nn="legacy", mag_disturbance_mask=None):
    """한 round의 (갱신한 모델로 재계산한 SplitState, 단계별 학습 기록)을 반환한다."""
    opt_gain, opt_sensor = optimizers
    if joint and (sensor is None or opt_sensor is None):
        raise ValueError("연계 학습에는 센서 모델과 센서 옵티마이저가 필요합니다.")
    if gain.split.use_context and sensor is None:
        raise ValueError("특징을 쓰는 이득망에는 센서 모델이 필요합니다.")
    if round_index < 0 or warmup < 0:
        raise ValueError("round_index와 warmup은 음수일 수 없습니다.")
    if state is None:
        initial = gain.initial_state(inputs["qinit"])
    else:
        initial = restore_split_state(tuple(value.detach() for value in state), gain)
    branch = round_index % 2
    check_loss_scales(scales, mag_nn)
    s0, s1, s2 = scales[:3]
    update_sensor = joint and round_index >= warmup
    keep_mag = None
    if update_sensor and mag_disturbance_mask is not None:
        if mag_disturbance_mask.dtype != torch.bool or mag_disturbance_mask.shape != inputs["m"].shape[:2]:
            raise ValueError("자력계 교란 마스크에는 창과 측정 초에 맞는 불리언 배열이 필요합니다.")
        excluded_mag_seconds = mag_disturbance_mask.sum().item()
        if excluded_mag_seconds:
            keep_mag = ~mag_disturbance_mask
    gain.eval().requires_grad_(False)
    if sensor is not None:
        sensor.eval().requires_grad_(update_sensor)
    opt_gain.zero_grad(set_to_none=True)
    if opt_sensor is not None:
        opt_sensor.zero_grad(set_to_none=True)
    active_gain = _gain_parameters(gain, branch)
    for parameter in active_gain:
        parameter.requires_grad_(True)
    with torch.set_grad_enabled(update_sensor):
        outputs = _sensor_outputs(gain, sensor, inputs)
    if update_sensor:
        # 이득 단계는 센서 가중치를 바꾸지 않는다. 같은 센서 전진의 값을 분리해
        # 이득만 미분한 뒤, 보관한 그래프로 센서 단계를 미분한다.
        sensor_graph = outputs
        outputs = SensorOutputs(*(value.detach() if value is not None else None for value in sensor_graph))
        sensor.requires_grad_(False)
    _, posterior = _advance(gain, initial, inputs, outputs, labels)
    att = _attitude_loss(posterior, labels["q"][:, 1:])
    objective = att / s0
    norm, coef = _step(opt_gain, active_gain, objective)
    records = [dict(phase="gain", branch=branch, att=att.item(), objective=objective.item(),
                    gradient_norm=norm, clip=coef)]

    if update_sensor:
        gain.requires_grad_(False)
        sensor.requires_grad_(True)
        opt_gain.zero_grad(set_to_none=True)
        opt_sensor.zero_grad(set_to_none=True)
        _, posterior = _advance(gain, initial, inputs, sensor_graph, labels)
        att = _attitude_loss(posterior, labels["q"][:, 1:], keep_mag=keep_mag)
        lg, lm = losses_from_outputs(sensor_graph, labels, keep_mag=keep_mag)
        objective = att / s0 + 0.1 * lg / s1 + 0.1 * lm / s2
        if len(scales) == 4:
            ld = direction_loss(sensor_graph.mag, labels["mag"], keep_mag=keep_mag)
            objective = objective + 0.1 * ld / scales[3]
        norm, coef = _step(opt_sensor, sensor.parameters(), objective)
        records.append(dict(phase="sensor", att=att.item(), lg=lg.item(), lm=lm.item(),
                            objective=objective.item(), gradient_norm=norm, clip=coef))
        if len(scales) == 4:
            records[-1]["ld"] = ld.item()
        if mag_disturbance_mask is not None:
            records[-1]["excluded_mag_seconds"] = (excluded_mag_seconds / labels["mag_rate_hz"]
                                                 if "mag_rate_hz" in labels else excluded_mag_seconds)
        del outputs, sensor_graph
        with torch.no_grad():
            outputs = _sensor_outputs(gain, sensor, inputs)
    # 센서가 고정된 round에는 이득 갱신 전후의 센서 출력이 같다.
    with torch.no_grad():
        next_state, _ = _advance(gain, initial, inputs, outputs, labels)
    return next_state, records


def _squared_angle_deg(posterior, truth):
    error = qmul(qconj(truth), posterior)
    angle = 2 * torch.atan2(torch.linalg.vector_norm(error[..., 1:], dim=-1), error[..., 0].abs())
    return torch.rad2deg(angle).square()


def trusted_round(gain, sensor, optimizer, ds, ids, off, states, acquisition, round_index, scale):
    """시작한 창만 전파하고 포함한 모든 창·초의 평균으로 이득을 한 번 갱신한다."""
    validate_start_control("trusted60", gain.split.feature_control)
    groups = {}
    for i in ids:
        first = acquisition(i)["T"]
        if off >= first:
            groups.setdefault(first, []).append(i)
    branch = round_index % 2
    optimizer.zero_grad(set_to_none=True)
    if not groups:
        return {}, [dict(phase="gain", branch=branch, skipped=True, reason="before_start", active_seconds=0)]

    gain.eval().requires_grad_(False)
    sensor.eval().requires_grad_(False)
    parameters = _gain_parameters(gain, branch)
    for parameter in parameters:
        parameter.requires_grad_(True)
    chunks = []
    posteriors, truths = [], []
    for first in sorted(groups):
        members = groups[first]
        inputs, labels = make_batch(ds, members, off, SEGMENT_SECONDS, include_qinit=False)
        if off == first:
            initial = gain.initial_state(np.stack([acquisition(i)["q_T"] for i in members]))
        else:
            initial = restore_split_state(states[first], gain)
        with torch.no_grad():
            outputs = _sensor_outputs(gain, sensor, inputs)
        chunks.append((first, initial, inputs, outputs, labels))
        _, posterior = _advance(gain, initial, inputs, outputs, labels)
        posteriors.append(posterior)
        truths.append(labels["q"][:, 1:])

    posterior = torch.cat(posteriors, dim=0)
    att = _attitude_loss(posterior, torch.cat(truths, dim=0))
    objective = att / scale
    norm, coef = _step(optimizer, parameters, objective)
    active_seconds = posterior.shape[0] * SEGMENT_SECONDS
    record = dict(phase="gain", branch=branch, active_seconds=active_seconds, included_seconds=active_seconds,
                  att=att.item(), objective=objective.item(), gradient_norm=norm, clip=coef)
    with torch.no_grad():
        states = {first: tuple(_advance(gain, initial, inputs, outputs, labels)[0])
                  for first, initial, inputs, outputs, labels in chunks}
    return states, [record]


def lane_attitudes(gain, sensor, ds, lane, *, start, acquisition):
    """같은 창 묶음의 추정 자세와 참값을 1초부터 순서대로 반환한다."""
    if start == "trusted60":
        estimates, truths = [], []
        for i in lane:
            window = ds.window(i)
            result = run_split(window, ds.sigmas, gain, sensor, initial=acquisition(i),
                               chunk_s=30, allow_diagnostic=True)
            estimates.append(result["qhat_wxyz"])
            truths.append(window["q_true_wxyz"][1:])
        yield torch.from_numpy(np.stack(estimates)), torch.from_numpy(np.stack(truths))
        return
    first = start_offset(start)
    state = None
    if first:
        prefix = np.stack([acquisition(i)["q_prefix"] for i in lane])
        truth = np.stack([ds.window(i)["q_true_wxyz"][1:observation_count(ds, first) + 1] for i in lane])
        prefix = torch.as_tensor(prefix).to(gain.mag_scale_uT)
        state = gain.initial_state(prefix[:, -1])
        yield prefix, torch.as_tensor(truth).to(prefix)
    for off_s in range(first, ds.window_s, 30):
        inputs, labels = make_batch(ds, lane, off_s, min(30, ds.window_s - off_s),
                                    include_qinit=state is None, start_mode=start)
        if state is None:
            state = gain.initial_state(inputs["qinit"])
        outputs = _sensor_outputs(gain, sensor, inputs)
        state, posterior = _advance(gain, state, inputs, outputs, labels)
        yield posterior, labels["q"][:, 1:]


@torch.no_grad()
def validate(gain, sensor, ds, ids=None, batch=128, *, start="raw60", acquisition=None):
    """창마다 1초부터 마지막 초까지의 RMS(도)를 구해 창 평균과 입력 순서별 값을 낸다."""
    ids = list(ds.validation_ids if ids is None else ids)
    if not ids or batch < 1:
        raise ValueError("검증에는 하나 이상의 창과 양수인 batch가 필요합니다.")
    if not set(ids).issubset(ds.ids("VAL")):
        raise ValueError("검증에는 VAL 창만 사용할 수 있습니다.")
    gain.eval()
    if sensor is not None:
        sensor.eval()
    if acquisition is None:
        acquisition = acquisition_for_start(ds, start, sensor, start_gate=getattr(gain, "start_gate", None))
    scores = []
    for pos in range(0, len(ids), batch):
        lane = ids[pos:pos + batch]
        if start == "trusted60":
            for posterior, truth in lane_attitudes(gain, sensor, ds, lane, start=start, acquisition=acquisition):
                for i, q, target in zip(lane, posterior.numpy(), truth.numpy(), strict=True):
                    first = observation_count(ds, acquisition(i)["T"])
                    if first >= len(q):
                        raise ValueError(f"창 {i}에 추적 시작 이후의 검증 초가 없습니다.")
                    error = np.rad2deg(qangle(q[first:], target[first:]))
                    scores.append(float(np.sqrt(np.square(error).mean())))
            continue
        squared = gain.mag_scale_uT.new_zeros((len(lane),))
        for posterior, truth in lane_attitudes(gain, sensor, ds, lane, start=start, acquisition=acquisition):
            squared += _squared_angle_deg(posterior, truth).sum(dim=1)
        scores.extend((squared / observation_count(ds, ds.window_s)).sqrt().tolist())
    value = float(np.mean(scores))
    if not np.isfinite(value):
        raise FloatingPointError("검증 자세 오차가 유한하지 않습니다.")
    return value, scores
