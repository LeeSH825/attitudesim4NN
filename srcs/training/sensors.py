"""센서 사전학습의 회전 증분 손실, 자력계 NLL, 특징 정규화."""

import copy
from itertools import chain
import math

import numpy as np
import torch
from torch.nn import functional as F

from .data import _gyro_batch, acquisition_for_start, calibrated_acquisition, make_batch, observation_count, start_offset
from .options import DIAGNOSTIC_SOURCES, RECORDED_STARTS

if "." in __package__:
    from ..filters.acquisition import DEFAULT_INITIAL_Q_WXYZ, RAW60_SECONDS, initialize_raw60, mag_intervals
    from ..filters.sensor_nn_mekf import sensor_chunk
    from ..filters.gyro_rotation import compose, rotation_increments
    from ..sensors.timing import LEGACY_DT, LEGACY_GYRO_HZ, window_timing
    from ..filters.split_context import context_blocks
    from ..filters.split_dynamics import qconj, qexp, qlog, qmul
    from ..filters.start_state import recorded_q0
    from ..sensors.calibration import SensorOutputs
else:
    from filters.acquisition import DEFAULT_INITIAL_Q_WXYZ, RAW60_SECONDS, initialize_raw60, mag_intervals
    from filters.sensor_nn_mekf import sensor_chunk
    from filters.gyro_rotation import compose, rotation_increments
    from sensors.timing import LEGACY_DT, LEGACY_GYRO_HZ, window_timing
    from filters.split_context import context_blocks
    from filters.split_dynamics import qconj, qexp, qlog, qmul
    from filters.start_state import recorded_q0
    from sensors.calibration import SensorOutputs


ATTITUDE_LOSS_SCALE = math.radians(1.0) ** 2


def sensor_outputs(sensor, inputs, *, return_hidden=True, details=False):
    """필터와 보조 손실이 같은 센서 순전파의 결과를 사용하도록 한다."""
    dt_arg = {"gyro_dt": inputs["gyro_dt"]} if "gyro_dt" in inputs else {}
    if "g_lengths" in inputs:
        dt_arg["lengths"] = inputs["g_lengths"]
    if "gyro_left_pad" in inputs:
        dt_arg["gyro_left_pad"] = inputs["gyro_left_pad"]
    return sensor.outputs(inputs["g"], inputs["m"], active_start=inputs["active_start"],
                          return_hidden=return_hidden, details=details, **dt_arg)


def _increment_loss(truth, predicted):
    error = qlog(qmul(truth, qconj(predicted)))
    return 1e6 * F.huber_loss(error, torch.zeros_like(error), delta=0.005)


def mean_or_zero(values):
    """남은 표본이 없으면 기울기를 연결한 채 0을 반환한다."""
    return values.mean() if values.numel() else values.sum()


def losses_from_outputs(outputs, labels, *, keep_mag=None):
    """보정 gyro의 1·2초 비중첩 증분 손실과 Mag 잔차의 축별 Gaussian NLL."""
    q = labels["q"]
    batch, seconds = outputs.mag.shape[:2]
    if seconds < 1 or q.shape != (batch, seconds + 1, 4):
        raise ValueError("참값 자세는 활성 구간의 시작과 끝을 포함해야 합니다.")
    pieces = labels.get("pieces")
    if ((pieces is None and outputs.gyro.shape != (batch, LEGACY_GYRO_HZ * seconds, 3))
            or labels["mag"].shape != outputs.mag.shape):
        raise ValueError("1초당 자이로 표본 10개와 자력계 표본 1개가 필요합니다.")
    if pieces is None:
        samples = qexp(LEGACY_DT * outputs.gyro.reshape(batch, seconds, LEGACY_GYRO_HZ, 3))
        increments = samples[:, :, 0]
        for sample in samples[:, :, 1:].unbind(dim=2):
            increments = qmul(increments, sample)
    else:
        increments = compose(rotation_increments(outputs.gyro, pieces), pieces["mask"], normalize=False)
    mag_hz = labels.get("mag_rate_hz", 1)
    if mag_hz > 1:
        grouped = increments.reshape(batch, -1, mag_hz, 4)
        increments = grouped[:, :, 0]
        for rotation in grouped[:, :, 1:].unbind(2):
            increments = qmul(increments, rotation)
        seconds = increments.shape[1]
        q = q[:, ::mag_hz]
    lg = _increment_loss(qmul(qconj(q[:, :-1]), q[:, 1:]), increments)
    even_seconds = 2 * (seconds // 2)
    if even_seconds:
        predicted = qmul(increments[:, :even_seconds:2], increments[:, 1:even_seconds:2])
        truth = qmul(qconj(q[:, :even_seconds:2]), q[:, 2:even_seconds + 1:2])
        lg = lg + 0.5 * _increment_loss(truth, predicted)

    residual_target = labels["mag"] - outputs.affine
    mu, log_var = outputs.mu, outputs.log_variance
    if keep_mag is not None:
        residual_target, mu, log_var = residual_target[keep_mag], mu[keep_mag], log_var[keep_mag]
    lm = mean_or_zero((residual_target - mu).square() * torch.exp(-log_var)
                      + log_var + 1e-4 * log_var.square())
    return lg, lm


def sensor_losses(sensor, inputs, labels):
    """하나의 미니배치에서 (gyro 보조 손실, Mag 보조 손실)을 계산한다."""
    return losses_from_outputs(sensor_outputs(sensor, inputs, return_hidden=False), labels)


def direction_loss(corrected, truth, *, keep_mag=None):
    """자기장 벡터 사이 각도의 평균 제곱을 rad²로 계산한다."""
    if keep_mag is not None:
        corrected, truth = corrected[keep_mag], truth[keep_mag]
    cross = torch.linalg.vector_norm(torch.linalg.cross(corrected, truth, dim=-1), dim=-1)
    dot = (corrected * truth).sum(dim=-1)
    # 영벡터의 atan2(0, 0)은 값과 기울기를 모두 0으로 둔다.
    dot = torch.where((cross == 0) & (dot == 0), torch.ones_like(dot), dot)
    return mean_or_zero(torch.atan2(cross, dot).square())


def _loss_terms(outputs, labels, mag_nn, keep_mag=None):
    lg, lm = losses_from_outputs(outputs, labels, keep_mag=keep_mag)
    if mag_nn == "direction":
        return lg, lm, direction_loss(outputs.mag, labels["mag"], keep_mag=keep_mag)
    if mag_nn != "legacy":
        raise ValueError(f"알 수 없는 자력계 손실: {mag_nn}")
    return lg, lm


def _disturbed_mag(ds, ids):
    """자력계 교란 기록이 있는 창만 창 번호별 교란 초 표시로 모은다."""
    masks = {}
    for window_id in ids:
        mask = ds.mag_disturbance_mask(window_id)
        if mask.any():
            masks[int(window_id)] = mask
    return masks


def _clean_mag(masks, ds, ids, offset, length_s):
    """묶음 구간에서 교란 기록이 없는 자력계 초를 True로 표시한다. 교란 초가 없으면 None이다."""
    if not masks:
        return None
    start, stop = observation_count(ds, offset), observation_count(ds, offset + length_s)
    disturbed = np.stack([masks[int(i)][start:stop] if int(i) in masks else np.zeros(stop - start, dtype=bool)
                          for i in ids])
    return torch.from_numpy(~disturbed) if disturbed.any() else None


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
    ids = _context_ids(ds)[:4]
    inputs, labels = make_batch(ds, ids, 60, 10, sensor_only=True)
    keep = _clean_mag(_disturbed_mag(ds, ids), ds, ids, 60, 10)
    if keep is not None and not keep.any():
        raise ValueError("센서 척도를 잴 TRAIN 창의 60–70초가 모두 자력계 교란 구간입니다.")
    outputs = sensor_outputs(sensor, inputs, return_hidden=False)
    return _scales(*_loss_terms(outputs, labels, mag_nn, keep_mag=keep))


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
    # 보정 NN은 자력계 교란 기록이 없는 초로만 자력계 손실을 계산한다.
    disturbed = _disturbed_mag(ds, [*train_ids, *val_ids])

    def objective(ids, offset):
        inputs, labels = make_batch(ds, ids, offset, 10, sensor_only=True)
        outputs = sensor_outputs(sensor, inputs, return_hidden=False)
        keep = _clean_mag(disturbed, ds, ids, offset, 10)
        terms = _loss_terms(outputs, labels, mag_nn, keep_mag=keep)
        value = terms[0] / s1 + terms[1] / s2
        if len(terms) == 3:
            value = value + terms[2] / scales[3]
        if not torch.isfinite(value):
            raise FloatingPointError("센서 사전학습 목적이 유한하지 않습니다.")
        return value, terms, keep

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
        value, terms, keep = objective(ids, offset)
        lg, lm = terms[:2]
        value.backward()
        norm, coef = clip_gradients(sensor.parameters())
        optimizer.step()
        records.append(dict(step=step, ids=ids.tolist(), offset=offset, objective=value.item(),
                            lg=lg.item(), lm=lm.item(), gradient_norm=norm, clip=coef))
        if keep is not None:
            records[-1]["excluded_mag_seconds"] = int((~keep).sum()) / getattr(ds, "mag_rate_hz", 1)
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


def _context_offsets(window_s, normalization, first=60):
    if normalization == "legacy":
        return (first,)
    return np.linspace(first, window_s - 10, 8, dtype=int)


def _mag_check_priors(gain, sensor, ds, ids, end_s, *, start="raw60", acquisition=None):
    """학습 시작 자세에서 이어 전파한 각 측정 갱신 직전의 자세를 모은다."""
    first = start_offset(start)
    raw_prefix = start == "raw60"
    windows = ([ds.measurements(i, reference_first=True) for i in ids] if start == "reference_first"
               else [ds.measurements(i) for i in ids])
    timings = [window_timing(w) for w in windows]
    legacy = all(t.legacy for t in timings)

    def stack(key, end):
        return torch.from_numpy(np.stack([window[key][:end] for window in windows]))

    if start == "trusted60":
        records = [acquisition(i) for i in ids]
        first = records[0]["T"]
        if any(record["T"] != first for record in records):
            raise ValueError("검사값 사전 자세를 함께 계산할 창은 추적 시작 초가 같아야 합니다.")
        q0 = [record["q_T"] for record in records]
    elif start == "raw60":
        q0 = [ds.acquisition(i, measurements=w)["q60"] for i, w in zip(ids, windows)]
    elif start == "calibrated60":
        if legacy:
            q0 = [calibrated_acquisition(w, ds.sigmas, sensor)["q60"] for w in windows]
        else:
            count = observation_count(ds, RAW60_SECONDS)
            inputs, _ = _gyro_batch(windows, [0] * len(windows), count, sensor_only=True,
                                    dt_input=getattr(ds, "gyro_dt_input", None))
            inputs["m"] = stack("mag_raw_uT", count)
            calibrated = sensor_outputs(sensor, inputs, return_hidden=False)
            gyro = calibrated.gyro.detach().cpu().numpy()
            mag = calibrated.mag.detach().cpu().numpy()
            q0 = []
            for i, (t, w) in enumerate(zip(timings, windows)):
                first_row = t.gyro_slice_start(0, count)
                stop_row = t.counts[count]
                prefix = gyro[i, :stop_row - first_row]
                if first_row:
                    # 조각 순번은 과거 이력을 포함한 원본 파일 기준이다.
                    prefix = np.concatenate((w["gyro_raw_rad_s"][:first_row], prefix))
                q0.append(initialize_raw60(prefix, mag[i], w["B_I_uT"], ds.sigmas, timing=t)["q60"])
    elif start in RECORDED_STARTS:
        q0 = [recorded_q0(w, start) for w in windows]
    else:
        q0 = [DEFAULT_INITIAL_Q_WXYZ] * len(ids)
    state = gain.initial_state(np.stack(q0))

    first, end_s = observation_count(ds, first), observation_count(ds, end_s)
    chunk = observation_count(ds, 30)
    gyro = stack("gyro_raw_rad_s", timings[0].counts[end_s]) if legacy else None
    mag, field = stack("mag_raw_uT", end_s), stack("B_I_uT", end_s)
    sources = gain.split.feature_sources
    parts = []
    for start in range(first, end_s, chunk):
        stop = min(start + chunk, end_s)
        if legacy:
            outputs = sensor_chunk(sensor, gyro, mag, start, stop, return_hidden="hidden" in sources,
                                   details=True, timing=timings[0])
            pieces = None
        else:
            # 보정기는 각 창의 유효한 자이로만 받고 특징 교환은 원래 창 묶음에서 수행한다.
            inputs, _ = _gyro_batch(windows, [start] * len(windows), stop - start, sensor_only=True,
                                    dt_input=getattr(ds, "gyro_dt_input", None), raw_prefix=raw_prefix)
            inputs["m"] = mag[:, start:stop]
            outputs = sensor_outputs(sensor, inputs, return_hidden="hidden" in sources, details=True)
            pieces = inputs["pieces"]
        # 초기 주입 가중치는 0이므로 진단용 특징의 잔차도 참값 없이 0으로 둘 수 있다.
        labels = {"gyro": outputs.gyro, "mag": outputs.mag} if DIAGNOSTIC_SOURCES.intersection(sources) else None
        mag_dt = torch.from_numpy(np.stack([mag_intervals(t.mag, start, stop) for t in timings]))
        state, _, records = gain(state, outputs.gyro, outputs.mag, field[:, start:stop], outputs.hg, outputs.hm,
                                 outputs=outputs, labels=labels, trace=True, pieces=pieces, mag_dt_s=mag_dt)
        parts.append(torch.stack([row["qprior"] for row in records], dim=1))
    return torch.cat(parts, dim=1)


def _normalization_samples(sources, outputs, inputs, labels, *, attitudes=None):
    """특징 순서대로 센서·블록별 통계에 포함할 표본을 낸다."""
    if "hidden" in sources:
        for side, hidden in enumerate((outputs.hg, outputs.hm)):
            if hidden is not None:
                active = hidden[inputs["active_mask"]] if side == 0 and "active_mask" in inputs else hidden.flatten(0, 1)
                yield (side, "hidden"), active
    selected = tuple(name for name in sources if name != "hidden")
    if not selected:
        return
    if attitudes is None:
        attitudes = labels["q"][:, 1:]
    rows = [[], []]
    window = None
    for t in range(outputs.mag.shape[1]):
        gyro, mag, window = context_blocks(selected, outputs, inputs["BI"][:, t], attitudes[:, t],
                                           t, dt=inputs["mag_dt_s"][:, t], labels=labels, window=window,
                                           statistics=True, pieces=inputs.get("pieces"))
        rows[0].append(gyro)
        rows[1].append(mag)
    for side, seconds in enumerate(rows):
        for name in seconds[0]:
            block = torch.stack([row[name] for row in seconds], dim=1)
            if side == 1 and name == "window":
                # 두 이동 평균은 매초의 y, 이동 표준편차는 구간 전체에서 한 번만 센다.
                yield (side, name), block[:, :, :2].reshape(-1, 2)
                yield (side, "window_std"), block[:, -1, 2:]
            else:
                yield (side, name), block.flatten(0, 1)


@torch.no_grad()
def refit_context(gain, sensor, ds, *, mag_nn="legacy", start="raw60"):
    """최대 64개 TRAIN 창의 특징 모멘트와 첫 네 창의 손실 척도를 구한다."""
    chosen = _context_ids(ds)
    net = gain.split
    sources = net.feature_sources if net.use_context else ("hidden",)
    offsets = _context_offsets(ds.window_s, net.feature_norm)
    acquisition = None
    if start == "trusted60":
        acquisition = acquisition_for_start(ds, start, sensor, start_gate=gain.start_gate)
        chosen = [i for i in chosen if acquisition(i)["T"] + 10 <= ds.window_s]
        if not chosen:
            raise ValueError("특징 정규화에는 추적 시작 뒤에 10초가 남은 TRAIN 창이 필요합니다.")
        first_s = {i: acquisition(i)["T"] for i in chosen}
        offsets = {i: _context_offsets(ds.window_s, net.feature_norm, first_s[i]) for i in chosen}
    if "mag_check" not in sources:
        sensor.eval()
        return _fit_moments(net, sensor, ds, chosen, sources, offsets, mag_nn, start_mode=start)

    modes = [(module, module.training) for model in (gain, sensor) for module in model.modules()]
    try:
        gain.eval()
        sensor.eval()
        if acquisition is None:
            lanes = np.array_split(chosen, math.ceil(len(chosen) / 16))
            end_s = max(offsets) + 10
            priors = torch.cat([_mag_check_priors(gain, sensor, ds, ids, end_s, start=start) for ids in lanes])
            first_s = start_offset(start)
        else:
            priors = {}
            for first in sorted(set(first_s.values())):
                members = [i for i in chosen if first_s[i] == first]
                for pos in range(0, len(members), 16):
                    lane = members[pos:pos + 16]
                    end_s = max(offsets[lane[0]]) + 10
                    rows = _mag_check_priors(gain, sensor, ds, lane, end_s, start=start, acquisition=acquisition)
                    priors.update(zip(lane, rows, strict=True))
    finally:
        for module, training in modes:
            module.training = training
    # 기존 경로처럼 통계를 구한 뒤 센서 모델은 eval 상태로 둔다.
    sensor.eval()
    return _fit_moments(net, sensor, ds, chosen, sources, offsets, mag_nn, priors, first_s, start_mode=start)


def _fit_moments(net, sensor, ds, chosen, sources, offsets, mag_nn, priors=None, first_s=RAW60_SECONDS,
                 *, start_mode="raw60"):
    other_sources = tuple(s for s in sources if s != "mag_check") if priors is not None else sources
    moments = {}
    for i in range(0, len(chosen), 4):
        ids = chosen[i:i + 4]
        variable = isinstance(offsets, dict)
        for k, off in enumerate(offsets[ids[0]] if variable else offsets):
            if variable and any(not window_timing(ds.window(j)).legacy for j in ids):
                inputs, labels = make_batch(ds, ids, [offsets[j][k] for j in ids], 10,
                                            sensor_only=not net.needs_details, include_qinit=False)
            elif variable:
                samples = [make_batch(ds, [j], offsets[j][k], 10, sensor_only=not net.needs_details,
                                      include_qinit=False) for j in ids]
                # 각 창의 추적 시작은 60초 이후여서 모두 같은 길이의 자이로 이력을 가진다.
                inputs = {key: (torch.cat([x[key] for x, _ in samples]) if key != "active_start" else value)
                          for key, value in samples[0][0].items()}
                labels = {key: torch.cat([y[key] for _, y in samples]) for key in samples[0][1]}
            else:
                inputs, labels = make_batch(ds, ids, off, 10, sensor_only=not net.needs_details,
                                            include_qinit=False, start_mode=start_mode)
            outputs = sensor_outputs(sensor, inputs, return_hidden="hidden" in sources, details=net.needs_details)
            if i == 0 and k == 0:
                scales = _scales(*_loss_terms(outputs, labels, mag_nn))
            samples = _normalization_samples(other_sources, outputs, inputs, labels)
            if priors is not None:
                if variable:
                    starts = [observation_count(ds, offsets[j][k] - first_s[j]) for j in ids]
                    attitudes = torch.stack([priors[j][pos:pos + observation_count(ds, 10)] for j, pos in zip(ids, starts)])
                else:
                    start = observation_count(ds, off - first_s)
                    attitudes = priors[i:i + 4, start:start + observation_count(ds, 10)]
                checks = _normalization_samples(("mag_check",), outputs, inputs, None, attitudes=attitudes)
                samples = chain(samples, checks)
            for key, active in samples:
                if key not in moments:
                    zero = active.new_zeros(active.shape[-1])
                    moments[key] = [zero, zero.clone(), 0]
                moments[key][0] += active.sum(dim=0)
                moments[key][1] += active.square().sum(dim=0)
                moments[key][2] += len(active)
    starts = [0, 0]
    buffers = ((net.gmean, net.gscale), (net.mmean, net.mscale))
    for (side, name), (total, squares, count) in moments.items():
        mean, second = total / count, squares / count
        std = (second - mean.square()).clamp_min(0).sqrt()
        if name == "hidden":
            floor = (0.05 * second.mean().sqrt()).clamp_min(1e-3)
        else:
            floor = (0.05 * second.sqrt()).clamp_min(1e-12)
        end = starts[side] + len(mean)
        mean_buf, scale_buf = buffers[side]
        mean_buf[starts[side]:end].copy_(mean)
        scale_buf[starts[side]:end].copy_(std.clamp_min(floor))
        starts[side] = end
    return scales
