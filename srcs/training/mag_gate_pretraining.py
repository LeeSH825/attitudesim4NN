"""고정 센서의 자기장과 자이로 회전으로 교란 기록을 학습한다."""

from copy import deepcopy
from hashlib import sha256
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from .artifacts import log_record
from .data import make_batch, observation_count
from .gain import mag_gate_scales
from .options import gate_tracking, mag_gate_settings
from .sensors import sensor_outputs

if "." in __package__:
    from ..datasets.mag_disturbance import validate_gate_classes
    from ..filters.mag_gate import MagGate, mag_gate_step, save_mag_gate
    from ..filters.gyro_rotation import gyro_turn
else:
    from datasets.mag_disturbance import validate_gate_classes
    from filters.mag_gate import MagGate, mag_gate_step, save_mag_gate
    from filters.gyro_rotation import gyro_turn


FIRST = 60
PRETRAINED_GATE = "mag_gate_pretrained.pt"
PRETRAIN_LOG = "mag_gate_pretrain.jsonl"
START_GATE = "start_gate_pretrained.pt"
START_LOG = "start_gate_pretrain.jsonl"


def _labels(size, mag_hz=1, threshold=2):
    size = torch.as_tensor(size)[:, FIRST * mag_hz + 1:]
    mask = (size == 0) | (size >= threshold)
    labels = (size[mask] == 0).double()
    opened = int(labels.sum())
    closed = labels.numel() - opened
    validate_gate_classes(opened, closed, threshold)
    counts = dict(windows=len(size), open_seconds=opened, closed_seconds=closed)
    if mag_hz != 1:
        counts.update(open_samples=opened, closed_samples=closed,
                      open_seconds=opened / mag_hz, closed_seconds=closed / mag_hz)
    return mask, labels, counts


def disturbance_sizes(ds, threshold=2):
    """센서 학습 전에 TRAIN과 선택 VAL 양쪽의 교란 기록을 확인한다."""
    result = []
    for ids in (ds.ids("TRAIN"), ds.validation_ids):
        sizes = np.stack([ds.mag_disturbance_size(i) for i in ids])
        _labels(sizes, getattr(ds, "mag_rate_hz", 1), threshold)
        result.append(sizes)
    return result


@torch.no_grad()
def sensor_stream(sensor, ds, ids, *, start_mode="raw60"):
    """60초 이후의 보정 자기장, 기준장, 구간 회전과 관측 간격을 30초씩 구한다."""
    sensor.eval()
    mag = torch.zeros(len(ids), observation_count(ds, ds.window_s), 3, dtype=torch.float64)
    field = torch.zeros_like(mag)
    turn = torch.zeros(len(ids), observation_count(ds, ds.window_s), 4, dtype=torch.float64)
    mag_dt = torch.zeros_like(mag[..., 0])
    for start in range(FIRST, ds.window_s, 30):
        seconds = min(30, ds.window_s - start)
        inputs, _ = make_batch(ds, ids, start, seconds, include_qinit=False, start_mode=start_mode)
        outputs = sensor_outputs(sensor, inputs, return_hidden=False)
        window = slice(observation_count(ds, start), observation_count(ds, start + seconds))
        mag[:, window] = outputs.mag
        field[:, window] = inputs["BI"]
        turn[:, window] = gyro_turn(outputs.gyro, inputs.get("pieces"))
        mag_dt[:, window] = inputs["mag_dt_s"]
    return mag, field, turn, mag_dt


class _LabeledStream:
    def __init__(self, mag, field, turn, mag_dt_s, size, *, mag_hz=1, threshold=2):
        first = FIRST * mag_hz
        observations = (torch.as_tensor(v, dtype=torch.float64).detach()[:, first:].unbind(1)
                        for v in (mag, field, turn, mag_dt_s))
        self.samples = tuple(zip(*observations, strict=True))
        self.size_features = None
        self.mask, self.labels, self.counts = _labels(size, mag_hz, threshold)
        ones = torch.ones_like(self.labels)
        unit = "samples" if mag_hz != 1 else "seconds"
        self.weights = torch.where(self.labels.bool(), 0.5 / self.counts["open_" + unit] * ones,
                                   0.5 / self.counts["closed_" + unit] * ones)

    @torch.no_grad()
    def features(self, gate):
        mag, field, _, _ = self.samples[0]
        age = mag.new_zeros(len(mag))
        state = mag, field, age[:, None]
        first = torch.zeros(len(mag), dtype=torch.bool)
        sizes, changes, ages = [], [], []
        for mag, field, turn, dt in self.samples[1:]:
            ages.append(age)
            _, d1, d3, age, state = mag_gate_step(gate, mag, field, turn, state, first, dt=dt)
            if self.size_features is None:
                sizes.append(d1)
            changes.append(d3)
        # 자기장 크기 검사와 그 척도는 배율을 갱신해도 같다.
        if self.size_features is None:
            d1 = torch.stack(sizes, 1)[self.mask]
            self.size_features = (d1 / gate.s1).square()
        d3 = torch.stack(changes, 1)[self.mask]
        previous_age = torch.stack(ages, 1)[self.mask]
        x3 = d3.square() / (gate.s3.square() + (gate.gamma * previous_age).square())
        return self.size_features, x3

    def loss(self, gate, features, *, backward=False):
        x1, x3 = features
        total = 0.0
        with torch.set_grad_enabled(backward):
            for start in range(0, len(x1), 65536):
                part = slice(start, start + 65536)
                value = binary_cross_entropy_with_logits(
                    gate.logits(x1[part], x3[part]), self.labels[part], weight=self.weights[part], reduction="sum")
                if backward:
                    value.backward()
                total += value.item()
        if not math.isfinite(total):
            raise FloatingPointError("자력계 배율 사전학습 손실이 유한하지 않습니다.")
        return total


def fit_mag_gate(train, selection, *, form, seed, scales, on_cycle=None, mag_hz=1, settings=None):
    """각각 (자기장, 기준장, 회전, 관측 간격, 교란 크기)인 두 창 묶음으로 배율을 선택한다."""
    settings = mag_gate_settings(settings)
    threshold, lr = settings["mag_gate_min_disturbance_uT"], settings["mag_gate_lr"]
    steps, patience = settings["mag_gate_steps_per_cycle"], settings["mag_gate_patience"]
    train, selection = (_LabeledStream(*part, mag_hz=mag_hz, threshold=threshold) for part in (train, selection))
    history = []
    best_loss, best_cycle = math.inf, 0
    with torch.random.fork_rng(devices=[]):
        gate = MagGate(form, seed=seed, scales=scales, constants=gate_tracking(settings))
        optimizer = torch.optim.Adam(gate.parameters(), lr=lr)
        for cycle in range(1, settings["mag_gate_max_cycles"] + 1):
            features = train.features(gate)
            for _ in range(steps):
                optimizer.zero_grad(set_to_none=True)
                train.loss(gate, features, backward=True)
                optimizer.step()
            train_loss = train.loss(gate, features)
            selection_loss = selection.loss(gate, selection.features(gate))
            parameters = {key: value.detach().tolist() for key, value in gate.named_parameters()}
            row = dict(cycle=cycle, train_loss=train_loss, selection_loss=selection_loss, parameters=parameters)
            history.append(row)
            if on_cycle is not None:
                on_cycle(row)
            if selection_loss < best_loss:
                best_loss, best_cycle, best_state = selection_loss, cycle, deepcopy(gate.state_dict())
            if cycle - best_cycle >= patience:
                break
        gate.load_state_dict(best_state)
    source = dict(method="B", form=gate.form, seed=seed, cycles=cycle, best_cycle=best_cycle,
                  selection_loss=best_loss, first_index=FIRST * mag_hz, min_disturbance_uT=threshold,
                  training="TRAIN 각 부류에 절반의 가중치를 준 이진 교차 엔트로피",
                  selection="잠금 파일에서 고른 VAL 창을 매 주기 다시 추적",
                  train_counts=train.counts, selection_counts=selection.counts, steps_per_cycle=steps, lr=lr)
    return gate, source, history


def pretrain_gate(sensor, ds, out, sizes, *, form, seed, start, batch,
                  filename=PRETRAINED_GATE, log_name=PRETRAIN_LOG, settings=None):
    settings = mag_gate_settings(settings)
    scales = mag_gate_scales(sensor, ds, start=start, batch=batch, quantile=settings["mag_gate_quantile"],
                             floor=settings["mag_gate_change_floor"], constants=gate_tracking(settings))
    train = (*sensor_stream(sensor, ds, ds.ids("TRAIN"), start_mode=start), sizes[0])
    selection = (*sensor_stream(sensor, ds, ds.validation_ids, start_mode=start), sizes[1])
    with (out / log_name).open("wb") as log:
        gate, source, _ = fit_mag_gate(train, selection, form=form, seed=seed, scales=scales,
                                       on_cycle=lambda row: log_record(log, row), mag_hz=getattr(ds, "mag_rate_hz", 1),
                                       settings=settings)
    source["dataset"] = dict(profile=ds.profile, manifest_sha256=ds.manifest_sha256, split_sha256=ds.split_sha256)
    source["validation_windows"] = len(ds.validation_ids)
    source.update(getattr(ds, "sample_rates", {}))
    path = out / filename
    temporary = None
    try:
        with NamedTemporaryFile(dir=out, delete=False) as stream:
            temporary = Path(stream.name)
            save_mag_gate(stream, gate, source)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path, sha256(path.read_bytes()).hexdigest()
