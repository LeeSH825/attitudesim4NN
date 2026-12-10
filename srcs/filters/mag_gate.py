"""보정 센서와 기준장으로 자력계 이득 배율을 계산한다."""

import hashlib
import io
import math
from collections.abc import Mapping
from pathlib import Path

import torch
from torch import nn
from torch.nn.functional import softplus

from .split_dynamics import body, qmul, qnormalize

if "." in __package__:
    from ..training.options import MAG_GATE_FORMS
else:
    from training.options import MAG_GATE_FORMS


_FORMS = MAG_GATE_FORMS[1:]
_CPU = {"device": "cpu", "dtype": torch.float64}


def _form_name(form):
    if type(form) is int and 1 <= form <= len(_FORMS):
        return _FORMS[form - 1]
    if isinstance(form, str) and form in _FORMS:
        return form
    raise ValueError(f"알 수 없는 자력계 배율 꼴입니다: {form!r}")


def _numbers(values, keys):
    if isinstance(values, Mapping):
        missing = set(keys) - values.keys()
        if missing:
            raise ValueError(f"자력계 배율 설정에 필요한 키가 없습니다: {sorted(missing)}")
        values = [values[key] for key in keys]
    if not isinstance(values, (list, tuple, torch.Tensor)) or torch.as_tensor(values).shape != (len(keys),):
        raise ValueError(f"자력계 배율 설정에 {keys} 값이 필요합니다.")
    result = tuple(float(v) for v in values)
    if not all(math.isfinite(v) for v in result):
        raise ValueError(f"자력계 배율 설정 {keys} 값은 유한해야 합니다.")
    return result


class MagGate(nn.Module):
    """두 검사값의 제곱을 받아 관측 이득에 곱할 배율을 낸다."""

    def __init__(self, form, *, seed=11, scales=(1.0, 1.0), constants=(0.3, 0.05, 180.0)):
        super().__init__()
        self.form = _form_name(form)
        if isinstance(constants, Mapping) and "T_max" in constants and "t_max" not in constants:
            constants = {**constants, "t_max": constants["T_max"]}
        s1, s3 = _numbers(scales, ("s1", "s3"))
        alpha, gamma, t_max = _numbers(constants, ("alpha", "gamma", "t_max"))
        if min(s1, s3) <= 0 or not 0 <= alpha <= 1 or gamma < 0 or t_max <= 0:
            raise ValueError("자력계 배율의 척도 또는 추적 상수 범위가 올바르지 않습니다.")
        for key, value in (("s1", s1), ("s3", s3), ("alpha", alpha), ("gamma", gamma), ("t_max", t_max)):
            self.register_buffer(key, torch.tensor(value, **_CPU))
        with torch.random.fork_rng(devices=[]):
            if self.form == "log_linear":
                self.u = nn.Parameter(torch.zeros(3, **_CPU))
            elif self.form == "square_linear":
                self.c = nn.Parameter(torch.tensor(8.0, **_CPU))
                self.beta = nn.Parameter(torch.full((2,), math.log(math.expm1(2.0)), **_CPU))
            else:
                torch.default_generator.manual_seed(seed + 20000)
                self.net = nn.Sequential(nn.Linear(2, 16, **_CPU), nn.Tanh(), nn.Linear(16, 1, **_CPU))
                with torch.no_grad():
                    self.net[-1].weight.zero_()
                    self.net[-1].bias.zero_()

    @property
    def scales(self):
        return {"s1": self.s1.item(), "s3": self.s3.item()}

    @property
    def constants(self):
        return {"alpha": self.alpha.item(), "gamma": self.gamma.item(), "t_max": self.t_max.item()}

    def logits(self, x1, x3):
        if self.form == "square_linear":
            b1, b3 = softplus(self.beta).unbind()
            logit = self.c - b1 * x1.clamp_max(100) - b3 * x3.clamp_max(100)
        else:
            l1, l3 = torch.log1p(x1), torch.log1p(x3)
            if self.form == "log_linear":
                score = self.u[0] + self.u[1] * l1 + self.u[2] * l3
            else:
                score = self.net(torch.stack((l1, l3), dim=-1)).squeeze(-1)
            logit = 2 + 4 * score
        return logit

    def forward(self, x1, x3):
        return torch.sigmoid(self.logits(x1, x3))


def combine_increments(increments):
    """한 초의 자이로 회전 증분을 표본 순서로 합성한다."""
    first, *rest = increments.detach().unbind(dim=-2)
    dq = first
    for increment in rest:
        dq = qnormalize(qmul(dq, increment))
    return dq


def tracking_fraction(one_second, dt):
    """1초에 따라가는 비율을 실제 관측 간격의 비율로 바꾼다."""
    return torch.where(dt == 1, one_second, 1 - (1 - one_second) ** dt)


def mag_gate_step(gate, mag, field, dq, state, first, *, dt, always_open=False):
    """현재 관측의 배율, 두 검사값, 갱신 뒤 경과 초 및 다음 추적 상태를 낸다."""
    mag, field, dq = mag.detach(), field.detach(), dq.detach()
    c, b, age = (v.detach() for v in state)
    age = age.reshape(-1)
    dt = torch.as_tensor(dt, dtype=age.dtype, device=age.device).reshape(-1)
    first = first.reshape(-1)
    p = body(dq, c)
    r, delta = mag - p, field - b
    d1 = torch.where(first, 0.0, (mag.norm(dim=-1) - field.norm(dim=-1)).abs())
    d3 = torch.where(first, 0.0, (r.norm(dim=-1) - delta.norm(dim=-1)).abs())
    if always_open:
        w = torch.ones_like(d1)
    else:
        x1 = (d1 / gate.s1).square()
        x3 = d3.square() / (gate.s3.square() + (gate.gamma * age).square())
        w = torch.where(first, 1.0, gate(x1, x3))
    follow = tracking_fraction(gate.alpha * w.detach(), dt).unsqueeze(-1)
    age = (1 - w.detach()) * (age + dt)
    reset = first | (age >= gate.t_max)
    c = torch.where(reset[:, None], mag, p + follow * r)
    b = torch.where(reset[:, None], field, b + follow * delta)
    age = torch.where(reset, 0.0, age)
    return w, d1, d3, age, (c, b, age[:, None])


def gate_from_metadata(info, *, seed=11):
    """체크포인트에 기록한 배율 구조와 추적 설정으로 모듈을 복원한다."""
    if not isinstance(info, Mapping) or not {"form", "training", "scales", "constants"} <= info.keys():
        raise ValueError("체크포인트의 자력계 배율에 form, training, scales, constants가 필요합니다.")
    return MagGate(info["form"], seed=seed, scales=info["scales"], constants=info["constants"])


def read_mag_gate(path, form, sha256):
    """파일 바이트의 해시를 확인하고 배율 모듈과 학습 자료 설명을 반환한다."""
    payload = Path(path).read_bytes()
    if not isinstance(sha256, str) or hashlib.sha256(payload).hexdigest() != sha256.lower():
        raise ValueError("자력계 배율 파일의 SHA-256이 요청 값과 다릅니다.")
    saved = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    if not isinstance(saved, Mapping) or saved.get("kind") != "mag_gate":
        raise ValueError("자력계 배율 파일의 kind는 mag_gate여야 합니다.")
    missing = {"form", "scales", "constants", "state", "source"} - saved.keys()
    if missing:
        raise ValueError(f"자력계 배율 파일에 필요한 키가 없습니다: {sorted(missing)}")
    if _form_name(saved["form"]) != _form_name(form):
        raise ValueError("자력계 배율 파일의 form이 요청한 꼴과 다릅니다.")
    if not isinstance(saved["source"], (str, dict)):
        raise ValueError("자력계 배율 파일의 source에는 학습 자료 설명이 필요합니다.")
    gate = MagGate(form, scales=saved["scales"], constants=saved["constants"])
    state = saved["state"]
    parameters = dict(gate.named_parameters())
    if not isinstance(state, Mapping) or state.keys() != parameters.keys():
        raise ValueError(f"자력계 배율 파일의 state 키는 {list(parameters)}여야 합니다.")
    with torch.no_grad():
        for key, parameter in parameters.items():
            value = state[key]
            if gate.form == "square_linear" and key == "c" and isinstance(value, torch.Tensor) and value.shape == (1,):
                value = value.squeeze(0)
            if not isinstance(value, torch.Tensor) or value.shape != parameter.shape:
                raise ValueError(f"자력계 배율 파라미터 {key}의 모양은 {tuple(parameter.shape)}이어야 합니다.")
            if value.dtype not in (torch.float64, torch.float32) or not value.isfinite().all():
                raise ValueError(f"자력계 배율 파라미터 {key}에는 유한한 실수가 필요합니다.")
            parameter.copy_(value)
    return gate, saved["source"]


def save_mag_gate(path, gate, source):
    """배율 모듈 또는 이를 포함한 필터에서 배율 파일을 저장한다."""
    gate = getattr(gate, "mag_gate", gate)
    if not isinstance(gate, MagGate) or not isinstance(source, (str, dict)):
        raise ValueError("저장할 자력계 배율 모듈과 학습 자료 설명이 필요합니다.")
    state = {key: value.detach().to(**_CPU) for key, value in gate.named_parameters()}
    torch.save({"kind": "mag_gate", "form": _FORMS.index(gate.form) + 1, "state": state,
                "scales": gate.scales, "constants": gate.constants, "source": source}, path)
