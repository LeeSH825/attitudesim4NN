"""구간 평균 자이로 각속도(rad/s)를 보정하는 인과적 팽창 CNN."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

if "." in __package__:
    from ..training.options import LEGACY_GYRO_CNN_SCALE_DEG_S, validate_gyro_dt_input
else:
    from training.options import LEGACY_GYRO_CNN_SCALE_DEG_S, validate_gyro_dt_input


_KERNEL_SIZE = 7
_DILATIONS = (1, 4, 16, 64)
GYRO_HISTORY_SAMPLES = (_KERNEL_SIZE - 1) * sum(_DILATIONS)


class _GyroBatchNorm(nn.BatchNorm1d):
    def forward(self, x, real=None):
        if real is None or not self.training or (x.shape[0] * x.shape[-1] > 1 and real.all()):
            return super().forward(x)
        samples = x.transpose(1, 2)[real]
        if len(samples) < 2:
            raise ValueError("학습 모드의 자이로 배치 정규화에는 왼쪽 복제를 포함해 유효한 위치가 두 개 이상 필요합니다.")
        variance, mean = torch.var_mean(samples, dim=0, correction=0)
        with torch.no_grad():
            self.num_batches_tracked.add_(1)
            weight = self.momentum if self.momentum is not None else 1 / self.num_batches_tracked.item()
            self.running_mean.lerp_(mean.detach(), weight)
            unbiased = variance.detach() * (len(samples) / (len(samples) - 1))
            self.running_var.lerp_(unbiased, weight)
        normalized = (x - mean[None, :, None]) * (variance + self.eps).rsqrt()[None, :, None]
        return normalized * self.weight[None, :, None] + self.bias[None, :, None]


def _active_indices(g, starts, lengths):
    starts = torch.as_tensor(starts, device=g.device)
    lengths = torch.as_tensor(lengths, device=g.device)
    if ((starts < 0) | (starts > lengths) | (lengths > g.shape[1])).any():
        raise ValueError("각 창의 자이로 이력과 활성 표본 수를 확인하세요.")
    offsets = torch.arange(int((lengths - starts).max()), device=g.device)
    indices = starts[:, None] + offsets
    return indices, indices < lengths[:, None]


def _gather_active(values, indices, active):
    """값의 표본 축을 행별로 맞추고 활성 구간 뒤쪽은 0으로 채운다."""
    rows = torch.arange(len(values), device=values.device)[:, None]
    selected = values[rows, indices.clamp(min=0, max=max(0, values.shape[1] - 1))]
    return torch.where(active[..., None], selected, 0.)


def active_gyro_samples(g, starts, lengths):
    """CNN을 거치지 않는 묶음에서도 같은 이력 경계와 채움 마스크를 사용한다."""
    indices, active = _active_indices(g, starts, lengths)
    return _gather_active(g, indices, active), active


def _make_cnn(in_channels=3):
    # 학습 시드는 CPU에서 float32로 초기화한 뒤 double로 올리는 순서를 사용한다.
    factory = {"device": "cpu", "dtype": torch.float32}
    layers = [nn.ReplicationPad1d((GYRO_HISTORY_SAMPLES, 0))]
    for out_channels, dilation in zip((16, 32, 64, 128), _DILATIONS):
        layers.extend([
            nn.Conv1d(in_channels, out_channels, _KERNEL_SIZE, dilation=dilation, **factory),
            _GyroBatchNorm(out_channels, **factory),
            nn.GELU(),
            nn.Dropout(0.1),
        ])
        in_channels = out_channels
    output = nn.Conv1d(in_channels, 3, kernel_size=1, **factory)
    nn.init.zeros_(output.weight)
    nn.init.zeros_(output.bias)
    return nn.Sequential(*layers, output)


class _GyroCNN(nn.Module):
    _use_residual_cap = True

    def _init_cnn(self, norm):
        self.gyro_dt_input = norm.get("gyro_dt_input")
        if self.gyro_dt_input is None:
            self.cnn = _make_cnn()
            return
        validate_gyro_dt_input(self.gyro_dt_input, has_cnn=True)
        self.cnn = _make_cnn(4)
        self.dt_mean = float(norm["gyro_dt_mean_s"])
        self.dt_scale = max(float(norm["gyro_dt_std_s"]), 1e-3 * self.dt_mean)

    def _inputs(self, g, gyro_dt):
        base, normalized = self._prepare(g)
        if self.gyro_dt_input:
            if gyro_dt is None or gyro_dt.shape != g.shape[:2]:
                raise ValueError("시간 간격 입력에는 자이로 표본마다 구간 길이가 필요합니다.")
            interval = (gyro_dt.to(normalized) - self.dt_mean) / self.dt_scale
            normalized = torch.cat((normalized, interval.unsqueeze(-1)), dim=-1)
        return base, normalized

    def _masked_forward(self, g, gyro_dt, starts, lengths, return_hidden, details, left_pad):
        indices, active = _active_indices(g, starts, lengths)
        if not indices.shape[1]:
            return self._empty_output(g[:, :0], return_hidden, details)
        lengths = torch.as_tensor(lengths, device=g.device)
        has_active = active.any(dim=1, keepdim=True)
        rectangular = (lengths == g.shape[1]).all() and active.all()
        real = torch.arange(g.shape[1], device=g.device) < lengths[:, None]
        g = torch.where(real[..., None], g, 0.)
        if gyro_dt is not None:
            gyro_dt = torch.where(real, gyro_dt, 0.)
        base, normalized = self._inputs(g, gyro_dt)
        # 0번 이전은 행마다 자기 첫 값을 복제한다. index + shift가 각 층에서의 표본 위치다.
        individual_padding = self.training and left_pad is not None
        if individual_padding:
            # 부족한 이력만 복제해 각 행의 첫 입력을 왼쪽에 맞춘다. 행 끝의 채움은 BN에서 뺀다.
            shift = torch.as_tensor(left_pad, device=g.device)[:, None]
            width = int((lengths + shift[:, 0]).max())
            at = torch.arange(width, device=g.device) - shift
            rows = torch.arange(len(g), device=g.device)[:, None]
            padded = normalized[rows, at.clamp(0, g.shape[1] - 1)]
            x = torch.where(at[..., None] < lengths[:, None, None], padded, 0.).transpose(1, 2)
        else:
            shift = GYRO_HISTORY_SAMPLES if self.training else max(0, GYRO_HISTORY_SAMPLES - min(starts))
            x = F.pad(normalized.transpose(1, 2), (shift, 0), mode="replicate")

        def active_channels(layer_output):
            # 활성 구간이 같으면 기존 슬라이스와 역전파의 누적 순서도 유지한다.
            if rectangular and not individual_padding:
                return layer_output[..., -indices.shape[1]:].transpose(1, 2)
            return _gather_active(layer_output.transpose(1, 2), indices + shift, active)

        hidden = []
        for layer in list(self.cnn.children())[1:]:
            if isinstance(layer, nn.Conv1d):
                shift = shift - (layer.kernel_size[0] - 1) * layer.dilation[0]
            if isinstance(layer, _GyroBatchNorm) and self.training:
                at = torch.arange(x.shape[-1], device=g.device) - shift
                # 단독 학습에서도 왼쪽 복제는 BN에 들어간다. 오른쪽 채움과 빈 행만 뺀다.
                x = layer(x, has_active & (at < lengths[:, None]))
            else:
                x = layer(x)
            if return_hidden and isinstance(layer, nn.GELU):
                hidden.append(active_channels(x))
        base = base[:, -indices.shape[1]:] if rectangular else _gather_active(base, indices, active)
        return self._correction(base, active_channels(x), hidden, details)

    def _empty_output(self, empty, return_hidden, details):
        features = empty.new_empty((len(empty), 0, 240)) if return_hidden else None
        result = empty, features
        return (*result, empty, empty if self._use_residual_cap else None) if details else result

    def forward(self, g, *, active_start=0, return_hidden=True, details=False, gyro_dt=None, lengths=None,
                left_pad=None):
        """선행 이력 뒤의 보정값과 선택한 은닉 특징을 반환한다.

        eval에서는 첫 활성 표본의 수용영역보다 앞선 입력을 생략한다. train에서는
        BN 통계와 Dropout 난수의 순서를 보존하기 위해 기존의 전체 구간을 계산한다.
        """
        if lengths is not None:
            return self._masked_forward(g, gyro_dt, active_start, lengths, return_hidden, details, left_pad)
        if active_start == g.shape[1]:
            return self._empty_output(g[:, active_start:], return_hidden, details)
        if not 0 <= active_start < g.shape[1]:
            raise ValueError("active_start는 자이로 입력 안의 활성 구간 시작 표본이어야 합니다.")
        sample_count = g.shape[1] - active_start
        start = 0 if self.training else active_start
        left = max(0, start - GYRO_HISTORY_SAMPLES)
        base, normalized = self._inputs(g[:, left:], gyro_dt[:, left:] if gyro_dt is not None else None)
        x = normalized.transpose(1, 2)
        layers = iter(self.cnn)
        pad_layer = next(layers)
        missing = max(0, GYRO_HISTORY_SAMPLES - start)
        if missing == GYRO_HISTORY_SAMPLES:
            x = pad_layer(x)
        elif missing:
            x = F.pad(x, (missing, 0), mode="replicate")
        hidden = []
        for layer in layers:
            x = layer(x)
            if return_hidden and isinstance(layer, nn.GELU):
                # 왼쪽 패딩이 남은 중간층도 마지막 표본을 기준으로 입력 시각에 맞춘다.
                hidden.append(x[..., -sample_count:].transpose(1, 2))
        return self._correction(base[:, -sample_count:], x[..., -sample_count:].transpose(1, 2), hidden, details)

    def _correction(self, base, head, hidden, details):
        delta = self.gyro_std * head
        if self._use_residual_cap:
            ratio = torch.tanh(delta / self.residual_cap)
            correction = self.residual_cap * ratio
        else:
            ratio = None
            correction = delta
        corrected = base + correction
        features = torch.cat(hidden, dim=-1) if hidden else None
        if details:
            cap_fraction = ratio.detach().abs() if ratio is not None else None
            return corrected, features, correction.detach(), cap_fraction
        return corrected, features


def _gyro_output_scale(norm):
    values = norm.get("gyro_cnn_scale_deg_s", LEGACY_GYRO_CNN_SCALE_DEG_S)
    # 기존 모델처럼 float32에서 도를 라디안으로 환산한 뒤 float64로 보관한다.
    return torch.tensor(values, dtype=torch.float32, device="cpu") * math.pi / 180


class GyroNet(_GyroCNN):
    """(배치, 표본, 3) 각속도에서 보정 각속도와 같은 시점의 240개 특징을 구한다."""

    _learned_matrix = False

    def __init__(self, norm):
        super().__init__()
        factory = {"device": "cpu", "dtype": torch.float32}
        self._init_cnn(norm)

        for name, key in (("mean_u", "gmean"), ("std_u", "gstd")):
            value = torch.as_tensor(norm[key], dtype=torch.float64, device="cpu")
            self.register_buffer(name, value.detach().clone())
        if self._use_residual_cap:
            self.register_buffer("residual_cap", torch.tensor(float(norm["gyro_cap_rad_s"]), dtype=torch.float64, device="cpu"))
        if self._learned_matrix:
            # 예심 코드처럼 CNN 다음 난수로 C̃를 뽑는다. 난수 상태는 되돌려 자력계 NN의 처음 값과
            # 사전학습 드롭아웃 난수를 상한 없는 잔차 CNN과 같게 둔다.
            with torch.random.fork_rng(devices=[]):
                self.gyro_Rot = nn.Parameter(0.05 * torch.randn(3, 3, **factory))
        else:
            self.register_buffer("gyro_Rot", torch.zeros(3, 3, **factory))
        self.register_buffer("gyro_std", _gyro_output_scale(norm))
        self.double()
        self.eval()

    def _prepare(self, g):
        return g, (g - self.mean_u) / self.std_u


class UncappedGyroNet(GyroNet):
    """CNN이 추정한 자이로 잔차를 상한 없이 더한다."""

    _use_residual_cap = False


class BrossardGyroNet(UncappedGyroNet):
    """학습 행렬 (I + C̃)로 원시 각속도를 보정하고 CNN 잔차를 상한 없이 더한다 (Brossard 등, 2020).

    보정 각속도 = (I + C̃)·원시 각속도 + σ·CNN((원시 − 평균)/표준편차). C̃는 CNN과 함께 학습한다.
    """

    _learned_matrix = True

    def _correction(self, base, head, hidden, details):
        delta = self.gyro_std * head
        eye = torch.eye(3, dtype=self.gyro_Rot.dtype, device=self.gyro_Rot.device)
        corrected = base @ (eye + self.gyro_Rot).T + delta
        features = torch.cat(hidden, dim=-1) if hidden else None
        if details:
            # 다른 상한 없는 방식처럼 전체 보정량(보정 − 원시)을 내고 상한 비율은 없다.
            return corrected, features, (corrected - base).detach(), None
        return corrected, features


def gyro_correction_parts(raw, corrected, matrix):
    """원시·보정 각속도와 학습 행렬 C̃에서 행렬 보정량 C̃·원시와 NN 보정량(나머지)을 나눈다."""
    matrix_part = raw @ np.asarray(matrix).T
    return matrix_part, corrected - raw - matrix_part


class AffineGyro(nn.Module):
    """고정 아핀 역변환으로 원시 각속도를 보정한다."""

    def __init__(self, norm):
        super().__init__()
        # 다른 자이로 방식과 자력계 초기 가중치를 맞추기 위해 CNN 난수를 소비한다.
        if norm.get("gyro_dt_input") is not None:
            validate_gyro_dt_input(norm["gyro_dt_input"], has_cnn=False)
        _make_cnn()
        self.register_buffer("S_inv", torch.tensor(norm["gyro_S_inv"], dtype=torch.float64, device="cpu"))
        self.register_buffer("bias", torch.tensor(norm["gyro_b"], dtype=torch.float64, device="cpu"))

    def forward(self, g, *, active_start=0, return_hidden=True, details=False, lengths=None):
        if lengths is None:
            if not 0 <= active_start <= g.shape[1]:
                raise ValueError("active_start는 자이로 입력 안의 활성 구간 시작 표본이어야 합니다.")
            corrected = (g[:, active_start:] - self.bias) @ self.S_inv.T
        else:
            raw, active = active_gyro_samples(g, active_start, lengths)
            corrected = torch.where(active[..., None], (raw - self.bias) @ self.S_inv.T, 0.)
        if details:
            return corrected, None, None, None
        return corrected, None


class AffineGyroCNN(_GyroCNN):
    """고정 아핀 보정 뒤 CNN이 추정한 잔차를 더한다."""

    def __init__(self, norm):
        super().__init__()
        self._init_cnn(norm)
        for name, key in (("S_inv", "gyro_S_inv"), ("bias", "gyro_b"),
                          ("u_scale", "gyro_u_scale"), ("residual_cap", "gyro_u_cap")):
            self.register_buffer(name, torch.tensor(norm[key], dtype=torch.float64, device="cpu"))
        self.register_buffer("gyro_std", _gyro_output_scale(norm))
        self.double()
        self.eval()

    def _prepare(self, g):
        u = (g - self.bias) @ self.S_inv.T
        return u, u / self.u_scale
