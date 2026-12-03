"""구간 평균 자이로 각속도(rad/s)를 보정하는 인과적 팽창 CNN."""

import math

import torch
from torch import nn
from torch.nn import functional as F


_KERNEL_SIZE = 7
_DILATIONS = (1, 4, 16, 64)
GYRO_HISTORY_SAMPLES = (_KERNEL_SIZE - 1) * sum(_DILATIONS)


def _make_cnn():
    # 학습 시드는 CPU에서 float32로 초기화한 뒤 double로 올리는 순서를 사용한다.
    factory = {"device": "cpu", "dtype": torch.float32}
    layers = [nn.ReplicationPad1d((GYRO_HISTORY_SAMPLES, 0))]
    in_channels = 3
    for out_channels, dilation in zip((16, 32, 64, 128), _DILATIONS):
        layers.extend([
            nn.Conv1d(in_channels, out_channels, _KERNEL_SIZE, dilation=dilation, **factory),
            nn.BatchNorm1d(out_channels, **factory),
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

    def forward(self, g, *, active_start=0, return_hidden=True, details=False):
        """선행 이력 뒤의 보정값과 선택한 은닉 특징을 반환한다.

        eval에서는 첫 활성 표본의 수용영역보다 앞선 입력을 생략한다. train에서는
        BN 통계와 Dropout 난수의 순서를 보존하기 위해 기존의 전체 구간을 계산한다.
        """
        if not 0 <= active_start < g.shape[1]:
            raise ValueError("active_start는 자이로 입력 안의 활성 구간 시작 표본이어야 합니다.")
        sample_count = g.shape[1] - active_start
        start = 0 if self.training else active_start
        left = max(0, start - GYRO_HISTORY_SAMPLES)
        base, normalized = self._prepare(g[:, left:])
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
        delta = self.gyro_std * x[..., -sample_count:].transpose(1, 2)
        if self._use_residual_cap:
            ratio = torch.tanh(delta / self.residual_cap)
            correction = self.residual_cap * ratio
        else:
            ratio = None
            correction = delta
        corrected = base[:, -sample_count:] + correction
        features = torch.cat(hidden, dim=-1) if return_hidden else None
        if details:
            cap_fraction = ratio.detach().abs() if ratio is not None else None
            return corrected, features, correction.detach(), cap_fraction
        return corrected, features


class GyroNet(_GyroCNN):
    """(배치, 표본, 3) 각속도에서 보정 각속도와 같은 시점의 240개 특징을 구한다."""

    def __init__(self, norm):
        super().__init__()
        factory = {"device": "cpu", "dtype": torch.float32}
        self.cnn = _make_cnn()

        for name, key in (("mean_u", "gmean"), ("std_u", "gstd")):
            value = torch.as_tensor(norm[key], dtype=torch.float64, device="cpu")
            self.register_buffer(name, value.detach().clone())
        if self._use_residual_cap:
            self.register_buffer("residual_cap", torch.tensor(float(norm["gyro_cap_rad_s"]), dtype=torch.float64, device="cpu"))
        self.register_buffer("gyro_Rot", torch.zeros(3, 3, **factory))
        # 원본의 축별 스케일은 float32에서 rad/s로 환산한 뒤 float64로 보관한다.
        self.register_buffer("gyro_std", torch.tensor([1, 2, 5], **factory) * math.pi / 180)
        self.double()
        self.eval()

    def _prepare(self, g):
        return g, (g - self.mean_u) / self.std_u


class UncappedGyroNet(GyroNet):
    """CNN이 추정한 자이로 잔차를 상한 없이 더한다."""

    _use_residual_cap = False


class AffineGyro(nn.Module):
    """고정 아핀 역변환으로 원시 각속도를 보정한다."""

    def __init__(self, norm):
        super().__init__()
        # 다른 자이로 방식과 자력계 초기 가중치를 맞추기 위해 CNN 난수를 소비한다.
        _make_cnn()
        self.register_buffer("S_inv", torch.tensor(norm["gyro_S_inv"], dtype=torch.float64, device="cpu"))
        self.register_buffer("bias", torch.tensor(norm["gyro_b"], dtype=torch.float64, device="cpu"))

    def forward(self, g, *, active_start=0, return_hidden=True, details=False):
        if not 0 <= active_start < g.shape[1]:
            raise ValueError("active_start는 자이로 입력 안의 활성 구간 시작 표본이어야 합니다.")
        corrected = (g[:, active_start:] - self.bias) @ self.S_inv.T
        if details:
            return corrected, None, None, None
        return corrected, None


class AffineGyroCNN(_GyroCNN):
    """고정 아핀 보정 뒤 CNN이 추정한 잔차를 더한다."""

    def __init__(self, norm):
        super().__init__()
        self.cnn = _make_cnn()
        for name, key in (("S_inv", "gyro_S_inv"), ("bias", "gyro_b"),
                          ("u_scale", "gyro_u_scale"), ("residual_cap", "gyro_u_cap")):
            self.register_buffer(name, torch.tensor(norm[key], dtype=torch.float64, device="cpu"))
        self.register_buffer("gyro_std", torch.tensor([1, 2, 5], dtype=torch.float32, device="cpu") * math.pi / 180)
        self.double()
        self.eval()

    def _prepare(self, g):
        u = (g - self.bias) @ self.S_inv.T
        return u, u / self.u_scale
