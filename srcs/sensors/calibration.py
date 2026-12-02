"""학습된 자이로·자력계 보정 모델과 체크포인트 로더."""

import torch
from torch import nn

from .gyro_nn import AffineGyro, AffineGyroCNN, GyroNet
from .mag_nn import MagHNN


class JointSensors(nn.Module):
    """각 센서의 보정값과 같은 표본 시각의 은닉 특징을 함께 계산한다."""

    def __init__(self, norm):
        super().__init__()
        gyro_type = norm.get("gyro_nn", "legacy")
        modules = {"legacy": GyroNet, "affine": AffineGyro, "affine_cnn": AffineGyroCNN}
        if not isinstance(gyro_type, str) or gyro_type not in modules:
            raise ValueError(f"알 수 없는 자이로 보정 방식: {gyro_type}")
        self.gyro = modules[gyro_type](norm)
        self.mag = MagHNN()
        for name in ("mmean", "mstd", "affine_C", "affine_d"):
            value = torch.as_tensor(norm[name], dtype=torch.float64, device="cpu")
            self.register_buffer(name, value.detach().clone())
        self.eval()

    def mag_distribution(self, mag, *, return_hidden=True):
        """학습과 추론에 쓰는 아핀 기준값, 잔차 평균, 로그분산과 은닉 특징을 구한다."""
        mag = mag.to(self.mmean)
        normalized_mag = (mag - self.mmean) / self.mstd
        residual, log_variance, hidden = self.mag(normalized_mag, return_hidden=return_hidden)
        affine = mag @ self.affine_C.T + self.affine_d
        return affine, residual, log_variance, hidden

    def correct_mag(self, mag, *, return_hidden=True):
        """이 체크포인트의 정규화·아핀 변환·MLP를 함께 사용해 자력계만 보정한다."""
        affine, residual, _, hidden = self.mag_distribution(mag, return_hidden=return_hidden)
        return affine + residual, hidden

    def forward(self, packet):
        """g (B, Ng, 3), m (B, Nm, 3)에서 보정 gyro, 특징 240개, 보정 Mag, 특징 192개를 낸다."""
        gyro, gyro_hidden = self.gyro(packet["g"])
        mag, mag_hidden = self.correct_mag(packet["m"])
        return gyro, gyro_hidden, mag, mag_hidden


def build_sensor(norm):
    """프로파일 정규화 값으로 학습 가능한 float64 센서를 초기화한다."""
    return JointSensors(norm)


def load_sensor(path):
    """센서가 포함된 추론 체크포인트에서 파라미터와 버퍼 전체를 복원한다."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if "." in __package__:
        from ..training.options import checkpoint_options
    else:
        from training.options import checkpoint_options
    checkpoint_options(checkpoint, path=path)
    if checkpoint.get("sensor") is None:
        raise ValueError("이 체크포인트에는 센서 보정 가중치가 없습니다.")
    sensor = build_sensor(checkpoint["norm"])
    sensor.load_state_dict(checkpoint["sensor"], strict=True)
    return sensor.eval().requires_grad_(False)
