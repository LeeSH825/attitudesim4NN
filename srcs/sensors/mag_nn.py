"""정규화한 자력계 표본에서 축별 비선형 보정량과 은닉 특징을 구한다."""

import torch
from torch import nn
from torch.nn import functional as F


class DropConnectLinear(nn.Linear):
    """학습 모드에서 가중치에 1% dropout을 적용하는 선형층."""

    def forward(self, x):
        weight = F.dropout(self.weight, p=0.01, training=self.training)
        return F.linear(x, weight, self.bias)


class ScalarHNN(nn.Module):
    """자기장 세 성분으로 한 축의 보정 평균과 로그분산을 예측한다."""

    def __init__(self):
        super().__init__()
        # 사전학습 시드로 float32 가중치를 추출하고 센서 계산은 float64로 한다.
        factory = {"device": "cpu", "dtype": torch.float32}
        self.hidden = nn.ModuleList(
            DropConnectLinear(width, 64, **factory) for width in (3, 64, 64, 64)
        )
        self.output = nn.Linear(64, 2, **factory)
        # 학습 전에는 affine 보정만 적용되도록 평균 출력 행을 0으로 둔다.
        nn.init.zeros_(self.output.weight[0])
        nn.init.zeros_(self.output.bias[0])
        self.double()

    def forward(self, x):
        for layer in self.hidden:
            x = F.relu(layer(x))
        return self.output(x), x


class MagHNN(nn.Module):
    """평균 보정량(µT), 로그분산, xyz 순서의 192차원 은닉 특징을 반환한다."""

    def __init__(self):
        super().__init__()
        self.axes = nn.ModuleList(ScalarHNN() for _ in range(3))
        self.eval()

    def forward(self, normalized_mag, *, return_hidden=True):
        outputs = []
        hidden = []
        for axis in self.axes:
            head, features = axis(normalized_mag)
            outputs.append(head)
            if return_hidden:
                hidden.append(features)
        # (..., 축, 평균·로그분산) 순서로 모아 각 표본의 세 축을 정렬한다.
        heads = torch.stack(outputs, dim=-2)
        return heads[..., 0], heads[..., 1].clamp(-10.0, 3.0), torch.cat(hidden, dim=-1) if return_hidden else None
