"""두 개의 독립 GRU로 정규화된 자세 칼만 이득 K = G1 Jᵀ G2를 계산한다."""

import math
from typing import NamedTuple
import warnings

import torch
from torch import nn

from .split_context import block_widths
from .split_features import ATTITUDE_SCALE_RAD

if "." in __package__:
    from ..training.options import checkpoint_features, checkpoint_options, diagnostic_reason, validate_feature_options
else:
    from training.options import checkpoint_features, checkpoint_options, diagnostic_reason, validate_feature_options


CONTEXT_SECONDS = 32


class SplitGain(NamedTuple):
    g1: torch.Tensor
    g2: torch.Tensor
    gain: torch.Tensor
    h1: torch.Tensor
    h2: torch.Tensor
    factor: torch.Tensor | None = None


def _factor_head(factory_kwargs):
    return nn.Sequential(
        nn.Linear(36, 36, **factory_kwargs),
        nn.ReLU(),
        nn.Linear(36, 9, **factory_kwargs),
    )


class SplitGainNet(nn.Module):
    """각 18차원 특징에서 3×3 인자 G1, G2를 추정한다.

    새 모델은 G1 = I, G2 = αI에서 시작한다. initial_gain_scale은 α이며,
    데이터에서 구한 값이 없으면 α의 기본값은 1이다.
    gain_sigmoid의 초기 이득은 특징을 끈 모델 이득의 sigmoid(2)배다.
    """

    _version = 2

    def __init__(self, initial_gain_scale=1.0, *, context=False, mag_scale_uT=1.0, seed=11, options=None):
        super().__init__()
        if not math.isfinite(initial_gain_scale):
            raise ValueError("initial_gain_scale은 유한해야 합니다.")
        self.use_context = context
        options = validate_feature_options(options, features=context)
        self.feature_sources = tuple(options["feature_sources"])
        self.feature_norm = options["feature_norm"]
        self.start_mode = options["start"]
        self.feature_control = options["feature_control"]
        self.injection = options["injection"]
        self.gyro_nn = options["gyro_nn"]
        self.diagnostic_reason = diagnostic_reason(options)
        if context:
            widths = [block_widths(source, self.gyro_nn) for source in self.feature_sources]
            ng, nm = map(sum, zip(*widths))
        else:
            ng, nm = 240, 192

        # 시드와 생성 순서는 초기 은닉 상태의 값까지 결정한다.
        factory_kwargs = {"dtype": torch.float32, "device": "cpu"}
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            self.l1 = nn.Sequential(nn.Linear(18, 480, **factory_kwargs), nn.ReLU())
            self.register_buffer("hidden1_initial", torch.randn(2, 1, 36, **factory_kwargs))
            self.GRU1 = nn.GRU(480, 36, num_layers=2, **factory_kwargs)
            self.l2 = _factor_head(factory_kwargs)

            self.l3 = nn.Sequential(nn.Linear(18, 480, **factory_kwargs), nn.ReLU())
            self.register_buffer("hidden2_initial", torch.randn(2, 1, 36, **factory_kwargs))
            self.GRU2 = nn.GRU(480, 36, num_layers=2, **factory_kwargs)
            self.l4 = _factor_head(factory_kwargs)

            if context:
                torch.default_generator.manual_seed(seed + 10000)
                self.project_g = nn.Linear(ng, 8, **factory_kwargs) if ng else None
                self.project_m = nn.Linear(nm, 8, **factory_kwargs)
                if self.injection == "gain_sigmoid":
                    self.mod_g = None
                    self.mod_m = nn.Linear(8, 480, **factory_kwargs)
                    self.gate_m = nn.Linear(44, 1, **factory_kwargs)
                else:
                    width = {"film": 960, "shift": 480, "gain_scale": 3, "attention": 960}[self.injection]
                    self.mod_g = nn.Linear(16 if self.injection == "attention" else 8, width, **factory_kwargs)
                    self.mod_m = nn.Linear(8 if self.injection == "gain_scale" else 16, width, **factory_kwargs)
                if self.injection == "attention":
                    self.query_g = nn.Linear(36, 16, **factory_kwargs)
                    self.key_g = nn.Linear(8, 16, **factory_kwargs)
                    self.value_g = nn.Linear(8, 16, **factory_kwargs)
                    self.query_m = nn.Linear(36, 16, **factory_kwargs)
                    self.key_m = nn.Linear(16, 16, **factory_kwargs)
                    self.value_m = nn.Linear(16, 16, **factory_kwargs)
                    self.lag_g = nn.Parameter(torch.zeros(CONTEXT_SECONDS, 16, **factory_kwargs))
                    self.lag_m = nn.Parameter(torch.zeros(CONTEXT_SECONDS, 16, **factory_kwargs))

        self.double()
        double_cpu = {"dtype": torch.float64, "device": "cpu"}
        self.register_buffer("mag_scale", torch.tensor(float(mag_scale_uT), **double_cpu))
        attitude_scale = math.radians(options["attitude_scale_deg"]) if "attitude_scale_deg" in options else ATTITUDE_SCALE_RAD
        self.register_buffer("D", torch.full((3,), attitude_scale, **double_cpu))
        self.register_buffer("gmean", torch.zeros(ng, **double_cpu))
        self.register_buffer("gscale", torch.ones(ng, **double_cpu))
        self.register_buffer("mmean", torch.zeros(nm, **double_cpu))
        self.register_buffer("mscale", torch.ones(nm, **double_cpu))
        identity = torch.eye(3, **double_cpu).reshape(9)
        with torch.no_grad():
            for head, scale in ((self.l2, 1.0), (self.l4, initial_gain_scale)):
                head[-1].weight.zero_()
                head[-1].bias.copy_(scale * identity)
            if context:
                for modulator in (self.mod_g, self.mod_m, getattr(self, "gate_m", None)):
                    if modulator is not None:
                        modulator.weight.zero_()
                        modulator.bias.zero_()

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args):
        # 기존 단독 Split 필터 이득망은 GRU·이득 파라미터와 초기 hidden만 저장했다.
        scales = ("mag_scale", "D", "gmean", "gscale", "mmean", "mscale")
        if (prefix == "" and local_metadata.get("version") == 1 and not self.use_context
                and all(prefix + key not in state_dict for key in scales)):
            for key in scales:
                state_dict[prefix + key] = getattr(self, key)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, *args)

    @property
    def needs_details(self):
        return self.use_context and any(source != "hidden" for source in self.feature_sources)

    def project_context(self, hg, hm):
        """같은 시각의 두 센서 특징을 정규화하고 각각 8개 성분에 투영한다."""
        if not self.use_context:
            raise ValueError("특징을 투영하려면 context=True가 필요합니다.")
        if hm is None or hm.ndim != 2 or hm.shape[-1] != self.mmean.numel():
            raise ValueError("자력계 특징의 차원이 투영층 구성과 다릅니다.")
        if hg is None and self.project_g is None:
            hg = hm[:, :0]
        if hg is None or hg.shape != (hm.shape[0], self.gmean.numel()):
            raise ValueError("자이로 특징의 차원이 투영층 구성과 다릅니다.")
        if self.feature_control == "batch_roll":
            if hm.shape[0] < 2:
                raise ValueError("batch_roll에는 묶음마다 창이 두 개 이상 필요합니다.")
            hg, hm = torch.roll(hg, -1, 0), torch.roll(hm, -1, 0)
        gyro = self.project_g((hg - self.gmean) / self.gscale) if self.project_g is not None else None
        mag = self.project_m((hm - self.mmean) / self.mscale)
        zg = _bounded_feature(gyro) if gyro is not None else hm.new_zeros((hm.shape[0], 8))
        return zg, _bounded_feature(mag)

    def inject_context(self, a1, a2, zg, zm, *, h1=None, h2=None, context_history=None, context_count=None):
        """두 가지의 첫 선형층 출력에 투영한 센서 특징을 반영한다."""
        if self.injection == "gain_scale":
            return a1, a2
        if self.injection == "gain_sigmoid":
            return a1, a2 + self.mod_m(zm)
        if self.injection == "attention":
            if context_history is None or context_count is None:
                raise ValueError("어텐션에는 현재 초를 포함한 특징 이력과 채워진 칸 수가 필요합니다.")
            slots = torch.arange(CONTEXT_SECONDS, device=context_history.device)
            padding = slots < CONTEXT_SECONDS - context_count
            cg = _attend(context_history[:, :, :8], self.query_g(h1[-1]), self.key_g, self.value_g, self.lag_g, padding)
            cm = _attend(context_history, self.query_m(h2[-1]), self.key_m, self.value_m, self.lag_m, padding)
            return _film(a1, self.mod_g(cg)), _film(a2, self.mod_m(cm))
        if self.injection == "shift":
            return a1 + self.mod_g(zg), a2 + self.mod_m(torch.cat((zg, zm), dim=-1))
        return _film(a1, self.mod_g(zg)), _film(a2, self.mod_m(torch.cat((zg, zm), dim=-1)))

    def initial_hidden(self, batch_size):
        """새 관측 시퀀스의 가지별 은닉 상태를 (2, B, 36)으로 복사한다."""
        h1 = self.hidden1_initial.expand(-1, batch_size, -1).clone()
        h2 = self.hidden2_initial.expand(-1, batch_size, -1).clone()
        return h1, h2

    def forward(self, f1, f2, jacobian, h1=None, h2=None, projected=None, *, context_history=None, context_count=None):
        """측정 1회의 (B, 18) 특징 두 개와 (B, 3, 3) Jacobian을 받는다."""
        if f1.ndim != 2 or f1.shape[-1] != 18 or f2.shape != f1.shape:
            raise ValueError("두 가지의 특징은 모두 (B, 18)이어야 합니다.")
        if jacobian.shape != (f1.shape[0], 3, 3):
            raise ValueError("정규화된 Jacobian은 (B, 3, 3)이어야 합니다.")
        if (h1 is None) != (h2 is None):
            raise ValueError("두 가지의 은닉 상태를 함께 전달해야 합니다.")
        if h1 is None:
            h1, h2 = self.initial_hidden(f1.shape[0])

        a1, a2 = self.l1[0](f1), self.l3[0](f2)
        if self.use_context:
            if projected is None:
                raise ValueError("특징을 쓰는 이득망에는 투영한 자이로·자력계 특징이 필요합니다.")
            zg, zm = projected
            if zg.shape != (f1.shape[0], 8) or zm.shape != zg.shape:
                raise ValueError("투영한 센서 특징은 각각 (B, 8)이어야 합니다.")
            a1, a2 = self.inject_context(a1, a2, zg, zm, h1=h1, h2=h2,
                                         context_history=context_history, context_count=context_count)

        # 각 가지의 GRU를 한 시각만큼 갱신한다.
        y1, h1 = self.GRU1(self.l1[1](a1).unsqueeze(0), h1)
        y2, h2 = self.GRU2(self.l3[1](a2).unsqueeze(0), h2)
        g1 = self.l2(y1[0]).reshape(-1, 3, 3)
        g2 = self.l4(y2[0]).reshape(-1, 3, 3)
        gain = g1 @ jacobian.transpose(-1, -2) @ g2
        factor = None
        if self.use_context and self.injection == "gain_scale":
            row_scale = (3 * torch.tanh(self.mod_g(zg) / 3)).exp()
            col_scale = (3 * torch.tanh(self.mod_m(zm) / 3)).exp()
            gain = row_scale.unsqueeze(-1) * gain * col_scale.unsqueeze(-2)
        elif self.use_context and self.injection == "gain_sigmoid":
            score = self.gate_m(torch.cat((y2[0], zm), dim=-1))
            factor = torch.sigmoid(2.0 + 4.0 * score)
            gain = factor.unsqueeze(-1) * gain
        return SplitGain(g1, g2, gain, h1, h2, factor)


def _bounded_feature(projected):
    return torch.tanh(projected / torch.sqrt(1 + projected.square().mean(dim=-1, keepdim=True)))


def _film(activation, modulation):
    scale, shift = modulation.chunk(2, dim=-1)
    return (1 + scale) * activation + shift


def _attend(history, query, key, value, lag, padding):
    # 마지막 칸이 현재 초이므로 시차 표를 역순으로 맞춘다.
    keys = key(history) + lag.flip((0,))
    scores = (query.unsqueeze(1) * keys).sum(dim=-1) / 4
    weights = scores.masked_fill(padding, -torch.inf).softmax(dim=1)
    return (weights.unsqueeze(-1) * value(history)).sum(dim=1)


def build_gain(norm, context=False, *, initial_gain_scale=None, seed=11, options=None,
               mag_gate=None, mag_gate_training="attitude"):
    """학습 데이터의 자기장 척도와 초기 이득 α를 사용해 Split 필터를 만든다."""
    from .split_filter import SplitKalmanNet

    if initial_gain_scale is None:
        if "alpha" in norm:
            initial_gain_scale = norm["alpha"]
        else:
            warnings.warn("정규화에 alpha가 없어 초기 이득 1.0을 사용합니다. "
                          "새 이득망의 초기값은 initial_gain_scale로 지정할 수 있습니다.", stacklevel=2)
            initial_gain_scale = 1.0
    options = {"gyro_nn": norm.get("gyro_nn", "legacy"), **(options or {})}
    if "attitude_scale_deg" in norm:
        options.setdefault("attitude_scale_deg", norm["attitude_scale_deg"])
    return SplitKalmanNet(norm["fieldscale"], context=context, initial_gain_scale=initial_gain_scale,
                          seed=seed, options=options, mag_gate=mag_gate, mag_gate_training=mag_gate_training)


def load_gain(path, *, allow_diagnostic=False, allow_mag_gate=False):
    """추론 체크포인트에 저장된 특징 구성, 이득 파라미터와 정규화 버퍼를 복원한다."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if "mag_gate" in checkpoint and not allow_mag_gate:
        raise ValueError("자력계 배율 체크포인트는 실험 도구에서 allow_mag_gate=True로 여세요.")
    options = checkpoint_options(checkpoint, path=path)
    context = checkpoint_features(checkpoint, path=path)
    reason = diagnostic_reason(options)
    if reason and not allow_diagnostic:
        raise ValueError(reason)
    state = checkpoint.get("gain")
    if state is None:
        raise ValueError("이 체크포인트에는 Split 이득 가중치가 없습니다.")
    # 구형 추론 파일에는 alpha가 없을 수 있다. 초기 이득을 포함한 두 머리는 바로 아래에서 복원한다.
    gate_args = {}
    if "mag_gate" in checkpoint:
        from .mag_gate import gate_from_metadata

        info = checkpoint["mag_gate"]
        gate = gate_from_metadata(info, seed=options["seed"])
        gate_args = {"mag_gate": gate, "mag_gate_training": info["training"]}
    model = build_gain(checkpoint["norm"], context=context, options=options, initial_gain_scale=1.0,
                       seed=options["seed"], **gate_args)
    model.gyro_nominal_hz = checkpoint["norm"].get("gyro_nominal_hz", 10)
    model.gyro_dt_input = checkpoint["norm"].get("gyro_dt_input")
    model.load_state_dict(state, strict=True)
    if options["start"] == "trusted60":
        if "start_gate" not in checkpoint:
            raise ValueError("체크포인트에 시작용 배율이 없습니다.")
        model.start_gate = checkpoint["start_gate"]
    return model.eval()
