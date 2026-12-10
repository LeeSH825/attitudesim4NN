"""Split KalmanNet으로 매초 자세를 보정하고, 투영한 센서 특징으로 이득을 조절한다."""

import math
from collections import namedtuple
from collections.abc import Mapping
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from .acquisition import DEFAULT_INITIAL_Q_WXYZ, RAW60_SECONDS, initialize_raw60, mag_intervals
from .mag_gate import MagGate, combine_increments, mag_gate_step
from .sensor_nn_mekf import corrected_arrays, sensor_chunk, validate_chunk_seconds
from .gyro_rotation import compose, rotation_increments
from .trusted_start import STOP_TIMES, initialize_trusted60
from .split_context import raw_context
from .split_dynamics import inject_correction, qexp, qmul, qnormalize
from .split_features import split_features
from .split_gain import CONTEXT_SECONDS, SplitGainNet
from .start_state import recorded_q0

if "." in __package__:
    from ..sensors.timing import LEGACY_DT, LEGACY_GYRO_HZ, pack_pieces, window_timing
    from ..sensors.gyro_nn import GYRO_HISTORY_SAMPLES
    from ..training.options import MAG_GATE_TRAININGS, RECORDED_STARTS, initial_state_record
else:
    from sensors.timing import LEGACY_DT, LEGACY_GYRO_HZ, pack_pieces, window_timing
    from sensors.gyro_nn import GYRO_HISTORY_SAMPLES
    from training.options import MAG_GATE_TRAININGS, RECORDED_STARTS, initial_state_record


SPLIT_GYRO_HZ = LEGACY_GYRO_HZ


class SplitState(NamedTuple):
    """연속한 두 구간을 처리할 때 다음 구간에 그대로 넘길 상태."""

    q: torch.Tensor                 # 현재 자세 (B, 4), wxyz
    h1: torch.Tensor                # 자세 가지의 GRU 이력 (2, B, 36)
    h2: torch.Tensor                # 관측 가지의 GRU 이력 (2, B, 36)
    previous_prior_q: torch.Tensor  # 직전 측정 갱신 직전의 자세
    previous_post_q: torch.Tensor   # 직전 측정 갱신 직후의 자세
    older_post_q: torch.Tensor      # 한 번 더 앞선 갱신 직후의 자세
    previous_mag: torch.Tensor      # 직전 자력계 관측 (B, 3), µT
    update_count: torch.Tensor      # 초기화 이후의 측정 갱신 횟수 (B, 1)


SplitWindowState = namedtuple("SplitWindowState", (*SplitState._fields, "ema_gyro", "ema_mag", "recent_y"))
_HISTORY_FIELDS = ("context_history", "context_count")
SplitAttentionState = namedtuple("SplitAttentionState", (*SplitState._fields, *_HISTORY_FIELDS))
SplitWindowAttentionState = namedtuple("SplitWindowAttentionState", (*SplitWindowState._fields, *_HISTORY_FIELDS))
_GATE_FIELDS = ("gate_c", "gate_b", "gate_age")
SplitGateState = namedtuple("SplitGateState", SplitState._fields + _GATE_FIELDS)
SplitWindowGateState = namedtuple("SplitWindowGateState", SplitWindowState._fields + _GATE_FIELDS)
SplitAttentionGateState = namedtuple("SplitAttentionGateState", SplitAttentionState._fields + _GATE_FIELDS)
SplitWindowAttentionGateState = namedtuple("SplitWindowAttentionGateState", SplitWindowAttentionState._fields + _GATE_FIELDS)
_GATE_STATES = {SplitState: SplitGateState, SplitWindowState: SplitWindowGateState,
                SplitAttentionState: SplitAttentionGateState, SplitWindowAttentionState: SplitWindowAttentionGateState}


def split_state_type(gain):
    """이득망의 이동 통계와 특징 이력 구성에 맞는 상태 형식을 고른다."""
    net = getattr(gain, "split", gain)
    base = SplitState
    if net.use_context:
        window = "window" in net.feature_sources
        if net.injection == "attention":
            base = SplitWindowAttentionState if window else SplitAttentionState
        elif window:
            base = SplitWindowState
    return _GATE_STATES[base] if getattr(gain, "mag_gate", None) is not None else base


def restore_split_state(values, gain=None):
    """저장된 텐서들을 이득망 구성에 맞는 필터 상태로 복원한다."""
    if gain is not None:
        state_type = split_state_type(gain)
        if len(values) != len(state_type._fields):
            raise ValueError("저장된 필터 상태의 항목 수가 이득망 구성과 다릅니다.")
        return state_type(*values)
    if len(values) == len(SplitState._fields):
        return SplitState(*values)
    if len(values) == len(SplitWindowState._fields):
        return SplitWindowState(*values)
    raise ValueError("이 항목 수의 필터 상태를 복원하려면 이득망을 지정하세요.")


class SplitKalmanNet(nn.Module):
    """mag_scale_uT는 학습 데이터의 |B_I| 중앙값, initial_gain_scale은 초기 이득의 α."""

    _version = 2

    def __init__(self, mag_scale_uT, *, initial_gain_scale=1.0, context=False, seed=11, options=None,
                 mag_gate=None, mag_gate_training="attitude"):
        super().__init__()
        if not math.isfinite(mag_scale_uT) or mag_scale_uT <= 0:
            raise ValueError("mag_scale_uT에는 µT 단위의 유한한 양수가 필요합니다.")
        self.split = SplitGainNet(initial_gain_scale, context=context, mag_scale_uT=mag_scale_uT,
                                  seed=seed, options=options)
        if mag_gate is not None:
            if not isinstance(mag_gate, MagGate) or self.split.injection == "gain_sigmoid":
                raise ValueError("자력계 배율에는 gain_sigmoid를 사용하지 않는 이득망과 배율 모듈이 필요합니다.")
            if mag_gate_training not in MAG_GATE_TRAININGS:
                raise ValueError(f"알 수 없는 자력계 배율 학습 방식입니다: {mag_gate_training!r}")
            self.mag_gate = mag_gate.requires_grad_(mag_gate_training != "frozen")
            self.mag_gate_training = mag_gate_training
        elif mag_gate_training != "attitude":
            raise ValueError("자력계 배율 학습 방식을 지정하려면 배율을 켜야 합니다.")
        self.eval()

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args):
        if getattr(self, "mag_gate", None) is None and any(k.startswith(prefix + "mag_gate.") for k in state_dict):
            raise ValueError("자력계 배율 체크포인트에는 배율을 복원하는 이득망 로더가 필요합니다.")
        # 초기 Split 필터 모델은 자기장 척도와 이득망을 각각 별도 이름으로 저장했다.
        old_scale = prefix + "mag_scale_uT"
        old_net, net = prefix + "gain_net.", prefix + "split."
        if (not self.split.use_context and old_scale in state_dict
                and not any(key.startswith(net) for key in state_dict)):
            state_dict[net + "mag_scale"] = state_dict.pop(old_scale)
            for key in list(state_dict):
                if key.startswith(old_net):
                    state_dict[net + key[len(old_net):]] = state_dict.pop(key)
            for key in ("D", "gmean", "gscale", "mmean", "mscale"):
                state_dict[net + key] = getattr(self.split, key)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, *args)

    @property
    def mag_scale_uT(self):
        return self.split.mag_scale

    @property
    def gain_net(self):
        return self.split

    def initial_state(self, q0):
        """각 시퀀스의 시작 자세 (B, 4)와 두 가지의 초기 은닉 상태를 준비한다."""
        q0 = torch.as_tensor(q0, dtype=self.mag_scale_uT.dtype, device=self.mag_scale_uT.device)
        if q0.ndim != 2 or q0.shape[1] != 4 or q0.shape[0] == 0:
            raise ValueError("q0에는 (B, 4) 모양의 초기 자세가 필요합니다.")
        if not torch.isfinite(q0).all() or (q0 == 0).all(dim=-1).any():
            raise ValueError("초기 자세는 유한하고 영이 아닌 쿼터니언이어야 합니다.")
        q = qnormalize(q0)
        h1, h2 = self.gain_net.initial_hidden(q.shape[0])
        previous_mag = q.new_zeros(q.shape[0], 3)
        count = q.new_zeros((q.shape[0], 1))
        state_type = split_state_type(self)
        extra = ()
        if "ema_gyro" in state_type._fields:
            empty = q.new_empty((q.shape[0], 0))
            extra = (empty, empty, empty)
        if "context_history" in state_type._fields:
            extra += (q.new_zeros((q.shape[0], CONTEXT_SECONDS, 16)), q.new_zeros((q.shape[0], 1)))
        if "gate_c" in state_type._fields:
            extra += (torch.zeros_like(previous_mag), torch.zeros_like(previous_mag), torch.zeros_like(count))
        return state_type(q, h1, h2, q, q, q, previous_mag, count, *extra)

    def update(self, state, q_prior, mag, field_inertial, hg=None, hm=None, *, dt, trace=False, window=None, dq=None,
               rule_weight=None):
        """전파 직후의 자세에 같은 시각의 자력계 관측 한 개를 반영한다."""
        if getattr(state, "_fields", None) != split_state_type(self)._fields:
            raise ValueError("필터 상태의 필드가 이득망 구성과 다릅니다.")
        if hasattr(state, "ema_gyro") != (window is not None):
            raise ValueError("측정 갱신에 전달한 이동 통계가 필터 상태 구성과 다릅니다.")
        f1, f2, jacobian, innovation = split_features(
            q_prior, state.previous_prior_q, state.previous_post_q, state.older_post_q,
            state.previous_mag, state.update_count, mag, field_inertial, self.mag_scale_uT, self.split.D,
        )
        projected = self.split.project_context(hg, hm) if self.split.use_context else None
        history_fields = ()
        if hasattr(state, "context_history"):
            current = torch.cat(projected, dim=-1).unsqueeze(1)
            history = torch.cat((state.context_history[:, 1:], current), dim=1)
            count = (state.context_count + 1).clamp_max(CONTEXT_SECONDS)
            history_fields = (history, count)
            factors = self.split(f1, f2, jacobian, state.h1, state.h2, projected,
                                 context_history=history, context_count=count)
        else:
            factors = self.split(f1, f2, jacobian, state.h1, state.h2, projected)
        if hasattr(state, "gate_c"):
            if dq is None or dq.shape != q_prior.shape:
                raise ValueError("자력계 배율 갱신에는 직전 관측 뒤의 자이로 회전 dq (B, 4)가 필요합니다.")
            w, d1, d3, age, gate_state = mag_gate_step(
                self.mag_gate, mag, field_inertial, dq, (state.gate_c, state.gate_b, state.gate_age),
                state.update_count[:, 0] == 0, dt=dt,
            )
            factors = factors._replace(gain=w[:, None, None] * factors.gain, factor=w[:, None])
            history_fields += gate_state
        elif rule_weight is not None:
            factors = factors._replace(gain=rule_weight[:, None, None] * factors.gain, factor=rule_weight[:, None])
        # Kν의 각 성분은 2° 단위다. 회전벡터를 rad로 바꿔 현재 자세에 주입한다.
        correction_rad = (factors.gain @ innovation.unsqueeze(-1)).squeeze(-1) * self.split.D
        q_post = inject_correction(q_prior, correction_rad)
        if rule_weight is not None:
            q_post = torch.where(rule_weight[:, None] == 0, q_prior, q_post)
        next_state = type(state)(q_post, factors.h1, factors.h2, q_prior, q_post, state.previous_post_q,
                                 mag, state.update_count + 1, *(window or ()), *history_fields)
        if not trace:
            return next_state
        if projected is None:
            zeros = q_prior.new_zeros((q_prior.size(0), 8))
            projected = (zeros, zeros)
        record = {
            "qprior": q_prior, "qpost": q_post,
            "innovation_normalized": innovation, "innovation_uT": innovation * self.mag_scale_uT,
            "gain_normalized": factors.gain, "gain_rad_per_uT": self.split.D[:, None] * factors.gain / self.mag_scale_uT,
            "correction_rad": correction_rad, "projected_gyro": projected[0], "projected_mag": projected[1],
        }
        if factors.factor is not None:
            record["gain_factor"] = factors.factor
        if hasattr(state, "gate_c"):
            record.update(mag_gate_d1_uT=d1[:, None], mag_gate_d3_uT=d3[:, None], mag_gate_age_s=age[:, None])
        return next_state, record

    def forward(self, state, gyro, mag, field_inertial, hg=None, hm=None, *, mag_dt_s, trace=False, outputs=None, labels=None,
                rule_weights=None, pieces=None):
        """연속한 T초를 처리하여 마지막 상태와 매초의 사후 자세 (B, T, 4)를 반환한다.

        gyro는 (B, N, 3) rad/s, mag와 field_inertial은 (B, T, 3) µT다.
        은닉 특징은 hg와 hm으로 받고, 추가 특징은 같은 구간의 센서 outputs에서 계산한다.
        trace=True이면 세 번째 반환값에 매초의 기록을 담는다.
        입력 텐서는 모델과 같은 dtype·device를 쓴다. 구간 사이의 기울기도 전달된다.
        """
        if getattr(state, "_fields", None) != split_state_type(self)._fields:
            raise ValueError("필터 상태의 필드가 이득망 구성과 다릅니다.")
        batch = state.q.shape[0]
        if mag.ndim != 3 or mag.shape[0] != batch or mag.shape[-1] != 3 or field_inertial.shape != mag.shape:
            raise ValueError("자력계와 기준장은 모두 (B, T, 3)이어야 합니다.")
        seconds = mag.shape[1]
        if mag_dt_s.shape != (batch, seconds):
            raise ValueError("각 창의 자력계 관측마다 직전 관측 뒤 경과 시간(초)이 필요합니다.")
        if rule_weights is not None and rule_weights.shape != (batch, seconds):
            raise ValueError("규칙 배율에는 각 창의 측정 초마다 배율 한 개가 필요합니다.")
        if pieces is None and gyro.shape != (batch, SPLIT_GYRO_HZ * seconds, 3):
            raise ValueError("자력계 한 표본마다 자이로 표본 10개가 필요합니다.")
        if self.split.needs_details and outputs is None:
            raise ValueError("선택한 특징에는 센서 보정기의 상세 출력이 필요합니다.")
        if self.split.use_context and "hidden" in self.split.feature_sources:
            if self.split.gyro_nn != "affine" and (hg is None or hg.shape != (*gyro.shape[:2], 240)):
                raise ValueError("자이로 표본마다 은닉 특징 240개가 필요합니다.")
            if hm is None or hm.shape != (batch, seconds, 192):
                raise ValueError("자력계 은닉 특징은 (B, T, 192)이어야 합니다.")
        window = (state.ema_gyro, state.ema_mag, state.recent_y) if hasattr(state, "ema_gyro") else None
        # 표본별 회전 증분은 이전 자세에 무관하므로 한 번에 구한다.
        increments = rotation_increments(gyro, pieces)
        posteriors, records = [], []
        for j in range(seconds):
            q_prior = state.q
            for step, increment in enumerate(increments[:, j].unbind(dim=1)):
                following = qnormalize(qmul(q_prior, increment))
                q_prior = following if pieces is None else torch.where(pieces["mask"][:, j, step, None], following, q_prior)
            gyro_feature = mag_feature = None
            if self.split.use_context:
                gyro_feature, mag_feature, window = raw_context(
                    self.split.feature_sources, outputs, field_inertial[:, j], q_prior, j,
                    dt=mag_dt_s[:, j], labels=labels, window=window, hg=hg, hm=hm, pieces=pieces,
                )
            gate_args = {}
            if hasattr(state, "gate_c"):
                gate_args["dq"] = (combine_increments(increments[:, j]) if pieces is None
                                   else compose(increments[:, j].detach(), pieces["mask"][:, j]))
            if rule_weights is not None:
                gate_args["rule_weight"] = rule_weights[:, j]
            result = self.update(state, q_prior, mag[:, j], field_inertial[:, j], gyro_feature, mag_feature,
                                 dt=mag_dt_s[:, j], trace=trace, window=window, **gate_args)
            if trace:
                state, record = result
                records.append(record)
            else:
                state = result
            posteriors.append(state.q)
        qhat = torch.stack(posteriors, dim=1) if posteriors else state.q.unsqueeze(1).expand(-1, 0, -1)
        return (state, qhat, records) if trace else (state, qhat)


def split_initial_state(gain, q0=None, *, q60=None):
    """지정한 시작 자세 (B, 4)로 상태를 만든다. q60은 이전 버전의 인자명이다."""
    if (q0 is None) == (q60 is None):
        raise ValueError("시작 자세 q0 또는 기존 인자 q60 중 하나를 지정하세요.")
    return gain.initial_state(q0 if q0 is not None else q60)


def split_update(gain, state, m, B_I, hg=None, hm=None, *, dt, trace=True, window=None, dq=None):
    """전파된 자세 state[0]에 대해 한 번 측정 갱신한다."""
    state = restore_split_state(state, gain)
    kwargs = {} if dq is None else {"dq": dq}
    return gain.update(state, state.q, m, B_I, hg, hm, dt=dt, trace=trace, window=window, **kwargs)


def split_advance(gain, state, gyro, mag, B_I, hg=None, hm=None, *, mag_dt_s, outputs=None, labels=None):
    """활성 구간의 (B, T, 4) 사후 자세와 다음 구간으로 넘길 상태를 반환한다."""
    state, attitudes = gain(restore_split_state(state, gain), gyro, mag, B_I, hg, hm, mag_dt_s=mag_dt_s,
                            outputs=outputs, labels=labels)
    return attitudes, state


def trusted_acquisition(window, sigmas, sensor, start_gate):
    """고정 보정기로 처음 300초를 보정한 뒤 해당 창의 시작 상태를 구한다."""
    if sensor is None or start_gate is None:
        raise ValueError("믿을 초 60개 시작에는 고정된 보정 NN과 시작용 배율이 필요합니다.")
    timing = window_timing(window)
    limit = min(len(timing.mag), STOP_TIMES[-1] * timing.mag_rate_hz)
    gyro, mag = corrected_arrays(sensor, window["gyro_raw_rad_s"][:timing.counts[limit]],
                                 window["mag_raw_uT"][:limit], start_s=0, timing=timing)
    return initialize_trusted60(gyro, mag, window["B_I_uT"][:limit], sigmas, start_gate,
                                timing=timing)


@torch.no_grad()
def run_split(data, sigmas, gain, sensor=None, chunk_s=30, trace=False, *, initial="direct", q0=None,
              allow_diagnostic=False, rule_gate=None, initial_state=None):
    """직접 시작하면 0초의 q0(wxyz)에서 전파하고 1초에 처음 갱신한다.

    q0를 생략하면 MEKF 워크벤치와 같은 [1, 0, 0, 0]을 쓴다. initial="raw60"은
    원시 관측과 sigmas로 처음 60초의 자세를 구하고 61초에 처음 갱신한다.
    같은 입력·잡음으로 이미 계산한 raw60 초기 상태를 initial에 넘길 수도 있다.
    initial에는 시작 방법·출처·시각·적용한 자세, initial_state에는 갱신 전 상태를 반환한다.
    sensor 보정과 trace 기록은 선택한 시작 시각 이후의 첫 표본부터 적용한다.
    """
    validate_chunk_seconds(chunk_s)
    if rule_gate is not None:
        from srcs.training.rule_gate import RuleTracker, gyro_turn
        if sensor is None or getattr(gain, "mag_gate", None) is not None or gain.split.injection == "gain_sigmoid":
            raise ValueError("규칙 배율에는 배율 없이 고정한 센서 보정 모델이 필요합니다.")
        tracker = RuleTracker((rule_gate["d1_uT"], rule_gate["d3_uT"]))
    reason = gain.split.diagnostic_reason
    saved_initial = None
    if isinstance(initial, Mapping):
        saved_initial = initial
        if {"T", "q_T", "P_T", "bias_T", "trusted_count", "fallback_all"}.issubset(initial):
            initial = "trusted60"
        elif {"q_prefix", "q60"}.issubset(initial):
            initial = "raw60"
        else:
            raise ValueError("계산된 raw60 초기화에 q_prefix와 q60이 필요합니다.")
    if reason and (not allow_diagnostic or gain.split.feature_control == "batch_roll"):
        raise ValueError(reason)
    if initial not in ("direct", "raw60", "trusted60", *RECORDED_STARTS):
        raise ValueError("선택한 시작 방식을 이 필터에서 사용할 수 없습니다.")
    start_record = initial_state_record(initial, initial_state, uses_covariance=False)
    if start_record and q0 is not None:
        raise ValueError("기록된 자세로 시작할 때는 시작 자세를 따로 입력할 수 없습니다.")
    if initial == "trusted60" and (sensor is None or q0 is not None):
        raise ValueError("믿을 초 60개 시작에는 초기 자세를 지정하지 않고 고정된 보정 NN을 사용하세요.")
    if initial == "raw60" and q0 is not None:
        raise ValueError("q0로 시작하려면 initial='direct'를 사용하세요. raw60은 센서로 자세를 구합니다.")
    if gain.split.use_context and sensor is None:
        raise ValueError("특징을 사용해 자세를 추정하려면 센서 모델이 필요합니다.")
    if getattr(gain, "mag_gate", None) is not None and sensor is None:
        raise ValueError("자력계 배율로 자세를 추정하려면 고정된 센서 보정 모델이 필요합니다.")
    timing = window_timing(data)
    for model in (gain, sensor):
        model_hz = getattr(model, "gyro_nominal_hz", timing.nominal_hz)
        if model_hz != timing.nominal_hz:
            raise ValueError(f"이 모델은 {model_hz:g} Hz 자이로로 학습되어 {timing.nominal_hz:g} Hz 자료에 쓸 수 없습니다.")
    if sensor is not None and hasattr(gain, "gyro_dt_input") and hasattr(sensor, "gyro"):
        if gain.gyro_dt_input != getattr(sensor.gyro, "gyro_dt_input", None):
            raise ValueError("이득 모델과 센서 보정 모델의 시간 간격 입력 설정이 다릅니다.")
    gyro_t, mag_t = timing.end, timing.mag
    gyro = np.asarray(data["gyro_raw_rad_s"], dtype=np.float64)
    mag = np.asarray(data["mag_raw_uT"], dtype=np.float64)
    field = np.asarray(data["B_I_uT"], dtype=np.float64)
    if mag_t.ndim != 1:
        raise ValueError("자력계 시각은 1차원 배열이어야 합니다.")
    if initial == "raw60" and mag_t.size < RAW60_SECONDS * timing.mag_rate_hz:
        raise ValueError("raw60 초기화에는 최소 60초의 자력계 시각이 필요합니다.")
    seconds = mag_t.size
    for rows, count in ((gyro, len(gyro_t)), (mag, seconds), (field, seconds)):
        if rows.shape != (count, 3) or not np.isfinite(rows).all():
            raise ValueError("각 센서 시각에 유한한 3축 표본 한 개가 필요합니다.")
    qhat = np.empty((seconds, 4), dtype=np.float64)
    if initial == "trusted60":
        initialization = (dict(saved_initial) if saved_initial is not None else
                          trusted_acquisition(data, sigmas, sensor, getattr(gain, "start_gate", None)))
        start_time_s = initialization["T"] * timing.mag_rate_hz
        if initialization["T"] not in STOP_TIMES or start_time_s > seconds:
            raise ValueError("믿을 초 60개 시작 시각이 창 범위를 벗어났습니다.")
        qhat[:start_time_s] = np.nan
        start_q = initialization["q_T"]
        source = "trusted60"
    elif initial == "raw60":
        start_time_s = RAW60_SECONDS * timing.mag_rate_hz
        if saved_initial is None:
            initialization = initialize_raw60(gyro, mag, field, sigmas, timing=timing)
        else:
            initialization = dict(saved_initial)
            prefix = np.asarray(initialization["q_prefix"])
            if prefix.shape != (start_time_s, 4) or not np.isfinite(prefix).all():
                raise ValueError("raw60 초기화에는 처음 60초의 유한한 추정 자세가 필요합니다.")
        qhat[:start_time_s] = initialization["q_prefix"]
        start_q = initialization["q60"]
        source = "raw60"
    elif start_record:
        start_time_s = 0
        initialization = start_record
        start_q = recorded_q0(data, initial)
        source = initialization["attitude_source"]
    else:
        start_time_s = 0
        initialization = {}
        start_q = DEFAULT_INITIAL_Q_WXYZ if q0 is None else q0
        source = "default" if q0 is None else "user"
    start_q = torch.as_tensor(start_q, dtype=gain.mag_scale_uT.dtype, device=gain.mag_scale_uT.device)
    if start_q.shape != (4,):
        raise ValueError("창의 시작 자세 q0는 [w, x, y, z] 네 성분이어야 합니다.")
    initial_state = gain.initial_state(start_q.unsqueeze(0))
    state = initial_state
    tracking_start = mag_t[start_time_s - 1] if start_time_s and not timing.legacy else start_time_s
    initialization.update(mode=initial, source=source, tracking_start_s=tracking_start,
                          q_wxyz=state.q[0].cpu().numpy().copy())
    raw_g, raw_m, fields = (
        torch.from_numpy(np.require(rows, requirements=["C", "W"])).unsqueeze(0)
        for rows in (gyro, mag, field)
    )
    gyro_used, mag_used = gyro.copy(), mag.copy()
    held = initialization.get("gyro_prefix_hold")
    if held is not None and not timing.extended:
        gyro_used[held[0]] = held[1]
    history = {}
    chunk_samples = chunk_s * timing.mag_rate_hz
    for start_s in range(start_time_s, seconds, chunk_samples):
        stop_s = min(start_s + chunk_samples, seconds)
        arrived, stop = timing.counts[[start_s, stop_s]]
        start = timing.gyro_slice_start(start_s, stop_s - start_s)
        pieces = None
        if not timing.legacy:
            packed = pack_pieces([timing], start_s, stop_s - start_s, [start],
                                 prefix_holds=[initialization.get("gyro_prefix_hold")])
            pieces = {key: torch.as_tensor(value, device=state.q.device) for key, value in packed.items()}
        outputs = labels = None
        if sensor is None:
            g, m, hg, hm = raw_g[:, start:stop], raw_m[:, start_s:stop_s], None, None
        else:
            hidden = gain.split.use_context and "hidden" in gain.split.feature_sources
            corrected = sensor_chunk(sensor, raw_g, raw_m, start_s, stop_s, return_hidden=hidden,
                                     details=gain.split.needs_details, timing=timing, gyro_start=start)
            if gain.split.needs_details:
                outputs = type(corrected)(*(v.to(state.q) if v is not None else None for v in corrected))
            g, hg, m, hm = corrected[:4]
            first_used = start if timing.extended and start_s == start_time_s == 0 else arrived
            gyro_used[first_used:stop] = g[0, first_used-start:].cpu().numpy()
            mag_used[start_s:stop_s] = m[0].cpu().numpy()
        if reason and allow_diagnostic:
            if "gyro_true_rad_s" not in data or "mag_true_B_uT" not in data:
                raise ValueError("진단용 특징 평가에는 창의 자이로와 자력계 참값이 필요합니다.")
            labels = {name: torch.as_tensor(np.array(data[key][lo:hi])).unsqueeze(0).to(state.q)
                      for name, key, lo, hi in (("gyro", "gyro_true_rad_s", start, stop),
                                                ("mag", "mag_true_B_uT", start_s, stop_s))}
        mag_dt_s = torch.as_tensor(mag_intervals(mag_t, start_s, stop_s), device=state.q.device).unsqueeze(0)
        rule_args = {}
        if rule_gate is not None:
            checked = tracker.checks(m, fields[:, start_s:stop_s], gyro_turn(g, pieces), mag_dt_s=mag_dt_s)
            rule_args["rule_weights"] = (~checked["closed"]).to(state.q)
        result = gain(state, g.to(state.q), m.to(state.q), fields[:, start_s:stop_s].to(state.q),
                      hg.to(state.q) if hg is not None else None, hm.to(state.q) if hm is not None else None,
                      mag_dt_s=mag_dt_s, trace=trace, outputs=outputs, labels=labels, pieces=pieces, **rule_args)
        if trace:
            state, tracked, records = result
            chunk = {key: torch.stack([row[key][0] for row in records]).cpu().numpy() for key in records[0]}
            j = np.arange(stop_s - start_s)
            last = timing.counts[start_s + 1:stop_s + 1] - 1
            dt = (np.full(j.size, LEGACY_DT) if timing.legacy else
                  np.array([timing.groups[k][-1].dt for k in range(start_s, stop_s)]))
            chunk.update(time=mag_t[start_s:stop_s], gyro_available_time=np.where(last >= 0, timing.arrival[last], np.nan),
                         preceding_segment_dt=dt, mag_index=j,
                         native_gyro_index=last - max(0, start - GYRO_HISTORY_SAMPLES))
            for key, values in chunk.items():
                history.setdefault(key, []).append(values)
        else:
            state, tracked = result
        qhat[start_s:stop_s] = tracked[0].cpu().numpy()
    return {
        "mag_t_s": mag_t.copy(), "qhat_wxyz": qhat, "final_state": state,
        "gyro_used_rad_s": gyro_used, "mag_used_uT": mag_used,
        "initial": initialization, "initial_state": initial_state,
        "trace": {key: np.concatenate(parts) for key, parts in history.items()},
    }


def run_split_window(data, sigmas, model, *, initial="direct", q0=None, sensor=None, chunk_s=30, trace=False,
                     rule_gate=None, initial_state=None):
    """기본은 0초 직접 시작이다. q0로 자세를 지정하거나 initial="raw60"을 선택한다."""
    kwargs = {"rule_gate": rule_gate} if rule_gate is not None else {}
    if initial_state is not None:
        kwargs["initial_state"] = initial_state
    return run_split(data, sigmas, model, sensor=sensor, chunk_s=chunk_s, trace=trace, initial=initial, q0=q0, **kwargs)
