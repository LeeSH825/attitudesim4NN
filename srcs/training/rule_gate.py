"""보정 자기장의 크기와 자이로 예측과의 차이로 관측을 열고 닫는다."""

import numpy as np
import torch

from .data import make_batch, observation_count, with_dt_input
from .gain import _sensor_outputs

if "." in __package__:
    from ..filters.gyro_rotation import gyro_turn
    from ..filters.mag_gate import tracking_fraction
    from ..filters.split_dynamics import body
else:
    from filters.gyro_rotation import gyro_turn
    from filters.mag_gate import tracking_fraction
    from filters.split_dynamics import body


HOLD, GROW, MAX_CLOSED, ALPHA = 10, 0.05, 180, 0.3
FIRST, QUANTILE, FIT_WINDOWS = 60, 0.999, 30


class RuleTracker:
    """여러 초씩 읽는 필터를 위해 창별 추적 벡터와 닫힘 시간을 이어 둔다."""

    def __init__(self, thresholds):
        self.thresholds = thresholds
        self.track = None
        self.since_flag = None
        self.run = None

    @torch.no_grad()
    def checks(self, mag, field, turn, *, mag_dt_s, first=0):
        mag, field, turn = [torch.as_tensor(v, dtype=torch.float64) for v in (mag, field, turn)]
        n, seconds = mag.shape[:2]
        mag_dt_s = torch.as_tensor(mag_dt_s, dtype=mag.dtype, device=mag.device)
        if mag_dt_s.shape != (n, seconds):
            raise ValueError("각 창의 자력계 표본마다 관측 간격이 하나씩 필요합니다.")
        d1 = (mag.norm(dim=-1) - field.norm(dim=-1)).abs()
        d3 = torch.zeros_like(d1)
        closed = torch.zeros_like(d1, dtype=torch.bool)
        resets = torch.zeros_like(closed)
        if self.track is None:
            self.track = mag[:, first].clone()
            self.since_flag = mag.new_full((n,), 10**6)
            self.run = mag.new_zeros(n)
            first += 1
        for t in range(first, seconds):
            pred = body(turn[:, t], self.track)
            residual = mag[:, t] - pred
            d3[:, t] = residual.norm(dim=-1)
            dt = mag_dt_s[:, t]
            follow = tracking_fraction(ALPHA, dt).unsqueeze(-1)
            if self.thresholds is None:
                self.track = pred + follow * residual
                continue
            t1, t3 = self.thresholds
            # 1초 경로의 원래 float32 임계값 연산 순서를 보존한다.
            limit = torch.where(dt == 1, t3 + GROW * self.run.to(torch.get_default_dtype()), t3 + GROW * self.run)
            flag = (d1[:, t] > t1) | (d3[:, t] > limit)
            self.since_flag = torch.where(flag, torch.zeros_like(self.since_flag), self.since_flag + dt)
            shut = self.since_flag <= HOLD
            release = shut & (self.run >= MAX_CLOSED)
            shut = shut & ~release
            self.since_flag = torch.where(release, torch.full_like(self.since_flag, 10**6), self.since_flag)
            self.run = torch.where(shut, self.run + dt, torch.zeros_like(self.run))
            closed[:, t] = shut
            resets[:, t] = release
            self.track = torch.where(shut.unsqueeze(-1), pred, pred + follow * residual)
            self.track = torch.where(release.unsqueeze(-1), mag[:, t], self.track)
        return {"d1": d1, "d3": d3, "closed": closed, "resets": resets}


def checks(mag, field, turn, thresholds=None, *, mag_dt_s, first=FIRST):
    """각 창의 시작 표본으로 추적을 초기화하고 다음 표본부터 규칙을 적용한다."""
    return RuleTracker(thresholds).checks(mag, field, turn, mag_dt_s=mag_dt_s, first=first)


@torch.no_grad()
def sensor_stream(gain, sensor, ds, ids, *, first=FIRST):
    """필터가 쓰는 보정 센서로 30초씩 자기장과 초별 회전을 구한다."""
    if getattr(getattr(sensor, "gyro", None), "gyro_dt_input", None) == "normalized":
        ds = with_dt_input(ds, "normalized")
    mag = torch.zeros(len(ids), observation_count(ds, ds.window_s), 3, dtype=torch.float64)
    field = torch.zeros_like(mag)
    turn = torch.zeros(len(ids), observation_count(ds, ds.window_s), 4, dtype=torch.float64)
    mag_dt = torch.zeros_like(mag[..., 0])
    mode = getattr(gain.split, "start_mode", "raw60") if first == FIRST else None
    for start in range(first, ds.window_s, 30):
        length = min(30, ds.window_s - start)
        inputs, _ = make_batch(ds, ids, start, length, include_qinit=False, start_mode=mode)
        outputs = _sensor_outputs(gain, sensor, inputs)
        window = slice(observation_count(ds, start), observation_count(ds, start + length))
        mag[:, window] = outputs.mag
        field[:, window] = inputs["BI"]
        turn[:, window] = gyro_turn(outputs.gyro, inputs.get("pieces"))
        mag_dt[:, window] = inputs["mag_dt_s"]
    return mag, field, turn, mag_dt


class TooFewCleanWindows(ValueError):
    """교란 없는 TRAIN 창만으로 임계값을 맞출 수 없다."""


def select_clean_windows(ds):
    """현재 프로파일의 TRAIN 창에서 모든 초의 교란 성분이 0인 창을 고른다."""
    clean = sorted(wid for wid in ds.ids("TRAIN") if not np.any(ds.mag_disturbance_mask(wid)))
    count = len(clean)
    if count < FIT_WINDOWS:
        raise TooFewCleanWindows(f"규칙 배율: 교란 없는 TRAIN 창이 {count}개로 {FIT_WINDOWS}개보다 적습니다.")
    stride = count // FIT_WINDOWS
    return count, stride, clean[::stride][:FIT_WINDOWS]


def fit_rule(gain, sensor, ds):
    """학습 데이터에서 임계값을 구하고 재현에 필요한 선택과 상수를 함께 돌려준다."""
    count, stride, ids = select_clean_windows(ds)
    if observation_count(ds, ds.window_s - FIRST) <= 1:
        raise ValueError("규칙 배율: 추적 시작 다음 표본이 없어 임계값을 구할 수 없습니다.")
    first = observation_count(ds, FIRST)
    mag, field, turn, mag_dt = sensor_stream(gain, sensor, ds, ids)
    record = checks(mag, field, turn, mag_dt_s=mag_dt, first=first)
    d1, d3 = (float(np.quantile(record[key][:, first + 1:].numpy(), QUANTILE)) for key in ("d1", "d3"))
    return dict(d1_uT=d1, d3_uT=d3, HOLD=HOLD, GROW=GROW, MAX_CLOSED=MAX_CLOSED,
                ALPHA=ALPHA, N=count, k=stride, window_ids=ids, quantile=QUANTILE, FIRST=FIRST)
