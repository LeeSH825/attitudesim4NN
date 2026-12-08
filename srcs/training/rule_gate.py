"""보정 자기장의 크기와 자이로 예측과의 차이로 관측을 열고 닫는다."""

import numpy as np
import torch

from .data import make_batch
from .gain import _sensor_outputs

if "." in __package__:
    from ..filters.mag_gate import combine_increments
    from ..filters.split_dynamics import body, qexp
else:
    from filters.mag_gate import combine_increments
    from filters.split_dynamics import body, qexp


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
    def checks(self, mag, field, turn, *, first=0):
        mag, field, turn = [torch.as_tensor(v, dtype=torch.float64) for v in (mag, field, turn)]
        n, seconds = mag.shape[:2]
        d1 = (mag.norm(dim=-1) - field.norm(dim=-1)).abs()
        d3 = torch.zeros_like(d1)
        closed = torch.zeros_like(d1, dtype=torch.bool)
        resets = torch.zeros_like(closed)
        if self.track is None:
            self.track = mag[:, first].clone()
            self.since_flag = torch.full((n,), 10**6)
            self.run = torch.zeros(n)
            first += 1
        for t in range(first, seconds):
            pred = body(turn[:, t], self.track)
            residual = mag[:, t] - pred
            d3[:, t] = residual.norm(dim=-1)
            if self.thresholds is None:
                self.track = pred + ALPHA * residual
                continue
            t1, t3 = self.thresholds
            flag = (d1[:, t] > t1) | (d3[:, t] > t3 + GROW * self.run)
            self.since_flag = torch.where(flag, torch.zeros_like(self.since_flag), self.since_flag + 1)
            shut = self.since_flag <= HOLD
            release = shut & (self.run >= MAX_CLOSED)
            shut = shut & ~release
            self.since_flag = torch.where(release, torch.full_like(self.since_flag, 10**6), self.since_flag)
            self.run = torch.where(shut, self.run + 1, torch.zeros_like(self.run))
            closed[:, t] = shut
            resets[:, t] = release
            self.track = torch.where(shut.unsqueeze(-1), pred, pred + ALPHA * residual)
            self.track = torch.where(release.unsqueeze(-1), mag[:, t], self.track)
        return {"d1": d1, "d3": d3, "closed": closed, "resets": resets}


def checks(mag, field, turn, thresholds=None, *, first=FIRST):
    """각 창의 시작 표본으로 추적을 초기화하고 다음 표본부터 규칙을 적용한다."""
    return RuleTracker(thresholds).checks(mag, field, turn, first=first)


def gyro_turn(gyro):
    """한 초의 보정 자이로 10표본을 시간 순서로 합성한다."""
    n, samples, _ = gyro.shape
    increments = qexp(gyro * 0.1).reshape(n, samples // 10, 10, 4)
    return combine_increments(increments)


@torch.no_grad()
def sensor_stream(gain, sensor, ds, ids, *, first=FIRST):
    """필터가 쓰는 보정 센서로 30초씩 자기장과 초별 회전을 구한다."""
    mag = torch.zeros(len(ids), ds.window_s, 3, dtype=torch.float64)
    field = torch.zeros_like(mag)
    turn = torch.zeros(len(ids), ds.window_s, 4, dtype=torch.float64)
    for start in range(first, ds.window_s, 30):
        length = min(30, ds.window_s - start)
        inputs, _ = make_batch(ds, ids, start, length, include_qinit=False)
        outputs = _sensor_outputs(gain, sensor, inputs)
        window = slice(start, start + length)
        mag[:, window] = outputs.mag
        field[:, window] = inputs["BI"]
        turn[:, window] = gyro_turn(outputs.gyro)
    return mag, field, turn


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
    if ds.window_s <= FIRST + 1:
        raise ValueError("규칙 배율: 추적 시작 다음 표본이 없어 임계값을 구할 수 없습니다.")
    record = checks(*sensor_stream(gain, sensor, ds, ids))
    d1, d3 = (float(np.quantile(record[key][:, FIRST + 1:].numpy(), QUANTILE)) for key in ("d1", "d3"))
    return dict(d1_uT=d1, d3_uT=d3, HOLD=HOLD, GROW=GROW, MAX_CLOSED=MAX_CLOSED,
                ALPHA=ALPHA, N=count, k=stride, window_ids=ids, quantile=QUANTILE, FIRST=FIRST)
