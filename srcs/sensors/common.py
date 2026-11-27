"""센서 시뮬레이션과 데이터셋 작성에서 공유하는 난수 생성, 참값 배열과 시각 검사."""

import numpy as np


def make_rng(*entropy):
    """시드와 식별 번호로 재현 가능한 PCG64 난수 생성기를 만든다."""
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))


def truth_arrays(truth):
    """2c 참값의 자이로 경계[s]·구간 평균 각속도[rad/s], 자력계 시각[s]·자기장[µT]을 읽는다."""
    edges = np.asarray(truth["t_gyro_edges_s"], dtype=np.float64)
    rates = np.asarray(truth["omega_true_BI_B"], dtype=np.float64)
    times = np.asarray(truth["t_mag_s"], dtype=np.float64)
    fields = np.asarray(truth["mag_true_B_uT"], dtype=np.float64)
    if edges.ndim != 1 or not edges.size or rates.shape != (edges.size - 1, 3):
        raise ValueError("인접한 자이로 경계 두 개마다 본체 3축 각속도 한 행이 필요합니다.")
    if times.ndim != 1 or fields.shape != (times.size, 3):
        raise ValueError("자력계 시각마다 본체 3축 자기장 한 행이 필요합니다.")
    if not all(np.isfinite(a).all() for a in (edges, rates, times, fields)):
        raise ValueError("센서 참값의 시각, 각속도와 자기장은 모두 유한해야 합니다.")
    if np.any(edges[1:] <= edges[:-1]) or np.any(times[1:] <= times[:-1]):
        raise ValueError("각 센서의 표본 시각은 중복 없이 증가해야 합니다.")
    return edges, rates, times, fields


def on_grid(actual, expected):
    """두 시각 격자의 모양과 값을 비교한다. 나노초를 초로 환산할 때의 반올림을 허용한다."""
    return actual.shape == expected.shape and np.all(
        np.abs(actual - expected) <= 4 * np.spacing(np.maximum(1.0, expected))
    )
