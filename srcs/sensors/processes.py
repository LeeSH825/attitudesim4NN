"""궤도에서 일조 여부를 구하고 센서 온도·느린 바이어스·위성 자체 자기장을 계산한다."""

import numpy as np

if "." in __package__:
    from ..configs import stage3
else:
    from configs import stage3


def sunlit(r_I_m, sun_I_m, *, earth_radius_m=None):
    """지구 중심 관성계의 위성·태양 위치 [m]로 원통형 지구 그림자를 판정한다.

    두 위치 배열의 행은 같은 시각, 열은 x, y, z다. 반환값은 시각별 일조 여부다.
    """
    position = np.asarray(r_I_m, dtype=np.float64)
    sun_position = np.asarray(sun_I_m, dtype=np.float64)
    if position.ndim != 2 or position.shape[1] != 3 or sun_position.shape != position.shape:
        raise ValueError("r_I_m과 sun_I_m은 모두 같은 (M, 3) 배열이어야 합니다.")
    if not np.all(np.isfinite(position)):
        raise ValueError("r_I_m에는 유한한 위성 위치가 필요합니다.")
    distance = np.linalg.norm(sun_position, axis=1, keepdims=True)
    if not np.all(np.isfinite(distance) & (distance > 0)):
        raise ValueError("sun_I_m은 모든 표본에서 유한한 태양 방향을 정해야 합니다.")
    direction = sun_position / distance
    # 태양 방향의 투영이 음수이면 지구 뒤쪽이다. 수직 거리까지 지구 반지름보다 작으면 그림자다.
    projection = np.sum(position * direction, axis=1)
    transverse = position - projection[:, None] * direction
    radius = stage3.EARTH_RADIUS_M if earth_radius_m is None else earth_radius_m
    in_shadow = (projection < 0) & (np.linalg.norm(transverse, axis=1) < radius)
    return ~in_shadow


def temperature_series(sunlit, temperature, *, previous=None, gyro_hz=None, mag_hz=1):
    """D+1개의 정수 초 일조 표본으로 D초 동안의 자이로·자력계 온도 [°C]를 구한다.

    정수 초 k의 일조 여부가 다음 1초의 목표 온도 T*를 정한다. 일조 중에는
    sunlit_C, 그림자에서는 eclipse_C를 쓴다. tau_s는 목표로 접근하는 열 시상수 [s]다.
    첫 구간은 초기 목표 온도에서 시작하고, 다음 구간은 직전 끝 온도 previous에서 잇는다.
    """
    flags = np.asarray(sunlit, dtype=bool)
    if flags.ndim != 1 or flags.size == 0:
        raise ValueError("sunlit에는 최소한 시작 시각의 일조 표본이 필요합니다.")
    tau = temperature["tau_s"]
    if tau <= 0:
        raise ValueError("열 시상수 tau_s는 양수여야 합니다.")
    targets = np.where(flags, float(temperature["sunlit_C"]), float(temperature["eclipse_C"]))
    intervals = flags.size - 1
    nodes = np.empty(intervals + 1, dtype=np.float64)
    nodes[0] = targets[0] if previous is None else previous
    decay = np.exp(-1.0 / tau)
    # 같은 목표를 유지한 지 u초 뒤의 온도는 T(k+u) = T* + (T(k) − T*) exp(−u/τ)다.
    # u=1로 계산한 정수 초의 끝 온도는 1 Hz 자력계의 측정 시각에 대응한다.
    for k, target in enumerate(targets[:-1]):
        nodes[k + 1] = target + (nodes[k] - target) * decay

    # 자이로는 각 표본 구간 중점의 온도를 쓴다. 10 Hz라면 매초 u는 0.05, 0.15, …, 0.95다.
    rate = stage3.GYRO_HZ if gyro_hz is None else gyro_hz
    midpoint_offsets = (np.arange(rate, dtype=np.float64) + 0.5) / rate
    midpoint_decay = np.exp(-midpoint_offsets / tau)
    interval_targets = targets[:-1, None]
    gyro = (nodes[:-1, None] - interval_targets) * midpoint_decay
    gyro += interval_targets
    if mag_hz == 1:
        return gyro.ravel(), nodes[1:]
    offsets = np.arange(1, mag_hz + 1) / mag_hz
    mag = interval_targets + (nodes[:-1, None] - interval_targets) * np.exp(-offsets / tau)
    mag[:, -1] = nodes[1:]
    return gyro.ravel(), mag.ravel()


def slow_bias(n, dt_s, sd, tau_s, rng, previous=None):
    """축마다 1차 Gauss–Markov 과정으로 (n, 3) 크기의 느린 바이어스를 만든다.

    sd는 정상상태의 축별 표준편차 [자이로 rad/s, 자력계 µT], dt_s는 표본 간격,
    tau_s는 바이어스의 상관 시간 [s]이다. tau_s가 길수록 이전 바이어스가 오래 남는다.
    """
    sd = np.asarray(sd, dtype=np.float64)
    if sd.shape != (3,):
        raise ValueError("sd에는 세 축의 표준편차가 필요합니다.")
    if dt_s <= 0 or tau_s <= 0:
        raise ValueError("표본 간격 dt_s와 상관 시간 tau_s는 양수여야 합니다.")
    if n == 0:
        return np.empty((0, 3), dtype=np.float64)
    from scipy.signal import lfilter

    # b[k] = φ b[k−1] + q z[k]. 축마다 z[k]의 분산이 1이므로 q² = sd²(1−φ²)로 둔다.
    phi = np.exp(-dt_s / tau_s)
    innovation_sd = sd * np.sqrt(1.0 - phi * phi)
    # 첫 표본 직전의 상태도 정상분포 N(0, sd²)에서 뽑는다. 다음 청크는 직전 마지막 b를 받는다.
    last = sd * rng.standard_normal(3) if previous is None else np.asarray(previous, dtype=np.float64)
    if last.shape != (3,):
        raise ValueError("previous에는 직전 표본의 세 축 바이어스가 필요합니다.")

    increments = rng.standard_normal((n, 3))
    increments *= innovation_sd
    # lfilter가 첫 출력에 더할 지연값은 φ·last다. axis=0이어서 세 축은 각각 시간순으로 계산된다.
    bias, _ = lfilter([1.0], [1.0, -phi], increments, axis=0, zi=(phi * last)[None, :])
    return bias


def platform_field(t_s, sunlit, si, *, start_s=0):
    """자력계의 측정 시각마다 태양전지·히터 전류가 만드는 본체 좌표계 자기장 [µT]을 구한다.

    m_p(t) = S(t)·platform_sunlit_uT + H(t)·platform_heater_uT.
    S와 H는 각각 일조 여부와 히터 켜짐 여부(0 또는 1)다. 두 설정값은 본체 xyz 벡터다.
    sunlit[0]은 임무 시각 start_s에 해당하며, 반환 배열의 각 행은 t_s의 한 시각에 대응한다.
    """
    t = np.asarray(t_s, dtype=np.float64)
    if t.ndim != 1 or np.any(~np.isfinite(t)):
        raise ValueError("자력계 시각은 유한한 1차원 배열이어야 합니다.")
    if not np.isfinite(start_s) or start_s != np.floor(start_s):
        raise ValueError("start_s는 정수 초여야 합니다.")
    indices = np.floor(t - start_s).astype(np.int64)
    flags = np.asarray(sunlit, dtype=bool)
    if flags.ndim != 1 or np.any(indices < 0) or np.any(indices >= flags.size):
        raise ValueError("일조 이력에 요청한 모든 시각의 표본이 필요합니다.")
    period = si["heater_period_s"]
    if period <= 0:
        raise ValueError("히터 주기 heater_period_s는 양수여야 합니다.")
    # 매 주기에서 heater_phase_s를 시작점으로 heater_duty × heater_period_s 동안 히터를 켠다.
    cycle_position = (t - si["heater_phase_s"]) % period
    heater_on = cycle_position < si["heater_duty"] * period
    return (flags[indices, None] * np.asarray(si["platform_sunlit_uT"], dtype=np.float64)
            + heater_on[:, None] * np.asarray(si["platform_heater_uT"], dtype=np.float64))
