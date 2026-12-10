"""궤도 환경과 본체 참값으로 확장 센서 모델의 연속 측정값을 만든다."""

from collections.abc import Mapping
from numbers import Integral

import numpy as np

from .common import make_rng, on_grid, truth_arrays
from .measurements import sensor_rngs
from .processes import platform_field, slow_bias, sunlit, temperature_series
from .profiles import load_sensor_config, profile_sigmas, resolve_sensor_profile, validate_profiles
from .response import additive_bias, gyro_clean, mag_clean, require_no_torquer_current

if "." in __package__:
    from ..configs import stage3
    from ..configs.truth import SamplingRates
else:
    from configs import stage3
    from configs.truth import SamplingRates


class SensorStream:
    """한 프로파일의 온도, 느린 바이어스와 난수열을 임무 시작부터 이어 가는 센서 모델.

    config에는 load_sensor_config 또는 validate_profiles로 확인한 확장 센서 설정을 넘긴다.
    sample(truth)에 인접한 참값 구간을 시각순으로 한 번씩 넘긴다. GUARD처럼 저장하지
    않는 구간도 처리해야 다음 창이 같은 열 이력과 바이어스 궤적에서 시작한다.
    """

    def __init__(self, env, profile_name, *, config, seed, window_s, noise_scale, channels=("gyro", "mag"),
                 torquer_term=None, sampling=None):
        stage3.validate_sensor_settings()
        self.channels = tuple(channels)
        if not self.channels or set(self.channels) - {"gyro", "mag"}:
            raise ValueError("확장 센서 모델에서 생성할 채널을 확인하세요.")
        if window_s is not None:
            if isinstance(window_s, bool) or not isinstance(window_s, Integral) or window_s <= 0:
                raise ValueError("window_s는 양의 정수 초 또는 None이어야 합니다.")
            window_s = int(window_s)
        self.positions = np.asarray(env["r_I_m"])
        self.sun_vectors = np.asarray(env["sun_I_m"])
        if (self.positions.ndim != 2 or self.positions.shape[1] != 3 or not len(self.positions)
                or self.sun_vectors.shape != self.positions.shape):
            raise ValueError("r_I_m와 sun_I_m에는 같은 1 Hz 시각에서의 위치 (D+1, 3)가 필요합니다.")
        self.env_times = np.asarray(env["t_s"]) if "t_s" in env else None
        if self.env_times is not None and self.env_times.shape != (len(self.positions),):
            raise ValueError("환경 t_s에는 위치 한 행마다 표본 시각 하나가 필요합니다.")

        profile = config["profiles"][profile_name]
        self.si = (resolve_sensor_profile(profile, gyro_hz=sampling.gyro)
                   if sampling is not None and sampling.gyro != stage3.GYRO_HZ else resolve_sensor_profile(profile))
        if torquer_term == "none":
            # 계산용 계수에서만 C·I를 생략한다. 원본 프로파일과 저장할 스냅샷은 보존한다.
            self.si["mag"].pop("torquer_C_uT_per_mA", None)
        elif torquer_term is not None:
            raise ValueError("토커 전류가 없는 시뮬레이션은 토커 항 없음(none)만 지원합니다.")
        elif "mag" in self.channels:
            require_no_torquer_current(self.si["mag"])
        self.sampling = sampling
        self.profile, self.noise_scale = profile, noise_scale
        if sampling is not None:
            self.sigma_g, self.sigma_m = profile_sigmas(profile, noise_scale, gyro_hz=sampling.gyro)
        self.temperature = config["temperature"]
        self.reference_C = config["reference_C"]

        self.left = 0
        self.last_temp = self.last_bg = self.last_bm = None
        self.seed = seed
        self.rng_id = profile["rng_id"]
        self.gyro_bias_rng = make_rng(seed, self.rng_id, stage3.GYRO_BIAS_ID)
        self.mag_bias_rng = make_rng(seed, self.rng_id, stage3.MAG_BIAS_ID)
        self.window_s = self.window_end = window_s
        self.gyro_rng, self.mag_rng = sensor_rngs(seed, self.rng_id, None if window_s is None else 0)

    def _chunk_seconds(self, edges, times):
        """자이로 경계·자력계 시각과 환경이 같은 구간을 덮는지 확인한다."""
        right = round(float(edges[-1]))
        duration = right - self.left
        if self.sampling is None and duration > 0:
            gyro_hz, g_rem = divmod(len(edges) - 1, duration)
            mag_hz, m_rem = divmod(len(times), duration)
            if g_rem or m_rem:
                raise ValueError("참값 구간의 초당 표본 수가 정수여야 합니다.")
            self.sampling = SamplingRates.checked(gyro_hz, mag_hz)
            self.sigma_g, self.sigma_m = profile_sigmas(self.profile, self.noise_scale, gyro_hz=gyro_hz)
            self.si["sigma_gyro_rad_s"], _ = profile_sigmas(self.profile, gyro_hz=gyro_hz)
        if duration == 0 and len(edges) == 1 and not len(times) and edges[0] == self.left:
            return np.asarray([self.left])
        if duration <= 0 or self.sampling is None:
            raise ValueError("참값 표본 시각이 임무 시작부터 이어져야 합니다.")
        if right >= len(self.positions):
            raise ValueError("궤도·환경 이력에 요청한 참값 구간의 양 끝점이 필요합니다.")
        seconds = np.arange(self.left, right + 1, dtype=np.int64)
        gyro_hz, mag_hz = self.sampling
        gyro_grid = np.arange(self.left * gyro_hz, right * gyro_hz + 1, dtype=np.int64) / gyro_hz
        mag_grid = np.arange(self.left * mag_hz + 1, right * mag_hz + 1, dtype=np.int64) / mag_hz
        if not on_grid(edges, gyro_grid) or not on_grid(times, mag_grid):
            raise ValueError(f"참값 입력은 {self.left}초부터 자이로 {gyro_hz} Hz·자력계 {mag_hz} Hz 격자로 이어져야 합니다.")
        if self.env_times is not None and not on_grid(self.env_times[self.left:right + 1], seconds):
            raise ValueError("환경 t_s의 k번째 행은 임무 시작 후 k초에 해당해야 합니다.")
        return seconds

    def _clean_chunk(self, rates, fields, seconds, mag_times, include_gyro_bias, include_mag_bias):
        """일조·온도·바이어스로 백색 잡음 직전의 자이로·자력계 측정값을 만든다."""
        rows = slice(self.left, int(seconds[-1]) + 1)
        flags = sunlit(self.positions[rows], self.sun_vectors[rows])
        gyro_hz, mag_hz = self.sampling
        T_g, T_m = temperature_series(flags, self.temperature, previous=self.last_temp,
                                      gyro_hz=gyro_hz, mag_hz=mag_hz)
        self.last_temp = T_m[-1]
        clean = {}
        # 한 장치에서 선택한 채널만 생성한다. 각 채널의 난수열과 이전 바이어스는 독립이다.
        if "gyro" in self.channels:
            b_g = slow_bias(len(rates), 1 / gyro_hz, self.si["gyro_slow_bias_sd_rad_s"],
                            self.si["gyro_slow_bias_tau_s"], self.gyro_bias_rng, previous=self.last_bg)
            clean["gyro"] = gyro_clean(rates, T_g, b_g, self.si, reference_C=self.reference_C)
            if include_gyro_bias:
                clean["gyro_bias_true_rad_s"] = additive_bias(T_g, b_g, self.si["gyro"], self.reference_C)
            self.last_bg = b_g[-1].copy()
        if "mag" in self.channels:
            m_p = platform_field(mag_times, flags, self.si, start_s=self.left)
            b_m = slow_bias(len(fields), 1 / mag_hz, self.si["mag_slow_bias_sd_uT"],
                            self.si["mag_slow_bias_tau_s"], self.mag_bias_rng, previous=self.last_bm)
            clean["mag"] = self._mag_response(fields, T_m, b_m, m_p, mag_times)
            if include_mag_bias:
                clean["mag_bias_true_uT"] = additive_bias(T_m, b_m, self.si["mag"], self.reference_C)
            self.last_bm = b_m[-1].copy()
        return clean

    def _mag_response(self, fields, temperature, bias, platform, times):
        return mag_clean(fields, temperature, bias, platform, self.si, reference_C=self.reference_C)

    def _add_mag_noise(self, clean, rows):
        mag = clean["mag"][rows]
        mag += self.mag_rng.standard_normal(mag.shape) * self.sigma_m

    def _add_white_noise(self, clean, right):
        """백색 잡음 창의 경계마다 생성기를 바꾸고 clean 배열에 σ·z를 더한다."""
        cursor = self.left
        while cursor < right:
            if cursor == self.window_end:
                window_id = cursor // self.window_s
                self.gyro_rng, self.mag_rng = sensor_rngs(self.seed, self.rng_id, window_id)
                self.window_end += self.window_s
            stop = right if self.window_end is None else min(right, self.window_end)
            start_row, end_row = cursor - self.left, stop - self.left
            if "gyro" in clean:
                gyro_rows = clean["gyro"][self.sampling.gyro * start_row:self.sampling.gyro * end_row]
                gyro_rows += self.gyro_rng.standard_normal(gyro_rows.shape) * self.sigma_g
            if "mag" in clean:
                self._add_mag_noise(clean, slice(self.sampling.mag * start_row, self.sampling.mag * end_row))
            cursor = stop

    def sample(self, truth, *, include_gyro_bias=False, include_mag_bias=False):
        """한 구간 (left, right]의 측정값과 요청한 센서의 가산 바이어스 참값을 반환한다."""
        edges, rates, times, fields = truth_arrays(truth)
        seconds = self._chunk_seconds(edges, times)
        if times.size:
            right = int(seconds[-1])
            clean = self._clean_chunk(rates, fields, seconds, times, include_gyro_bias, include_mag_bias)
            self._add_white_noise(clean, right)
            self.left = right
        else:
            # 빈 구간은 온도와 바이어스, 어느 난수열도 진행시키지 않는다.
            clean = {kind: np.empty((0, 3), dtype=np.float64) for kind in self.channels}
        result = {}
        if "gyro" in clean:
            result.update(gyro_t_s=edges[1:].copy(), gyro_raw_rad_s=clean["gyro"])
            if include_gyro_bias:
                result["gyro_bias_true_rad_s"] = clean["gyro_bias_true_rad_s"] if times.size else np.empty((0, 3))
        if "mag" in clean:
            result.update(mag_t_s=times.copy(), mag_raw_uT=clean["mag"])
            if include_mag_bias:
                result["mag_bias_true_uT"] = clean["mag_bias_true_uT"] if times.size else np.empty((0, 3))
        return result


def iter_sensor_chunks(truth_chunks, env, profile_name, *, config=None, seed=stage3.SEED,
                       window_s=stage3.WINDOW_S, noise_scale=stage3.NOISE_SCALE):
    """임무 0초부터 이어지는 참값과 같은 임무의 궤도·환경을 받아 측정값을 차례로 반환한다.

    자이로는 각 구간의 평균 각속도를 끝 시각으로 표시하고, 자력계는 정수 초 순간의
    본체 자기장을 관측한다. time 배열의 단위는 초, 측정값의 단위는 rad/s와 µT다.
    config에는 센서 설정 사전 또는 JSONC 파일 경로를 지정한다. 실행 기본값은 configs에 있다.
    window_s=None이면 백색 잡음 난수열이 연속이고, 양의 정수이면 매 창을 독립적으로 초기화한다.
    """
    if config is None:
        config = load_sensor_config()
    elif isinstance(config, Mapping):
        config = validate_profiles(config)
    else:
        config = load_sensor_config(config)
    stream = SensorStream(env, profile_name, config=config, seed=seed,
                          window_s=window_s, noise_scale=noise_scale)
    for truth in truth_chunks:
        yield stream.sample(truth)
