"""SensorStream._clean_chunk과 _add_white_noise의 순서로 동일한 잡음을 두 자기장 응답에 더한다."""

import numpy as np

from ..configs import stage3
from ..sensors.measurements import sensor_rngs
from ..sensors.processes import platform_field, slow_bias, sunlit, temperature_series
from ..sensors.response import additive_bias, gyro_clean, mag_clean
from ..sensors.simulation import SensorStream


class FieldStream(SensorStream):
    """본체 자기장을 응답 앞에 넣고 원래 측정값도 같은 백색 잡음으로 복원한다."""

    def __init__(self, env, profile_name, *, state, **kwargs):
        super().__init__(env, profile_name, **kwargs)
        self.state = state
        self.profile_name = profile_name
        self.baseline_mag = None

    def _clean_chunk(self, rates, fields, seconds, include_gyro_bias, include_mag_bias):
        """일조·온도·바이어스로 백색 잡음 직전의 자이로·자력계 측정값을 만든다."""
        rows = slice(self.left, int(seconds[-1]) + 1)
        flags = sunlit(self.positions[rows], self.sun_vectors[rows])
        T_g, T_m = temperature_series(flags, self.temperature, previous=self.last_temp)
        self.last_temp = T_m[-1]
        clean = {}
        # 한 장치에서 선택한 채널만 생성한다. 각 채널의 난수열과 이전 바이어스는 독립이다.
        if "gyro" in self.channels:
            b_g = slow_bias(len(rates), 1 / stage3.GYRO_HZ, self.si["gyro_slow_bias_sd_rad_s"],
                            self.si["gyro_slow_bias_tau_s"], self.gyro_bias_rng, previous=self.last_bg)
            clean["gyro"] = gyro_clean(rates, T_g, b_g, self.si, reference_C=self.reference_C)
            if include_gyro_bias:
                clean["gyro_bias_true_rad_s"] = additive_bias(T_g, b_g, self.si["gyro"], self.reference_C)
            self.last_bg = b_g[-1].copy()
        if "mag" in self.channels:
            m_p = platform_field(seconds[1:], flags, self.si, start_s=self.left)
            b_m = slow_bias(len(fields), 1 / stage3.MAG_HZ, self.si["mag_slow_bias_sd_uT"],
                            self.si["mag_slow_bias_tau_s"], self.mag_bias_rng, previous=self.last_bm)
            clean["mag"] = mag_clean(fields, T_m, b_m, m_p, self.si, reference_C=self.reference_C)
            # Keep the clean reference and change only rows with a nonzero body field.
            self.baseline_mag = clean["mag"].copy()
            delta = self.state.field_vector(self.profile_name, seconds[1:])
            active = np.any(delta != 0, axis=1)
            if np.any(active):
                perturbed_field = m_p.copy()
                perturbed_field[active] += delta[active]
                response = mag_clean(fields, T_m, b_m, perturbed_field, self.si, reference_C=self.reference_C)
                clean["mag"][active] = response[active]
            if include_mag_bias:
                clean["mag_bias_true_uT"] = additive_bias(T_m, b_m, self.si["mag"], self.reference_C)
            self.last_bm = b_m[-1].copy()
        return clean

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
                gyro_rows = clean["gyro"][stage3.GYRO_HZ * start_row:stage3.GYRO_HZ * end_row]
                gyro_rows += self.gyro_rng.standard_normal(gyro_rows.shape) * self.sigma_g
            if "mag" in clean:
                mag_rows = clean["mag"][start_row:end_row]
                noise = self.mag_rng.standard_normal(mag_rows.shape) * self.sigma_m
                mag_rows += noise
                self.baseline_mag[start_row:end_row] += noise
            cursor = stop
