"""SensorStream._clean_chunk과 _add_white_noise의 순서로 동일한 잡음을 두 자기장 응답에 더한다."""

import numpy as np

from ..sensors.simulation import SensorStream


class FieldStream(SensorStream):
    """본체 자기장을 응답 앞에 넣고 원래 측정값도 같은 백색 잡음으로 복원한다."""

    def __init__(self, env, profile_name, *, state, **kwargs):
        super().__init__(env, profile_name, **kwargs)
        self.state = state
        self.profile_name = profile_name
        self.baseline_mag = None

    def _mag_response(self, fields, temperature, bias, platform, times):
        clean = super()._mag_response(fields, temperature, bias, platform, times)
        self.baseline_mag = clean.copy()
        delta = self.state.field_vector(self.profile_name, times)
        active = np.any(delta != 0, axis=1)
        if np.any(active):
            perturbed = platform.copy()
            perturbed[active] += delta[active]
            response = super()._mag_response(fields, temperature, bias, perturbed, times)
            clean[active] = response[active]
        return clean

    def _add_mag_noise(self, clean, rows):
        mag = clean["mag"][rows]
        noise = self.mag_rng.standard_normal(mag.shape) * self.sigma_m
        mag += noise
        self.baseline_mag[rows] += noise
