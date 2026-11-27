"""자이로와 자력계를 이용한 raw60 초기화, MEKF 및 Split KalmanNet 자세 추정."""

from .acquisition import InsufficientGeometryError, align_vector, initialize_raw60, transport_magnetometer, wahba
from .mekf import (
    inject_correction, magnetometer_correction, mekf_propagate, mekf_update, phi_qd,
    predict_magnetometer, propagate_attitude, propagate_covariance, reset_jacobian, update_covariance,
)
from .tracking import run_mekf_from_initial, run_mekf_window, run_raw60_mekf

__all__ = [
    "align_vector", "transport_magnetometer", "wahba", "InsufficientGeometryError", "initialize_raw60",
    "phi_qd", "propagate_attitude", "propagate_covariance", "mekf_propagate",
    "predict_magnetometer", "magnetometer_correction", "inject_correction", "reset_jacobian",
    "update_covariance", "mekf_update", "run_mekf_from_initial", "run_mekf_window", "run_raw60_mekf",
    "corrected_arrays", "run_sensor_nn_mekf", "SplitKalmanNet", "build_gain", "load_gain",
    "split_initial_state", "split_update", "split_advance", "run_split", "run_split_window",
]


def __getattr__(name):
    if name in ("corrected_arrays", "run_sensor_nn_mekf"):
        from . import sensor_nn_mekf
        return getattr(sensor_nn_mekf, name)
    if name in ("build_gain", "load_gain"):
        from . import split_gain
        return getattr(split_gain, name)
    if name in ("SplitKalmanNet", "split_initial_state", "split_update", "split_advance", "run_split", "run_split_window"):
        from . import split_filter
        return getattr(split_filter, name)
    raise AttributeError(name)
