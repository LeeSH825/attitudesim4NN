"""Body angular velocity expressed as intrinsic ZYX Euler angle derivatives."""

import numpy as np

from .attitude_preview import attitude_rpy_deg


def euler_rates_at_attitude(body_time_s, body_xyz_rad_s, attitude_time_s, q_wxyz):
    """At coincident sample endpoints return (time, [roll_dot, pitch_dot, yaw_dot]) in rad/s.

    The same linear map gives a body's additive bias contribution to those rates.
    q_wxyz is the body-to-inertial attitude on the clock of the matching source.
    The ZYX chart has no unique derivatives at gimbal lock; return NaN there.
    """
    times = np.asarray(body_time_s, dtype=np.float64)
    attitude_times = np.asarray(attitude_time_s, dtype=np.float64)
    body_rates = np.asarray(body_xyz_rad_s, dtype=np.float64)
    quats = np.asarray(q_wxyz, dtype=np.float64)
    for clock in (times, attitude_times):
        if clock.ndim != 1 or not np.isfinite(clock).all() or np.any(np.diff(clock) <= 0):
            raise ValueError("각속도와 자세 시각은 유한하고 시간순이어야 합니다.")
    if not len(times) and not body_rates.size:
        body_rates = body_rates.reshape(0, 3)
    if not len(attitude_times) and not quats.size:
        quats = quats.reshape(0, 4)
    if body_rates.shape != (len(times), 3) or quats.shape != (len(attitude_times), 4):
        raise ValueError("각 시각의 3축 각속도와 wxyz 자세 쿼터니언이 필요합니다.")
    if not len(times) or not len(attitude_times):
        return np.empty(0), np.empty((0, 3))

    # Accept floating-point roundoff on the same grid; never substitute an adjacent gyro sample.
    right = np.searchsorted(times, attitude_times).clip(max=len(times) - 1)
    left = (right - 1).clip(min=0)
    closest = np.where(abs(attitude_times - times[left]) < abs(attitude_times - times[right]), left, right)
    matches = abs(times[closest] - attitude_times) <= 4 * np.spacing(np.maximum(1., abs(attitude_times)))
    selected_times = attitude_times[matches]
    result = np.full((len(selected_times), 3), np.nan)
    if len(selected_times):
        roll, pitch, _ = np.deg2rad(attitude_rpy_deg(quats[matches])).T
        cos_pitch = np.cos(pitch)
        # Within 1e-7 rad of the singularity SciPy's ZYX convention fixes a free angle.
        valid = cos_pitch > 1e-7
        p, q, r = body_rates[closest[matches][valid]].T
        sin_roll, cos_roll = np.sin(roll[valid]), np.cos(roll[valid])
        yaw_rate = (sin_roll * q + cos_roll * r) / cos_pitch[valid]
        result[valid] = np.column_stack((p + np.sin(pitch[valid]) * yaw_rate,
                                         cos_roll * q - sin_roll * r, yaw_rate))
    return selected_times, result
