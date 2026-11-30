"""Body-axis truth sampled on a common mission clock from the orbit, environment and attitude."""

from math import floor, isfinite
from numbers import Real

import numpy as np

from .environment import EnvironmentSampler
from .gyro import gyro_mean

if "." in __package__:
    from ..configs.truth import resolve_truth_config
else:
    from configs.truth import resolve_truth_config


def _whole_second(value):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not isfinite(value) or value < 0 or int(value) != value):
        raise ValueError("Truth chunk boundaries must be nonnegative whole mission seconds")
    return int(value)


def _check_interval(att, sampler, left, right):
    if right < left:
        raise ValueError("right must be greater than or equal to left")
    tolerance = 4 * np.spacing(np.maximum(1.0, [left, right]))
    for name, times in (("environment", sampler.times), ("attitude", getattr(att, "times", None))):
        if times is not None and (left < times[0] - tolerance[0] or right > times[-1] + tolerance[1]):
            raise ValueError(f"Requested truth interval lies outside the {name} time span")


def _previous_quaternion(value):
    if value is None:
        return None
    q = np.asarray(value, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all() or not np.any(q):
        raise ValueError("previous_q must be a finite, nonzero [w, x, y, z] quaternion")
    return q / np.max(np.abs(q))


def _sample_chunk(att, sampler, left, right, previous_q, settings):
    """궤도 환경의 자기장과 자세로 센서 모델에 입력할 본체 축 참값을 만든다."""
    gyro_hz, mag_hz = settings["gyro_rate_hz"], settings["mag_rate_hz"]
    first_edge = left * gyro_hz
    last_edge = right * gyro_hz
    if last_edge >= 2**53:
        raise ValueError("Gyro edge indices exceed the exact integer range of float64")
    edges = np.arange(first_edge, last_edge + 1, dtype=np.int64) / gyro_hz
    mag_ticks = np.arange(left * mag_hz + 1, right * mag_hz + 1, dtype=np.int64)
    mag_times = mag_ticks / mag_hz
    mag_edges = mag_ticks * (gyro_hz // mag_hz)
    field_I, position_I = sampler.sample(mag_times)
    field_B = np.empty_like(field_I)
    quaternions = np.empty((len(edges), 4), dtype=np.float64)

    # Reuse the rotation at each gyro edge for the coincident magnetometer
    # sample. Limit temporary Rotation objects independently of the chunk size.
    attitude_times = getattr(att, "times", None)
    batch_size = 32_768
    for start in range(0, len(edges), batch_size):
        stop = min(start + batch_size, len(edges))
        t = edges[start:stop]
        if attitude_times is not None and (t[0] < attitude_times[0] or t[-1] > attitude_times[-1]):
            t = np.clip(t, attitude_times[0], attitude_times[-1])  # nanosecond clock roundoff
        rotations = att(t)
        q = rotations.as_quat(scalar_first=True)
        if q.shape != (len(t), 4) or not np.isfinite(q).all():
            raise ValueError("att(t) must supply one finite rotation per gyro edge")
        signs = np.ones(len(q), dtype=np.int8)
        first_dot = q[0, 0] if previous_q is None else np.dot(q[0], previous_q)
        signs[0] = -1 if first_dot < 0 else 1
        signs[1:] = np.where(np.einsum("ij,ij->i", q[1:], q[:-1]) < 0, -1, 1)
        quaternions[start:stop] = q * np.cumprod(signs, dtype=np.int8)[:, None]
        previous_q = quaternions[stop - 1]

        lo, hi = np.searchsorted(mag_edges, [first_edge + start, first_edge + stop])
        if lo < hi:
            local_edges = mag_edges[lo:hi] - (first_edge + start)
            # R은 본체 → 관성 회전이다. 자력계가 보는 본체 축 성분은 B_B = Rᵀ B_I이다.
            body_to_I = rotations[local_edges].as_matrix()
            field_B[lo:hi] = np.einsum("nji,nj->ni", body_to_I, field_I[lo:hi])

    return {
        "t_gyro_edges_s": edges,
        "q_true_wxyz": quaternions,
        "omega_true_BI_B": gyro_mean(att, edges),  # 자세 모델의 본체 각속도를 각 자이로 구간에서 평균 [rad/s]
        "t_mag_s": mag_times,
        "mag_true_B_uT": field_B,
        "B_I_uT": field_I,
        "r_I_m": position_I,
        "mag_edge_indices_global": mag_edges,
    }


def truth_signals(att, env, left, right, previous_q=None, *, cfg=None):
    """Sample [left, right] in whole seconds. Magnetometer samples belong to (left, right]."""
    sampler = EnvironmentSampler(env)
    left, right = _whole_second(left), _whole_second(right)
    _check_interval(att, sampler, left, right)
    return _sample_chunk(att, sampler, left, right, _previous_quaternion(previous_q), resolve_truth_config(cfg))


def iter_truth_chunks(att, env, left=0, right=None, previous_q=None, *, cfg=None):
    """Yield bounded chunks, preserving quaternion signs and sharing the environment interpolants."""
    sampler = EnvironmentSampler(env)
    settings = resolve_truth_config(cfg)
    if right is None:
        end = sampler.times[-1]
        right = floor(end + 4 * np.spacing(max(1.0, abs(end))))
    left, right = _whole_second(left), _whole_second(right)
    _check_interval(att, sampler, left, right)
    previous_q = _previous_quaternion(previous_q)
    while True:
        stop = min(right, left + settings["chunk_duration_s"])
        chunk = _sample_chunk(att, sampler, left, stop, previous_q, settings)
        previous_q = chunk["q_true_wxyz"][-1].copy()
        yield chunk
        if stop == right:
            return
        del chunk
        left = stop
