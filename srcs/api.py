"""BEE-1012 시나리오, 궤도·환경·자세 참값과 센서 측정의 공개 함수."""

from numpy import ndarray

if __package__:
    from .datasets import read_receipt_seconds, split_windows, to_run_input, write_dataset, write_stage2_dataset
    from .scenario import scenario_config
    from .sensors import affine_output, iter_sensor_chunks, load_sensor_config, sensor_output, sensor_rngs
else:
    from datasets import read_receipt_seconds, split_windows, to_run_input, write_dataset, write_stage2_dataset
    from scenario import scenario_config
    from sensors import affine_output, iter_sensor_chunks, load_sensor_config, sensor_output, sensor_rngs

__all__ = [
    "propagate_environment", "scenario_config", "pointing_frames", "make_attitude",
    "gyro_mean", "truth_signals", "iter_truth_chunks", "iter_sensor_chunks", "load_sensor_config",
    "sensor_output", "affine_output", "sensor_rngs",
    "read_receipt_seconds", "split_windows", "write_dataset", "write_stage2_dataset", "to_run_input",
    "environment_from_states", "schedule_weight", "phase_ids",
]


def propagate_environment(cfg: dict, *, output_dir=None) -> dict[str, ndarray]:
    """Run the configured orbit and environment at 1 Hz, optionally saving the result."""
    if __package__:
        from .environment.propagation import propagate_environment as propagate
    else:
        from environment.propagation import propagate_environment as propagate
    return propagate(cfg, output_dir=output_dir)


def environment_from_states(cfg, r, v):
    """Evaluate the environment along externally supplied 1 Hz J2000 states [m, m/s]."""
    if __package__:
        from .environment.propagation import environment_from_states as sample
    else:
        from environment.propagation import environment_from_states as sample
    return sample(cfg, r, v)


def schedule_weight(t, schedule, *, target=None):
    """Return a pointing target's weight on a quintic transition schedule at mission time t."""
    if __package__:
        from .attitude.schedule import schedule_weight as weight
    else:
        from attitude.schedule import schedule_weight as weight
    return weight(t, schedule, target=target)


def phase_ids(t, schedule):
    """Return chronological hold (even) and slew (odd) phase numbers."""
    if __package__:
        from .attitude.schedule import phase_ids as phases
    else:
        from attitude.schedule import phase_ids as phases
    return phases(t, schedule)


def pointing_frames(r, v, sun, *, sun_axis_B=None, roll_axis_B=None):
    """Return Sun-pointing body-to-J2000 matrices from position, velocity and Sun position."""
    if __package__:
        from .attitude.pointing import pointing_frames as frames
    else:
        from attitude.pointing import pointing_frames as frames
    return frames(r, v, sun, sun_axis_B=sun_axis_B, roll_axis_B=roll_axis_B)


def make_attitude(env, cfg=None):
    """Return ideal or wheel-driven attitude. att(t) gives body-to-J2000 rotation, att(t, 1) body rate."""
    if __package__:
        from .attitude.guidance import make_attitude as build
    else:
        from attitude.guidance import make_attitude as build
    return build(env, cfg)


def gyro_mean(att, edges):
    """Return the mean body angular velocity [rad/s] in each consecutive time interval."""
    if __package__:
        from .truth.gyro import gyro_mean as mean_rate
    else:
        from truth.gyro import gyro_mean as mean_rate
    return mean_rate(att, edges)


def truth_signals(att, env, left, right, previous_q=None, *, cfg=None):
    """Return gyro-edge attitudes, interval-mean body rates and instantaneous magnetic truth."""
    if __package__:
        from .truth.signals import truth_signals as sample
    else:
        from truth.signals import truth_signals as sample
    return sample(att, env, left, right, previous_q, cfg=cfg)


def iter_truth_chunks(att, env, left=0, right=None, previous_q=None, *, cfg=None):
    """Yield successive truth dictionaries sharing one quaternion edge at each boundary."""
    if __package__:
        from .truth.signals import iter_truth_chunks as chunks
    else:
        from truth.signals import iter_truth_chunks as chunks
    return chunks(att, env, left, right, previous_q, cfg=cfg)
