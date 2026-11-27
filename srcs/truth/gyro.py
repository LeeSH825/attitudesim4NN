"""Body-frame gyroscope truth averaged over each sampling interval."""

import numpy as np


_NODE = np.sqrt(3.0 / 5.0)
_NODES = np.array([-_NODE, 0.0, _NODE])
_MEAN_WEIGHTS = np.array([5.0 / 18.0, 4.0 / 9.0, 5.0 / 18.0])
_BATCH_INTERVALS = 16_384


def _three_point_mean(att, left, right):
    midpoint = left * 0.5 + right * 0.5
    half_width = right * 0.5 - left * 0.5
    nodes = midpoint[:, None] + half_width[:, None] * _NODES
    rates = np.asarray(att(nodes.ravel(), 1), dtype=np.float64)
    if rates.shape != (nodes.size, 3) or not np.isfinite(rates).all():
        raise ValueError("att(t, 1) must return a finite three-component body rate for each time")
    return np.einsum("ijk,j->ik", rates.reshape(-1, 3, 3), _MEAN_WEIGHTS)


def _batch_mean(att, edges, breaks):
    if breaks is None:
        return _three_point_mean(att, edges[:-1], edges[1:])

    # Nanosecond control ticks and integer gyro ticks can represent the same
    # instant a few ULPs apart. Count only physically interior boundaries.
    tolerance = 4 * np.abs(np.spacing(edges))
    first = np.searchsorted(breaks, edges[:-1] + tolerance[:-1], side="right")
    stop = np.searchsorted(breaks, edges[1:] - tolerance[1:], side="left")
    counts = np.maximum(stop - first, 0)
    if not counts.any():
        return _three_point_mean(att, edges[:-1], edges[1:])

    means = np.zeros((len(counts), 3))
    # Bin i owns segments offsets[i] .. offsets[i+1]-1. Limit the number
    # of evaluation points even if one gyro bin contains many control ticks.
    offsets = np.r_[0, np.cumsum(counts + 1)]
    for start in range(0, offsets[-1], _BATCH_INTERVALS):
        segment = np.arange(start, min(start + _BATCH_INTERVALS, offsets[-1]))
        bins = np.searchsorted(offsets[1:], segment, side="right")
        local = segment - offsets[bins]
        left, right = edges[bins], edges[bins + 1]
        interior_left = local > 0
        interior_right = local < counts[bins]
        left[interior_left] = breaks[(first[bins] + local - 1)[interior_left]]
        right[interior_right] = breaks[(first[bins] + local)[interior_right]]
        sample = _three_point_mean(att, left, right)
        split = counts[bins] > 0
        means[bins[~split]] = sample[~split]
        parents = bins[split]
        fraction = (right[split] - left[split]) / (edges[parents + 1] - edges[parents])
        np.add.at(means, parents, sample[split] * fraction[:, None])
    return means


def gyro_mean(att, edges):
    """Return (N-1, 3) mean body rates [rad/s] for N interval edges [s].

    Use three Gauss–Legendre nodes per interval. For attitudes that publish
    sorted rate_breaks_s (wheel control ticks), integrate each smooth piece
    and weight its mean by the fraction of the gyro interval it spans.
    Edges may be nonuniform. A single edge gives an empty array of means.
    """
    edges = np.asarray(edges, dtype=np.float64)
    if edges.ndim != 1 or not edges.size or not np.isfinite(edges).all():
        raise ValueError("edges must be a nonempty, finite 1-D array of times in seconds")
    attitude_times = getattr(att, "times", None)
    if attitude_times is not None:
        start_time, end_time = attitude_times[0], attitude_times[-1]
        if edges[0] < start_time or edges[-1] > end_time:
            tolerance = 4 * np.abs(np.spacing([start_time, end_time]))
            if edges[0] < start_time - tolerance[0] or edges[-1] > end_time + tolerance[1]:
                raise ValueError("Gyroscope interval edges must lie within the attitude time span")
            edges = np.clip(edges, start_time, end_time)
    if np.any(edges[1:] <= edges[:-1]):
        raise ValueError("Gyroscope interval edges must increase strictly")

    breaks = getattr(att, "rate_breaks_s", None)
    if breaks is not None:
        breaks = np.asarray(breaks, dtype=np.float64)
        if breaks.ndim != 1:
            raise ValueError("rate_breaks_s must be a 1-D array of increasing times")
    means = np.empty((len(edges) - 1, 3), dtype=np.float64)
    for start in range(0, len(means), _BATCH_INTERVALS):
        stop = min(start + _BATCH_INTERVALS, len(means))
        means[start:stop] = _batch_mean(att, edges[start:stop + 1], breaks)
    return means
