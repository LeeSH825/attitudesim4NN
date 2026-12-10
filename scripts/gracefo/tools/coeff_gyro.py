"""Four-gyro rate reconstruction and TRAIN-window statistics."""

import numpy as np

from coeff_common import allan_sums, require_train


US = 1_000_000


def compose_rates(axis_rates_rad_s, H, R):
    """Return body-frame row vectors using all four gyro sensing axes."""
    H, R = np.asarray(H, dtype=float), np.asarray(R, dtype=float)
    if H.shape != (4, 3) or R.shape != (3, 3):
        raise ValueError("Expected 4 by 3 H and 3 by 3 R")
    geometry = H @ R.T
    if not np.isfinite(geometry).all() or np.linalg.matrix_rank(geometry) != 3:
        raise ValueError("Invalid four-gyro geometry")
    return np.asarray(axis_rates_rad_s) @ np.linalg.pinv(geometry).T


def _channel_angles(imu, channel, lo, hi, limits):
    mask = np.asarray(imu["gyro"]) == channel
    times = np.asarray(imu["t"])[mask]
    if not np.issubdtype(times.dtype, np.integer) or np.any(np.diff(times) <= 0):
        raise ValueError(f"Gyro {channel} requires strictly increasing integer microseconds")
    # Keep the native sample on each side for endpoint interpolation.
    rows = slice(max(0, times.searchsorted(lo, side="right") - 1),
                 times.searchsorted(hi, side="left") + 1)
    times = times[rows]
    angles = np.asarray(imu["angle"], dtype=float)[mask][rows]
    flags = np.asarray(imu["flag"])[mask][rows]
    if len(times) < 2 or not np.isfinite(angles).all():
        raise ValueError(f"Insufficient finite angles for gyro {channel}")
    increments = np.diff(angles)
    jumps = np.abs(increments) > limits["wrap_candidate_deg"]
    width = limits["wrap_width_deg"].get(str(channel))
    duration_us = np.diff(times)
    usable = duration_us <= round(limits["max_gyro_gap_s"] * US)
    if width is None:
        usable &= ~jumps
    else:
        increments[jumps] -= np.sign(increments[jumps]) * width
    if limits["gyro_time_flag_bad"]:
        usable &= ((flags[1:] | flags[:-1]) & 0b11000000) == 0
    usable &= np.abs(increments) * US <= limits["max_gyro_rate_deg_s"] * duration_us
    # Remove the arbitrary encoder origin before interpolation.
    continuous = np.r_[0.0, np.cumsum(increments)]
    return times, continuous, usable


def _reconstruct(imu, t0_gps, t1_gps, H, R, limits):
    lo, hi = round(t0_gps * US), round(t1_gps * US)
    channels = [_channel_angles(imu, k, lo, hi, limits) for k in range(1, 5)]
    grid = channels[-1][0]
    grid = grid[(grid >= lo) & (grid <= hi)]
    if len(grid) < 2:
        raise ValueError("No complete gyro-4 intervals inside this window")
    start, end = grid[:-1], grid[1:]
    dt = (end - start) / US
    rates = np.empty((len(dt), 4))
    valid = np.ones(len(dt), dtype=bool)
    for axis, (times, angle, usable) in enumerate(channels):
        left = times.searchsorted(start, side="right") - 1
        right = times.searchsorted(end, side="left")
        valid &= (left >= 0) & (right < len(times))
        defects = np.r_[0, np.cumsum(~usable)]
        valid &= defects[right.clip(0, len(times) - 1)] == defects[left.clip(0, len(times) - 1)]
        interpolated = np.interp(grid - lo, times - lo, angle)
        rates[:, axis] = np.deg2rad(np.diff(interpolated) / dt)
    if not valid.any():
        raise ValueError("No intervals supported by all four gyros")
    return start[valid], end[valid], compose_rates(rates[valid], H, R), int((~valid).sum())


def reconstruct_rates(imu, t0_gps, t1_gps, H, R, survey_limits):
    """Return interval endpoints in integer GPS microseconds and rates in rad/s."""
    return _reconstruct(imu, t0_gps, t1_gps, H, R, survey_limits)[:3]


def _factors(cadence_s, max_tau_s):
    if not 0 < cadence_s <= max_tau_s or not np.isfinite(max_tau_s):
        raise ValueError("Invalid gyro Allan times")
    return 2 ** np.arange(int(np.floor(np.log2(max_tau_s / cadence_s))) + 1)


def _integrated_bins(start, end, values, bin_us):
    """Time means over fully covered GPS bins for one uninterrupted run."""
    first = ((int(start[0]) + bin_us - 1) // bin_us) * bin_us
    last = (int(end[-1]) // bin_us) * bin_us
    if last <= first:
        return np.empty((0, 3))
    edges = np.arange(first, last + 1, bin_us, dtype=np.int64)
    # At an exact interval end the left interval gives its full integral.
    indices = end.searchsorted(edges, side="left")
    weighted = values * ((end - start) / bin_us)[:, None]
    prefix = np.vstack((np.zeros(3), np.cumsum(weighted, axis=0)))
    integral = prefix[indices] + values[indices] * ((edges - start[indices]) / bin_us)[:, None]
    return np.diff(integral, axis=0)


def _window_allan(start, end, diff, factors, bin_us):
    # Only pool squared differences within a contiguous run.
    totals = {name: np.zeros((len(fs), 3)) for name, fs in factors.items()}
    counts = {name: np.zeros(len(fs), dtype=np.int64) for name, fs in factors.items()}
    boundaries = np.r_[0, np.flatnonzero(start[1:] != end[:-1]) + 1, len(end)]
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        run = slice(lo, hi)
        binned = _integrated_bins(start[run], end[run], diff[run], bin_us)
        for name, data in (("native", diff[run]), ("weighted", binned)):
            if len(data) < 2:
                continue
            ss, n = allan_sums(data, factors[name])
            totals[name] += ss
            counts[name] += n
    curves = {}
    for name, ss in totals.items():
        norm = 2 * counts[name][:, None]
        curves[name] = np.sqrt(np.divide(ss, norm, out=np.full_like(ss, np.nan), where=norm > 0))
    return curves, counts


def _center(values):
    # Using a local origin preserves small differences around a steady rate.
    relative = values - values[0]
    mean = np.mean(relative, axis=0)
    return values[0] + mean, relative - mean


def _standardized_design(x_centered):
    std = np.sqrt(np.mean(np.square(x_centered), axis=0))
    scaled = np.divide(x_centered, std, out=np.zeros_like(x_centered), where=std > 0)
    design = np.column_stack((np.ones(len(scaled)), scaled))
    singular = np.linalg.svd(design, compute_uv=False)
    threshold = singular[0] * max(design.shape) * np.finfo(float).eps
    rank = int((singular > threshold).sum())
    return {"rank": rank, "condition_number": (float(singular[0] / singular[-1])
            if len(singular) == 4 and singular[-1] > 0 else None),
            "omega_std_deg_s": std.tolist()}


def _common_scale(blocks, n):
    # Each window contributes the R factor of its joint, demeaned [X, d].
    # Left orthogonal transformations preserve all residual sums of squares.
    joint = np.vstack(blocks)
    x, d = joint[:, :3], joint[:, 3:]
    u, singular, vt = np.linalg.svd(x, full_matrices=False)
    keep = singular > singular[0] * max(n, 3) * np.finfo(float).eps
    rank = int(keep.sum())
    inverse = vt[keep].T / singular[keep]
    coef = inverse @ (u[:, keep].T @ d)
    dof = n - len(blocks) - rank
    stderr = np.full((3, 3), np.nan)
    if rank and dof > 0:
        variance = np.sum((d - x @ coef) ** 2, axis=0) / dof
        # Thin decompositions of very short windows may omit null directions.
        # A coordinate is estimable when its projection onto row(X) is itself.
        projection = vt[keep].T @ vt[keep]
        estimable = np.linalg.norm(np.eye(3) - projection, axis=0) <= np.sqrt(np.finfo(float).eps)
        errors = np.sqrt(variance[:, None] * np.sum(inverse ** 2, axis=1)[None, :])
        stderr[:, estimable] = errors[:, estimable]
    return {
        "model": "d = window bias + K @ omega_ref, both rates in deg/s",
        "K": coef.T.tolist(), "formal_se_K": [_list_finite(row) for row in stderr],
        "degrees_of_freedom": dof, "within_window_design_rank": rank,
        "singular_values_deg_s": singular.tolist(),
        "full_rank": rank == 3,
        "interpretation": "OLS uses a minimum-norm solution if rank deficient. "
                          "Formal errors assume uncorrelated equal-variance intervals. "
                          "An unidentifiable coefficient has a null standard error.",
    }


def _list_finite(values):
    """Convert an axis vector to JSON numbers or null."""
    return [float(x) if np.isfinite(x) else None for x in values]


def _median_curves(curves):
    data = np.stack(curves)
    result = np.full(data.shape[1:], np.nan)
    for i in range(len(result)):
        supported = np.isfinite(data[:, i, :]).all(axis=1)
        if supported.any():
            result[i] = np.median(data[supported, i, :], axis=0)
    return result


def _bias_instability(curve, tau, factor):
    summaries = []
    for axis in curve.T:
        if not np.any(np.isfinite(axis)):
            summaries.append({"min_deg_s": None, "tau_s": None, "min_over_factor_deg_s": None})
            continue
        i = int(np.nanargmin(axis))
        summaries.append({"min_deg_s": float(axis[i]), "tau_s": float(tau[i]),
                          "min_over_factor_deg_s": float(axis[i] / factor)})
    return summaries


def _density(values):
    return {"deg_s_per_sqrt_Hz": _list_finite(values), "deg_per_sqrt_h": _list_finite(values * 60)}


class GyroAnalysis:
    """Accumulate one satellite in window-sized chunks, retaining d for exact quantiles."""

    def __init__(self, sat, kit, survey_limits, cfg):
        self.H = kit[sat]["H"]
        self.R = kit[sat]["R"]
        self.limits = survey_limits
        self.cfg = cfg
        self.bin_us = round(cfg["gyro_one_second_s"] * US)
        self.cadences = {"native": cfg["gyro_sample_s"], "weighted": self.bin_us / US}
        self.factors = {name: _factors(dt, cfg["allan_max_s"]) for name, dt in self.cadences.items()}
        self.curves = {name: [] for name in self.cadences}
        self.residual_axes = [[], [], []]
        self.records = []
        self.blocks = []
        self.total_duration_us = 0

    def add(self, window, gps_date, imu, attitude):
        require_train(window)
        t0, t1 = window["t0_gps"], window["t1_gps"]
        start, end, obs, rejected = _reconstruct(imu, t0, t1, self.H, self.R, self.limits)
        duration_us = end - start
        dt = duration_us / US
        rs = attitude.rotation_us(start)
        re = attitude.rotation_us(end)
        ref = (rs.inv() * re).as_rotvec() / dt[:, None]
        diff = np.rad2deg(obs - ref)
        ref = np.rad2deg(ref)
        if not np.isfinite(diff).all():
            raise ValueError("Nonfinite gyro difference")
        self.total_duration_us += int(duration_us.sum())
        refmean, x = _center(ref)
        bias, y = _center(diff)
        self.blocks.append(np.linalg.qr(np.column_stack((x, y)), mode="r"))
        for axis, col in zip(self.residual_axes, diff.T):
            axis.append(col.copy())
        curves, counts = _window_allan(start, end, diff, self.factors, self.bin_us)
        for name, curve in curves.items():
            self.curves[name].append(curve)
        self.records.append({
            "window_id": window["window_id"], "t0_gps": t0, "t1_gps": t1, "gps_date": str(gps_date),
            "interval_count": len(start), "unsupported_four_gyro_intervals": rejected,
            "mean_deg_s": bias.tolist(), "std_deg_s": np.sqrt(np.mean(y * y, axis=0)).tolist(),
            "omega_ref_mean_deg_s": refmean.tolist(),
            "standardized_design": _standardized_design(x),
            "allan_deg_s": {k: [_list_finite(v) for v in c] for k, c in curves.items()},
            "allan_pair_counts": {k: c.tolist() for k, c in counts.items()},
        })

    def finish(self):
        if not self.records:
            raise ValueError("No TRAIN gyro windows")
        cfg = self.cfg
        n = np.array([r["interval_count"] for r in self.records], dtype=np.int64)
        biases = np.array([r["mean_deg_s"] for r in self.records])
        stds = np.array([r["std_deg_s"] for r in self.records])
        refs = np.array([r["omega_ref_mean_deg_s"] for r in self.records])
        ref_stds = np.array([r["standardized_design"]["omega_std_deg_s"] for r in self.records])
        bias = np.average(biases, axis=0, weights=n)
        ref_mean = np.average(refs, axis=0, weights=n)
        std = np.sqrt(np.average(stds ** 2 + (biases - bias) ** 2, axis=0, weights=n))
        ref_std = np.sqrt(np.average(ref_stds ** 2 + (refs - ref_mean) ** 2, axis=0, weights=n))
        signed_q, abs_q = [], []
        for chunks in self.residual_axes:
            values = np.concatenate(chunks)
            signed_q.append(np.quantile(values, cfg["gyro_signed_quantiles"], overwrite_input=True))
            np.abs(values, out=values)
            abs_q.append(float(np.quantile(values, cfg["gyro_abs_quantile"], overwrite_input=True)))
            del values
        dates = np.array([r["gps_date"] for r in self.records])
        day_means = {}
        for date in np.unique(dates):
            take = dates == date
            day_means[str(date)] = np.average(biases[take], axis=0, weights=n[take]).tolist()
        mean_dt = self.total_duration_us / US / n.sum()
        density = {"native_sample_std_times_sqrt_mean_dt": _density(std * np.sqrt(mean_dt))}
        minima, allan, csv = {}, {}, []
        for name, curves in self.curves.items():
            tau = self.cadences[name] * self.factors[name]
            med = _median_curves(curves)
            allan[name] = {"tau_s": tau.tolist(), "median_deg_s": [_list_finite(row) for row in med]}
            for t, row in zip(tau, med):
                x, y, z = _list_finite(row)
                csv.append({"series": name, "tau_s": float(t), "x_deg_s": x, "y_deg_s": y, "z_deg_s": z})
            minima[name] = _bias_instability(med, tau, cfg["gyro_bias_allan_factor"])
            idx = np.flatnonzero(np.isclose(tau, self.cadences["weighted"], atol=0.0))
            if len(idx) == 1:
                density[f"{name}_allan_1s_times_sqrt_tau"] = _density(med[idx[0]] * np.sqrt(tau[idx[0]]))
        return {
            "n_intervals": int(n.sum()), "mean_dt_s": float(mean_dt),
            "statistics": "Each retained interval has equal weight. Standard deviations use ddof=0. "
                          "Window medians and the distribution of window biases weight windows equally.",
            "mean_deg_s": bias.tolist(), "std_deg_s": std.tolist(),
            "absolute_quantile_deg_s": {"probability": cfg["gyro_abs_quantile"], "values": abs_q},
            "signed_quantiles_deg_s": {"probabilities": cfg["gyro_signed_quantiles"],
                                       "values_by_quantile": np.array(signed_q).T.tolist()},
            "window_bias_deg_s": {"mean": biases.mean(axis=0).tolist(), "std": biases.std(axis=0).tolist(),
                                  "min": biases.min(axis=0).tolist(), "max": biases.max(axis=0).tolist()},
            "daily_mean_deg_s": day_means,
            "omega_ref_deg_s": {"mean": ref_mean.tolist(), "std": ref_std.tolist(),
                                "median_within_window_std": np.median(ref_stds, axis=0).tolist()},
            "allan_method": "Overlapping adjacent cluster means within each uninterrupted run. "
                            "Native taus use nominal sample spacing. Weighted series integrate the exact "
                            "overlap of each held interval rate with complete integer GPS second bins.",
            "allan": allan, "white_noise_density": density, "bias_instability_by_axis": minima,
            "common_scale_fit": _common_scale(self.blocks, int(n.sum())), "windows": self.records,
        }, csv
