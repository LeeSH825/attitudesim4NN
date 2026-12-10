"""Forward magnetometer calibration for paired TRAIN windows. Fields are in nT."""

from decimal import Decimal

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.linalg import polar
from scipy.spatial.transform import Rotation

from coeff_common import allan_sums


# Layout of the unweighted, augmented least-squares matrix.
FIELD = slice(0, 3)
BIAS = 3
CURRENT = slice(4, 10)
OBS = slice(10, 13)
FULL = "affine_torquer6"


def _pack(reference, measurement, current):
    n = len(measurement)
    if (np.shape(reference) != (n, 3) or np.shape(measurement) != (n, 3)
            or np.shape(current) != (n, 6)):
        raise ValueError("Expected three field axes and six torquer currents per row")
    packed = np.column_stack((reference, np.ones(n), current, measurement))
    if not np.isfinite(packed).all():
        raise ValueError("Magnetometer fit contains a non-finite input")
    return packed


class _QR:
    """Tall-skinny QR retains ||X beta - m|| and all column inner products."""

    def __init__(self):
        self.r = np.empty((0, OBS.stop))
        self.n = 0

    def merge(self, r, n):
        if n:
            self.r = np.linalg.qr(np.vstack((self.r, r)), mode="r")
            self.n += n

    def add(self, packed):
        self.merge(np.linalg.qr(packed, mode="r"), len(packed))


def _least_squares(x, y, n):
    # The cutoff uses the observation count of the original (uncompressed) X.
    rcond = np.finfo(float).eps * max(n, x.shape[1])
    beta, _, rank, singular = np.linalg.lstsq(x, y, rcond=rcond)
    return beta, int(rank), singular


def _residual_stats(summary, beta):
    if not summary.n:
        return {"n": 0, "mean_nT": None, "std_nT": None, "rms_nT": None,
                "vector_rms_nT": None}
    r = summary.r
    residual = r[:, OBS] - r[:, :OBS.start] @ beta
    one = r[:, BIAS]
    mean = one @ residual / summary.n
    centered = residual - one[:, None] * mean
    rms = np.linalg.norm(residual, axis=0) / np.sqrt(summary.n)
    return {"n": summary.n, "mean_nT": mean, "rms_nT": rms,
            "std_nT": np.linalg.norm(centered, axis=0) / np.sqrt(summary.n),
            "vector_rms_nT": float(np.linalg.norm(rms))}


def _model(summary, name):
    """Return a common coefficient layout, also for constrained models."""
    r = summary.r
    x, y = r[:, :OBS.start], r[:, OBS]
    beta = np.zeros((OBS.start, 3))
    if name in ("raw", "offset_only"):
        beta[FIELD] = np.eye(3)
        if name == "offset_only":
            beta[BIAS] = x[:, BIAS] @ (y - x[:, FIELD]) / summary.n
    elif name == "affine":
        beta[:CURRENT.start], _, _ = _least_squares(x[:, :CURRENT.start], y, summary.n)
    elif name == "affine_torquer3_net":
        net = x[:, 4:7] - x[:, 7:10]
        fit, _, _ = _least_squares(np.column_stack((x[:, :CURRENT.start], net)), y, summary.n)
        beta[:7] = fit
        beta[7:10] = -fit[4:7]
    elif name == FULL:
        beta, _, _ = _least_squares(x, y, summary.n)
    else:
        raise ValueError(f"Unknown magnetometer model {name}")
    return beta


def _coefficients(beta):
    return {"A": beta[FIELD].T, "o_nT": beta[BIAS], "C_nT_per_mA": beta[CURRENT].T}


def _full_fit(summary):
    x, y = summary.r[:, :OBS.start], summary.r[:, OBS]
    beta, rank, singular = _least_squares(x, y, summary.n)
    stderr = np.full_like(beta, np.nan)
    dof = summary.n - rank
    if rank and dof > 0:
        _, s, vt = np.linalg.svd(x, full_matrices=False)
        inv_diag = np.sum((vt[:rank].T / s[:rank]) ** 2, axis=1)
        variance = np.sum((y - x @ beta) ** 2, axis=0) / dof
        stderr = np.sqrt(inv_diag[:, None] * variance)
        if rank < x.shape[1]:
            # A parameter is estimable iff its coordinate axis is in row(X).
            # Obtain the full null space even for underdetermined tiny windows.
            full_vt = np.linalg.svd(x, full_matrices=True)[2]
            estimable = np.linalg.norm(full_vt[rank:], axis=0) <= np.sqrt(np.finfo(float).eps)
            stderr[~estimable] = np.nan
    return beta, {**_coefficients(beta), "formal_standard_error": _coefficients(stderr),
                  "n": summary.n, "residual_dof": dof, "rank": rank,
                  "design_condition_number": (float(singular[0] / singular[-1])
                                              if len(singular) == x.shape[1] and singular[-1] > 0
                                              else None),
                  "design_singular_values": singular}


def fit_affine_torquer6(b_ref_nT, measured_nT, current_mA):
    """Fit m = A b + o + C I. Coefficients are indexed by output axis first."""
    packed = _pack(b_ref_nT, measured_nT, current_mA)
    if len(packed) == 0:
        raise ValueError("No magnetometer observations")
    summary = _QR()
    summary.add(packed)
    return _full_fit(summary)[1]


def _polar_report(a):
    u, p = polar(a, side="right")
    eig = np.linalg.eigvalsh(p)
    proper = np.linalg.det(u) > 0 and np.linalg.matrix_rank(a) == 3
    rv = Rotation.from_matrix(u).as_rotvec(degrees=True) if proper else None
    return {"U": u, "P": p, "rotation_angle_deg": float(np.linalg.norm(rv)) if proper else None,
            "rotation_vector_deg": rv, "scale_error_ppm": (eig - 1) * 1e6,
            "nonorthogonality_rad_xy_xz_yz": p[(0, 0, 1), (1, 2, 2)],
            "proper_rotation_and_positive_definite_stretch": bool(proper)}


def _shift_values(spec):
    a, b, step = (Decimal(str(spec[k])) for k in ("start", "stop", "step"))
    if not all(x.is_finite() for x in (a, b, step)) or step <= 0 or a > b:
        raise ValueError("Invalid magnetometer shift scan range")
    intervals = (b - a) / step
    if intervals != intervals.to_integral_value():
        raise ValueError("Shift scan must include both endpoints on its grid")
    return [float(a + step * k) for k in range(int(intervals) + 1)]


class _Moments:
    """Merge population moments from unequal-length, non-overlapping series."""

    def __init__(self):
        self.n = 0
        self.mean = np.zeros(3)
        self.ss = np.zeros(3)

    def add(self, values):
        n = len(values)
        if n:
            avg = np.mean(values, axis=0)
            delta = avg - self.mean
            self.ss += np.sum((values - avg) ** 2, axis=0) + delta**2 * self.n * n / (self.n + n)
            self.mean += delta * n / (self.n + n)
            self.n += n

    def std(self):
        return np.sqrt(self.ss / self.n) if self.n else None


def _correlation(summary, constant):
    r = summary.r
    one, currents = r[:, BIAS], r[:, CURRENT]
    centered = currents - one[:, None] * ((one @ currents) / summary.n)
    lengths = np.linalg.norm(centered, axis=0)
    valid = (~constant) & (lengths > 0)
    normed = np.full_like(centered, np.nan)
    normed[:, valid] = centered[:, valid] / lengths[valid]
    return np.clip(normed.T @ normed, -1, 1)


def _residual_series(windows, beta, cfg):
    dt = float(cfg["mag_sample_s"])
    tau_max = float(cfg["allan_max_s"])
    moving_ratio = float(cfg["moving_average_s"]) / dt
    width = int(round(moving_ratio))
    if width < 1 or not np.isclose(width, moving_ratio) or tau_max < dt:
        raise ValueError("Invalid Allan or moving-average duration for MAG cadence")
    factors = 2 ** np.arange(int(np.floor(np.log2(tau_max / dt))) + 1)
    taus = dt * factors
    n_lags = max(len(bins) for _, bins, _ in windows)
    corr_sum = np.zeros((n_lags, 3))
    corr_n = np.zeros(n_lags, dtype=np.int64)
    diff, moving = _Moments(), _Moments()
    by_window, window_avgs, adevs = [], [], []
    for wid, bins, packed in windows:
        residual = packed[:, OBS] - packed[:, :OBS.start] @ beta
        avg = residual.mean(axis=0)
        window_avgs.append(avg)
        sumsq = np.zeros((len(factors), 3))
        counts = np.zeros(len(factors), dtype=np.int64)
        breaks = np.flatnonzero(np.diff(bins) != 1) + 1
        for seq in np.split(residual, breaks):
            n = len(seq)
            totals, pairs = allan_sums(seq, factors)
            sumsq += totals
            counts += pairs
            diff.add(np.diff(seq, axis=0))
            if n >= width:
                c = np.vstack((np.zeros(3), np.cumsum(seq, axis=0)))
                moving.add((c[width:] - c[:-width]) / width)
            nfft = next_fast_len(2 * n - 1)
            spectrum = rfft(seq - avg, n=nfft, axis=0)
            corr_sum[:n] += irfft(np.abs(spectrum)**2, n=nfft, axis=0)[:n]
            corr_n[:n] += np.arange(n, 0, -1)
        dev = np.full_like(sumsq, np.nan)
        valid = counts > 0
        dev[valid] = np.sqrt(sumsq[valid] / (2 * counts[valid, None]))
        adevs.append(dev)
        by_window.append({"window_id": wid, "n": len(residual), "runs": len(breaks) + 1,
                          "mean_nT": avg, "allan_nT": dev, "allan_pairs": counts})
    array = np.stack(adevs)
    median = np.full((len(factors), 3), np.nan)
    rows = []
    for j, tau in enumerate(taus):
        valid = np.all(np.isfinite(array[:, j]), axis=1)
        if valid.any():
            median[j] = np.median(array[valid, j], axis=0)
        rows.append(dict(zip(("tau_s", "x_nT", "y_nT", "z_nT", "windows"),
                             (float(tau), *median[j], int(valid.sum())))))
    available = corr_n > 0
    cov = corr_sum[available] / corr_n[available, None]
    crossings = []
    for c in cov.T:
        hits = np.flatnonzero(c < c[0] / np.e)
        crossings.append(float(dt * hits[0]) if c[0] > 0 and hits.size else None)
    diff_std = diff.std()
    one_sec = np.flatnonzero(np.isclose(taus, 1.0))
    return {
        "tau_s": taus, "median_allan_nT": median, "by_window": by_window,
        "white_allan_1s_nT": median[one_sec[0]] if one_sec.size else None,
        "white_first_difference_std_over_sqrt2_nT": diff_std / np.sqrt(2) if diff.n else None,
        "first_difference_count": diff.n, "moving_average_std_nT": moving.std(),
        "moving_average_count": moving.n, "window_means_std_nT": (
            np.std(window_avgs, axis=0, ddof=1) if len(window_avgs) > 1 else None),
        "autocorrelation_1_over_e_s": crossings,
        "autocorrelation_max_evaluated_lag_s": float(dt * (len(cov) - 1)),
        "method": ("Right-closed GPS time bins at the nominal MAG cadence. All lagged operations "
                   "stay within contiguous runs of one window. Allan medians weight windows equally. "
                   "ACF uses each window's mean, pools same-lag products by pair count, and reports "
                   "the first sampled lag below 1/e. Moving-average and difference SD use ddof=0. "
                   "The SD across window means uses ddof=1.")
    }, rows


class MagInversion:
    """Accumulate one satellite. Shifted reference series are discarded after QR."""

    def __init__(self, sat, config):
        self.cfg = config
        self.stolle = float(config["stolle_time_shift_s"][sat])
        self.scan = _shift_values(config["shift_scan_s"])
        self.summaries = {delta: (_QR(), _QR()) for delta in
                          sorted(set((*self.scan, 0.0, self.stolle, -self.stolle)))}
        self.daily = {}
        self.windows = []
        self.current_min = np.full(6, np.inf)
        self.current_max = np.full(6, -np.inf)

    def add_window(self, window_id, train_date, times_gps_s, measured_nT, current_mA,
                   dip_lat_deg, reference_nT, *, split):
        if split != "TRAIN":
            raise ValueError("Magnetometer inversion requires a TRAIN window")
        t = np.asarray(times_gps_s, dtype=float)
        lat = np.asarray(dip_lat_deg, dtype=float)
        if (t.ndim != 1 or not len(t) or len(t) != len(measured_nT) or t.shape != lat.shape
                or not np.all(np.isfinite(lat)) or not np.all(np.isfinite(t))):
            raise ValueError(f"Invalid MAG rows or dipole latitudes in window {window_id}")
        dt = float(self.cfg["mag_sample_s"])
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("mag_sample_s must be positive")
        bins = np.ceil(t / dt).astype(np.int64)
        if np.any(np.diff(bins) <= 0):
            raise ValueError(f"Multiple or unordered new MAG observations per time bin in {window_id}")
        subset = np.abs(lat) < self.cfg["dip_lat_limit_deg"]
        for delta, (all_rows, low_lat) in self.summaries.items():
            packed = _pack(reference_nT(t + delta), measured_nT, current_mA)
            r = np.linalg.qr(packed, mode="r")
            all_rows.merge(r, len(t))
            if np.all(subset):
                low_lat.merge(r, len(t))
            elif np.any(subset):
                low_lat.add(packed[subset])
            if delta == 0:
                daily = self.daily.setdefault(train_date, _QR())
                daily.merge(r, len(t))
                self.windows.append((window_id, bins, packed))
                self.current_min = np.minimum(self.current_min, packed[:, CURRENT].min(axis=0))
                self.current_max = np.maximum(self.current_max, packed[:, CURRENT].max(axis=0))

    def finish(self):
        if not self.windows:
            raise ValueError("No TRAIN magnetometer windows")
        base = self.summaries[0.0][0]
        models = {}
        scan_rows = []

        def evaluate(name, model, delta):
            overall, low = self.summaries[delta]
            beta = _model(overall, model)
            row = {"delta_s": delta, "all": _residual_stats(overall, beta),
                   "dip_lat_subset": _residual_stats(low, beta), **_coefficients(beta)}
            if model == "affine_torquer3_net":
                row["C_net_nT_per_mA"] = beta[4:7].T
            models[name] = row

        for name in ("raw", "offset_only", "affine", FULL, "affine_torquer3_net"):
            evaluate(name, name, 0.0)
        evaluate(FULL + "_shift_plus", FULL, self.stolle)
        evaluate(FULL + "_shift_minus", FULL, -self.stolle)
        for delta in self.scan:
            overall, low = self.summaries[delta]
            beta = _model(overall, FULL)
            scan_rows.append({"delta_s": delta, **_residual_stats(overall, beta),
                              "dip_lat_subset": _residual_stats(low, beta)})
        best = min(scan_rows, key=lambda row: row["vector_rms_nT"])
        beta, full = _full_fit(base)
        full["polar"] = _polar_report(full["A"])
        full["current_correlation_1A_2A_3A_1B_2B_3B"] = _correlation(
            base, self.current_min == self.current_max)
        daily, fits = {}, []
        for date, summary in sorted(self.daily.items()):
            coeff, day = _full_fit(summary)
            daily[date] = day
            fits.append(coeff)
        full["daily_fits"] = daily
        full["between_date_sd"] = _coefficients(np.std(fits, axis=0, ddof=1)) if len(fits) > 1 else None
        full["formal_error_note"] = (
            "Unweighted per-axis residual variance times the diagonal of the inverse normal matrix "
            "gives the formal variance. Temporal correlation can make the reported standard errors "
            "smaller than actual uncertainties. Rank-deficient fits use a minimum-norm solution and "
            "report null errors for non-estimable coefficients. Between-date SD uses ddof=1.")
        series, csv_rows = _residual_series(self.windows, beta, self.cfg)
        warnings = []
        if full["rank"] < OBS.start:
            warnings.append("The six-current magnetometer model is rank deficient")
        if not full["polar"]["proper_rotation_and_positive_definite_stretch"]:
            warnings.append("The fitted A has no unique proper-rotation/positive-definite polar factors")
        for date, day in daily.items():
            if day["rank"] < OBS.start:
                warnings.append(f"Rank-deficient daily magnetometer fit on {date}")
        return {
            "models": models, "time_shift_scan": {"rows": scan_rows, "best": best},
            "affine_torquer6_diagnostics": full, "residual_series": series, "warnings": warnings,
            "subset_note": ("The subset uses centered dipole latitude at the observation epoch. "
                            "Stolle (2021), Table 3 uses |QDLAT| < 50 deg, Kp <= 2 and "
                            "|Dst| <= 30 nT. Dipole latitude approximates QDLAT here and "
                            "no Kp or Dst filtering is applied."),
            "shift_definition": "Positive delta evaluates both attitude and field at t_MAG + delta. "
                                "Measurement, currents and latitude selection stay at t_MAG."
        }, csv_rows
