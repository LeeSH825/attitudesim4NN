"""Basilisk environment check: run the ORIGINAL BEE1012 Basilisk parent core for a short span.

Environment check only, not part of the re-implementation. It imports
reference/basilisk_parent/{bsk_core,generate}.py from the package unchanged
(no bytecode is written there) and calls the same functions the original
generate() calls, skipping only the lab-only parts:
the receipt CSV, the frozen-package manifest and plots.py.

Usage (venv python):
  .venv\\Scripts\\python.exe -B env_check\\bsk_smoke.py --package <BEE1012 package root> --out <folder> [--duration 6000]
"""
import argparse
import copy
import json
import platform
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--package', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--duration', type=int, default=6000)
    ap.add_argument('--seed', type=int, default=11)
    a = ap.parse_args()
    parent = a.package.resolve() / 'reference' / 'basilisk_parent'
    sys.path.insert(0, str(parent))
    import bsk_core as core
    import generate as gen
    import Basilisk
    from Basilisk.utilities.supportDataTools import dataFetcher

    out = a.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'output folder not empty: {out}')
    out.mkdir(parents=True, exist_ok=True)

    # Same overrides as the original `generate.py --demo` (first 6000 s), receipt check off.
    cfg = json.loads((parent / 'config_bee1012_10hz_1hz.json').read_text())
    cfg = copy.deepcopy(cfg)
    cfg['duration_s'] = a.duration
    cfg['require_full_receipt_span'] = False
    cfg['run_role'] = 'ENV_CHECK_FIRST_SPAN'
    cfg['chunk_s'] = a.duration
    gen.validate(cfg)

    timing = {}
    t = time.perf_counter()
    env, meta = core.propagate_environment(cfg, cfg['environment_step_s'])
    timing['environment_s'] = time.perf_counter() - t

    t = time.perf_counter()
    spline, rfun, sunfun = core.make_attitude(env, cfg)
    bfun = CubicSpline(env['t_s'], env['B_I_uT'])
    timing['attitude_spline_s'] = time.perf_counter() - t

    t = time.perf_counter()
    replay_qa = gen.replay(cfg, env, spline, out / 'basilisk_prescribed_states')
    timing['replay_s'] = time.perf_counter() - t

    overview = gen.diagnostics(env, spline, rfun, sunfun, cfg)
    qa = gen.numerical_checks(cfg, env, spline, rfun, sunfun, overview, replay_qa)

    gyro_rng = np.random.default_rng(np.random.SeedSequence([a.seed, 0]))
    mag_rng = np.random.default_rng(np.random.SeedSequence([a.seed, 1]))
    t = time.perf_counter()
    _, truth, chunk_qa, _ = gen.sensor_chunk(spline, rfun, bfun, cfg, 0, a.duration, gyro_rng, mag_rng, None)
    timing['truth_signals_s'] = time.perf_counter() - t

    # Extra checks on the truth signals (the contract the re-implementation must produce).
    q = truth['q_true_wxyz']
    w = truth['omega_true_BI_B']
    R = Rotation.from_quat(q[:, [1, 2, 3, 0]])
    integ = [R[0]]
    for wk in w:  # right multiplication: q_{k+1} = q_k (x) Exp(omega_k * 0.1)
        integ.append(integ[-1] * Rotation.from_rotvec(wk * 0.1))
    integ = Rotation.concatenate(integ)
    drift_deg = np.rad2deg((R.inv() * integ).magnitude())
    mag_idx = (truth['t_mag_s'] * 10).astype(int)
    norm_gap = np.abs(np.linalg.norm(truth['mag_true_B_uT'], axis=1) - np.linalg.norm(truth['B_I_uT'], axis=1))

    phase_names = {0: 'sun_hold_before', 1: 'slew_to_earth', 2: 'earth_hold', 3: 'slew_back', 4: 'sun_hold_after'}
    rate = np.rad2deg(np.linalg.norm(overview['omega_B_rad_s'], axis=1))
    per_phase = {}
    for pid, name in phase_names.items():
        m = overview['phase_id'] == pid
        if m.any():
            per_phase[name] = dict(t_from_s=float(overview['t_s'][m].min()), t_to_s=float(overview['t_s'][m].max()),
                                   body_rate_max_deg_s=float(rate[m].max()), body_rate_median_deg_s=float(np.median(rate[m])))

    np.savez_compressed(out / 'environment_1s.npz', **{k: v for k, v in env.items()})
    np.savez_compressed(out / 'truth_10hz_1hz.npz', **truth)
    np.savez_compressed(out / 'overview.npz', **overview)
    summary = dict(
        role='ENV_CHECK_ONLY original basilisk_parent core, first span of the BEE1012 config',
        python=sys.version.split()[0], platform=platform.platform(), basilisk_version=Basilisk.__version__,
        numpy=np.__version__, support_data_cache=str(dataFetcher.POOCH.path),
        duration_s=a.duration, timing_s=timing,
        original_numerical_checks={k: v for k, v in qa.items() if k not in ('thresholds', 'failures')},
        thresholds=qa['thresholds'], failures=qa['failures'],
        truth_chunk_checks=chunk_qa,
        extra=dict(gyro_integration_vs_truth_max_deg=float(drift_deg.max()),
                   gyro_integration_vs_truth_at_end_deg=float(drift_deg[-1]),
                   mag_norm_vs_field_norm_max_uT=float(norm_gap.max()),
                   mag_index_matches_10hz_edges=bool(np.array_equal(mag_idx, truth['mag_edge_indices_global']))),
        body_rate_by_phase=per_phase,
        meta={k: v for k, v in meta.items() if k != 'dependencies_sha256'},
        support_files_sha256=meta['dependencies_sha256'])
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(dict(status='PASS' if not qa['failures'] else 'FAIL', failures=qa['failures'],
                          timing_s=timing, out=str(out)), indent=2))


if __name__ == '__main__':
    main()
