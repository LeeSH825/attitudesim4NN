r"""3단계(센서 데이터) 비교 하네스.

직접 짠 3a(센서 모델)와 3b(창·split·저장 형식)를 원본과 비교한다. 원본은 읽기만 한다.
바이트코드를 쓰지 않고, 시작과 끝에 원본 파일 SHA-256을 확인한다.
수식과 규약: my_filter\3단계_센서_데이터_수식.md (하네스 사용법은 9절)

    3a 잡음만      패키지 bee1012.sensor_model.simulate, 원본 sensor_generation\generate.py::sensor_output과 비트 단위
    3a affine      (함수가 있을 때만) 패키지 bee1012.affine_thermal.simulate_affine_thermal,
                   원본 optional_affine_thermal_v5 (generate.py::sensor_output, sensor_model.py::apply_clean),
                   PKG\tests\verify_affine_thermal.py의 검사 3개
    3a 추가 항     (함수가 있을 때만) V5 + 느린 바이어스·자체 자기장·비선형·그림자 온도 (수식 문서 3.4절)를
                   하네스 안의 독립 식과 비교. 추가 항이 0이면 원본 apply_clean과 비트 단위
    3b split       원본 prepare_600s.py / prepare_3600s.py의 split 문장을 그대로 실행한 결과와 비교
    3b 저장        원본 prepare_600s.py 복사본(바이트 동일)을 패키지 밖 임시 폴더에서 돌린 결과와 파일·배열 단위로 비교.
                   이어서 원본 study.Data로 읽고, 창 하나를 패키지 run 입력으로 바꿔 다섯 방법을 돌린다.
                   write_dataset이 env를 받으면 모델 모드: 내 2단계 참값·환경으로 0 모델(원본과 raw까지 비트 단위)과
                   시험 모델(raw는 기준 모델과 허용 오차)을 600·3600초 모두 본다
    데이터셋       (--dataset 폴더) 만든 데이터셋 전체 검사: split 재계산, SHA, 모든 창의 센서 출력 재생성,
                   2단계 참값과 비교, 원본 study.Data, 패키지 run smoke. profiles.json이 설정 파일 형식이면 기준 모델로 재생성
    설정           (--config, 기본 srcs\configs\sensor_model.jsonc) 실제 설정 파일을 하네스 규칙으로 읽고 내 load/resolve와 비교

실행 (my_filter 폴더에서):
    .venv\Scripts\python.exe -B checks\check_stage3_sensor.py
    .venv\Scripts\python.exe -B checks\check_stage3_sensor.py --verbose --name sensor_output=make_raw
    .venv\Scripts\python.exe -B checks\check_stage3_sensor.py --dataset data\sensor_600s --truth all

내 함수 (표준 이름. 다르면 --name 표준이름=내이름):
    sensor_output(truth, profile, gyro_rng, mag_rng, noise_scale=1.0) -> dict(gyro_t_s, gyro_raw_rad_s, mag_t_s, mag_raw_uT)  3a 필수
    profile_sigmas(profile, noise_scale=1.0) -> (σ_g [rad/s], σ_m [µT])                                                         선택
    sensor_rngs(seed, rng_id, window_id=None) -> (gyro_rng, mag_rng)                                                            선택
    affine_output(truth, profile, resolved, temperature_config, gyro_rng, mag_rng, noise_scale=1.0) -> (runtime, diagnostics)   affine을 고를 때
    apply_clean(x, T, coeffs, reference_C=25) -> (N,3)                                                                          affine을 고를 때
    temperature_at(t, temperature_config) -> (N,)                                                                               선택
    split_windows(receipt_s, duration_s, window_s=600) -> dict(test, train, valid, guard, validation_selection_ids, records)     3b 필수
    write_dataset(out_dir, truth_window, duration_s, receipt_s, profiles, window_s=600, seed=11, *, epoch_utc) -> manifest       3b 필수
    to_run_input(window_dir, profile) -> dict(패키지 run 입력 5키)                                                                선택
  V5 + 추가 항 (수식 문서 3.4절, 있는 것만 본다). 설정 파일은 srcs\configs\sensor_model.jsonc (JSONC):
    load_sensor_config(path) -> dict (null 유지)
    resolve_sensor_profile(profile) -> si dict (SI 계수; null이면 ValueError)
    sunlit(r_I_m, sun_I_m) -> bool (M,)
    temperature_series(sunlit, temperature) -> (T_g (10D,), T_m (D,))
    slow_bias(n, dt_s, sd, tau_s, rng, previous=None) -> (n, 3)
    platform_field(t_s, sunlit, si) -> (N, 3) µT;  mag_nonlinear(B, si) -> (N, 3)
    gyro_clean(omega, T_g, b_g, si) -> (N, 3);  mag_clean(m_B, T_m, b_m, m_p, si) -> (N, 3)
    write_dataset(..., profiles=설정 dict, env=dict(r_I_m, sun_I_m))  (모델 모드: env를 받으면)
  truth: 2단계 참값 키(t_gyro_edges_s, q_true_wxyz, omega_true_BI_B, t_mag_s, mag_true_B_uT, B_I_uT, r_I_m, mag_edge_indices_global)
  profile: profiles.json의 'profiles' 항목 하나(dict).  profiles: profiles.json 전체(dict)
  truth_window(left, right) -> 그 구간의 truth dict.  receipt_s: epoch부터의 비콘 수신 시각 [s] (float 목록)

종료 코드: FAIL이 하나라도 있으면 1, 아니면 0.
"""
import argparse
import ast
import csv
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ME = HERE.parent
PKG = ME.parent / 'BEE1012_Standalone_20261123'
GEN_DIR = PKG / 'reference' / 'sensor_generation'
V5_DIR = PKG / 'reference' / 'optional_affine_thermal_v5'
ORIG = PKG / 'reference' / 'original_bee_20261116'
DEMO_CLEAN = ME / 'reference_outputs' / 'demo' / 'clean_input.npz'
DEMO_INPUT = ME / 'reference_outputs' / 'demo' / 'demo_input.npz'
REF6000 = ME / 'env_check' / 'basilisk_6000s' / 'truth_10hz_1hz.npz'
RECEIPTS = ME / 'data' / 'beacon' / 'bee1012_bcn_receipts_20261125.csv'

ORIG_EPOCH, ORIG_DURATION = '2026-10-07T05:00:52Z', 2_419_445   # 원본 데이터 (prepare_600s의 source)
NEW_EPOCH, NEW_DURATION = '2026-10-08T10:56:32Z', 2_419_200     # 2단계 결정 (첫 TLE, 28일)
NOISE_PROFILES = ['ST_COMPOSED_LSM6DSV320X_LIS2MDL', 'MTI2_COMMON_SPEC', 'BNO086_RAW_REFERENCE']
V5_PROFILES = ['BNO086_RAW_REFERENCE', 'ST_COMPOSED_LSM6DSV320X_LIS2MDL', 'MTI2_V5_SPEC']
V5_TO_NOISE = {'BNO086_RAW_REFERENCE': 'BNO086_RAW_REFERENCE', 'ST_COMPOSED_LSM6DSV320X_LIS2MDL': 'ST_COMPOSED_LSM6DSV320X_LIS2MDL',
               'MTI2_V5_SPEC': 'MTI2_COMMON_SPEC', 'MTI2_COMMON_SPEC': 'MTI2_COMMON_SPEC'}
RUNTIME_KEYS = ['gyro_t_s', 'gyro_raw_rad_s', 'mag_t_s', 'mag_raw_uT']
DIAG_KEYS = ['gyro_temperature_C', 'mag_temperature_C', 'gyro_clean_rad_s', 'mag_clean_uT', 'gyro_temperature_time_s',
             'mag_temperature_time_s']
RUN_KEYS = ['gyro_t_s', 'gyro_raw_rad_s', 'mag_t_s', 'mag_raw_uT', 'B_I_uT']
METHODS = ['raw_mekf', 'sensor_nn_mekf', 'raw_split', 'frozen_sensor_split', 'proposed']
PROTECTED_GROUPS = ('original_core', 'actual_study_preparation', 'original_sensor_generation',
                    'optional_affine_thermal_reference')
SPLIT_FIELDS = ['test', 'train', 'valid', 'guard', 'validation_selection_ids', 'records']

CANDIDATES = {
    'sensor_output': ['sensor_output', 'noise_output', 'make_raw', 'simulate_window'],
    'profile_sigmas': ['profile_sigmas', 'noise_sigmas', 'sensor_sigmas'],
    'sensor_rngs': ['sensor_rngs', 'make_rngs', 'window_rngs'],
    'affine_output': ['affine_output', 'affine_sensor_output', 'affine_thermal_output'],
    'apply_clean': ['apply_clean', 'apply_affine', 'affine_clean'],
    'temperature_at': ['temperature_at'],
    'split_windows': ['split_windows', 'make_split', 'window_split'],
    'write_dataset': ['write_dataset', 'prepare_windows', 'prepare_dataset', 'save_dataset'],
    'to_run_input': ['to_run_input', 'window_run_input', 'run_input'],
    # V5 + 추가 항 (수식 문서 3.4절)
    'load_sensor_config': ['load_sensor_config', 'load_config'],
    'resolve_sensor_profile': ['resolve_sensor_profile', 'resolve_profile_si'],
    'sunlit': ['sunlit', 'sunlit_flags', 'in_sunlight'],
    'temperature_series': ['temperature_series', 'eclipse_temperature'],
    'slow_bias': ['slow_bias', 'gauss_markov_bias'],
    'platform_field': ['platform_field'],
    'mag_nonlinear': ['mag_nonlinear'],
    'gyro_clean': ['gyro_clean'],
    'mag_clean': ['mag_clean'],
    # --dataset에서 참값을 다시 만들 때 쓰는 2단계 함수
    'scenario_config': ['scenario_config'],
    'propagate_environment': ['propagate_environment'],
    'make_attitude': ['make_attitude'],
    'truth_signals': ['truth_signals'],
    'iter_truth_chunks': ['iter_truth_chunks'],
}
STAGE3 = ['sensor_output', 'profile_sigmas', 'sensor_rngs', 'affine_output', 'apply_clean', 'temperature_at',
          'load_sensor_config', 'resolve_sensor_profile', 'sunlit', 'temperature_series', 'slow_bias', 'platform_field',
          'mag_nonlinear', 'gyro_clean', 'mag_clean', 'split_windows', 'write_dataset', 'to_run_input']


# ----------------------------------------------------------------------------- 불러오기와 패키지 보호
def load_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_user_file(path, srcs):
    """srcs 안의 파일은 패키지 모듈(srcs.api, srcs.sensors.noise …)로, 밖의 파일은 그 파일 하나로 불러온다."""
    path = Path(path).resolve()
    if path.is_relative_to(srcs):
        if str(srcs.parent) not in sys.path:
            sys.path.insert(0, str(srcs.parent))
        parts = path.relative_to(srcs).with_suffix('').parts
        if parts[-1] == '__init__':
            parts = parts[:-1]
        return importlib.import_module('.'.join((srcs.name, *parts)))
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    return load_path('stage3_user_' + path.stem, path)


def protected_changes():
    manifest = json.loads((PKG / 'SOURCE_ASSET_MANIFEST.json').read_text(encoding='utf-8'))
    files = [e for e in manifest['files'] if e['group'] in PROTECTED_GROUPS]
    bad = [e['path'] for e in files if sha_file(PKG / e['path']) != e['sha256']]
    return len(files), bad


def pycache_dirs():
    return {str(d) for d in PKG.rglob('__pycache__')}


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def pkg_python():
    exe = shutil.which('py')
    return [exe, '-3.13', '-B'] if exe else [sys.executable, '-B']


class Reference:
    """원본 함수 묶음. 모두 패키지 파일을 고치지 않고 불러온다."""

    def __init__(self):
        self.gen = load_path('stage3_ref_noise_generate', GEN_DIR / 'generate.py')
        self.v5 = load_path('stage3_ref_v5_sensor_model', V5_DIR / 'sensor_model.py')
        # V5 generate.py에서 순수 함수 두 개만 실행한다 (verify_affine_thermal.py와 같은 방법)
        src = (V5_DIR / 'generate.py').read_text(encoding='utf-8')
        body = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name in ('profile_sigmas', 'sensor_output')]
        ns = dict(np=np, temperature_at=self.v5.temperature_at, apply_clean=self.v5.apply_clean)
        exec(compile(ast.Module(body=body, type_ignores=[]), str(V5_DIR / 'generate.py'), 'exec'), ns)
        self.v5_sensor_output, self.v5_profile_sigmas = ns['sensor_output'], ns['profile_sigmas']
        if str(PKG) not in sys.path:
            sys.path.insert(0, str(PKG))
        from bee1012.sensor_model import simulate
        from bee1012.affine_thermal import simulate_affine_thermal
        self.simulate, self.simulate_affine_thermal = simulate, simulate_affine_thermal
        self.noise_cfg = self.gen.load_profiles(GEN_DIR / 'profiles.json')
        self.v5_cfg = {t: self.v5.load_profiles(V5_DIR / f) for t, f in
                       (('sinusoid', 'profiles.json'), ('constant25', 'profiles_constant25.json'))}
        self.split_body = {600: split_statements(GEN_DIR / 'prepare_600s.py'), 3600: split_statements(GEN_DIR / 'prepare_3600s.py')}

    def rngs(self, seed, rng_id, window_id=None):
        ids = [seed, rng_id] + ([] if window_id is None else [window_id])
        return tuple(np.random.Generator(np.random.PCG64(np.random.SeedSequence(ids + [k]))) for k in (1, 2))

    def split(self, receipts_csv, epoch_utc, duration, window_s, parent='STAGE3_HARNESS'):
        """원본 prepare_600s/3600s main()의 split 문장들을 그대로 실행한다."""
        ns = dict(np=np, datetime=datetime, timezone=timezone, csv=csv, sha=self.gen.sha, WINDOW_S=window_s,
                  src=SimpleNamespace(duration=duration, index={'epoch_utc': epoch_utc}, manifest={'physical_parent_id': parent}),
                  a=SimpleNamespace(timestamps=str(receipts_csv)))
        exec(self.split_body[window_s], ns)
        return ns['split']


def split_statements(script):
    """main()에서 인자 처리와 source 읽기를 뺀 split 계산 문장만 골라 컴파일한다 (split=dict(...)까지)."""
    tree = ast.parse(Path(script).read_text(encoding='utf-8'))
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    skip = {'ap', 'a', 'out', 'src', 'profiles'}
    keep = []
    for st in main.body:
        if isinstance(st, ast.Assign) and all(isinstance(t, ast.Name) and t.id in skip for t in st.targets):
            continue
        if (isinstance(st, ast.Expr) and isinstance(st.value, ast.Call) and isinstance(st.value.func, ast.Attribute)
                and isinstance(st.value.func.value, ast.Name) and st.value.func.value.id in ('ap', 'out')):
            continue
        keep.append(st)
        if isinstance(st, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'split' for t in st.targets):
            break
    return compile(ast.Module(body=keep, type_ignores=[]), str(script), 'exec')


# ----------------------------------------------------------------------------- 보고
class Report:
    def __init__(self, verbose):
        self.verbose, self.rows, self.lines = verbose, [], []

    def say(self, text=''):
        print(text, flush=True)
        self.lines.append(text)

    def add(self, group, label, err=None, limit=None, note='', status=None, optional=False, detail=None):
        if status is None:
            ok = err is not None and np.isfinite(err) and err <= limit
            status = 'PASS' if ok else ('WARN' if optional else 'FAIL')
        self.rows.append(dict(group=group, label=label, err=err, status=status, note=note))
        e = '' if err is None else f'{err:9.2e}'
        lim = '' if limit is None else f'≤{limit:.0e}'
        self.say(f'{status:4s}  {group:6s} {label:52s} {e:>9s} {lim:>7s}  {note}')
        if detail and self.verbose and status in ('FAIL', 'WARN'):
            for line in detail:
                self.say('              ' + line)


def check(rep, group, label, limit, fn, optional=False):
    """fn() -> (err, note[, detail[, status]]). 예외는 FAIL(선택 검사는 WARN)."""
    try:
        res = fn()
    except Exception as ex:
        rep.add(group, label, None, limit, f'예외 {type(ex).__name__}: {str(ex)[:170]}', optional=optional)
        return None
    if res is None:
        return None
    err, note = res[0], res[1]
    detail = res[2] if len(res) > 2 else None
    status = res[3] if len(res) > 3 else None
    rep.add(group, label, err, limit, note, status=status, optional=optional, detail=detail)
    return err


def diff(u, o):
    """비트 단위 비교. 같으면 0, 다르면 최대 |차이| (모양이 다르면 inf)와 처음 다른 표본."""
    u, o = np.asarray(u), np.asarray(o)
    if u.shape != o.shape:
        return float('inf'), f'모양이 다름: 내 것 {u.shape}, 기준 {o.shape}', None
    if np.array_equal(u, o):
        return 0.0, '', None
    if u.dtype.kind not in 'fiub' or o.dtype.kind not in 'fiub':
        return float('inf'), f'값이 다름: 내 것 {u.tolist()}, 기준 {o.tolist()}', None
    U = u.reshape(len(u), -1) if u.ndim else u.reshape(1, 1)
    O = o.reshape(len(o), -1) if o.ndim else o.reshape(1, 1)
    d = np.abs(U.astype(np.float64) - O.astype(np.float64))
    i = int(np.argmax(d.max(axis=1) > 0))
    detail = [f'처음 다른 표본 {i}: 내 것 {U[i].tolist()}', f'               기준 {O[i].tolist()}']
    return float(np.nanmax(d)) if np.isfinite(d).all() else float('inf'), f'처음 다른 표본 {i}', detail


class Worst:
    """비교를 하나씩 더하며 가장 큰 차이만 남긴다 (큰 데이터셋에서 배열을 쌓아 두지 않으려고)."""

    def __init__(self):
        self.best, self.n = (0.0, '비트 단위 같음', None), 0

    def add(self, label, u, o):
        self.n += 1
        err, note, detail = diff(u, o)
        if err > self.best[0]:
            self.best = (err, f'{label}: {note}', detail)


def worst(pairs):
    """[(라벨, 내 것, 기준)] 중 가장 큰 차이."""
    w = Worst()
    for label, u, o in pairs:
        w.add(label, u, o)
    return w.best


def as_pair(out):
    if isinstance(out, dict):
        return out.get('gyro_rad_s', out.get('gyro')), out.get('mag_uT', out.get('mag'))
    return out[0], out[1]


def accepts(fn, name):
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind == p.VAR_KEYWORD for p in params.values())


def frozen(d):
    out = {}
    for k, v in d.items():
        a = np.array(v, copy=True)
        a.setflags(write=False)
        out[k] = a
    return out


def iso(epoch, seconds):
    t = datetime.fromisoformat(epoch.replace('Z', '+00:00')) + timedelta(seconds=seconds)
    return t.isoformat().replace('+00:00', 'Z')


def write_receipts_csv(path, epoch, seconds):
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['received_utc'])
        for s in seconds:
            w.writerow([iso(epoch, s)])


def receipt_seconds(csv_path, epoch):
    """원본과 같은 식: (fromisoformat(received_utc) − epoch).total_seconds()."""
    e = datetime.fromisoformat(epoch.replace('Z', '+00:00'))
    with Path(csv_path).open(newline='', encoding='utf-8') as f:
        return [(datetime.fromisoformat(r['received_utc'].replace('Z', '+00:00')) - e).total_seconds() for r in csv.DictReader(f)]


def plain(x):
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return plain(x.tolist())
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    return x


# ----------------------------------------------------------------------------- 시험 입력
def demo_truth(clean):
    """clean 5키(상대 시각) → sensor_output이 받는 truth 형식."""
    return dict(t_gyro_edges_s=np.r_[0.0, clean['gyro_t_s']], omega_true_BI_B=clean['gyro_true_rad_s'],
                t_mag_s=clean['mag_t_s'], mag_true_B_uT=clean['mag_true_B_uT'], B_I_uT=clean['B_I_uT'])


def ref_window(ref6000, left, right):
    """저장된 원본 6000초 참값에서 [left, right] 구간 (원본 TruthSource.window와 같은 자르기)."""
    g0, g1, m0, m1 = 10 * left, 10 * right, left, right
    out = {}
    for k, v in ref6000.items():
        if k in ('t_gyro_edges_s', 'q_true_wxyz'):
            out[k] = v[g0:g1 + 1]
        elif k == 'omega_true_BI_B':
            out[k] = v[g0:g1]
        else:
            out[k] = v[m0:m1]
    return out


def call_runtime(out):
    """sensor_output 결과에서 4키 dict를 꺼낸다 ((dict, meta) tuple도 받는다)."""
    if isinstance(out, tuple):
        out = out[0]
    if hasattr(out, 'arrays'):
        out = out.arrays()
    return out


# ----------------------------------------------------------------------------- 기준
def test_reference(rep, R):
    clean = dict(np.load(DEMO_CLEAN))

    def demo_bitwise():
        rt, _ = R.simulate(clean, 'BNO086_RAW_REFERENCE', 11, 0)
        with np.load(DEMO_INPUT) as z:
            saved = {k: z[k] for k in z.files}
        return worst([(k, rt.arrays()[k], saved[k]) for k in RUN_KEYS])[:2]
    check(rep, '기준', '패키지 simulate = 0단계 demo_input.npz', 0.0, demo_bitwise)

    def simulate_vs_generator():
        pairs = []
        for name, p in R.noise_cfg['profiles'].items():
            for seed, wid, scale in ((11, 0, 1.0), (5, 4031, 1.0), (11, 3, 0.0)):
                rt, _ = R.simulate(clean, name, seed, wid, scale)
                ref = R.gen.sensor_output(demo_truth(clean), p, *R.rngs(seed, p['rng_id'], wid), scale)
                pairs += [(f'{name[:4]} {seed}/{wid} {k}', rt.arrays()[k], ref[k]) for k in RUNTIME_KEYS]
        err, note, _ = worst(pairs)
        return err, note if err else 'normal(0, σ) = standard_normal·σ, 3 프로파일 × 3 경우'
    check(rep, '기준', '패키지 simulate = 원본 sensor_output (창 RNG)', 0.0, simulate_vs_generator)

    def affine_vs_generator():
        pairs = []
        truth = demo_truth(clean)
        for temp, cfg in R.v5_cfg.items():
            for name in V5_PROFILES:
                p = cfg['profiles'][name]
                res = R.v5.resolve_profile(p)
                exp, ediag = R.v5_sensor_output(truth, p, res, cfg['temperature'], *R.rngs(11, p['rng_id']), 1.0)
                rt, diag, _ = R.simulate_affine_thermal(clean, name, 11, temp)
                pairs += [(f'{temp} {name[:4]} {k}', rt.arrays()[k], exp[k]) for k in RUNTIME_KEYS]
                pairs += [(f'{temp} {name[:4]} {k}', diag[k], ediag[k]) for k in DIAG_KEYS]
        return worst(pairs)[:2]
    check(rep, '기준', '패키지 simulate_affine_thermal = 원본 V5 sensor_output', 0.0, affine_vs_generator)

    def slew_visibility():
        ref6000 = dict(np.load(REF6000))
        w = ref_window(ref6000, 600, 1200)
        p = R.v5_cfg['sinusoid']['profiles']['BNO086_RAW_REFERENCE']
        res = R.v5.resolve_profile(p)
        _, diag = R.v5_sensor_output(w, p, res, R.v5_cfg['sinusoid']['temperature'], *R.rngs(11, p['rng_id'], 1), 1.0)
        g = res['gyro']
        dT = diag['gyro_temperature_C'][:, None] - 25
        bias = np.asarray(g['b0']) + dT * np.asarray(g['kb'])
        part = np.abs(diag['gyro_clean_rad_s'] - bias - w['omega_true_BI_B']).max(axis=1)   # scale + 축 정렬 부분
        slew = diag['gyro_temperature_time_s'] >= 900.0   # 원본 일정: slew 1은 900–1200초
        sg = R.gen.profile_sigmas(R.noise_cfg['profiles']['BNO086_RAW_REFERENCE'])[0]
        return (None, f'BNO V5 scale·축 정렬 오차: slew 중 최대 {np.rad2deg(part[slew].max()):.2e} °/s '
                      f'({part[slew].max() / sg:.2f} σ_g), 태양지향 유지 중 최대 {np.rad2deg(part[~slew].max()):.2e} °/s '
                      f'({part[~slew].max() / sg:.1e} σ_g)', None, 'INFO')
    check(rep, '기준', '원본 6000초 창 1(slew 1 포함)에서 V5 scale·축 정렬 크기', None, slew_visibility)

    def resolve_spec():
        err, note, detail = v5_resolve_matches(R)
        return err, (note if err else 'V5 세 프로파일을 설정 형식으로 옮겨 3.4절 식으로 바꾼 값 = 원본 resolve_profile (b0, s, kb, ks, C, σ)'), detail
    check(rep, '기준', '설정 파일 SI 변환 식 = 원본 V5 resolve_profile', 0.0, resolve_spec)


# ----------------------------------------------------------------------------- 3a 잡음만
def test_3a_noise(rep, U, R):
    g = '3a'
    if U['sensor_output'] is None:
        rep.add(g, 'sensor_output', status='FAIL', note='함수를 찾지 못함 (--name sensor_output=내이름)')
        return
    clean = dict(np.load(DEMO_CLEAN))
    ref6000 = dict(np.load(REF6000))
    cfg = R.noise_cfg['profiles']

    if U['profile_sigmas'] is not None:
        def sigmas():
            pairs = []
            for name, p in cfg.items():
                for scale in (1.0, 0.0, 2.5):
                    mine = as_pair(U['profile_sigmas'](dict(p), scale) if scale != 1.0 else U['profile_sigmas'](dict(p)))
                    ref = R.gen.profile_sigmas(p, scale)
                    pairs += [(f'{name[:4]} ×{scale} σ_g', np.float64(mine[0]), np.float64(ref[0])),
                              (f'{name[:4]} ×{scale} σ_m', np.float64(mine[1]), np.float64(ref[1]))]
            return worst(pairs)[:2]
        check(rep, g, 'profile_sigmas = 원본 profile_sigmas', 0.0, sigmas)
    else:
        rep.add(g, 'profile_sigmas', status='SKIP', note='없음 (선택)')

    if U['sensor_rngs'] is not None:
        def rngs():
            pairs = []
            for seed, rid, wid in ((11, 303, 0), (11, 101, 17), (3, 202, 4031)):
                for kind, (mine, ref) in zip(('gyro', 'Mag'), zip(U['sensor_rngs'](seed, rid, wid), R.rngs(seed, rid, wid))):
                    pairs.append((f'[{seed},{rid},{wid}] {kind}', mine.standard_normal(7), ref.standard_normal(7)))
            err, note, _ = worst(pairs)
            return err, note if err else 'SeedSequence([seed, rng_id, window_id, 1|2]), PCG64'
        check(rep, g, 'sensor_rngs 창 규칙 [seed, rng_id, window_id, 1|2]', 0.0, rngs)

        def rngs_cont():
            pairs = []
            for seed, rid in ((11, 303), (11, 202)):
                for kind, (mine, ref) in zip(('gyro', 'Mag'), zip(U['sensor_rngs'](seed, rid, None), R.rngs(seed, rid))):
                    pairs.append((f'[{seed},{rid}] {kind}', mine.standard_normal(7), ref.standard_normal(7)))
            return worst(pairs)[:2]
        check(rep, g, 'sensor_rngs 연속 규칙 [seed, rng_id, 1|2] (window_id=None)', 0.0, rngs_cont, optional=True)
    else:
        rep.add(g, 'sensor_rngs', status='SKIP', note='없음 (선택). 하네스가 RNG를 만들어 넘긴다')

    def vs_simulate():
        pairs, changed = [], []
        truth = demo_truth(clean)
        for name, p in cfg.items():
            for seed, wid, scale in ((11, 0, 1.0), (11, 7, 1.0), (5, 4031, 1.0), (11, 0, 0.0), (11, 3, 2.5)):
                rt, _ = R.simulate(clean, name, seed, wid, scale)
                t_in = frozen(truth)
                mine = call_runtime(U['sensor_output'](t_in, dict(p), *R.rngs(seed, p['rng_id'], wid), scale))
                pairs += [(f'{name[:4]} seed {seed} 창 {wid} ×{scale} {k}', mine[k], rt.arrays()[k]) for k in RUNTIME_KEYS]
                changed += [k for k in truth if not np.array_equal(t_in[k], truth[k])]
        err, note, detail = worst(pairs)
        if changed:
            return float('inf'), '입력 truth를 바꿈: ' + ', '.join(sorted(set(changed))), detail
        return err, (note if err else '3 프로파일 × 5 경우 (seed, window_id, noise_scale 0/1/2.5)'), detail
    check(rep, g, 'sensor_output = 패키지 simulate (demo clean_input, 90초)', 0.0, vs_simulate)

    def vs_generator_window():
        pairs = []
        w = ref_window(ref6000, 600, 1200)
        for name, p in cfg.items():
            ref = R.gen.sensor_output(w, p, *R.rngs(11, p['rng_id'], 1), 1.0)
            mine = call_runtime(U['sensor_output'](frozen(w), dict(p), *R.rngs(11, p['rng_id'], 1), 1.0))
            pairs += [(f'{name[:4]} {k}', mine[k], ref[k]) for k in RUNTIME_KEYS]
        err, note, detail = worst(pairs)
        return err, note if err else '원본 6000초 창 1 (600–1200초, 전역 시각, slew 1 포함)', detail
    check(rep, g, 'sensor_output = 원본 sensor_output (전역 시각 창)', 0.0, vs_generator_window)


# ----------------------------------------------------------------------------- 3a affine/thermal
def test_3a_affine(rep, U, R):
    g = '3a-aff'
    have = [k for k in ('affine_output', 'apply_clean', 'temperature_at') if U[k] is not None]
    if not have:
        rep.add(g, 'affine/thermal 함수', status='SKIP', note='없음. V5 + 추가 항 모델이면 apply_clean이 필요하다 (수식 문서 3.2, 3.4절)')
        return
    clean = dict(np.load(DEMO_CLEAN))
    ref6000 = dict(np.load(REF6000))
    rng = np.random.default_rng(20261125)

    if U['temperature_at'] is not None:
        def temps():
            t = np.r_[0.0, rng.uniform(0, 3e6, 500), 1500.0, 3000.0, 6000.0]
            pairs = [(temp, U['temperature_at'](t.copy(), dict(cfg['temperature'])), R.v5.temperature_at(t, cfg['temperature']))
                     for temp, cfg in R.v5_cfg.items()]
            return worst(pairs)[:2]
        check(rep, g, 'temperature_at = 원본 (sinusoid, constant25)', 0.0, temps)

    if U['apply_clean'] is not None:
        def clean_part():
            pairs = []
            for name in V5_PROFILES:
                res = R.v5.resolve_profile(R.v5_cfg['sinusoid']['profiles'][name])
                for kind, scale in (('gyro', 1.0), ('mag', 50.0)):
                    x = rng.uniform(-scale, scale, (257, 3))
                    T = rng.uniform(10, 40, 257)
                    pairs.append((f'{name[:4]} {kind}', U['apply_clean'](x.copy(), T.copy(), dict(res[kind]), 25),
                                  R.v5.apply_clean(x, T, res[kind], 25)))
            return worst(pairs)[:2]
        check(rep, g, 'apply_clean = 원본 apply_clean', 0.0, clean_part)

        def identity():
            pairs = []
            for kind, scale in (('gyro', 1.0), ('mag', 50.0)):
                r = R.v5.resolve_profile(R.v5_cfg['sinusoid']['profiles']['BNO086_RAW_REFERENCE'])[kind]
                ident = dict(r, b0=[0.0] * 3, s=[0.0] * 3, kb=[0.0] * 3, ks=[0.0] * 3, C=np.eye(3).tolist())
                x = rng.uniform(-scale, scale, (100, 3))
                pairs.append((kind, U['apply_clean'](x.copy(), rng.uniform(10, 40, 100), ident, 25), x))
            return worst(pairs)[:2]
        check(rep, g, '[affine 검사 2] 계수 0, C = I이면 입력 그대로', 0.0, identity)

        def order():
            worst_mine, gap, msgs = 0.0, 0.0, []
            for name in V5_PROFILES:
                res = R.v5.resolve_profile(R.v5_cfg['sinusoid']['profiles'][name])
                for kind in ('gyro', 'mag'):
                    r = res[kind]
                    x = np.array([[.2, -.4, .8], [.7, .1, -.3]]) if kind == 'gyro' else np.array([[20., -40., 30.], [17., 8., -22.]])
                    T = np.array([40., 10.])
                    dT = T[:, None] - 25
                    gain = 1 + np.asarray(r['s']) + dT * np.asarray(r['ks'])
                    correct = (x @ np.asarray(r['C']).T) * gain + np.asarray(r['b0']) + dT * np.asarray(r['kb'])
                    swapped = (x * gain) @ np.asarray(r['C']).T + np.asarray(r['b0']) + dT * np.asarray(r['kb'])
                    mine = np.asarray(U['apply_clean'](x.copy(), T.copy(), dict(r), 25))
                    scale = max(1.0, float(np.max(np.abs(correct))))
                    e_ok = float(np.max(np.abs(mine - correct))) / scale
                    e_sw = float(np.max(np.abs(mine - swapped))) / scale
                    gap = max(gap, float(np.max(np.abs(correct - swapped))))
                    worst_mine = max(worst_mine, e_ok)
                    if e_sw < e_ok:
                        msgs.append(f'{name[:4]} {kind}: C@D 순서(scale을 먼저 곱함)와 더 가깝다')
            if gap <= 1e-8:
                return float('inf'), f'시험 입력이 두 순서를 구분하지 못함 (차이 {gap:.1e})'
            if msgs:
                return float('inf'), msgs[0]
            return worst_mine, f'D@C와 C@D 차이 {gap:.1e}, 내 값은 D@C 쪽 (상대 오차)'
        check(rep, g, '[affine 검사 3] D(T)·C·x 순서 (C·D(T)·x와 구분)', 1e-12, order)

        def independent():
            worst_e = 0.0
            for name in V5_PROFILES:
                res = R.v5.resolve_profile(R.v5_cfg['sinusoid']['profiles'][name])
                for kind, scale in (('gyro', 1.0), ('mag', 50.0)):
                    r = res[kind]
                    x = rng.uniform(-scale, scale, (50, 3))
                    T = rng.uniform(10, 40, 50)
                    mine = np.asarray(U['apply_clean'](x.copy(), T.copy(), dict(r), 25))
                    ind = np.stack([np.diag(1 + np.asarray(r['s']) + np.asarray(r['ks']) * (t - 25)) @ np.asarray(r['C']) @ v
                                    + np.asarray(r['b0']) + np.asarray(r['kb']) * (t - 25) for v, t in zip(x, T)])
                    worst_e = max(worst_e, float(np.max(np.abs(mine - ind) / np.maximum(np.abs(ind), 1))))
            return worst_e, '표본마다 diag(1 + s + ks·ΔT) @ C @ x + b0 + kb·ΔT (원본 검사와 같은 독립 식)'
        check(rep, g, 'apply_clean = 독립 행렬 식', 1e-14, independent)

    if U['affine_output'] is not None:
        def vs_package():
            pairs = []
            truth = demo_truth(clean)
            for temp, cfg in R.v5_cfg.items():
                for name in V5_PROFILES:
                    p = cfg['profiles'][name]
                    res = R.v5.resolve_profile(p)
                    for scale in (1.0, 0.0):
                        rt, diag, _ = R.simulate_affine_thermal(clean, name, 11, temp, scale)
                        mine = U['affine_output'](frozen(truth), dict(p), res, dict(cfg['temperature']), *R.rngs(11, p['rng_id']), scale)
                        mrt, mdiag = call_runtime(mine[0]), mine[1]
                        pairs += [(f'{temp} {name[:4]} ×{scale} {k}', mrt[k], rt.arrays()[k]) for k in RUNTIME_KEYS]
                        pairs += [(f'{temp} {name[:4]} ×{scale} {k}', mdiag[k], diag[k]) for k in DIAG_KEYS if k in mdiag]
            err, note, detail = worst(pairs)
            return err, note if err else '3 프로파일 × 온도 2 × noise 1/0, runtime 4키 + 진단 6키', detail
        check(rep, g, 'affine_output = 패키지 simulate_affine_thermal (demo)', 0.0, vs_package)

        def vs_v5_window():
            pairs = []
            w = ref_window(ref6000, 600, 1200)
            for temp, cfg in R.v5_cfg.items():
                for name in V5_PROFILES:
                    p = cfg['profiles'][name]
                    res = R.v5.resolve_profile(p)
                    exp, ediag = R.v5_sensor_output(w, p, res, cfg['temperature'], *R.rngs(11, p['rng_id'], 1), 1.0)
                    mine = U['affine_output'](frozen(w), dict(p), res, dict(cfg['temperature']), *R.rngs(11, p['rng_id'], 1), 1.0)
                    pairs += [(f'{temp} {name[:4]} {k}', call_runtime(mine[0])[k], exp[k]) for k in RUNTIME_KEYS]
                    pairs += [(f'{temp} {name[:4]} {k}', mine[1][k], ediag[k]) for k in DIAG_KEYS if k in mine[1]]
            err, note, detail = worst(pairs)
            return err, note if err else '원본 6000초 창 1 (전역 시각: 온도는 전역 중점 시각), slew 1 포함', detail
        check(rep, g, 'affine_output = 원본 V5 sensor_output (전역 시각 창)', 0.0, vs_v5_window)

        def noise_zero():
            msgs, err = [], 0.0
            truth = demo_truth(clean)
            for name in V5_PROFILES:
                cfg = R.v5_cfg['sinusoid']
                p = cfg['profiles'][name]
                res = R.v5.resolve_profile(p)
                rt, diag = U['affine_output'](frozen(truth), dict(p), res, dict(cfg['temperature']), *R.rngs(11, p['rng_id']), 0.0)
                rt = call_runtime(rt)
                e1 = diff(rt['gyro_raw_rad_s'], diag['gyro_clean_rad_s'])[0]
                e2 = diff(rt['mag_raw_uT'], diag['mag_clean_uT'])[0]
                err = max(err, e1, e2)
                if np.array_equal(rt['gyro_raw_rad_s'], clean['gyro_true_rad_s']) or np.array_equal(rt['mag_raw_uT'], clean['mag_true_B_uT']):
                    msgs.append(f'{name[:4]}: noise_scale = 0에서 affine 오차가 사라짐')
            if msgs:
                return float('inf'), msgs[0]
            return err, 'noise_scale = 0이면 raw = clean part이고, 참값과는 다르다'
        check(rep, g, '[affine 검사 1] noise_scale = 0이어도 affine 오차가 남음', 0.0, noise_zero)


# ----------------------------------------------------------------------------- 3a 추가 항 (수식 문서 3.4절)
R_EARTH_M = 6_378_137.0
CONFIG_SCHEMA = 'bee1012-sensor-model-v1'
CONFIG_PATH = ME / 'srcs' / 'configs' / 'sensor_model.jsonc'
GYRO_KEYS = ['noise_asd_deg_s_sqrt_hz', 'b0_deg_s', 'scale_percent', 'kb_deg_s_per_C', 'ks_percent_per_C',
             'slow_bias_sd_deg_s', 'slow_bias_tau_s']
MAG_KEYS = ['noise_rms_uT', 'b0_uT', 'scale_percent', 'kb_uT_per_C', 'ks_percent_per_C', 'slow_bias_sd_uT', 'slow_bias_tau_s',
            'platform_sunlit_uT', 'platform_heater_uT', 'heater_period_s', 'heater_duty', 'heater_phase_s',
            'nonlinear_a2_uT_at_50uT', 'nonlinear_a3_uT_at_50uT']
SCALAR_KEYS = {'noise_asd_deg_s_sqrt_hz', 'noise_rms_uT', 'slow_bias_tau_s', 'heater_period_s', 'heater_duty', 'heater_phase_s'}
EXTRA_NAMES = ['load_sensor_config', 'resolve_sensor_profile', 'sunlit', 'temperature_series', 'slow_bias', 'platform_field',
               'mag_nonlinear', 'gyro_clean', 'mag_clean']
TEST_TEMPERATURE = dict(kind='eclipse_lag', sunlit_C=35.0, eclipse_C=5.0, tau_s=900.0)
TEST_EXTRA = dict(gyro=dict(slow_bias_sd_deg_s=[0.004, 0.003, 0.002], slow_bias_tau_s=1000.0),
                  mag=dict(slow_bias_sd_uT=[0.5, 0.4, 0.3], slow_bias_tau_s=3000.0, platform_sunlit_uT=[1.0, -0.7, 0.4],
                           platform_heater_uT=[0.3, 0.2, -0.5], heater_period_s=1200.0, heater_duty=0.25, heater_phase_s=100.0,
                           nonlinear_a2_uT_at_50uT=[2.0, -1.0, 1.5], nonlinear_a3_uT_at_50uT=[1.0, 0.5, -2.0]))
TOL_TEMP_C, TOL_GYRO, TOL_MAG, TOL_REL, TOL_SI = 1e-9, 1e-12, 1e-9, 1e-12, 1e-15   # °C, rad/s, µT, 상대, SI 변환 상대


def ref_strip_jsonc(text):
    """문자열 밖의 // 부터 줄 끝까지 지운다 (줄바꿈은 남김). 문자열 안의 역슬래시 다음 글자는 그대로 둔다."""
    out, i, n, inside = [], 0, len(text), False
    while i < n:
        c = text[i]
        if inside:
            out.append(c)
            if c == '\\' and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if c == '"':
                inside = False
            i += 1
            continue
        if c == '"':
            inside = True
            out.append(c)
        elif c == '/' and i + 1 < n and text[i + 1] == '/':
            j = text.find('\n', i)
            i = n if j < 0 else j
            continue
        else:
            out.append(c)
        i += 1
    return ''.join(out)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)


def ref_config_problems(cfg):
    """수식 문서 3.4절 파싱 규칙 4의 검사. 문제 목록(비면 통과)."""
    bad = []
    if cfg.get('schema') != CONFIG_SCHEMA:
        bad.append(f'schema {cfg.get("schema")!r}')
    if not _is_num(cfg.get('reference_C')):
        bad.append('reference_C')
    t = cfg.get('temperature')
    if not isinstance(t, dict) or set(t) != {'kind', 'sunlit_C', 'eclipse_C', 'tau_s'} or t.get('kind') != 'eclipse_lag' \
            or not all(_is_num(t.get(k)) for k in ('sunlit_C', 'eclipse_C', 'tau_s')) or not t['tau_s'] > 0:
        bad.append('temperature (kind eclipse_lag, sunlit_C, eclipse_C, tau_s > 0)')
    profiles = cfg.get('profiles')
    if not isinstance(profiles, dict) or not profiles:
        return bad + ['profiles']
    ids = []
    for n, p in profiles.items():
        if not isinstance(p, dict) or set(p) != {'enabled', 'rng_id', 'gyro', 'mag'}:
            bad.append(f'{n}: 키 {sorted(p) if isinstance(p, dict) else p}')
            continue
        if not isinstance(p['enabled'], bool):
            bad.append(f'{n}.enabled')
        if type(p['rng_id']) is not int:
            bad.append(f'{n}.rng_id')
        ids.append(p['rng_id'])
        for kind, keys in (('gyro', GYRO_KEYS), ('mag', MAG_KEYS)):
            d = p[kind]
            cross = [k for k in d if k in ('cross_percent', 'cross_deg')]
            if len(cross) != 1:
                bad.append(f'{n}.{kind}: cross_percent와 cross_deg 중 하나만')
            extra = set(d) - set(keys) - {'cross_percent', 'cross_deg', 'use_temperature'}
            missing = set(keys) - set(d)
            if extra or missing:
                bad.append(f'{n}.{kind}: 모르는 키 {sorted(extra)}, 없는 키 {sorted(missing)}')
            for k, v in d.items():
                if k == 'use_temperature':
                    if not isinstance(v, bool):
                        bad.append(f'{n}.{kind}.use_temperature: true/false가 아님')
                    continue
                if v is None:
                    continue
                if k in SCALAR_KEYS:
                    if not _is_num(v):
                        bad.append(f'{n}.{kind}.{k}: 수가 아님')
                elif not (isinstance(v, list) and len(v) == 3 and all(_is_num(x) for x in v)):
                    bad.append(f'{n}.{kind}.{k}: 길이 3인 수 목록이 아님')
    if len(ids) != len(set(ids)):
        bad.append('rng_id가 겹침')
    return bad


def ref_load_config(path):
    cfg = json.loads(ref_strip_jsonc(Path(path).read_text(encoding='utf-8')))
    bad = ref_config_problems(cfg)
    if bad:
        raise ValueError('설정 파일 검사: ' + '; '.join(bad))
    return cfg


def config_nulls(p):
    return [f'{kind}.{k}' for kind in ('gyro', 'mag') for k, v in p[kind].items() if v is None]


def with_temperature_flags(cfg):
    """use_temperature가 없는 센서에 기본값 true를 채운 사본 (2026-11-26 사용자가 더한 선택 키. 없으면 예전 모델과 같다)."""
    out = json.loads(json.dumps(plain(cfg)))
    for p in out.get('profiles', {}).values():
        for kind in ('gyro', 'mag'):
            if isinstance(p.get(kind), dict):
                p[kind].setdefault('use_temperature', True)
    return out


def temperature_terms(c):
    """V5 계수 dict. use_temperature가 false이면 kb·ΔT와 ks·ΔT만 끈다 (kb = ks = 0과 같은 값)."""
    if c.get('use_temperature', True):
        return c
    return dict(c, kb=[0.0] * 3, ks=[0.0] * 3)


def ref_resolve(p):
    """설정의 프로파일 하나 → SI (수식 문서 3.4절 'SI로 바꾸기'). null이 있으면 ValueError."""
    nulls = config_nulls(p)
    if nulls:
        raise ValueError('미확정(null): ' + ', '.join(nulls))
    out = {}
    for kind, b0k, kbk, factor in (('gyro', 'b0_deg_s', 'kb_deg_s_per_C', np.pi / 180), ('mag', 'b0_uT', 'kb_uT_per_C', None)):
        d = p[kind]
        b0, kb = np.asarray(d[b0k], float), np.asarray(d[kbk], float)
        if factor is not None:
            b0, kb = b0 * factor, kb * factor
        cross = np.asarray(d['cross_percent'], float) / 100 if 'cross_percent' in d else np.tan(np.deg2rad(np.asarray(d['cross_deg'], float)))
        C = np.eye(3)
        C[0, 1], C[0, 2], C[1, 2] = cross
        out[kind] = dict(b0=b0.tolist(), s=(np.asarray(d['scale_percent'], float) / 100).tolist(), kb=kb.tolist(),
                         ks=(np.asarray(d['ks_percent_per_C'], float) / 100).tolist(), C=C.tolist(),
                         use_temperature=bool(d.get('use_temperature', True)))
    g, m = p['gyro'], p['mag']
    out.update(sigma_gyro_rad_s=float(np.deg2rad(g['noise_asd_deg_s_sqrt_hz']) * np.sqrt(5)), sigma_mag_uT=float(m['noise_rms_uT']),
               gyro_slow_bias_sd_rad_s=(np.asarray(g['slow_bias_sd_deg_s'], float) * (np.pi / 180)).tolist(),
               gyro_slow_bias_tau_s=float(g['slow_bias_tau_s']),
               mag_slow_bias_sd_uT=np.asarray(m['slow_bias_sd_uT'], float).tolist(), mag_slow_bias_tau_s=float(m['slow_bias_tau_s']),
               platform_sunlit_uT=np.asarray(m['platform_sunlit_uT'], float).tolist(),
               platform_heater_uT=np.asarray(m['platform_heater_uT'], float).tolist(),
               heater_period_s=float(m['heater_period_s']), heater_duty=float(m['heater_duty']), heater_phase_s=float(m['heater_phase_s']),
               nonlinear_a2=(np.asarray(m['nonlinear_a2_uT_at_50uT'], float) / 50 ** 2).tolist(),
               nonlinear_a3=(np.asarray(m['nonlinear_a3_uT_at_50uT'], float) / 50 ** 3).tolist())
    return out


SI_KEYS = ['sigma_gyro_rad_s', 'sigma_mag_uT', 'gyro_slow_bias_sd_rad_s', 'gyro_slow_bias_tau_s', 'mag_slow_bias_sd_uT',
           'mag_slow_bias_tau_s', 'platform_sunlit_uT', 'platform_heater_uT', 'heater_period_s', 'heater_duty', 'heater_phase_s',
           'nonlinear_a2', 'nonlinear_a3']


def ref_sunlit(r, sun):
    """원통 그림자. 햇빛이면 True."""
    r, sun = np.asarray(r, float), np.asarray(sun, float)
    s = sun / np.linalg.norm(sun, axis=1, keepdims=True)
    p = np.sum(r * s, axis=1)
    perp = np.linalg.norm(r - p[:, None] * s, axis=1)
    return ~((p < 0) & (perp < R_EARTH_M))


def ref_temperature(sunlit, cfg, T0=None):
    """S[L … L+n] → (T_g (10n,), T_m (n,), T[L+n]). T0는 앞 덩어리에서 넘어온 T[L]."""
    S = np.asarray(sunlit, bool)
    n = len(S) - 1
    Tt = [float(cfg['sunlit_C']) if s else float(cfg['eclipse_C']) for s in S]
    e1 = float(np.exp(-1.0 / cfg['tau_s']))
    T = [Tt[0] if T0 is None else float(T0)]
    for k in range(n):
        T.append(Tt[k] + (T[k] - Tt[k]) * e1)
    T, Tt = np.array(T), np.array(Tt)
    eu = np.exp(-((np.arange(10) + 0.5) / 10) / cfg['tau_s'])
    Tg = (Tt[:n, None] + (T[:n, None] - Tt[:n, None]) * eu[None, :]).reshape(-1)
    return Tg, T[1:], T[-1]


def ref_slow_bias(n, dt, sd, tau, rng, previous=None):
    """1차 Gauss–Markov. previous가 없으면 z0를 먼저 뽑는다."""
    from scipy.signal import lfilter
    sd = np.asarray(sd, float)
    phi = float(np.exp(-dt / tau))
    q = sd * np.sqrt(1 - phi * phi)
    prev = sd * rng.standard_normal(3) if previous is None else np.asarray(previous, float)
    w = rng.standard_normal((n, 3))
    return lfilter([1.0], [1.0, -phi], q * w, axis=0, zi=(phi * prev)[None, :])[0]


def ref_heater(t, si):
    t = np.asarray(t, float)
    return np.mod(t - si['heater_phase_s'], si['heater_period_s']) < si['heater_duty'] * si['heater_period_s']


def ref_platform(t, sunlit, si, offset=0):
    """정수 시각 t의 자체 자기장. sunlit[k − offset]가 시각 k의 햇빛 여부."""
    t = np.asarray(t)
    k = np.round(t).astype(int) - offset
    s = np.asarray(sunlit, bool)[k].astype(float)[:, None]
    h = ref_heater(t, si).astype(float)[:, None]
    return s * np.asarray(si['platform_sunlit_uT'], float) + h * np.asarray(si['platform_heater_uT'], float)


def ref_nonlinear(B, si):
    B = np.asarray(B, float)
    return np.asarray(si['nonlinear_a2'], float) * B ** 2 + np.asarray(si['nonlinear_a3'], float) * B ** 3


def ref_gyro_clean(R, w, Tg, bg, si):
    return R.v5.apply_clean(w, Tg, temperature_terms(si['gyro']), 25) + bg


def ref_mag_clean(R, mB, Tm, bm, mp, si):
    Bs = mB + mp
    return R.v5.apply_clean(Bs, Tm, temperature_terms(si['mag']), 25) + ref_nonlinear(Bs, si) + bm


def model_raw(R, cfg, seed, sunlit, records, truth_of, D, on_window, block_s=86_400):
    """V5 + 추가 항의 기준 raw를 enabled 프로파일, 창마다 on_window(r, 프로파일, gyro_raw, mag_raw)로 넘긴다.

    cfg는 설정 파일 전체(파싱한 dict). 전역 과정(온도, 느린 바이어스)은 덩어리(기본 하루)마다 상태를 넘기며 만든다.
    sunlit은 S[0 … D]. 창은 한 덩어리 안에 있어야 한다. 꼬리 창은 원본 규칙대로 겹친 부분을 앞 창 raw에서 복사한다.
    """
    prof = {n: p for n, p in cfg['profiles'].items() if p['enabled']}
    names = list(prof)
    si = {n: ref_resolve(prof[n]) for n in names}
    gens = {n: [np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, prof[n]['rng_id'], k]))) for k in (3, 4)] for n in names}
    prev = {n: [None, None] for n in names}
    block = D if D <= 2 * block_s else block_s
    todo = sorted(records, key=lambda r: r['id'])
    done, last, T_last = set(), {}, None
    for L in range(0, D, block):
        Rr = min(D, L + block)
        Tg, Tm, T_last = ref_temperature(sunlit[L:Rr + 1], cfg['temperature'], T_last)
        proc = {}
        for n in names:
            x = si[n]
            bg = ref_slow_bias(10 * (Rr - L), 0.1, x['gyro_slow_bias_sd_rad_s'], x['gyro_slow_bias_tau_s'], gens[n][0], prev[n][0])
            bm = ref_slow_bias(Rr - L, 1.0, x['mag_slow_bias_sd_uT'], x['mag_slow_bias_tau_s'], gens[n][1], prev[n][1])
            prev[n] = [bg[-1], bm[-1]]
            proc[n] = (bg, bm, ref_platform(np.arange(L + 1, Rr + 1), sunlit, x))
        for r in todo:
            if r['id'] in done or not (L <= r['start_s'] and r['end_s'] <= Rr):
                continue
            s, e = r['start_s'] - L, r['end_s'] - L
            tr = truth_of(r)
            for n in names:
                bg, bm, mp = proc[n]
                gc = ref_gyro_clean(R, tr['omega_true_BI_B'], Tg[10 * s:10 * e], bg[10 * s:10 * e], si[n])
                mc = ref_mag_clean(R, tr['mag_true_B_uT'], Tm[s:e], bm[s:e], mp[s:e], si[n])
                rg, rm = R.rngs(seed, prof[n]['rng_id'], r['id'])
                graw = gc + rg.standard_normal(gc.shape) * si[n]['sigma_gyro_rad_s']
                mraw = mc + rm.standard_normal(mc.shape) * si[n]['sigma_mag_uT']
                if 'tail_overlap_s' in r:
                    ov = r['tail_overlap_s']
                    pg, pm = last[(r['id'] - 1, n)]   # 원본처럼 앞 창이 저장된 창이어야 한다
                    graw[:10 * ov], mraw[:ov] = pg[-10 * ov:], pm[-ov:]
                last[(r['id'], n)] = (graw, mraw)
                on_window(r, n, graw, mraw)
            for key in [k for k in last if k[0] < r['id'] - 1]:
                del last[key]
            done.add(r['id'])
    missing = [r['id'] for r in todo if r['id'] not in done]
    if missing:
        raise ValueError(f'하루 덩어리 경계를 넘는 창: {missing[:5]}')


V5_NAME = {'MTI2_COMMON_SPEC': 'MTI2_V5_SPEC'}


def config_from_v5(R, zero):
    """하네스 시험 설정 (수식 문서 3.4절 형식).

    잡음 프로파일 3개와 같은 이름·rng_id·ASD·RMS. V5 부분은 패키지 V5 profiles.json의 축별 값(selection.values) 그대로,
    추가 항은 TEST_EXTRA. zero면 모두 0(C = I)이라 잡음만 모델과 같다. null이 든 꺼진 프로파일 하나를 붙인다.
    """
    base = R.v5_cfg['sinusoid']['profiles']
    keymap = dict(gyro=dict(b0='b0_deg_s', scale='scale_percent', kb='kb_deg_s_per_C', ks='ks_percent_per_C'),
                  mag=dict(b0='b0_uT', scale='scale_percent', kb='kb_uT_per_C', ks='ks_percent_per_C'))
    out = dict(schema=CONFIG_SCHEMA, reference_C=25, temperature=dict(TEST_TEMPERATURE), profiles={})
    for name, p in R.noise_cfg['profiles'].items():
        src = base[V5_NAME.get(name, name)]
        q = dict(enabled=True, rng_id=p['rng_id'], gyro=dict(noise_asd_deg_s_sqrt_hz=p['gyro_asd_deg_s_sqrt_hz']),
                 mag=dict(noise_rms_uT=p['mag_output_rms_uT']))
        for kind in ('gyro', 'mag'):
            for k, key in keymap[kind].items():
                q[kind][key] = [0.0] * 3 if zero else [float(v) for v in src[kind][k]['selection']['values']]
            unit = src[kind]['cross']['source_spec']['unit']
            ck = 'cross_percent' if zero or unit == 'percent' else 'cross_deg'
            q[kind][ck] = [0.0] * 3 if zero else [float(v) for v in src[kind]['cross']['selection']['values']]
            for key, v in TEST_EXTRA[kind].items():
                q[kind][key] = (([0.0] * 3 if isinstance(v, list) else (0.0 if key in ('heater_duty', 'heater_phase_s') else v))
                                if zero else json.loads(json.dumps(v)))
        out['profiles'][name] = q
    off = json.loads(json.dumps(out['profiles']['MTI2_COMMON_SPEC']))
    off.update(enabled=False, rng_id=999)
    off['gyro']['noise_asd_deg_s_sqrt_hz'] = None
    off['mag']['b0_uT'] = None
    out['profiles']['HARNESS_DISABLED'] = off
    assert not ref_config_problems(out), ref_config_problems(out)
    return out


def v5_resolve_matches(R):
    """패키지 V5 세 프로파일을 설정 형식으로 옮겨 ref_resolve한 값이 원본 resolve_profile과 비트 단위로 같은지."""
    cfg = config_from_v5(R, False)
    pairs = []
    for name in R.noise_cfg['profiles']:
        mine = ref_resolve(cfg['profiles'][name])
        orig = R.v5.resolve_profile(R.v5_cfg['sinusoid']['profiles'][V5_NAME.get(name, name)])
        for kind in ('gyro', 'mag'):
            pairs += [(f'{name[:4]} {kind} {k}', np.asarray(mine[kind][k]), np.asarray(orig[kind][k])) for k in ('b0', 's', 'kb', 'ks', 'C')]
        sg, sm = R.gen.profile_sigmas(R.noise_cfg['profiles'][name])
        pairs += [(f'{name[:4]} σ_g', np.float64(mine['sigma_gyro_rad_s']), np.float64(sg)), (f'{name[:4]} σ_m', np.float64(mine['sigma_mag_uT']), np.float64(sm))]
    return worst(pairs)


def test_config_file(rep, U, path):
    """실제 설정 파일(기본 srcs\\configs\\sensor_model.jsonc)을 하네스 규칙으로 읽고, 내 load/resolve와 맞춰 본다."""
    g = '설정'
    path = Path(path)
    if not path.is_file():
        rep.add(g, f'설정 파일 {path.name}', status='SKIP', note=f'없음: {path}')
        return
    try:
        cfg = ref_load_config(path)
    except Exception as e:
        rep.add(g, f'설정 파일 {path.name} (하네스 규칙)', status='FAIL', note=f'{type(e).__name__}: {e}'[:220])
        return
    rows = []
    for n, p in cfg['profiles'].items():
        nulls = config_nulls(p)
        if p['enabled'] and nulls:
            rep.add(g, f'{n}: enabled인데 미확정(null)', status='FAIL', note=', '.join(nulls)[:200])
            continue
        if p['enabled']:
            si = ref_resolve(p)
            rows.append(f'{n} (σ_g {si["sigma_gyro_rad_s"]:.3e} rad/s, σ_m {si["sigma_mag_uT"]:.3f} µT)')
        else:
            rows.append(f'{n} 꺼짐 (null {len(nulls)}개)')
    rep.add(g, f'설정 파일 {path.name} (하네스 규칙으로 읽음)', status='INFO', note='; '.join(rows))
    if U['load_sensor_config'] is not None:
        def same_parse():
            got = U['load_sensor_config'](str(path))
            same = with_temperature_flags(got) == with_temperature_flags(cfg)
            return (0.0, '하네스 파싱 결과와 같음') if same else (float('inf'), '하네스 파싱 결과와 다름')
        check(rep, g, 'load_sensor_config(실제 설정 파일)', 0.0, same_parse)
        if U['resolve_sensor_profile'] is not None:
            def same_resolve():
                worst_e, note = 0.0, '비트 단위 같음'
                for n, p in cfg['profiles'].items():
                    if not p['enabled']:
                        continue
                    mine, ref = U['resolve_sensor_profile'](json.loads(json.dumps(p))), ref_resolve(p)
                    for k in ['gyro', 'mag'] + SI_KEYS:
                        sub = [(mine[k][x], ref[k][x]) for x in ('b0', 's', 'kb', 'ks', 'C')] if k in ('gyro', 'mag') else [(mine[k], ref[k])]
                        for u, o in sub:
                            u, o = np.asarray(u, float), np.asarray(o, float)
                            e = float(np.max(np.abs(u - o)) / max(float(np.max(np.abs(o))), 1e-300)) if u.shape == o.shape else float('inf')
                            if e > worst_e:
                                worst_e, note = e, f'{n} {k}'
                return worst_e, note
            check(rep, g, 'resolve_sensor_profile(실제 설정 파일, enabled)', TOL_SI, same_resolve)


def synthetic_env(n):
    """β = 0인 원궤도(주기 5770초, 고도 약 570 km)와 거의 고정된 태양 방향. 행 k = 시각 k초."""
    t = np.arange(n, dtype=float)
    u, inc = 2 * np.pi * t / 5770.0, np.deg2rad(97.7)
    r = 6.95e6 * np.c_[np.cos(u), np.sin(u) * np.cos(inc), np.sin(u) * np.sin(inc)]
    a = 2e-7 * t
    sun = 1.496e11 * np.c_[np.cos(a), np.sin(a) * 0.917, np.sin(a) * 0.398]
    return r, sun


def test_3a_extra(rep, U, R):
    g = '3a-ext'
    have = [k for k in EXTRA_NAMES if U[k] is not None]
    if not have:
        rep.add(g, '추가 항 함수', status='SKIP', note='없음 (수식 문서 3.4절의 ' + ', '.join(EXTRA_NAMES) + ')')
        return
    rep.add(g, '추가 항 함수', status='INFO', note=f'있음 {len(have)}/{len(EXTRA_NAMES)}: ' + ', '.join(have))
    rng = np.random.default_rng(20261126)
    n_env = 20_001
    r_env, sun_env = synthetic_env(n_env)
    r_rand = rng.uniform(-7.5e6, 7.5e6, (3000, 3))
    sun_rand = rng.normal(size=(3000, 3)) * 1.496e11
    S = ref_sunlit(r_env, sun_env)
    D = n_env - 1
    cfg = config_from_v5(R, False)
    si = ref_resolve(cfg['profiles']['BNO086_RAW_REFERENCE'])

    def rel(u, o):
        u, o = np.asarray(u, float), np.asarray(o, float)
        if u.shape != o.shape:
            return float('inf'), f'모양이 다름: 내 것 {u.shape}, 기준 {o.shape}', None
        err, note, detail = diff(u, o)
        return err / max(1e-300, float(np.max(np.abs(o)))), (note if err else '비트 단위 같음'), detail

    if U['load_sensor_config'] is not None:
        def load_check():
            text = json.dumps(cfg, indent=2, ensure_ascii=False).split('\n')
            lines = ['// 시험용 설정 (하네스가 만든 것)', '//{"schema": "주석 안의 가짜 JSON"}']
            for j, line in enumerate(text):
                lines.append(line + ('   // 줄 끝 주석 "따옴표" // 두 번' if j % 3 == 1 else ''))
                if j == 0:
                    lines += ['  "note_url": "http://example.com//a//b", // 문자열 안의 //는 남아야 한다',
                              '  "note_quote": "say \\"hi\\" // not a comment \\\\", // 이스케이프',
                              '  // 문자열 밖 한 줄 주석']
            path = Path(tempfile.mkdtemp(prefix='stage3_cfg_')) / 'tricky.jsonc'
            path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
            want = ref_load_config(path)
            got = U['load_sensor_config'](str(path))
            if with_temperature_flags(got) != with_temperature_flags(want):
                diffk = [k for k in set(want) | set(got) if plain(want.get(k)) != plain(got.get(k))]
                return float('inf'), f'파싱 결과가 다름 (키 {sorted(diffk)[:4]})', [f'note_url 내 것 {got.get("note_url")!r}, 기준 {want.get("note_url")!r}',
                                                                                f'note_quote 내 것 {got.get("note_quote")!r}, 기준 {want.get("note_quote")!r}']
            bad_path = path.with_name('unknown_key.jsonc')
            bad = json.loads(json.dumps(cfg))
            bad['profiles']['MTI2_COMMON_SPEC']['mag']['b0_ut'] = [0.0, 0.0, 0.0]   # 오타 키
            bad_path.write_text(json.dumps(bad), encoding='utf-8')
            try:
                U['load_sensor_config'](str(bad_path))
            except Exception:
                return 0.0, '줄 주석·줄 끝 주석 지움, 문자열 안의 //와 이스케이프 보존, 오타 키(b0_ut) 거부'
            return float('inf'), '모르는 키(b0_ut, 오타)가 든 설정을 거부하지 않음'
        check(rep, g, 'load_sensor_config = JSONC 파싱·검사', 0.0, load_check)

    if U['resolve_sensor_profile'] is not None:
        def resolve_check():
            pairs = []
            for name, p in cfg['profiles'].items():
                if not p['enabled']:
                    continue
                mine, ref = U['resolve_sensor_profile'](json.loads(json.dumps(p))), ref_resolve(p)
                for kind in ('gyro', 'mag'):
                    pairs += [(f'{name[:4]} {kind}.{k}', np.asarray(mine[kind][k], float), np.asarray(ref[kind][k], float)) for k in ('b0', 's', 'kb', 'ks', 'C')]
                pairs += [(f'{name[:4]} {k}', np.asarray(mine[k], float), np.asarray(ref[k], float)) for k in SI_KEYS]
            err = 0.0
            note, detail = '비트 단위 같음', None
            for label, u, o in pairs:
                e, n_, d_ = rel(u, o) if np.any(o) else (diff(u, o)[0], diff(u, o)[1], diff(u, o)[2])
                if e > err:
                    err, note, detail = e, f'{label}: {n_}', d_
            try:
                U['resolve_sensor_profile'](json.loads(json.dumps(cfg['profiles']['HARNESS_DISABLED'])))
                return float('inf'), 'null(미확정)이 든 프로파일에서 ValueError가 나지 않음'
            except ValueError:
                pass
            return err, note + ('' if err else '; null이 든 프로파일은 ValueError'), detail
        check(rep, g, 'resolve_sensor_profile = SI 변환 (null이면 ValueError)', TOL_SI, resolve_check)

    if U['sunlit'] is not None:
        def sun_check():
            pairs = [('합성 궤도', np.asarray(U['sunlit'](r_env.copy(), sun_env.copy()), bool), S),
                     ('무작위 위치·태양 방향', np.asarray(U['sunlit'](r_rand.copy(), sun_rand.copy()), bool), ref_sunlit(r_rand, sun_rand))]
            for label, u, o in pairs:
                if u.shape != o.shape:
                    return float('inf'), f'{label}: 모양 {u.shape} / 기준 {o.shape}'
                bad = int(np.sum(u != o))
                if bad:
                    i = int(np.argmax(u != o))
                    return float(bad), f'{label}: 다른 행 {bad}개 (처음 {i}: 내 것 {bool(u[i])}, 기준 {bool(o[i])})'
            return 0.0, f'원통 그림자, 합성 궤도 {n_env}행(그림자 {1 - S.mean():.1%}) + 무작위 3000행'
        check(rep, g, 'sunlit = 원통 그림자 (R_E 6,378,137 m)', 0.0, sun_check)

    if U['temperature_series'] is not None:
        Tg_ref, Tm_ref, _ = ref_temperature(S, TEST_TEMPERATURE)

        def temp_check():
            out = U['temperature_series'](S.copy(), dict(TEST_TEMPERATURE))
            Tg, Tm = np.asarray(out[0], float), np.asarray(out[1], float)
            err, note, detail = worst([('T_g (gyro 구간 중점)', Tg, Tg_ref), ('T_m (Mag 시각)', Tm, Tm_ref)])
            return err, (note if err else f'T_g {len(Tg_ref)}개, T_m {len(Tm_ref)}개, 범위 {Tm_ref.min():.2f}–{Tm_ref.max():.2f} °C'), detail
        check(rep, g, 'temperature_series = 그림자 1차 지연 (중점, 정수 시각)', TOL_TEMP_C, temp_check)

    if U['slow_bias'] is not None:
        def gm_check():
            pairs = []
            for label, n, dt, sd, tau, rid, sid in (('gyro', 12_345, 0.1, np.asarray(si['gyro_slow_bias_sd_rad_s'], float), 1000.0, 303, 3),
                                                    ('Mag', 7_001, 1.0, np.asarray(si['mag_slow_bias_sd_uT'], float), 3000.0, 202, 4)):
                mk = lambda: np.random.Generator(np.random.PCG64(np.random.SeedSequence([11, rid, sid])))
                ref = ref_slow_bias(n, dt, sd, tau, mk())
                mine = np.asarray(U['slow_bias'](n, dt, sd.copy(), tau, mk()), float)
                pairs.append((f'{label} 한 번에', mine, ref))
                gen_c, parts, prev_row = mk(), [], None
                for m in (1, 999, 5000, n - 6000):
                    part = np.asarray(U['slow_bias'](m, dt, sd.copy(), tau, gen_c, previous=prev_row), float)
                    parts.append(part)
                    prev_row = part[-1].copy()
                pairs.append((f'{label} 1/999/5000/나머지로 나눠', np.concatenate(parts), ref))
            err, note, detail = worst(pairs)
            scale = max(float(np.max(np.abs(p[2]))) for p in pairs)
            return err / scale, (note if err else 'gyro [11, 303, 3], Mag [11, 202, 4]: 한 번에 = 나눠 만든 것 = 기준'), detail
        check(rep, g, 'slow_bias = 1차 Gauss–Markov (z0 먼저, 나눠 만들기)', TOL_REL, gm_check)

    if U['platform_field'] is not None:
        def plat_check():
            t = np.arange(1, D + 1)
            return rel(U['platform_field'](t.copy(), S.copy(), json.loads(json.dumps(si))), ref_platform(t, S, si))[:2]
        check(rep, g, 'platform_field = S·v_sun + H·v_heater', TOL_REL, plat_check)

    if U['mag_nonlinear'] is not None:
        def nl_check():
            B = rng.uniform(-50, 50, (2000, 3))
            return rel(U['mag_nonlinear'](B.copy(), json.loads(json.dumps(si))), ref_nonlinear(B, si))[:2]
        check(rep, g, 'mag_nonlinear = a2·B² + a3·B³ (50 µT 기준)', TOL_REL, nl_check)

    v5p = ref_resolve(cfg['profiles']['MTI2_COMMON_SPEC'])
    v5p0 = dict(v5p, nonlinear_a2=[0.0] * 3, nonlinear_a3=[0.0] * 3)
    nn = 3000
    w = rng.uniform(-1e-3, 1e-3, (10 * nn, 3))
    Tg = rng.uniform(5, 35, 10 * nn)
    bg = rng.normal(0, 1e-4, (10 * nn, 3))
    mB = rng.uniform(-45, 45, (nn, 3))
    Tm = rng.uniform(5, 35, nn)
    bm = rng.normal(0, 0.5, (nn, 3))
    mp = rng.normal(0, 1.0, (nn, 3))
    if U['gyro_clean'] is not None:
        def gclean():
            zero = U['gyro_clean'](w.copy(), Tg.copy(), np.zeros_like(bg), json.loads(json.dumps(v5p)))
            e0 = diff(zero, R.v5.apply_clean(w, Tg, v5p['gyro'], 25))
            if e0[0]:
                return e0[0], '바이어스 0에서 원본 apply_clean과 다름: ' + e0[1], e0[2]
            return rel(U['gyro_clean'](w.copy(), Tg.copy(), bg.copy(), json.loads(json.dumps(v5p))), ref_gyro_clean(R, w, Tg, bg, v5p))
        check(rep, g, 'gyro_clean = V5 + b_g (b_g = 0이면 원본과 비트 단위)', TOL_REL, gclean)
    if U['mag_clean'] is not None:
        def mclean():
            zero = U['mag_clean'](mB.copy(), Tm.copy(), np.zeros_like(bm), np.zeros_like(mp), json.loads(json.dumps(v5p0)))
            e0 = diff(zero, R.v5.apply_clean(mB, Tm, v5p['mag'], 25))
            if e0[0]:
                return e0[0], '추가 항 0에서 원본 apply_clean과 다름: ' + e0[1], e0[2]
            mine = U['mag_clean'](mB.copy(), Tm.copy(), bm.copy(), mp.copy(), json.loads(json.dumps(v5p)))
            err, note, detail = rel(mine, ref_mag_clean(R, mB, Tm, bm, mp, v5p))
            after = R.v5.apply_clean(mB, Tm, v5p['mag'], 25) + mp + ref_nonlinear(mB + mp, v5p) + bm
            if err > TOL_REL and diff(np.asarray(mine, float), after)[0] < 1e-9:
                note = '자체 자기장을 V5 뒤에 더한 값과 같다 (B_s = m_B + m_p를 V5에 넣어야 한다)'
            return err, note if err else '추가 항 0이면 원본 apply_clean과 비트 단위, 모두 넣으면 기준 식과 같음', detail
        check(rep, g, 'mag_clean = V5(m_B + m_p) + f + b_m', TOL_REL, mclean)

    # use_temperature (2026-11-26 사용자가 더한 선택 키): false이면 kb·ΔT, ks·ΔT만 0. 없으면 true
    if U['gyro_clean'] is not None or U['mag_clean'] is not None or U['resolve_sensor_profile'] is not None:
        def temp_flag():
            p = json.loads(json.dumps(cfg['profiles']['MTI2_COMMON_SPEC']))
            p['gyro']['use_temperature'] = False
            p['mag']['use_temperature'] = False
            off_si = ref_resolve(p)
            parts, worst_e, worst_note, detail = [], 0.0, '', None
            if U['resolve_sensor_profile'] is not None:
                mine = U['resolve_sensor_profile'](json.loads(json.dumps(p)))
                for kind in ('gyro', 'mag'):
                    if mine[kind].get('use_temperature', True) is not False:
                        return float('inf'), f'resolve_sensor_profile: {kind}의 use_temperature false가 SI 계수에 남지 않음'
                    for k in ('kb', 'ks'):
                        if diff(np.asarray(mine[kind][k], float), np.asarray(off_si[kind][k], float))[0]:
                            return float('inf'), f'resolve_sensor_profile: use_temperature false에서 {kind}.{k} 값이 바뀜 (보존해야 함)'
                parts.append('resolve가 플래그를 넘기고 kb·ks 값은 보존')
            if U['gyro_clean'] is not None:
                ref_off = ref_gyro_clean(R, w, Tg, bg, off_si)
                size = float(np.max(np.abs(ref_off - ref_gyro_clean(R, w, Tg, bg, v5p))))
                e, n_, d_ = rel(U['gyro_clean'](w.copy(), Tg.copy(), bg.copy(), json.loads(json.dumps(off_si))), ref_off)
                parts.append(f'gyro_clean (온도 항 크기 {size:.1e} rad/s)')
                if e > worst_e:
                    worst_e, worst_note, detail = e, 'gyro_clean: ' + n_, d_
            if U['mag_clean'] is not None:
                ref_off = ref_mag_clean(R, mB, Tm, bm, mp, off_si)
                size = float(np.max(np.abs(ref_off - ref_mag_clean(R, mB, Tm, bm, mp, v5p))))
                e, n_, d_ = rel(U['mag_clean'](mB.copy(), Tm.copy(), bm.copy(), mp.copy(), json.loads(json.dumps(off_si))), ref_off)
                parts.append(f'mag_clean (온도 항 크기 {size:.1e} µT)')
                if e > worst_e:
                    worst_e, worst_note, detail = e, 'mag_clean: ' + n_, d_
            return worst_e, (worst_note if worst_e else 'false이면 kb·ΔT, ks·ΔT만 0: ' + ', '.join(parts)), detail
        check(rep, g, 'use_temperature false = 온도 항(kb·ΔT, ks·ΔT)만 끔', TOL_REL, temp_flag)


# ----------------------------------------------------------------------------- 3b split
TAIL_MODE = ['discard']   # main()이 --tail로 정한다. discard = 꼬리 창을 버림(수식 문서 1.5 (나)), original = 원본 규칙


def split_for_tail(ref):
    """원본 규칙 split(ref)을 꼬리 정책에 맞춘다. discard면 꼬리 창 레코드와 그 TEST 번호를 뺀다."""
    if TAIL_MODE[0] == 'original':
        return ref
    tails = {r['id'] for r in ref['records'] if 'tail_overlap_s' in r}
    out = dict(ref)
    out['records'] = [r for r in ref['records'] if r['id'] not in tails]
    out['test'] = [i for i in ref['test'] if i not in tails]
    return out


def compare_split(mine, ref):
    D = max(r['end_s'] for r in ref['records']) if ref['records'] else 0
    W = ref['records'][0]['end_s'] - ref['records'][0]['start_s'] if ref['records'] else 1
    ref_tp = ref['tail_policy']
    ref = split_for_tail(ref)
    for k in SPLIT_FIELDS:
        if k not in mine:
            return float('inf'), f'키 없음: {k}', None
        a, b = plain(mine[k]), plain(ref[k])
        if a != b:
            if k == 'records':
                i = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                return float('inf'), f'records가 다름 (길이 {len(a)}/{len(b)}, 처음 다른 행 {i})', [
                    f'내 것 {a[i] if i < len(a) else "없음"}', f'기준 {b[i] if i < len(b) else "없음"}']
            sa, sb = set(a), set(b)
            return float('inf'), f'{k}: 개수 {len(a)}/{len(b)}, 내 것에만 {sorted(sa - sb)[:5]}, 기준에만 {sorted(sb - sa)[:5]}', [
                f'내 것 {a[:12]}', f'기준 {b[:12]}']
    tp = mine.get('tail_policy')
    if TAIL_MODE[0] == 'original':
        if isinstance(tp, dict):
            for k in ('overlap_s', 'receipt_rows'):
                if k in tp and plain(tp[k]) != ref_tp[k]:
                    return float('inf'), f'tail_policy.{k}: {tp[k]} / 기준 {ref_tp[k]}', None
    else:
        if not isinstance(tp, dict) or plain(tp.get('discarded_s')) != D % W or plain(tp.get('receipt_rows')) != ref_tp['receipt_rows']:
            got = {k: tp.get(k) for k in ('discarded_s', 'receipt_rows')} if isinstance(tp, dict) else tp
            return float('inf'), f'tail_policy (discard): {got} / 기준 discarded_s {D % W}, receipt_rows {ref_tp["receipt_rows"]}', None
    counts = {s: sum(r['split'] == s for r in ref['records']) for s in ('TEST', 'TRAIN', 'VAL', 'GUARD')}
    tail = f', 꼬리 {D % W}초 버림' if TAIL_MODE[0] == 'discard' and D % W else ''
    return 0.0, ' '.join(f'{k} {v}' for k, v in counts.items()) + tail, None


def split_cases(work):
    """(라벨, 수신 시각 CSV, epoch, 기간, 창 길이) 목록. 처음 넷은 실제 비콘 수신 시각."""
    cases = []
    if RECEIPTS.exists():
        for W in (600, 3600):
            cases.append((f'비콘 스냅샷, 2단계 시작·28일, {W}초', RECEIPTS, NEW_EPOCH, NEW_DURATION, W))
        for W in (600, 3600):
            cases.append((f'비콘 스냅샷, 원본 epoch·기간(꼬리 245초), {W}초', RECEIPTS, ORIG_EPOCH, ORIG_DURATION, W))
    synthetic = [
        ('합성: 경계·중복·범위 밖·꼬리 수신, 5745초', [-3.0, 0.0, 599.999, 3000.0, 3000.0, 5500.0, 5745.0, 9999.0], 5745, 600),
        ('합성: 범위 밖 수신만 (−3초, 6000초, 7000초), 6000초', [-3.0, 6000.0, 7000.0], 6000, 600),
        ('합성: 3600초 창, 36000초', [0.0, 7200.0, 7200.5], 36000, 3600),
        ('합성: 3600초 창, 꼬리 1800초', [0.0, 3599.9, 37000.0], 39600, 3600),
    ]
    for label, secs, D, W in synthetic:
        p = work / f'receipts_{len(cases)}.csv'
        write_receipts_csv(p, ORIG_EPOCH, secs)
        cases.append((label, p, ORIG_EPOCH, D, W))
    return cases


def test_3b_split(rep, U, R, work):
    g = '3b'
    if U['split_windows'] is None:
        rep.add(g, 'split_windows', status='FAIL', note='함수를 찾지 못함 (--name split_windows=내이름)')
        return
    for label, path, epoch, D, W in split_cases(work):
        def one(path=path, epoch=epoch, D=D, W=W):
            ref = R.split(path, epoch, D, W)
            secs = receipt_seconds(path, epoch)
            mine = U['split_windows'](list(secs), D, W)
            return compare_split(mine, ref)
        check(rep, g, f'split: {label}', 0.0, one)


# ----------------------------------------------------------------------------- 3b 저장 (작은 종단)
MINI_D, MINI_CUT = 5745, 2950
MINI_RECEIPTS = [-3.0, 0.0, 599.999, 3000.0, 3000.0, 5500.0, 9999.0]


def make_source_run(root, truth, epoch, duration, cut):
    """원본 TruthSource가 읽는 source run 형식 (chunks.json, manifest.json, resolved_config.json, 참값 chunk)."""
    root.mkdir(parents=True)
    chunks = []
    for k, (lo, hi) in enumerate(((0, cut), (cut, duration))):
        p = root / 'truth' / f'{k:04d}' / 'truth.npz'
        p.parent.mkdir(parents=True)
        np.savez_compressed(p, **ref_window(truth, lo, hi))
        chunks.append(dict(left_s=lo, right_s=hi, truth=p.relative_to(root).as_posix()))
    (root / 'chunks.json').write_text(json.dumps(dict(epoch_utc=epoch, chunks=chunks), indent=1))
    (root / 'manifest.json').write_text(json.dumps(dict(duration_s=duration, physical_parent_id='STAGE3_HARNESS_REF6000'), indent=1))
    (root / 'resolved_config.json').write_text(json.dumps(dict(gyro_rate_hz=10, mag_rate_hz=1), indent=1))


def run_original_prepare(work, src, receipts_csv, out, window_s=600):
    """원본 prepare 스크립트의 바이트 동일 복사본을 원래 배치(generator\\ 하위 폴더)로 놓고 돌린다."""
    prep = work / 'prepare_original'
    if not prep.exists():
        (prep / 'generator').mkdir(parents=True)
        for name in ('prepare_600s.py', 'prepare_3600s.py'):
            shutil.copy2(GEN_DIR / name, prep / name)
        shutil.copy2(GEN_DIR / 'generate.py', prep / 'generator' / 'generate.py')
        shutil.copy2(GEN_DIR / 'profiles.json', prep / 'generator' / 'profiles.json')
        for a, b in ((GEN_DIR / 'prepare_600s.py', prep / 'prepare_600s.py'), (GEN_DIR / 'generate.py', prep / 'generator' / 'generate.py')):
            if sha_file(a) != sha_file(b):
                raise RuntimeError('복사본 SHA가 원본과 다름')
    script = prep / f'prepare_{window_s}s.py'
    p = subprocess.run(pkg_python() + [str(script), '--source', str(src), '--timestamps', str(receipts_csv), '--output', str(out)],
                       capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError('원본 prepare 실행 실패: ' + p.stderr[-400:])
    return p.stdout


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def compare_trees(rep, g, mine, ref, label, model=None):
    """원본 prepare 출력(ref)과 내 출력(mine)을 파일·배열 단위로 비교한다.

    model = dict(config, raw): 모델 모드. profiles.json = 넘긴 설정(파싱한 dict)인지 본다.
    raw가 있으면 프로파일 raw는 원본 파일 대신 기준 모델 raw[(창 id, 프로파일)]와 허용 오차로 비교한다.
    """
    def exists():
        need = ['split_lock.json', 'manifest.json', 'profiles.json']
        missing = [n for n in need if not (mine / n).is_file()]
        return (float('inf') if missing else 0.0), ('없음: ' + ', '.join(missing) if missing else ', '.join(need))
    if check(rep, g, f'{label}: 필수 JSON 파일', 0.0, exists) != 0.0:
        return

    lock_m, lock_r = json.loads((mine / 'split_lock.json').read_text(encoding='utf-8')), json.loads((ref / 'split_lock.json').read_text(encoding='utf-8'))
    check(rep, g, f'{label}: split_lock.json 내용', 0.0, lambda: compare_split(lock_m, lock_r))

    def lock_fields():
        def get(d, path):
            for k in path.split('.'):
                d = d.get(k) if isinstance(d, dict) else None
            return plain(d)
        keys = ['schema', 'window_s', 'receipt_rows', 'tail_policy.receipt_rows']
        if TAIL_MODE[0] == 'original':
            keys.insert(3, 'tail_policy.overlap_s')
        bad = [k for k in keys if get(lock_m, k) != get(lock_r, k)]
        prov = [k for k in lock_r if k not in SPLIT_FIELDS + keys + ['tail_policy'] and plain(lock_m.get(k)) != plain(lock_r.get(k))]
        note = ('다름: ' + ', '.join(bad)) if bad else 'schema, window_s, receipt_rows, tail_policy 숫자 같음'
        if prov:
            note += f'; 출처·설명 필드 {len(prov)}개는 달라도 됨 ({", ".join(prov)})'
        return (float('inf') if bad else 0.0), note
    check(rep, g, f'{label}: split_lock.json 형식 필드', 0.0, lock_fields)

    def profiles():
        a = json.loads((mine / 'profiles.json').read_text(encoding='utf-8'))
        if model:
            if with_temperature_flags(a) != with_temperature_flags(model['config']):
                return float('inf'), 'profiles.json이 넘긴 설정(파싱한 dict, use_temperature 기본 true)과 다름'
            off = [n for n, p in model['config']['profiles'].items() if not p['enabled']]
            made = sorted({n for r in json.loads((mine / 'manifest.json').read_text(encoding='utf-8')).get('records', []) for n in r.get('profiles', {})})
            if set(off) & set(made):
                return float('inf'), f'꺼진 프로파일을 만듦: {sorted(set(off) & set(made))}'
            return 0.0, f'profiles.json = 넘긴 설정, 만든 프로파일 {made}, 꺼진 프로파일 {off}는 뺌'
        b = json.loads((ref / 'profiles.json').read_text(encoding='utf-8'))
        return (0.0, '같음') if a == b else (float('inf'), '내용이 다름')
    check(rep, g, f'{label}: profiles.json', 0.0, profiles)

    man_m = json.loads((mine / 'manifest.json').read_text(encoding='utf-8'))
    man_r = json.loads((ref / 'manifest.json').read_text(encoding='utf-8'))
    tail_ids = [r['id'] for r in man_r['records'] if 'tail_overlap_s' in r]
    if TAIL_MODE[0] == 'discard':
        man_r = dict(man_r, records=[r for r in man_r['records'] if 'tail_overlap_s' not in r])
        if tail_ids:
            def tail_dropped():
                there = [i for i in tail_ids if (mine / 'windows' / f'{i:04d}').exists()
                         or any(r.get('id') == i for r in man_m.get('records', []))]
                if there:
                    return float('inf'), f'꼬리 창 {there}을 저장함 (꼬리 정책 discard)'
                return 0.0, f'꼬리 창 {tail_ids} 저장 안 함 (원본 규칙이면 TEST로 저장되는 창)'
            check(rep, g, f'{label}: 꼬리 창을 버림 (--tail discard)', 0.0, tail_dropped)

    def manifest():
        bad = []
        if man_m.get('schema') != man_r['schema']:
            bad.append(f'schema {man_m.get("schema")}')
        if man_m.get('status') != 'READY':
            bad.append(f'status {man_m.get("status")} (READY여야 study.Data가 읽음)')
        if plain(man_m.get('profile_sigmas')) != plain(man_r['profile_sigmas']):
            bad.append('profile_sigmas')
        if man_m.get('split_sha256') != sha_file(mine / 'split_lock.json'):
            bad.append('split_sha256 ≠ split_lock.json의 SHA')
        rm = [{k: r[k] for k in ('id', 'start_s', 'end_s', 'split', 'tail_overlap_s') if k in r} for r in man_m.get('records', [])]
        rr = [{k: r[k] for k in ('id', 'start_s', 'end_s', 'split', 'tail_overlap_s') if k in r} for r in man_r['records']]
        if rm != rr:
            bad.append(f'records 창 목록 (내 것 {len(rm)}, 기준 {len(rr)})')
        return (float('inf') if bad else 0.0), ('; '.join(bad) if bad else f'records {len(rr)}개, profile_sigmas, status READY, split_sha256')
    check(rep, g, f'{label}: manifest.json', 0.0, manifest)

    def receipts_and_sha():
        bad, n = [], 0
        rec_m = {r['id']: r for r in man_m.get('records', [])}
        for r in man_r['records']:
            i = r['id']
            folder = mine / 'windows' / f'{i:04d}'
            if not (folder / 'receipt.json').is_file():
                bad.append(f'{i:04d}/receipt.json 없음')
                continue
            rj = json.loads((folder / 'receipt.json').read_text(encoding='utf-8'))
            if rj != rec_m.get(i):
                bad.append(f'{i:04d}: receipt.json ≠ manifest 레코드')
            files = [(rj.get('truth'), rj.get('truth_sha256')), (rj.get('field'), rj.get('field_sha256'))]
            files += [(v.get('path'), v.get('sha256')) for v in rj.get('profiles', {}).values()]
            for rel, h in files:
                n += 1
                if rel is None or not (mine / rel).is_file():
                    bad.append(f'{i:04d}: 경로 없음 {rel}')
                elif sha_file(mine / rel) != h:
                    bad.append(f'{i:04d}: SHA 불일치 {rel}')
            if set(rj.get('profiles', {})) != set(r['profiles']):
                bad.append(f'{i:04d}: 프로파일 목록 {sorted(rj.get("profiles", {}))}')
        return (float('inf') if bad else 0.0), (bad[0] + (f' 외 {len(bad) - 1}건' if len(bad) > 1 else '') if bad else f'파일 {n}개의 SHA = 기록값')
    check(rep, g, f'{label}: receipt.json = manifest 레코드, SHA', 0.0, receipts_and_sha)

    def guard_absent():
        guard = [r['id'] for r in lock_r['records'] if r['split'] == 'GUARD']
        there = [i for i in guard if (mine / 'windows' / f'{i:04d}').exists()]
        if there:
            return float('inf'), f'GUARD 창 폴더가 있음 {there[:5]} (원본은 저장하지 않는다)', None, 'WARN'
        return 0.0, f'GUARD {len(guard)}개 저장 안 함'
    check(rep, g, f'{label}: GUARD 창은 저장하지 않음', 0.0, guard_absent, optional=True)

    model_raw_ref = model.get('raw') if model else None
    raw_err = {}

    def arrays():
        pairs, keyerr, same_bytes, total = [], [], 0, 0
        wg, wm = Worst(), Worst()
        for r in man_r['records']:
            i = r['id']
            for name in ['truth.npz', 'field_reference.npz'] + [f'{p}.npz' for p in r['profiles']]:
                a_path, b_path = mine / 'windows' / f'{i:04d}' / name, ref / 'windows' / f'{i:04d}' / name
                if not a_path.is_file():
                    keyerr.append(f'{i:04d}/{name} 없음')
                    continue
                a, b = load_npz(a_path), load_npz(b_path)
                prof = name[:-4] if name not in ('truth.npz', 'field_reference.npz') else None
                expected = set(b)
                if prof and model_raw_ref is not None:
                    # The original reference predates the stored per-profile additive biases.
                    for bias_key, raw_key in [('gyro_bias_true_rad_s', 'gyro_raw_rad_s'),
                                              ('mag_bias_true_uT', 'mag_raw_uT')]:
                        if bias_key in a:
                            expected.add(bias_key)
                            bias = a[bias_key]
                            if bias.shape != b[raw_key].shape or not np.isfinite(bias).all():
                                keyerr.append(f'{i:04d}/{name}: {bias_key} 모양 또는 값 오류')
                if set(a) != expected:
                    keyerr.append(f'{i:04d}/{name} 키 {sorted(a)} (기준 {sorted(b)})')
                    continue
                total += 1
                keys = list(b)
                if prof and model_raw_ref is not None:
                    eg, em = model_raw_ref[(i, prof)]
                    wg.add(f'{i:04d}/{name}:gyro_raw_rad_s', a['gyro_raw_rad_s'], eg)
                    wm.add(f'{i:04d}/{name}:mag_raw_uT', a['mag_raw_uT'], em)
                    keys = [k for k in keys if k not in ('gyro_raw_rad_s', 'mag_raw_uT')]
                else:
                    same_bytes += a_path.read_bytes() == b_path.read_bytes()
                pairs += [(f'{i:04d}/{name}:{k}', a[k], b[k]) for k in keys]
                pairs += [(f'{i:04d}/{name}:{k} dtype', np.array(str(a[k].dtype)), np.array(str(b[k].dtype))) for k in b]
        if keyerr:
            return float('inf'), keyerr[0] + (f' 외 {len(keyerr) - 1}건' if len(keyerr) > 1 else '')
        raw_err.update(gyro=wg.best, mag=wm.best, n=wg.n)
        err, note, detail = worst(pairs)
        what = '참값·자기장·시각' if model_raw_ref is not None else '모든 배열'
        return err, (note if err else f'npz {total}개의 {what} 비트 단위 같음 (파일 바이트까지 같은 것 {same_bytes}개)'), detail
    check(rep, g, f'{label}: 창 npz 배열 (참값, 자기장, 프로파일' + (' 시각' if model_raw_ref is not None else '') + ')', 0.0, arrays)
    if model_raw_ref is not None and raw_err:
        for key, unit, tol in (('gyro', 'rad/s', TOL_GYRO), ('mag', 'µT', TOL_MAG)):
            e, note, detail = raw_err[key]
            check(rep, g, f'{label}: {key} raw = 기준 모델 (V5 + 추가 항 + 창 잡음)', tol,
                  lambda e=e, note=note, detail=detail, unit=unit: (e, note if e else f'프로파일 npz {raw_err["n"]}개, 최대 차이 [{unit}]', detail))

    tail = [r for r in man_r['records'] if 'tail_overlap_s' in r]
    if tail:
        def tail_copy():
            r = tail[0]
            i, ov = r['id'], r['tail_overlap_s']
            prev = r['id'] - 1
            pairs = []
            for p in r['profiles']:
                a = load_npz(mine / 'windows' / f'{i:04d}' / f'{p}.npz')
                b = load_npz(mine / 'windows' / f'{prev:04d}' / f'{p}.npz')
                pairs += [(f'{p[:4]} gyro', a['gyro_raw_rad_s'][:10 * ov], b['gyro_raw_rad_s'][-10 * ov:]),
                          (f'{p[:4]} Mag', a['mag_raw_uT'][:ov], b['mag_raw_uT'][-ov:]),
                          (f'{p[:4]} 시각', a['gyro_t_s'][:10 * ov], b['gyro_t_s'][-10 * ov:])]
            err, note, detail = worst(pairs)
            return err, (note if err else f'꼬리 창 {i:04d}의 처음 {ov}초 raw = 창 {prev:04d}의 마지막 {ov}초'), detail
        check(rep, g, f'{label}: 꼬리 창 겹침 구간 raw 복사', 0.0, tail_copy)

    def posix_paths():
        rel = [r['truth'] for r in man_m.get('records', [])]
        back = [p for p in rel if '\\' in p]
        if back:
            return None, f'경로에 역슬래시 {len(back)}개 (Windows에서는 읽히지만 Linux에서는 깨진다; as_posix() 권장)', None, 'INFO'
        return None, '경로가 / 구분 (어느 OS에서도 읽힘)', None, 'INFO'
    check(rep, g, f'{label}: receipt 경로 구분자', None, posix_paths)


def study_script():
    return r'''
import json, os, sys
from pathlib import Path
sys.dont_write_bytecode = True
args = json.loads(sys.argv[1])
os.environ['BEE_WINDOW_S'] = str(args['window_s'])
os.environ['BEE_OUTPUT_ROOT'] = args['cache']
sys.path.insert(0, args['orig'])
import numpy as np
import study
out = {'window_s': study.WINDOW_S, 'profiles': {}}
for prof in args['profiles']:
    r = {}
    try:
        ds = study.Data(args['data'], prof)
        r['ids'] = {s: ds.ids(s) for s in ['TRAIN', 'VAL', 'TEST']}
        r['sigmas'] = ds.sigmas
        i = r['ids']['TRAIN'][0]
        z = ds.get(i)
        r['keys'] = {k: list(v.shape) for k, v in z.items()}
        try:
            ds.get(r['ids']['TEST'][0]); r['test_blocked'] = False
        except PermissionError:
            r['test_blocked'] = True
        p, y = study.batch(ds, [i], 0, 10, 'cpu')
        r['batch0'] = {k: list(v.shape) for k, v in list(p.items()) + list(y.items()) if hasattr(v, 'shape')}
        p, y = study.batch(ds, [i], 60, 10, 'cpu')
        r['qinit60_finite'] = bool(np.isfinite(p['qinit'].numpy()).all())
        if args['fit']:
            norm = study.fit(ds)
            r['fit'] = {k: norm[k] for k in ['fieldscale', 'alpha', 'gyro_cap_rad_s', 'samples', 'ols_condition']}
        if prof == args['mekf_profile']:
            q, _ = study.mekf(ds, [i])
            np.save(Path(args['cache']) / f'study_mekf_{i:04d}.npy', q[0]); r['mekf_window'] = i
        r['ok'] = True
    except Exception as ex:
        r['ok'] = False; r['error'] = f'{type(ex).__name__}: {ex}'
    out['profiles'][prof] = r
print('STUDY_JSON ' + json.dumps(out))
'''


def harness_run_input(window_dir, profile):
    """창 하나 → 패키지 run 입력 5키 (상대 시각은 정수 격자로 새로 만든다) + 채점용 참값."""
    raw = load_npz(window_dir / f'{profile}.npz')
    fld = load_npz(window_dir / 'field_reference.npz')
    tru = load_npz(window_dir / 'truth.npz')
    T = len(raw['mag_t_s'])
    inp = dict(gyro_t_s=np.arange(1, 10 * T + 1) / 10, gyro_raw_rad_s=raw['gyro_raw_rad_s'],
               mag_t_s=np.arange(1, T + 1, dtype=np.float64), mag_raw_uT=raw['mag_raw_uT'], B_I_uT=fld['B_I_uT'])
    truth = dict(time_s=inp['mag_t_s'], q_true_wxyz=tru['q_true_wxyz'][1:])
    return inp, truth


def test_study_and_run(rep, g, U, data, work, label, profiles, fit=True, run=True):
    """원본 study.Data로 읽고, TRAIN 첫 창을 패키지 run에 넣는다. raw_mekf = study.mekf인지 본다."""
    lock = json.loads((data / 'split_lock.json').read_text(encoding='utf-8'))
    W = lock['window_s']
    cache = work / f'study_cache_{label}'
    cache.mkdir(parents=True, exist_ok=True)
    script = work / 'study_read.py'
    script.write_text(study_script(), encoding='utf-8')
    mekf_profile = next((p for p in profiles if V5_TO_NOISE.get(p) in NOISE_PROFILES), profiles[0])
    args = dict(data=str(data), cache=str(cache), orig=str(ORIG), window_s=W, profiles=profiles, fit=fit, mekf_profile=mekf_profile)
    t0 = time.perf_counter()
    p = subprocess.run(pkg_python() + [str(script), json.dumps(args)], capture_output=True, text=True,
                       env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
    secs = time.perf_counter() - t0
    line = next((ln for ln in p.stdout.splitlines() if ln.startswith('STUDY_JSON ')), None)
    if line is None:
        rep.add(g, f'{label}: 원본 study.Data로 읽기', status='FAIL', note=f'실행 실패: {(p.stderr or p.stdout)[-300:]}')
        return
    res = json.loads(line[len('STUDY_JSON '):])
    counts = {s: sum(r['split'] == s for r in lock['records']) for s in ('TRAIN', 'VAL', 'TEST')}
    for prof, r in res['profiles'].items():
        def one(r=r, prof=prof):
            if not r['ok']:
                return float('inf'), r['error'][:200]
            bad = []
            got = {s: len(v) for s, v in r['ids'].items()}
            if got != counts:
                bad.append(f'ids {got} (split_lock {counts})')
            if not r['test_blocked']:
                bad.append('TEST 창을 학습 모드에서 읽을 수 있음')
            want = {'q_true_wxyz': [W + 1, 4], 'gyro_raw_rad_s': [10 * W, 3], 'gyro_true_rad_s': [10 * W, 3], 'mag_raw_uT': [W, 3],
                    'mag_true_B_uT': [W, 3], 'B_I_uT': [W, 3]}
            bad += [f'{k} {r["keys"].get(k)}' for k, v in want.items() if r['keys'].get(k) != v]
            if not r['qinit60_finite']:
                bad.append('batch(off=60)의 qinit이 유한하지 않음')
            if fit and not (np.isfinite(r['fit']['fieldscale']) and np.isfinite(r['fit']['alpha'])):
                bad.append('fit 값이 유한하지 않음')
            note = f'TRAIN {counts["TRAIN"]} VAL {counts["VAL"]} TEST {counts["TEST"]}, get·batch(0, 60)'
            if fit:
                f = r['fit']
                note += f', fit: fieldscale {f["fieldscale"]:.3f} µT, alpha {f["alpha"]:.1f}, 표본 {f["samples"]}'
            return (float('inf') if bad else 0.0), ('; '.join(bad) if bad else note)
        check(rep, g, f'{label}: study.Data({prof[:4]}…) 읽기 (SHA 검사 포함)', 0.0, one)
    rep.add(g, f'{label}: study 실행 시간', status='INFO', note=f'{secs:.1f}초 (torch 불러오기 포함)')
    r0 = res['profiles'][mekf_profile]
    if not r0.get('ok'):
        return
    i = r0['mekf_window']
    run_profile = V5_TO_NOISE.get(mekf_profile, mekf_profile)
    inp, truth = harness_run_input(data / 'windows' / f'{i:04d}', mekf_profile)
    ip, tp = work / f'run_input_{label}_{i:04d}.npz', work / f'run_truth_{label}_{i:04d}.npz'
    np.savez_compressed(ip, **inp)
    np.savez_compressed(tp, **truth)
    if U.get('to_run_input') is not None:
        def user_conv():
            mine = U['to_run_input'](data / 'windows' / f'{i:04d}', mekf_profile)
            if isinstance(mine, (str, Path)):
                mine = load_npz(mine)
            values = worst([(k, mine[k], inp[k]) for k in ('gyro_raw_rad_s', 'mag_raw_uT', 'B_I_uT')])
            if values[0]:
                return float('inf'), values[1]
            times = worst([(k, mine[k], inp[k]) for k in ('gyro_t_s', 'mag_t_s')])
            return times[0], f'값 3키 비트 단위 같음, 시각 최대 차이 {times[0]:.1e} s (상대 시각 0.1…, 1…)'
        check(rep, g, f'{label}: to_run_input = 하네스 변환', 1e-9, user_conv)
    if not run:
        return
    od = work / f'run_{label}_{i:04d}'
    t0 = time.perf_counter()
    p = subprocess.run(pkg_python() + [str(PKG / 'run.py'), 'run', '--input', str(ip), '--output', str(od), '--profile', run_profile,
                                       '--weights-set', f'{W}s', '--method', 'all'], capture_output=True, text=True)
    secs = time.perf_counter() - t0

    def smoke():
        if p.returncode or not (od / 'COMPLETE.json').is_file():
            return float('inf'), f'run 실패: {(p.stderr or p.stdout)[-250:]}'
        bad = []
        for m in METHODS:
            z = load_npz(od / m / 'prediction.npz')
            if z['qhat_wxyz'].shape != (W, 4) or not np.isfinite(z['qhat_wxyz']).all():
                bad.append(f'{m} qhat {z["qhat_wxyz"].shape}')
        return (float('inf') if bad else 0.0), ('; '.join(bad) if bad else f'다섯 방법 COMPLETE, 창 {i:04d} ({W}초), {secs:.1f}초')
    check(rep, g, f'{label}: 패키지 run --method all (smoke)', 0.0, smoke)

    def same_as_study():
        q_run = load_npz(od / 'raw_mekf' / 'prediction.npz')['qhat_wxyz']
        q_study = np.load(cache / f'study_mekf_{i:04d}.npy')
        err = float(np.abs(q_run - q_study).max())
        ang = 2 * np.degrees(np.arccos(np.clip(np.abs(np.sum(q_run * truth['q_true_wxyz'], axis=1)), 0, 1)))
        return err, f'변환한 입력의 raw_mekf = study.mekf(같은 창). 참고: 60초 뒤 오차 RMS {np.sqrt(np.mean(ang[60:] ** 2)):.2f}°'
    if p.returncode == 0:
        check(rep, g, f'{label}: 패키지 raw_mekf = 원본 study.mekf', 1e-12, same_as_study)


def test_3b_store(rep, U, R, work, args):
    g = '3b-저장'
    if U['write_dataset'] is None:
        rep.add(g, 'write_dataset', status='FAIL', note='함수를 찾지 못함 (--name write_dataset=내이름)')
        return
    if accepts(U['write_dataset'], 'env'):
        test_3b_store_model(rep, U, R, work, args)
        if not args.also_noise_store:
            return
        # 모델 검사와 독립된 폴더에서 원본 잡음 전용 prepare를 실행한다.
        work = work / 'noise_only'
        work.mkdir(exist_ok=True)
    ref6000 = dict(np.load(REF6000))
    src = work / 'mini_source'
    make_source_run(src, ref6000, ORIG_EPOCH, MINI_D, MINI_CUT)
    rc = work / 'mini_receipts.csv'
    write_receipts_csv(rc, ORIG_EPOCH, MINI_RECEIPTS)
    out_ref, out_mine = work / 'mini_original', work / 'mini_mine'
    t0 = time.perf_counter()
    try:
        run_original_prepare(work, src, rc, out_ref)
    except Exception as ex:
        rep.add(g, '원본 prepare_600s 복사본 실행', status='FAIL', note=str(ex)[:200])
        return
    rep.add(g, '원본 prepare_600s 복사본 실행', status='INFO',
            note=f'원본 6000초 참값의 처음 {MINI_D}초 (창 9개 + 꼬리 345초, chunk 이음새 {MINI_CUT}초), {time.perf_counter() - t0:.1f}초')
    source = R.gen.TruthSource(src)
    secs = receipt_seconds(rc, ORIG_EPOCH)
    kwargs = {}
    fn = U['write_dataset']
    for k, v in (('epoch_utc', ORIG_EPOCH), ('timestamps_path', str(rc))):
        if accepts(fn, k):
            kwargs[k] = v

    def call():
        t0 = time.perf_counter()
        fn(out_mine, source.window, MINI_D, list(secs), json.loads(json.dumps(R.noise_cfg)), window_s=600, seed=11, **kwargs)
        return 0.0, f'{time.perf_counter() - t0:.1f}초' + (f', 넘긴 추가 인자 {sorted(kwargs)}' if kwargs else '')
    if check(rep, g, 'write_dataset 실행 (같은 참값·수신 시각·프로파일)', 0.0, call) != 0.0:
        return
    compare_trees(rep, g, out_mine, out_ref, '작은 종단')
    if not args.no_study:
        test_study_and_run(rep, g, U, out_mine, work, '작은 종단', list(R.noise_cfg['profiles']), fit=True, run=not args.no_run)
    test_3b_store_3600(rep, U, R, work, args)


REFERENCE_RATES = {"gyro_rate_hz": 10, "mag_rate_hz": 1}
MINI3600_D, MINI3600_CUT = 23_400, 12_000
MINI3600_RECEIPTS = [0.0, 100.5, 23_000.0]


def test_3b_store_3600(rep, U, R, work, args):
    """3600초 창: 내 2단계 참값 23400초(창 6개 + 꼬리 1800초)로 원본 prepare_3600s 복사본과 비교한다."""
    g, label = '3b-저장', '작은 종단 3600초'
    need = ['scenario_config', 'propagate_environment', 'make_attitude', 'truth_signals']
    missing = [k for k in need if U[k] is None]
    if missing:
        rep.add(g, f'{label}', status='SKIP', note='2단계 함수가 없어 참값을 만들 수 없음: ' + ', '.join(missing))
        return
    t0 = time.perf_counter()
    cfg = U['scenario_config'](duration_s=MINI3600_D, truth=REFERENCE_RATES)
    env = U['propagate_environment'](cfg)
    att = U['make_attitude'](env, cfg)
    truth = U['truth_signals'](att, env, 0, MINI3600_D, cfg=cfg)
    epoch = datetime.fromisoformat(cfg['epoch_utc_iso'].replace('Z', '+00:00')).isoformat().replace('+00:00', 'Z')
    src = work / 'mini3600_source'
    make_source_run(src, truth, epoch, MINI3600_D, MINI3600_CUT)
    rc = work / 'mini3600_receipts.csv'
    write_receipts_csv(rc, epoch, MINI3600_RECEIPTS)
    out_ref, out_mine = work / 'mini3600_original', work / 'mini3600_mine'
    try:
        run_original_prepare(work, src, rc, out_ref, 3600)
    except Exception as ex:
        rep.add(g, f'{label}: 원본 prepare_3600s 복사본 실행', status='FAIL', note=str(ex)[:200])
        return
    rep.add(g, f'{label}: 원본 prepare_3600s 복사본 실행', status='INFO',
            note=f'내 2단계 참값 {MINI3600_D}초 (창 6개 + 꼬리 1800초, chunk 이음새 {MINI3600_CUT}초), {time.perf_counter() - t0:.1f}초')
    source = R.gen.TruthSource(src)
    secs = receipt_seconds(rc, epoch)
    fn = U['write_dataset']
    kwargs = {k: v for k, v in (('epoch_utc', epoch), ('timestamps_path', str(rc))) if accepts(fn, k)}

    def call():
        t1 = time.perf_counter()
        fn(out_mine, source.window, MINI3600_D, list(secs), json.loads(json.dumps(R.noise_cfg)), window_s=3600, seed=11, **kwargs)
        return 0.0, f'{time.perf_counter() - t1:.1f}초'
    if check(rep, g, f'{label}: write_dataset(window_s=3600) 실행', 0.0, call) != 0.0:
        return
    compare_trees(rep, g, out_mine, out_ref, label)
    if not args.no_study:
        test_study_and_run(rep, g, U, out_mine, work, '작은 종단 3600초', list(R.noise_cfg['profiles']), fit=True, run=False)


def test_3b_store_model(rep, U, R, work, args):
    """모델 모드(write_dataset이 env를 받음). 내 2단계 참값·환경으로 600초·3600초 작은 종단.

    profiles에는 설정 파일 형식(수식 문서 3.4절)의 dict를 넘긴다. 꺼진 프로파일(null 포함)도 하나 들어 있다.
    0 모델(V5 계수 0, C = I, 추가 항 0): 원본 prepare 복사본과 raw까지 비트 단위.
    시험 모델(V5 값 + TEST_EXTRA): 형식은 원본과, raw는 기준 모델과 허용 오차로.
    """
    g = '3b-저장'
    need = ['scenario_config', 'propagate_environment', 'make_attitude', 'truth_signals']
    missing = [k for k in need if U[k] is None]
    if missing:
        rep.add(g, '모델 모드 작은 종단', status='SKIP', note='2단계 함수가 없어 참값·환경을 만들 수 없음: ' + ', '.join(missing))
        return
    fn = U['write_dataset']
    t0 = time.perf_counter()
    cfg = U['scenario_config'](duration_s=MINI3600_D, truth=REFERENCE_RATES)
    env = U['propagate_environment'](cfg)
    att = U['make_attitude'](env, cfg)
    epoch = datetime.fromisoformat(cfg['epoch_utc_iso'].replace('Z', '+00:00')).isoformat().replace('+00:00', 'Z')
    r_all, sun_all = np.asarray(env['r_I_m']), np.asarray(env['sun_I_m'])
    S_all = ref_sunlit(r_all, sun_all)
    rep.add(g, '모델 모드: 2단계 참값·환경', status='INFO',
            note=f'{MINI3600_D}초, 그림자 {1 - S_all.mean():.1%}, {time.perf_counter() - t0:.1f}초. write_dataset이 env를 받아 모델 모드로 검사')
    names = list(R.noise_cfg['profiles'])
    for W, D, cut, recs, run in ((600, MINI_D, MINI_CUT, MINI_RECEIPTS, not args.no_run),
                                 (3600, MINI3600_D, MINI3600_CUT, MINI3600_RECEIPTS, False)):
        truth = U['truth_signals'](att, env, 0, D, cfg=cfg)
        envD = dict(r_I_m=r_all[:D + 1].copy(), sun_I_m=sun_all[:D + 1].copy())
        src = work / f'model{W}_source'
        make_source_run(src, truth, epoch, D, cut)
        rc = work / f'model{W}_receipts.csv'
        write_receipts_csv(rc, epoch, recs)
        out_ref = work / f'model{W}_original'
        try:
            run_original_prepare(work, src, rc, out_ref, W)
        except Exception as ex:
            rep.add(g, f'모델 {W}초: 원본 prepare_{W}s 복사본 실행', status='FAIL', note=str(ex)[:200])
            continue
        source = R.gen.TruthSource(src)
        secs = receipt_seconds(rc, epoch)
        kwargs = {k: v for k, v in (('epoch_utc', epoch), ('timestamps_path', str(rc))) if accepts(fn, k)}
        man_r = json.loads((out_ref / 'manifest.json').read_text(encoding='utf-8'))
        for zero in (True, False):
            mcfg = config_from_v5(R, zero)
            label = f'모델 {W}초 ' + ('0 모델' if zero else '시험 모델')
            out = work / f'model{W}_{"zero" if zero else "test"}'

            def call(out=out, mcfg=mcfg, W=W, D=D):
                t1 = time.perf_counter()
                fn(out, source.window, D, list(secs), json.loads(json.dumps(mcfg)), window_s=W, seed=11,
                   env={k: v.copy() for k, v in envD.items()}, **kwargs)
                return 0.0, f'{time.perf_counter() - t1:.1f}초 (기간 {D}초, 꼬리 {D % W}초)'
            if check(rep, g, f'{label}: write_dataset 실행', 0.0, call) != 0.0:
                continue
            raw = None
            if not zero:
                raw = {}
                try:
                    recs = [r for r in man_r['records'] if TAIL_MODE[0] == 'original' or 'tail_overlap_s' not in r]
                    model_raw(R, mcfg, 11, S_all[:D + 1], recs, lambda r: source.window(r['start_s'], r['end_s']), D,
                              lambda r, n, gr, mr: raw.__setitem__((r['id'], n), (gr, mr)))
                except Exception as e:
                    rep.add(g, f'{label}: 기준 모델 raw', status='FAIL', note=f'{type(e).__name__}: {e}'[:200])
                    continue
            compare_trees(rep, g, out, out_ref, label, model=dict(config=mcfg, raw=raw))
            if not zero and not args.no_study:
                test_study_and_run(rep, g, U, out, work, label, names, fit=True, run=run)


# ----------------------------------------------------------------------------- 데이터셋 전체
def stage2_truth_chunks(U, duration, days, rep):
    cfg = U['scenario_config'](duration_s=duration, truth=REFERENCE_RATES)
    t0 = time.perf_counter()
    env = U['propagate_environment'](cfg)
    att = U['make_attitude'](env, cfg)
    rep.add('데이터셋', '2단계 참값 다시 만들기 (내 srcs)', status='INFO',
            note=f'환경 + 자세 {time.perf_counter() - t0:.0f}초, epoch {cfg["epoch_utc_iso"]}')
    if days is None and U['iter_truth_chunks'] is not None:
        for chunk in U['iter_truth_chunks'](att, env, cfg=cfg):
            yield cfg, chunk
        return
    step = 86_400
    for d in (days if days is not None else range(-(-duration // step))):
        lo, hi = d * step, min(duration, (d + 1) * step)
        yield cfg, U['truth_signals'](att, env, lo, hi, cfg=cfg)


def test_dataset(rep, U, R, data, work, args):
    g = '데이터셋'
    data = Path(data).resolve()
    lock = json.loads((data / 'split_lock.json').read_text(encoding='utf-8'))
    man = json.loads((data / 'manifest.json').read_text(encoding='utf-8'))
    profiles_cfg = json.loads((data / 'profiles.json').read_text(encoding='utf-8'))
    W = lock['window_s']
    D = max(r['end_s'] for r in lock['records'])
    rep.add(g, '데이터셋', status='INFO', note=f'{data}  창 {W}초, 기간 {D}초, 프로파일 {list(profiles_cfg["profiles"])}')

    def split_again():
        rc = Path(args.receipts)
        ref = R.split(rc, lock['epoch_utc'], D, W)
        err, note, detail = compare_split(lock, ref)
        same_file = lock.get('timestamp_file_sha256') == sha_file(rc)
        note += '; timestamp_file_sha256 = ' + ('수신 시각 파일 SHA' if same_file else '다른 파일 (출처 확인)')
        return err, note, detail
    check(rep, g, f'split 재계산 (원본 규칙, {Path(args.receipts).name})', 0.0, split_again)

    t0 = time.perf_counter()
    compare = {}

    def files():
        bad, n, nbytes = [], 0, 0
        if man.get('status') != 'READY':
            bad.append(f'status {man.get("status")}')
        if man.get('split_sha256') != sha_file(data / 'split_lock.json'):
            bad.append('split_sha256')
        want = [r for r in lock['records'] if r['split'] != 'GUARD']
        got = [{k: r[k] for k in ('id', 'start_s', 'end_s', 'split', 'tail_overlap_s') if k in r} for r in man['records']]
        if got != want:
            bad.append(f'manifest records {len(got)}개 ≠ split_lock 비GUARD {len(want)}개')
        for r in man['records']:
            folder = data / 'windows' / f'{r["id"]:04d}'
            rj = json.loads((folder / 'receipt.json').read_text(encoding='utf-8')) if (folder / 'receipt.json').is_file() else None
            if rj != r:
                bad.append(f'{r["id"]:04d}: receipt.json ≠ manifest')
            for rel, h in [(r['truth'], r['truth_sha256']), (r['field'], r['field_sha256'])] + [(v['path'], v['sha256']) for v in r['profiles'].values()]:
                n += 1
                p = data / rel
                if not p.is_file():
                    bad.append(f'없음 {rel}')
                    continue
                nbytes += p.stat().st_size
                if sha_file(p) != h:
                    bad.append(f'SHA 불일치 {rel}')
        compare['bytes'] = nbytes
        return (float('inf') if bad else 0.0), (bad[0] + (f' 외 {len(bad) - 1}건' if len(bad) > 1 else '') if bad else
                                                f'창 {len(man["records"])}개, 파일 {n}개 {nbytes / 2**30:.2f} GiB의 SHA = 기록값, status READY')
    check(rep, g, 'manifest·receipt·SHA', 0.0, files)

    schema = profiles_cfg.get('schema')
    model = schema == CONFIG_SCHEMA
    if model:
        test_dataset_model(rep, U, R, data, man, lock, profiles_cfg, D, W, args)
    else:
        test_dataset_plain(rep, R, data, man, profiles_cfg, schema, args)
    test_dataset_truth(rep, U, data, man, lock, D, W, args)
    rep.add(g, '데이터셋 검사 시간', status='INFO', note=f'{time.perf_counter() - t0:.0f}초')
    if not args.no_study:
        names = [n for n, p in profiles_cfg['profiles'].items() if not model or p['enabled']]
        test_study_and_run(rep, g, U, data, work, '데이터셋', names, fit=not args.no_fit, run=not args.no_run)


def test_dataset_model(rep, U, R, data, man, lock, cfg, D, W, args):
    """모델 모드 데이터셋(profiles.json이 설정 파일 형식): 설정 검사, 내 2단계 환경으로 그림자를 다시 계산해 모든 창의 raw를 기준 모델과 비교."""
    g = '데이터셋'
    enabled = [n for n, p in cfg['profiles'].items() if p.get('enabled')]

    def config_file():
        bad = ref_config_problems(cfg)
        for n in enabled:
            if config_nulls(cfg['profiles'][n]):
                bad.append(f'{n}: enabled인데 null(미확정)이 있음 {config_nulls(cfg["profiles"][n])[:3]}')
        made = sorted({n for r in man['records'] for n in r['profiles']})
        if made != sorted(enabled):
            bad.append(f'만든 프로파일 {made} ≠ enabled {sorted(enabled)}')
        off = [n for n in cfg['profiles'] if n not in enabled]
        return (float('inf') if bad else 0.0), (bad[0] if bad else f'설정 형식 검사 통과, 만든 프로파일 = enabled {enabled}, 꺼진 것 {off}')
    if check(rep, g, '설정 (profiles.json = 파싱한 설정 파일)', 0.0, config_file) != 0.0:
        return
    rep.add(g, 'sensor_model.jsonc (원래 설정 파일 복사본)', status='INFO',
            note='있음' + (', 파싱 결과 = profiles.json' if with_temperature_flags(ref_load_config(data / 'sensor_model.jsonc')) == with_temperature_flags(cfg)
                         else ', 파싱 결과가 profiles.json과 다름')
            if (data / 'sensor_model.jsonc').is_file() else '없음 (선택)')

    def sigmas():
        bad = []
        for n in enabled:
            si = ref_resolve(cfg['profiles'][n])
            if man['profile_sigmas'].get(n) != dict(gyro_rad_s=si['sigma_gyro_rad_s'], mag_uT=si['sigma_mag_uT']):
                bad.append(f'{n}: {man["profile_sigmas"].get(n)}')
        extra = sorted(set(man['profile_sigmas']) - set(enabled))
        if extra:
            bad.append(f'꺼진 프로파일의 σ도 있음: {extra}')
        return (float('inf') if bad else 0.0), ('; '.join(bad) if bad else 'profile_sigmas = 설정의 ASD·RMS로 계산한 값 (비트 단위, enabled만)')
    check(rep, g, 'manifest profile_sigmas', 0.0, sigmas)

    need = ['scenario_config', 'propagate_environment']
    if any(U[k] is None for k in need):
        rep.add(g, '모든 창의 raw 다시 만들기', status='SKIP', note='2단계 함수가 없어 그림자를 계산할 환경을 만들 수 없음')
        return
    res = {}

    def regenerate():
        t0 = time.perf_counter()
        env = U['propagate_environment'](U['scenario_config'](duration_s=D))
        S = ref_sunlit(env['r_I_m'], env['sun_I_m'])
        wg, wm, nwin = Worst(), Worst(), [0]

        def truth_of(r):
            tru = load_npz(data / 'windows' / f'{r["id"]:04d}' / 'truth.npz')
            return dict(omega_true_BI_B=tru['gyro_true_rad_s'], mag_true_B_uT=tru['mag_true_B_uT'])

        def on_window(r, n, gr, mr):
            raw = load_npz(data / r['profiles'][n]['path'])
            wg.add(f'{r["id"]:04d} {n[:4]} gyro_raw_rad_s', raw['gyro_raw_rad_s'], gr)
            wm.add(f'{r["id"]:04d} {n[:4]} mag_raw_uT', raw['mag_raw_uT'], mr)
            nwin[0] += 1
        model_raw(R, cfg, args.seed, S, man['records'], truth_of, D, on_window)
        res.update(gyro=wg.best, mag=wm.best, n=nwin[0], t=time.perf_counter() - t0, shadow=1 - S.mean())
        return None, f'환경 {D}초 다시 계산, 그림자 {1 - S.mean():.1%}, 창×프로파일 {nwin[0]}개, {res["t"]:.0f}초', None, 'INFO'
    check(rep, g, '모든 창의 raw 다시 만들기 (기준 모델, 내 2단계 환경)', None, regenerate)
    if res:
        for key, unit, tol in (('gyro', 'rad/s', TOL_GYRO), ('mag', 'µT', TOL_MAG)):
            e, note, detail = res[key]
            check(rep, g, f'{key} raw = 기준 모델 (모든 창)', tol, lambda e=e, note=note, detail=detail, unit=unit: (e, note if e else f'최대 차이 [{unit}]', detail))


def test_dataset_plain(rep, R, data, man, profiles_cfg, schema, args):
    g = '데이터셋'

    def sigmas():
        bad = []
        for name, p in profiles_cfg['profiles'].items():
            if profiles_cfg.get('schema') == 'sensor-profile-noise-reference-v1':
                sg, sm = R.gen.profile_sigmas(p)
            else:
                sg, sm = R.v5_profile_sigmas(p)
            got = man['profile_sigmas'].get(name, {})
            if got.get('gyro_rad_s') != float(sg) or got.get('mag_uT') != float(sm):
                bad.append(f'{name}: {got}')
        return (float('inf') if bad else 0.0), ('; '.join(bad) if bad else 'profile_sigmas = 원본 profile_sigmas (비트 단위)')
    check(rep, g, 'manifest profile_sigmas', 0.0, sigmas)

    def regenerate():
        if schema not in ('sensor-profile-noise-reference-v1', 'sensor-affine-thermal-v1'):
            return None, f'profiles.json schema {schema}: 원본 생성기로 다시 만들 수 없음 (자체 모델)', None, 'SKIP'
        acc, nwin, prev = Worst(), 0, {}
        resolved = {name: R.v5.resolve_profile(p) for name, p in profiles_cfg['profiles'].items()} if schema != 'sensor-profile-noise-reference-v1' else {}
        for r in man['records']:
            i = r['id']
            folder = data / 'windows' / f'{i:04d}'
            tru, fld = load_npz(folder / 'truth.npz'), load_npz(folder / 'field_reference.npz')
            start, end = r['start_s'], r['end_s']
            edges = np.arange(10 * start, 10 * end + 1) / 10
            truth = dict(t_gyro_edges_s=edges, omega_true_BI_B=tru['gyro_true_rad_s'], t_mag_s=fld['time_s'], mag_true_B_uT=tru['mag_true_B_uT'])
            acc.add(f'{i:04d} field time_s', fld['time_s'], np.arange(start + 1, end + 1, dtype=np.float64))
            nwin += 1
            for name, p in profiles_cfg['profiles'].items():
                raw = load_npz(folder / f'{name}.npz')
                rg, rm = R.rngs(args.seed, p['rng_id'], i)
                if schema == 'sensor-profile-noise-reference-v1':
                    exp = R.gen.sensor_output(truth, p, rg, rm)
                else:
                    exp, _ = R.v5_sensor_output(truth, p, resolved[name], profiles_cfg['temperature'], rg, rm, 1.0)
                if 'tail_overlap_s' in r and name in prev:
                    ov = r['tail_overlap_s']
                    exp['gyro_raw_rad_s'][:10 * ov] = prev[name]['gyro_raw_rad_s'][-10 * ov:]
                    exp['mag_raw_uT'][:ov] = prev[name]['mag_raw_uT'][-ov:]
                for k in RUNTIME_KEYS:
                    acc.add(f'{i:04d} {name[:4]} {k}', raw[k], exp[k])
                prev[name] = raw
        err, note, detail = acc.best
        return err, (note if err else f'창 {nwin}개 × 프로파일 {len(profiles_cfg["profiles"])}개: raw = 원본 생성식 (RNG [{args.seed}, rng_id, 창 id, 1|2])'), detail
    check(rep, g, '모든 창의 센서 출력 다시 만들기', 0.0, regenerate)


def test_dataset_truth(rep, U, data, man, lock, D, W, args):
    g = '데이터셋'
    if args.truth != 'none':
        need = ['scenario_config', 'propagate_environment', 'make_attitude', 'truth_signals']
        missing = [k for k in need if U[k] is None]
        if missing:
            rep.add(g, '2단계 참값과 비교', status='SKIP', note='2단계 함수 없음: ' + ', '.join(missing))
        else:
            def truth_vs_stage2():
                total_days = -(-D // 86_400)
                days = None if args.truth == 'all' else sorted({0, total_days // 2, total_days - 1})
                by_id = {r['id']: r for r in man['records']}
                acc, nwin, sign_flip, epoch_ok = Worst(), 0, 0, None
                for cfg, chunk in stage2_truth_chunks(U, D, days, rep):
                    epoch_ok = datetime.fromisoformat(cfg['epoch_utc_iso'].replace('Z', '+00:00')) == datetime.fromisoformat(lock['epoch_utc'].replace('Z', '+00:00'))
                    if not epoch_ok:
                        break
                    lo, hi = int(round(chunk['t_gyro_edges_s'][0])), int(round(chunk['t_gyro_edges_s'][-1]))
                    for r in by_id.values():
                        if not (lo <= r['start_s'] and r['end_s'] <= hi):
                            continue
                        i, s0 = r['id'], r['start_s'] - lo
                        w = ref_window(chunk, s0, s0 + W)
                        folder = data / 'windows' / f'{i:04d}'
                        tru, fld = load_npz(folder / 'truth.npz'), load_npz(folder / 'field_reference.npz')
                        q_ref = w['q_true_wxyz'][::10]
                        if tru['q_true_wxyz'].shape == q_ref.shape and not np.array_equal(tru['q_true_wxyz'], q_ref) and np.array_equal(tru['q_true_wxyz'], -q_ref):
                            sign_flip += 1
                            q_ref = -q_ref
                        for label, u, o in ((f'{i:04d} q_true_wxyz', tru['q_true_wxyz'], q_ref),
                                            (f'{i:04d} gyro_true_rad_s', tru['gyro_true_rad_s'], w['omega_true_BI_B']),
                                            (f'{i:04d} mag_true_B_uT', tru['mag_true_B_uT'], w['mag_true_B_uT']),
                                            (f'{i:04d} B_I_uT', fld['B_I_uT'], w['B_I_uT']), (f'{i:04d} r_I_m', fld['r_I_m'], w['r_I_m']),
                                            (f'{i:04d} time_s', fld['time_s'], w['t_mag_s'])):
                            acc.add(label, u, o)
                        nwin += 1
                if epoch_ok is False:
                    return float('inf'), f'2단계 scenario_config의 epoch ≠ split_lock epoch_utc {lock["epoch_utc"]}'
                err, note, detail = acc.best
                note = note if err else f'창 {nwin}개의 참값·자기장 = 내 2단계 출력 (비트 단위)'
                status = None
                if sign_flip and args.truth == 'all':
                    note += f'; q 부호가 반대인 창 {sign_flip}개 (같은 자세. 원본은 전 구간에서 부호를 잇는다)'
                    status = 'WARN' if err == 0 else None
                elif sign_flip:
                    note += f'; q 부호가 반대인 창 {sign_flip}개 (sample 모드는 날마다 부호를 새로 정하므로 참고만)'
                return err, note, detail, status
            check(rep, g, f'2단계 참값과 비교 (--truth {args.truth})', 0.0, truth_vs_stage2)


# ----------------------------------------------------------------------------- 실행
def find_functions(modules, overrides, user_dirs):
    def mine(obj):
        mod = sys.modules.get(getattr(obj, '__module__', None) or '')
        path = getattr(mod, '__file__', None)
        return path is not None and any(Path(path).resolve().is_relative_to(d) for d in user_dirs)

    U, found = {}, []
    for key in CANDIDATES:
        names = [overrides[key]] if key in overrides else CANDIDATES[key]
        hit = None
        for mod in modules:
            for nm in names:
                obj = getattr(mod, nm, None)
                if callable(obj) and (key in overrides or mine(obj)):
                    hit = (mod, nm, obj)
                    break
            if hit:
                break
        if key in overrides and hit is None:
            sys.exit(f'--name {key}={overrides[key]}: 내 모듈에 그런 함수가 없음')
        U[key] = hit[2] if hit else None
        if key in STAGE3:
            found.append(f'{key}={hit[0].__name__}.{hit[1]}' if hit else f'{key}=없음')
    return U, found


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='replace')
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--module', action='append', default=[], help='내 파일(.py). 여러 번 가능. 없으면 srcs 아래 .py 전부')
    ap.add_argument('--srcs', default=str(ME / 'srcs'), help='내 코드 폴더 (기본 my_filter\\srcs). 안의 파일은 패키지 모듈로 불러온다')
    ap.add_argument('--name', action='append', default=[], help='표준이름=내이름 (여러 번 가능)')
    ap.add_argument('--tail', choices=['discard', 'original'], default='discard',
                    help='나누어떨어지지 않을 때 꼬리 창: discard(버림, 수식 문서 1.5 권장, 기본) 또는 original(원본 규칙: TEST, 겹침 복사)')
    ap.add_argument('--config', default=str(CONFIG_PATH), help='센서 설정 파일 (JSONC, 수식 문서 3.4절). 기본 my_filter\\srcs\\configs\\sensor_model.jsonc')
    ap.add_argument('--dataset', help='만든 데이터셋 폴더를 전체 검사')
    ap.add_argument('--receipts', default=str(RECEIPTS), help='split 재계산에 쓸 수신 시각 CSV (received_utc 열)')
    ap.add_argument('--seed', type=int, default=11, help='--dataset의 RNG seed (원본 11)')
    ap.add_argument('--truth', choices=['sample', 'all', 'none'], default='sample',
                    help='--dataset 참값을 내 2단계로 다시 만들어 비교: sample(첫날·가운데·마지막 날), all, none')
    ap.add_argument('--skip', action='append', default=[], choices=['3a', '3b', 'store'], help='이 묶음을 건너뜀')
    ap.add_argument('--also-noise-store', action='store_true',
                    help='확장 모델 저장 검사 후 잡음 전용 600초·3600초 창도 원본 prepare와 대조')
    ap.add_argument('--no-study', action='store_true', help='원본 study.Data 읽기와 run smoke 생략')
    ap.add_argument('--no-run', action='store_true', help='패키지 run smoke만 생략')
    ap.add_argument('--no-fit', action='store_true', help='--dataset에서 study.fit(TRAIN 전체 읽기) 생략')
    ap.add_argument('--work', help='임시 폴더 (기본: 시스템 임시 폴더, 끝나면 지움)')
    ap.add_argument('--keep', action='store_true', help='임시 폴더를 지우지 않음')
    ap.add_argument('--verbose', action='store_true', help='실패한 검사의 첫 차이 표본 출력')
    ap.add_argument('--out', help='결과를 이 텍스트 파일에도 저장')
    args = ap.parse_args()
    TAIL_MODE[0] = args.tail

    n_prot, bad0 = protected_changes()
    cache0 = pycache_dirs()
    rep = Report(args.verbose)
    R = Reference()

    srcs = Path(args.srcs).resolve()
    targets = [Path(m).resolve() for m in args.module] or sorted(
        (p for p in srcs.rglob('*.py') if '__pycache__' not in p.parts), key=lambda p: (len(p.relative_to(srcs).parts), str(p)))
    user_dirs = {srcs} | {t.parent for t in targets}
    modules = []
    for p in targets:
        try:
            modules.append(load_user_file(p, srcs))
        except Exception as ex:
            rep.say(f'불러오기 실패: {p.name}: {type(ex).__name__}: {ex}')
    overrides = dict(s.split('=', 1) for s in args.name)
    unknown = set(overrides) - set(CANDIDATES)
    if unknown:
        sys.exit('--name의 표준 이름이 아님: ' + ', '.join(sorted(unknown)))
    U, found = find_functions(modules, overrides, user_dirs)

    rep.say('3단계 센서 데이터 하네스 (비교는 비트 단위; 오차 0이 통과)')
    rep.say(f'꼬리 창 정책: {args.tail} ({"꼬리를 버림" if args.tail == "discard" else "원본 규칙: TEST, 앞 창에서 겹침 복사"})')
    rep.say(f'내 코드: {srcs}  (모듈 {len(modules)}개)')
    rep.say('대응: ' + ', '.join(found))
    rep.say(f'원본: {GEN_DIR}, {V5_DIR}, {ORIG}')
    rep.say(f'패키지 실행: {" ".join(pkg_python())}')
    rep.say('')

    work = Path(args.work).resolve() if args.work else Path(tempfile.mkdtemp(prefix='stage3_harness_'))
    work.mkdir(parents=True, exist_ok=True)
    try:
        test_reference(rep, R)
        if '3a' not in args.skip:
            test_config_file(rep, U, args.config)
            test_3a_noise(rep, U, R)
            test_3a_affine(rep, U, R)
            test_3a_extra(rep, U, R)
        if '3b' not in args.skip:
            test_3b_split(rep, U, R, work)
        if 'store' not in args.skip:
            test_3b_store(rep, U, R, work, args)
        if args.dataset:
            test_dataset(rep, U, R, args.dataset, work, args)
    finally:
        if not args.keep and not args.work:
            shutil.rmtree(work, ignore_errors=True)
        elif args.keep:
            rep.say(f'임시 폴더 남김: {work}')

    n2, bad1 = protected_changes()
    new_cache = pycache_dirs() - cache0
    rep.add('패키지', f'원본 SHA-256 {n_prot}개 (시작/끝)', status='PASS' if not (bad0 or bad1) else 'FAIL',
            note='변경 없음' if not (bad0 or bad1) else 'bad: ' + ', '.join(sorted(set(bad0 + bad1))))
    rep.add('패키지', '새 __pycache__ 없음', status='PASS' if not new_cache else 'FAIL', note=', '.join(sorted(new_cache)))

    counts = {s: sum(r['status'] == s for r in rep.rows) for s in ('PASS', 'FAIL', 'WARN', 'SKIP', 'INFO')}
    rep.say('')
    rep.say('요약: ' + ', '.join(f'{k} {v}' for k, v in counts.items()))
    if args.out:
        Path(args.out).write_text('\n'.join(rep.lines) + '\n', encoding='utf-8')
    sys.exit(1 if counts['FAIL'] else 0)


if __name__ == '__main__':
    main()
