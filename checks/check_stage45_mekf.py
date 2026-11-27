r"""4·5단계(MEKF, raw60 초기화) 비교 하네스.

직접 짠 MEKF(4단계)와 raw60 초기화(5단계)를 패키지 원본 함수와 0단계 기준 출력에 비교한다.
원본은 읽기만 한다. 바이트코드를 쓰지 않고, 시작과 끝에 original_core SHA-256을 확인한다.
수식과 규약: my_filter\4-5단계_MEKF_raw60_수식.md (하네스 사용법은 9절)

    기준        0단계 기준 출력(raw_mekf, sensor_nn_mekf)이 지금 원본 함수로 비트 단위로 다시 나오는지.
                1차 근사 Φ를 쓰면 얼마나 달라지는지 (참고)
    4 부품      (함수가 있을 때만) phi_qd, reset_jacobian, mekf_propagate, mekf_update를 원본
                fast_mekf_reference의 exact_blocks, reset_jacobian, propagate, update와 무작위 입력으로 비교
    4 종단      run_mekf를 패키지가 저장한 initial_q60_wxyz, initial_P60에서 시작해, demo 두 방법
                (raw_mekf, sensor_nn_mekf)의 qhat과 MEKF trace 키 전부와 비교
    5 raw60     initialize_raw60을 demo 기준 출력(qhat 처음 60개, q60, P60)과, 내 데이터셋 창 여러 개에서
                원본 common_acquisition과 비교
    종단        initialize_raw60 + run_mekf = 패키지 raw_mekf (demo)
    데이터셋    내 데이터셋 창 몇 개를 to_run_input으로 바꿔 패키지 run --method raw_mekf --trace와 비교

실행 (my_filter 폴더에서):
    .venv\Scripts\python.exe -B checks\check_stage45_mekf.py
    .venv\Scripts\python.exe -B checks\check_stage45_mekf.py --phi first        (1차 근사 Φ로 짠 단계)
    .venv\Scripts\python.exe -B checks\check_stage45_mekf.py --verbose --name run_mekf=track
    .venv\Scripts\python.exe -B checks\check_stage45_mekf.py --dataset data\sensor_3600s --windows 8,200

내 함수 (표준 이름. 다르면 --name 표준이름=내이름). 모두 필터 하나(배치 차원 없음), float64:
    run_mekf(gyro, mag, B_I, sigmas, initial, trace=False) -> (qhat (T,4), trace dict)        4단계 필수
    mekf_propagate(q, b, P, gyro, dt, Q, Qb=0.0) -> (q, b, P)                                  권장
    mekf_update(q, b, P, m, B_I, R) -> (q, b, P, rec)                                          권장
    phi_qd(omega, dt, Q, Qb=0.0) -> (Phi (6,6), Qd (6,6))                                      선택
    reset_jacobian(dtheta) -> (3,3)                                                            선택
    initialize_raw60(gyro, mag, B_I, sigmas) -> dict(q_prefix (60,4), q60 (4,), P60 (6,6), bias60 (3,))   5단계 필수
    align_vector(body, inertial) -> (4,)                                                       선택
    wahba(cross) -> (3,3)                                                                      선택
    to_run_input(window_dir, profile) -> 패키지 run 입력 5키 dict                                3단계 것 (데이터셋 묶음)
  gyro (10T,3) rad/s, mag (T,3) µT, B_I (T,3) µT, sigmas = dict(gyro_rad_s=σ_g, mag_uT=σ_m).
  Q = σ_g²·0.1 [rad²/s] (연속 PSD), Qb = 바이어스 random walk PSD (원본 0), R = σ_m² [µT²].
  initial = dict(q_prefix (60,4), q60 (4,), P60 (6,6), bias60 (3,)). qhat의 처음 60개는 q_prefix다.
  trace 키 (패키지 이름, 측정 갱신마다 한 행): qprior, qpost, innovation_uT, gain_rad_per_uT, gain_bias_per_uT,
    correction_rad, bias_prior_rad_s, bias_post_rad_s, covariance_prior, covariance_post
    (선택: time_s_after60, bias_after60_rad_s, covariance_after60, final_P)
  rec (mekf_update의 넷째 값): 위 trace 키 한 행의 값을 담은 dict. 배열 (3,)이면 innovation으로 본다.

종료 코드: FAIL이 하나라도 있으면 1, 아니면 0.
"""
import argparse
import concurrent.futures
import hashlib
import importlib
import importlib.util
import inspect
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ME = HERE.parent
PKG = ME.parent / 'BEE1012_Standalone_20261123'
ORIG = PKG / 'reference' / 'original_bee_20261116'
REF = ME / 'reference_outputs'
DATA600 = ME / 'data' / 'sensor_600s'
DEMO_PROFILE = 'BNO086_RAW_REFERENCE'
PROFILES = ['ST_COMPOSED_LSM6DSV320X_LIS2MDL', 'BNO086_RAW_REFERENCE', 'MTI2_COMMON_SPEC']
SHORT = {'ST_COMPOSED_LSM6DSV320X_LIS2MDL': 'ST', 'BNO086_RAW_REFERENCE': 'BNO', 'MTI2_COMMON_SPEC': 'MTi'}
RUN_KEYS = ['gyro_t_s', 'gyro_raw_rad_s', 'mag_t_s', 'mag_raw_uT', 'B_I_uT']

# trace 키와 비교 방법 (quat: ±q 중 가까운 쪽 절대, vec: 그 배열 전체의 최대 크기에 대한 상대,
# mat: 표본마다 그 행렬의 최대 크기에 대한 상대, cov: 표본마다 블록(자세·교차·바이어스)별 상대, exact: 절대)
TRACE = {'qprior': 'quat', 'qpost': 'quat', 'innovation_uT': 'vec', 'gain_rad_per_uT': 'mat',
         'gain_bias_per_uT': 'mat', 'correction_rad': 'vec', 'bias_prior_rad_s': 'vec', 'bias_post_rad_s': 'vec',
         'covariance_prior': 'cov', 'covariance_post': 'cov'}
EXTRA = {'time_s_after60': 'exact', 'bias_after60_rad_s': 'vec', 'covariance_after60': 'cov', 'final_P': 'cov'}
UNIT = {'quat': '', 'vec': '상대', 'mat': '상대', 'cov': '블록 상대', 'exact': ''}

# raw60 처음 몇 초는 Wahba 교차 행렬이 거의 rank 1이라(두 번째 특잇값/첫 번째 ≈ 1e-6) 반올림 차이가 커진다.
# 서로 독립인 두 구현이 j = 1에서 1.0e-10까지 달랐다(수식 문서 4.3절). 그래서 j = 1..9초만 따로 둔다.
EARLY_SECONDS = range(1, 10)
EARLY_TOL = 1e-8

CANDIDATES = {
    'run_mekf': ['run_mekf', 'mekf_run', 'continue_mekf', 'track_mekf'],
    'mekf_propagate': ['mekf_propagate', 'propagate_mekf', 'mekf_predict', 'propagate'],
    'mekf_update': ['mekf_update', 'update_mekf', 'measurement_update', 'mag_update'],
    'phi_qd': ['phi_qd', 'transition_blocks', 'exact_blocks', 'discrete_blocks'],
    'reset_jacobian': ['reset_jacobian', 'covariance_reset'],
    'initialize_raw60': ['initialize_raw60', 'raw60', 'raw60_initialize', 'acquire_raw60', 'common_acquisition'],
    'align_vector': ['align_vector', 'align_vectors'],
    'wahba': ['wahba', 'wahba_svd', 'solve_wahba'],
    'to_run_input': ['to_run_input'],
}
STAGE4 = ['run_mekf', 'mekf_propagate', 'mekf_update', 'phi_qd', 'reset_jacobian']
STAGE5 = ['initialize_raw60', 'align_vector', 'wahba']
REQUIRED = {'run_mekf': 4, 'initialize_raw60': 5}


# ----------------------------------------------------------------------------- 불러오기와 패키지 보호
def load_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_user_file(path, srcs):
    """srcs 안의 파일은 패키지 모듈(srcs.filters.mekf …)로, 밖의 파일은 그 파일 하나로 불러온다."""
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
    return load_path('stage45_user_' + path.stem, path)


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
        U[key] = Wrapped(key, hit[1], hit[2]) if hit else None
        found.append(f'{key}={hit[0].__name__}.{hit[1]}' if hit else f'{key}=없음')
    return U, found


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def original_core_changes():
    manifest = json.loads((PKG / 'SOURCE_ASSET_MANIFEST.json').read_text(encoding='utf-8'))
    files = [e for e in manifest['files'] if e['group'] == 'original_core']
    bad = [e['path'] for e in files if sha_file(PKG / e['path']) != e['sha256']]
    return len(files), bad


def pycache_dirs():
    return {str(d) for d in PKG.rglob('__pycache__')}


def pkg_python():
    exe = shutil.which('py')
    return [exe, '-3.13', '-B'] if exe else [sys.executable, '-B']


# ----------------------------------------------------------------------------- 사용자 함수 감싸기
def _copy(x):
    if isinstance(x, dict):
        return {k: _copy(v) for k, v in x.items()}
    if isinstance(x, np.ndarray):
        return x.copy()
    return x


def _same(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.shape == b.shape and np.array_equal(a, b, equal_nan=True)
    return a == b


class Wrapped:
    """입력 복사, 입력 변경 감지, 출력 배열 dtype 기록."""

    def __init__(self, key, name, fn):
        self.key, self.name, self.fn = key, name, fn
        self.mutated = False
        self.dtypes = set()

    def accepts(self, param):
        try:
            ps = inspect.signature(self.fn).parameters
        except (TypeError, ValueError):
            return False
        return param in ps or any(p.kind == p.VAR_KEYWORD for p in ps.values())

    def __call__(self, *args, **kw):
        base = [_copy(a) for a in args]
        work = [_copy(a) for a in args]
        out = self.fn(*work, **kw)
        if any(not _same(b, w) for b, w in zip(base, work)):
            self.mutated = True
        self._dtypes(out)
        return out

    def _dtypes(self, out):
        if isinstance(out, (tuple, list)):
            for o in out:
                self._dtypes(o)
        elif isinstance(out, dict):
            for o in out.values():
                self._dtypes(o)
        elif isinstance(out, np.ndarray) and out.dtype.kind == 'f':
            self.dtypes.add(str(out.dtype))


def fit(u, shape, what=''):
    """출력 모양 맞추기. 배치 1 출력((1,)+shape)은 받아 준다."""
    u = np.asarray(u, dtype=np.float64)
    if u.shape == tuple(shape):
        return u
    if u.shape == (1,) + tuple(shape):
        return u[0]
    raise ValueError(f'{what} 모양 {u.shape}, 기대 {tuple(shape)}')


def strip_trace(tr):
    if tr is None:
        return {}
    return {(k[6:] if k.startswith('trace_') else k): v for k, v in dict(tr).items()}


def call_run(U, gyro, mag, B, sig, initial):
    f = U['run_mekf']
    out = f(gyro, mag, B, sig, initial, trace=True) if f.accepts('trace') else f(gyro, mag, B, sig, initial)
    if isinstance(out, dict):
        q = out.get('qhat', out.get('qhat_wxyz'))
        tr = {k: v for k, v in out.items() if k not in ('qhat', 'qhat_wxyz')}
    else:
        q, tr = out[0], (out[1] if len(out) > 1 else {})
    return fit(q, (len(mag), 4), 'qhat'), strip_trace(tr)


def call_raw60(U, gyro, mag, B, sig):
    z = U['initialize_raw60'](gyro, mag, B, sig)
    return dict(q_prefix=fit(z['q_prefix'], (60, 4), 'q_prefix'), q60=fit(z['q60'], (4,), 'q60'),
                P60=fit(z['P60'], (6, 6), 'P60'), bias60=fit(z.get('bias60', np.zeros(3)), (3,), 'bias60'))


# ----------------------------------------------------------------------------- 오차
def per_sample(kind, u, o):
    """표본(첫 축)마다의 오차. 반환 (N,) 배열."""
    u, o = np.asarray(u, dtype=np.float64), np.asarray(o, dtype=np.float64)
    if u.shape != o.shape:
        raise ValueError(f'모양 {u.shape}, 기준 {o.shape}')
    if u.ndim == 1 and kind != 'quat':
        u, o = u[None], o[None]
    if kind == 'quat':
        if u.ndim == 1:
            u, o = u[None], o[None]
        return np.minimum(np.abs(u - o).max(-1), np.abs(u + o).max(-1))
    n = len(o)
    if kind == 'exact':
        return np.abs(u - o).reshape(n, -1).max(1)
    if kind == 'vec':
        s = np.abs(o).max()
        return np.abs(u - o).reshape(n, -1).max(1) / (s if s > 0 else 1.0)
    if kind == 'mat':
        d = np.abs(u - o).reshape(n, -1).max(1)
        s = np.abs(o).reshape(n, -1).max(1)
        return d / np.where(s > 0, s, 1.0)
    if kind == 'cov':
        if o.ndim == 2:
            u, o = u[None], o[None]
        whole = np.abs(o).reshape(len(o), -1).max(1)
        out = np.zeros(len(o))
        for a, b, c, d in ((0, 3, 0, 3), (0, 3, 3, 6), (3, 6, 3, 6), (3, 6, 0, 3)):
            ub, ob = u[:, a:b, c:d], o[:, a:b, c:d]
            s = np.abs(ob).reshape(len(o), -1).max(1)
            s = np.where(s > 0, s, np.where(whole > 0, whole, 1.0))
            out = np.maximum(out, np.abs(ub - ob).reshape(len(o), -1).max(1) / s)
        return out
    raise KeyError(kind)


def err_of(kind, u, o, tol, index_name='표본', offset=0):
    e = per_sample(kind, u, o)
    e = np.where(np.isfinite(e), e, np.inf)
    worst = float(e.max()) if e.size else 0.0
    bad = np.flatnonzero(e > tol)
    note = ''
    if bad.size:
        note = f'처음 넘는 {index_name} {int(bad[0]) + offset} ({e[bad[0]]:.1e}), 넘는 수 {bad.size}/{e.size}'
    return worst, note, int(bad[0]) if bad.size else None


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
        self.say(f'{status:4s}  {group:8s} {label:56s} {e:>9s} {lim:>7s}  {note}')
        if detail and self.verbose and status in ('FAIL', 'WARN'):
            for line in detail:
                self.say('                ' + line)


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


# ----------------------------------------------------------------------------- 원본 기준
class Reference:
    """원본 함수 묶음. 패키지 파일을 고치지 않고 불러온다 (common → repair → fast_mekf_reference)."""

    def __init__(self):
        self.fm = load_path('fast_mekf_reference', ORIG / 'fast_mekf_reference.py')
        self.repair = load_path('repair', ORIG / 'repair.py')
        self.common = load_path('common', ORIG / 'common.py')
        if str(PKG) not in sys.path:
            sys.path.append(str(PKG))
        from bee1012.sensor_model import noise_sigmas
        self.noise_sigmas = noise_sigmas

    # 4단계 원본 (배치 1로 감싸기)
    def blocks(self, omega, dt, Q, Qb=0.0, first=False):
        omega = np.atleast_2d(omega)
        if first:
            n = len(omega)
            phi = np.broadcast_to(np.eye(6), (n, 6, 6)).copy()
            phi[:, :3, :3] = np.eye(3) - self.fm.skew(omega * dt)
            phi[:, :3, 3:] = -dt * np.eye(3)
            qd = np.zeros_like(phi)
            qd[:, :3, :3] = Q * dt * np.eye(3)
            qd[:, 3:, 3:] = Qb * dt * np.eye(3)
            return phi, qd
        return self.fm.exact_blocks(omega, dt, np.full(len(omega), Q), Qb)

    def propagate(self, q, b, P, g, dt, Q, Qb=0.0, first=False):
        if not first:
            q1, b1, P1 = self.fm.propagate(q[None], b[None], P[None], g[None], dt, np.array([Q]), Qb)
            return q1[0], b1[0], P1[0]
        w = g - b
        q1 = self.fm.qmul(q[None], self.fm.qexp(w[None] * dt))
        q1 /= np.linalg.norm(q1, axis=1, keepdims=True)
        phi, qd = self.blocks(w, dt, Q, Qb, first=True)
        P1 = phi @ P[None] @ phi.transpose(0, 2, 1) + qd
        return q1[0], b.copy(), (.5 * (P1 + P1.transpose(0, 2, 1)))[0]

    def update(self, q, b, P, m, B, R):
        rec = []
        q1, b1, P1, _ = self.fm.update(q[None], b[None], P[None], m[None], B[None], np.array([R]), recorder=rec)
        return q1[0], b1[0], P1[0], {k: v[0] for k, v in rec[0].items()}

    def update_variant(self, q, b, P, m, B, R, kind):
        """진단용: 흔한 실수를 넣은 측정 갱신 (원본 update와 같은 순서로 짬)."""
        fm = self.fm
        h = fm.body_prediction(q[None], B[None])[0]
        y = m - h
        H = np.zeros((3, 6))
        H[:, :3] = fm.skew(h[None])[0] * (-1 if kind == 'H 부호 반대' else 1)
        S = H @ P @ H.T + R * np.eye(3)
        K = P @ H.T @ np.linalg.inv(S)
        dx = K @ y
        A = np.eye(6) - K @ H
        Pc = A @ P if kind == '공분산 단순형 (I−KH)P' else A @ P @ A.T + R * K @ K.T
        G = np.eye(6)
        d = dx[:3]
        x = np.linalg.norm(d)
        a, bb, _, _ = fm.coefficients(np.array([x]))
        Kd = fm.skew(d[None])[0]
        if kind == 'reset 없음':
            pass
        elif kind == 'reset 1차 I−½[δθ]×':
            G[:3, :3] = np.eye(3) - .5 * Kd
        elif kind == 'reset 전치 (부호 반대)':
            G[:3, :3] = np.eye(3) + a[0] * Kd + bb[0] * Kd @ Kd
        else:
            G[:3, :3] = np.eye(3) - a[0] * Kd + bb[0] * Kd @ Kd
        Pn = G @ Pc @ G.T
        Pn = .5 * (Pn + Pn.T)
        e = fm.qexp(d[None])[0]
        qn = fm.qmul(e[None], q[None])[0] if kind == '왼쪽 주입 Exp(δθ)⊗q' else fm.qmul(q[None], e[None])[0]
        qn = qn / np.linalg.norm(qn)
        return qn, b + dx[3:], Pn

    def run(self, gyro, mag, B, sig, initial, first=False):
        """bee1012.mekf.run_mekf와 같은 순서 (k = 600부터, (k+1) % 10 == 0에 측정 갱신)."""
        q = np.asarray(initial['q60'], float).reshape(4)
        P = np.asarray(initial['P60'], float).reshape(6, 6)
        b = np.asarray(initial['bias60'], float).reshape(3)
        Q, R = sig['gyro_rad_s'] ** 2 * .1, sig['mag_uT'] ** 2
        tail, recs = [], []
        for k in range(600, len(gyro)):
            q, b, P = self.propagate(q, b, P, gyro[k], .1, Q, 0.0, first)
            if (k + 1) % 10 == 0:
                j = (k + 1) // 10 - 1
                q, b, P, r = self.update(q, b, P, mag[j], B[j], R)
                np.linalg.cholesky(P)
                tail.append(q.copy())
                recs.append(r)
        qhat = np.vstack([np.asarray(initial['q_prefix'], float).reshape(-1, 4), np.array(tail)])
        tr = {k: np.stack([r[k] for r in recs]) for k in recs[0]}
        tr.update(time_s_after60=np.arange(61, len(mag) + 1, dtype=float), bias_after60_rad_s=tr['bias_post_rad_s'].copy(),
                  covariance_after60=tr['covariance_post'].copy(), final_P=P.copy())
        return qhat, tr

    # 5단계 원본
    def raw60(self, gyro, mag, B, sig):
        z = self.common.common_acquisition(gyro[None, :600], mag[None, :60], B[None, :60], sig)
        return dict(q_prefix=z['q_prefix'][0], q60=z['q60'][0], P60=z['P60'][0], bias60=z['bias60'][0],
                    singular_values=z['singular_values'][0])

    def cross_ratios(self, gyro, mag, B):
        """raw60 매초 교차 행렬의 두 번째/첫 번째 특잇값 (조건 표시용)."""
        fm = self.fm
        rel = np.array([[1., 0, 0, 0]])
        C = np.zeros((3, 3))
        out = []
        for j in range(60):
            for k in range(10 * j, 10 * j + 10):
                rel = fm.qmul(rel, fm.qexp(gyro[None, k] * .1))
                rel /= np.linalg.norm(rel, axis=1, keepdims=True)
            m0 = self.repair.active(rel, mag[None, j])[0]
            C += np.outer(B[j], m0)
            s = np.linalg.svd(C, compute_uv=False)
            out.append(s[1] / s[0])
        return np.array(out)


# ----------------------------------------------------------------------------- 입력
class Inputs:
    def __init__(self, seed, n):
        rng = np.random.default_rng(seed)
        self.rng = rng

        def dirs(m):
            d = rng.standard_normal((m, 3))
            return d / np.linalg.norm(d, axis=1, keepdims=True)

        def logu(lo, hi, m):
            return np.exp(rng.uniform(np.log(lo), np.log(hi), m))

        def unit(m):
            q = rng.standard_normal((m, 4))
            return q / np.linalg.norm(q, axis=1, keepdims=True)

        def spd(m):
            out = []
            for _ in range(m):
                s = np.r_[logu(1e-4, .5, 3), logu(1e-7, 1e-2, 3)]
                W = rng.standard_normal((6, 6))
                C = W @ W.T + 6 * rng.uniform(.05, 1.) * np.eye(6)
                d = 1 / np.sqrt(np.diag(C))
                out.append(C * d[:, None] * d[None, :] * s[:, None] * s[None, :])
            return np.array(out)

        self.dirs, self.logu, self.unit = dirs, logu, unit
        sig_g = [1.1708e-4, 1.4830e-4, 5.4637e-4]
        sig_m = [0.05, 0.3, 0.6]
        # Φ, Q_d: |ω| 대역 (dt = 0.1이므로 x = |ω|·0.1). x < 0.05에서 원본은 Taylor 계수를 쓴다.
        m = max(8, n // 4)
        self.omega = [('ω = 0', np.zeros((4, 3))),
                      ('|ω| 1e-15..1e-9', dirs(m) * logu(1e-15, 1e-9, m)[:, None]),
                      ('|ω| 1e-9..1e-5', dirs(m) * logu(1e-9, 1e-5, m)[:, None]),
                      ('|ω| 1e-5..1e-2 (데이터 범위)', dirs(m) * logu(1e-5, 1e-2, m)[:, None]),
                      ('|ω|·dt 0.04..0.06 (Taylor 경계)', dirs(m) * rng.uniform(.4, .6, m)[:, None]),
                      ('|ω| 0.6..20 rad/s', dirs(m) * logu(.6, 20., m)[:, None])]
        self.omega_Q = [(lab, w, rng.choice(sig_g, len(w)) ** 2 * .1 * logu(.5, 2., len(w))) for lab, w in self.omega]
        self.Qb = logu(1e-14, 1e-8, m)
        self.delta = [('δθ = 0', np.zeros((4, 3))),
                      ('|δθ| 1e-15..1e-9', dirs(m) * logu(1e-15, 1e-9, m)[:, None]),
                      ('|δθ| 1e-9..1e-5', dirs(m) * logu(1e-9, 1e-5, m)[:, None]),
                      ('|δθ| 1e-5..1e-2', dirs(m) * logu(1e-5, 1e-2, m)[:, None]),
                      ('|δθ| 0.04..0.06 (Taylor 경계)', dirs(m) * rng.uniform(.04, .06, m)[:, None]),
                      ('|δθ| 0.06..1', dirs(m) * logu(.06, 1., m)[:, None])]
        # 전파 상태
        N = n
        self.p_q, self.p_b, self.p_P = unit(N), dirs(N) * logu(1e-7, 1e-2, N)[:, None], spd(N)
        self.p_g = self.p_b + dirs(N) * logu(1e-8, .2, N)[:, None]
        self.p_Q = rng.choice(sig_g, N) ** 2 * .1
        # 측정 갱신 상태
        self.u_q, self.u_b, self.u_P = unit(N), dirs(N) * logu(1e-7, 1e-2, N)[:, None], spd(N)
        self.u_B = dirs(N) * rng.uniform(18., 50., N)[:, None]
        sm = rng.choice(sig_m, N)
        self.u_R = sm ** 2
        err = dirs(N) * logu(1e-5, .3, N)[:, None]
        self.u_m = np.empty((N, 3))
        self.u_err = err
        self.u_noise = rng.standard_normal((N, 3)) * sm[:, None]


# ----------------------------------------------------------------------------- 4 부품
def test_parts(rep, U, R, D, tol, first):
    g = '4 부품'
    fm = R.fm
    ref_name = '1차 근사 Φ' if first else '원본 exact_blocks'
    if U['phi_qd'] is not None:
        f = U['phi_qd']

        def blocks(lab, w, Q, Qb=0.0, with_qb=False):
            ePhi, eQd, worst, where = 0.0, 0.0, -1.0, ''
            alt = 0.0
            for i in range(len(w)):
                out = f(w[i], .1, float(Q[i]), Qb) if with_qb else f(w[i], .1, float(Q[i]))
                Phi, Qd = fit(out[0], (6, 6), 'Phi'), fit(out[1], (6, 6), 'Qd')
                rP, rQ = R.blocks(w[i], .1, float(Q[i]), Qb, first)
                a = float(np.abs(Phi - rP[0]).max())
                b = float(per_sample('cov', Qd, rQ[0])[0])
                if not np.isfinite(a) or not np.isfinite(b):
                    a = b = np.inf
                if max(a, b) > worst:
                    worst, where = max(a, b), f'{lab}, 표본 {i}'
                ePhi, eQd = max(ePhi, a), max(eQd, b)
                if not first:
                    fP, _ = R.blocks(w[i], .1, float(Q[i]), Qb, True)
                    alt = max(alt, float(np.abs(Phi - fP[0]).max()))
            return ePhi, eQd, where, alt

        for lab, w, Q in D.omega_Q:
            def one(lab=lab, w=w, Q=Q):
                a, b, where, alt = blocks(lab, w, Q)
                note = f'Φ 절대 {a:.1e}, Q_d 블록 상대 {b:.1e}'
                if max(a, b) > tol and not first and alt <= tol and a > tol:
                    note += '; 1차 근사 Φ와 같음 (--phi first로 보거나 닫힌꼴로 바꿈)'
                if not np.isfinite(max(a, b)):
                    note += '; NaN/inf: x = 0에서 0으로 나눈 것 같음 (원본은 x < 0.05에서 Taylor 계수)'
                return max(a, b), note
            check(rep, g, f'phi_qd = {ref_name}: {lab}', tol, one)
        if f.accepts('Qb') or len(inspect.signature(f.fn).parameters) >= 4:
            def rw():
                lab, w, Q = D.omega_Q[3]
                a = b = 0.0
                for i in range(len(D.Qb)):
                    out = f(w[i], .1, float(Q[i]), float(D.Qb[i]))
                    rP, rQ = R.blocks(w[i], .1, float(Q[i]), float(D.Qb[i]), first)
                    a = max(a, float(np.abs(fit(out[0], (6, 6)) - rP[0]).max()))
                    b = max(b, float(per_sample('cov', fit(out[1], (6, 6)), rQ[0])[0]))
                return max(a, b), f'Qb 1e-14..1e-8 (원본 실행은 0), Φ {a:.1e}, Q_d {b:.1e}'
            check(rep, g, f'phi_qd(Qb > 0) = {ref_name} (변형용)', tol, rw, optional=True)

    if U['reset_jacobian'] is not None and not first:
        f = U['reset_jacobian']
        for lab, d in D.delta:
            def one(lab=lab, d=d):
                e = 0.0
                for i in range(len(d)):
                    e = max(e, float(np.abs(fit(f(d[i]), (3, 3), 'reset') - fm.reset_jacobian(d[i][None])[0]).max()))
                note = '' if e <= tol else ('NaN/inf: δθ = 0에서 0으로 나눈 것 같음' if not np.isfinite(e) else '')
                d0 = d[int(np.argmax(np.linalg.norm(d, axis=1)))]
                if e > tol and np.isfinite(e) and np.linalg.norm(d0) > 1e-6:
                    Kd = fm.skew(d0[None])[0]
                    a, b, _, _ = fm.coefficients(np.array([np.linalg.norm(d0)]))
                    mine = fit(f(d0), (3, 3))
                    scale = np.linalg.norm(d0)
                    for lab, alt in (('1차 근사 I − ½[δθ]×로 보임', np.eye(3) - .5 * Kd),
                                     ('부호가 반대인 I + a[δθ]× + b[δθ]×²로 보임', np.eye(3) + a[0] * Kd + b[0] * Kd @ Kd),
                                     ('전치(= 부호 반대)로 보임', (np.eye(3) - a[0] * Kd + b[0] * Kd @ Kd).T)):
                        if np.abs(mine - alt).max() < 1e-9 * scale:
                            note = lab + ' (원본은 I − a[δθ]× + b[δθ]×²)'
                            break
                return (e if np.isfinite(e) else float('inf')), note
            check(rep, g, f'reset_jacobian = 원본: {lab}', tol, one)

    if U['mekf_propagate'] is not None:
        f = U['mekf_propagate']

        def prop():
            eq = eb = eP = 0.0
            where = ''
            alt = {}
            for i in range(len(D.p_q)):
                out = f(D.p_q[i], D.p_b[i], D.p_P[i], D.p_g[i], .1, float(D.p_Q[i]))
                q, b, P = fit(out[0], (4,), 'q'), fit(out[1], (3,), 'b'), fit(out[2], (6, 6), 'P')
                rq, rb, rP = R.propagate(D.p_q[i], D.p_b[i], D.p_P[i], D.p_g[i], .1, float(D.p_Q[i]), 0.0, first)
                a = float(per_sample('quat', q, rq)[0])
                bb = float(np.abs(b - rb).max() / max(np.abs(rb).max(), 1e-300))
                c = float(per_sample('cov', P, rP)[0])
                if max(a, bb, c) > max(eq, eb, eP):
                    where = f'표본 {i} (|ω| {np.linalg.norm(D.p_g[i] - D.p_b[i]):.1e} rad/s)'
                eq, eb, eP = max(eq, a), max(eb, bb), max(eP, c)
                if c > tol and not first:
                    for kind in ('1차 근사 Φ',):
                        _, _, fP = R.propagate(D.p_q[i], D.p_b[i], D.p_P[i], D.p_g[i], .1, float(D.p_Q[i]), 0.0, True)
                        alt[kind] = max(alt.get(kind, 0.0), float(per_sample('cov', P, fP)[0]))
            e = max(eq, eb, eP)
            note = f'q {eq:.1e}, b {eb:.1e}, P 블록 상대 {eP:.1e}'
            if e > tol:
                note += f'; 최악 {where}'
                if alt and max(alt.values()) <= tol:
                    note += '; P가 1차 근사 Φ 기준과 같음'
                if eq > tol:
                    note += '; q: ω = gyro − b, q ⊗ Exp(ω·dt) (오른쪽), 정규화를 확인'
            return e, note
        check(rep, g, f'mekf_propagate = 원본 propagate{" (1차 근사 Φ)" if first else ""} (Qb = 0)', tol, prop)

        if f.accepts('Qb') or len(inspect.signature(f.fn).parameters) >= 7:
            def prop_rw():
                e = 0.0
                for i in range(min(len(D.p_q), len(D.Qb))):
                    Qb = float(D.Qb[i])
                    out = f(D.p_q[i], D.p_b[i], D.p_P[i], D.p_g[i], .1, float(D.p_Q[i]), Qb)
                    _, _, rP = R.propagate(D.p_q[i], D.p_b[i], D.p_P[i], D.p_g[i], .1, float(D.p_Q[i]), Qb, first)
                    e = max(e, float(per_sample('cov', fit(out[2], (6, 6)), rP)[0]))
                return e, 'Qb 1e-14..1e-8 rad²/s³ (원본 실행은 0, 바이어스 변형에서 쓸 수 있음)'
            check(rep, g, f'mekf_propagate(Qb > 0) = 원본 propagate{" (1차 근사 Φ)" if first else ""} (변형용)', tol, prop_rw,
                  optional=True)

    if U['mekf_update'] is not None:
        f = U['mekf_update']
        variants = ['왼쪽 주입 Exp(δθ)⊗q', 'reset 없음', 'reset 1차 I−½[δθ]×', 'reset 전치 (부호 반대)', 'H 부호 반대',
                    '공분산 단순형 (I−KH)P']

        def upd():
            worst = dict(q=0.0, b=0.0, P=0.0)
            recw = {}
            where = ''
            votes = {v: 0 for v in variants}
            bad_n = 0
            for i in range(len(D.u_q)):
                q0 = D.u_q[i]
                m = fm.body_prediction(fm.qmul(q0[None], fm.qexp(D.u_err[i][None])), D.u_B[i][None])[0] + D.u_noise[i]
                out = f(q0, D.u_b[i], D.u_P[i], m, D.u_B[i], float(D.u_R[i]))
                q, b, P = fit(out[0], (4,), 'q'), fit(out[1], (3,), 'b'), fit(out[2], (6, 6), 'P')
                rq, rb, rP, rr = R.update(q0, D.u_b[i], D.u_P[i], m, D.u_B[i], float(D.u_R[i]))
                e = dict(q=float(per_sample('quat', q, rq)[0]),
                         b=float(np.abs(b - rb).max() / max(np.abs(rb).max(), 1e-300)),
                         P=float(per_sample('cov', P, rP)[0]))
                if max(e.values()) > max(worst.values()):
                    where = f'표본 {i} (오차각 {np.degrees(np.linalg.norm(D.u_err[i])):.2g}°)'
                for k in worst:
                    worst[k] = max(worst[k], e[k])
                if len(out) > 3 and out[3] is not None:
                    rec = out[3]
                    if isinstance(rec, np.ndarray):
                        rec = {'innovation_uT': rec}
                    rec = strip_trace(rec)
                    for k, kind in TRACE.items():
                        if k in rec:
                            shape = np.shape(rr[k])
                            u = fit(rec[k], shape, k)
                            if kind == 'vec':
                                ek = float(np.abs(u - rr[k]).max() / max(np.abs(rr[k]).max(), 1e-300))
                            else:
                                ek = float(per_sample(kind, u, rr[k])[0])
                            recw[k] = max(recw.get(k, 0.0), ek)
                if max(e.values()) > tol:
                    bad_n += 1
                    for v in variants:
                        vq, vb, vP = R.update_variant(q0, D.u_b[i], D.u_P[i], m, D.u_B[i], float(D.u_R[i]), v)
                        if (per_sample('quat', q, vq)[0] <= 1e-9 and per_sample('cov', P, vP)[0] <= 1e-9
                                and np.abs(b - vb).max() <= 1e-9 * max(np.abs(vb).max(), 1e-300)):
                            votes[v] += 1
            e = max(worst.values())
            note = f'q {worst["q"]:.1e}, b {worst["b"]:.1e}, P {worst["P"]:.1e}'
            if recw:
                short = {'innovation_uT': 'y', 'gain_rad_per_uT': 'K자세', 'gain_bias_per_uT': 'K바이어스', 'correction_rad': 'δθ',
                         'bias_prior_rad_s': 'b⁻', 'bias_post_rad_s': 'b⁺', 'covariance_prior': 'P⁻', 'covariance_post': 'P⁺',
                         'qprior': 'q⁻', 'qpost': 'q⁺'}
                note += ', rec ' + ' '.join(f'{short.get(k, k)} {v:.0e}' for k, v in recw.items())
                e = max(e, max(recw.values()))
            if e > tol:
                note += f'; 최악 {where}'
                hit = [v for v, c in votes.items() if bad_n and c == bad_n]
                if hit:
                    note += '; 이 실수와 같음: ' + ', '.join(hit)
            return e, note
        check(rep, g, 'mekf_update = 원본 update (q, b, P, rec)', tol, upd)


# ----------------------------------------------------------------------------- 기준과 4 종단
class Demo:
    def __init__(self):
        self.inp = dict(np.load(REF / 'demo' / 'demo_input.npz'))
        self.pred = {m: dict(np.load(REF / 'demo_run' / m / 'prediction.npz')) for m in ('raw_mekf', 'sensor_nn_mekf')}
        meta = json.loads((REF / 'demo_run' / 'raw_mekf' / 'metadata.json').read_text(encoding='utf-8'))
        self.sig = meta['noise_sigmas']

    def initial(self, m):
        z = self.pred[m]
        return dict(q_prefix=z['qhat_wxyz'][:60].copy(), q60=z['initial_q60_wxyz'].copy(), P60=z['initial_P60'].copy(),
                    bias60=np.zeros(3))

    def arrays(self, m):
        z = self.pred[m]
        return z['gyro_used_rad_s'], z['mag_used_uT'], self.inp['B_I_uT']


def demo_available():
    files = [REF / 'demo' / 'demo_input.npz'] + [REF / 'demo_run' / m / 'prediction.npz' for m in ('raw_mekf', 'sensor_nn_mekf')]
    return [str(p) for p in files if not p.exists()]


def test_reference(rep, R, demo):
    g = '기준'
    for m in ('raw_mekf', 'sensor_nn_mekf'):
        def one(m=m):
            z = demo.pred[m]
            q, tr = R.run(*demo.arrays(m), demo.sig, demo.initial(m))
            e = float(np.abs(q - z['qhat_wxyz']).max())
            for k in list(TRACE) + list(EXTRA):
                e = max(e, float(np.abs(tr[k] - z['trace_' + k]).max()))
            return e, 'qhat과 trace 14키를 원본 함수로 다시 계산 (비트 단위)'
        check(rep, g, f'0단계 {m} = 원본 propagate/update (패키지 initial에서)', 0.0, one)

    def raw60():
        z = demo.pred['raw_mekf']
        r = R.raw60(demo.inp['gyro_raw_rad_s'], demo.inp['mag_raw_uT'], demo.inp['B_I_uT'], demo.sig)
        e = max(float(np.abs(r['q_prefix'] - z['qhat_wxyz'][:60]).max()), float(np.abs(r['q60'] - z['initial_q60_wxyz']).max()),
                float(np.abs(r['P60'] - z['initial_P60']).max()))
        same = all(np.array_equal(demo.pred[m]['initial_P60'], z['initial_P60']) for m in demo.pred)
        return e, f'q_prefix, q60, P60 (비트 단위). 두 방법의 initial이 같음: {same}'
    check(rep, g, '0단계 initial_q60/P60, qhat[:60] = 원본 common_acquisition', 0.0, raw60)

    def gyro_used():
        z = demo.pred['raw_mekf']
        return float(np.abs(z['gyro_used_rad_s'] - demo.inp['gyro_raw_rad_s']).max()), 'raw_mekf는 raw gyro·Mag를 그대로 씀'
    check(rep, g, 'raw_mekf gyro_used = demo raw gyro', 0.0, gyro_used)

    def first_gap():
        q1, t1 = R.run(*demo.arrays('raw_mekf'), demo.sig, demo.initial('raw_mekf'), first=True)
        q0, t0 = R.run(*demo.arrays('raw_mekf'), demo.sig, demo.initial('raw_mekf'))
        eq = float(per_sample('quat', q1, q0).max())
        eP = float(per_sample('cov', t1['covariance_post'], t0['covariance_post']).max())
        eb = float(per_sample('vec', t1['bias_post_rad_s'], t0['bias_post_rad_s']).max())
        ang = np.degrees(R.fm.qangle(q1, q0)).max()
        return eq, f'1차 근사 Φ − 닫힌꼴 (demo raw_mekf): qhat {eq:.1e} ({ang:.1e}°), P {eP:.1e}, 바이어스 {eb:.1e}', None, 'INFO'
    check(rep, g, '참고: 1차 근사 Φ와 닫힌꼴의 차이', None, first_gap)


def compare_trace(rep, g, label, q, tr, rq, rtr, tol, first_ref=None, required=True):
    """qhat과 trace 키 전부. 처음 넘는 측정 갱신 번호(t = 61 + n초)를 알려 준다."""
    def qh():
        e, note, i = err_of('quat', q, rq, tol, '초', 1)
        if first_ref is not None and e > tol:
            e1 = float(per_sample('quat', q, first_ref[0]).max())
            if e1 <= tol:
                note += '; 1차 근사 Φ 기준과 같음 (닫힌꼴로 바꾸면 됨)'
        return e, note
    check(rep, g, f'{label}: qhat (T, 4), ±q', tol, qh)
    for keys, req in ((TRACE, required), (EXTRA, False)):
        for k, kind in keys.items():
            def one(k=k, kind=kind):
                if k not in tr:
                    return float('inf'), 'trace에 이 키가 없음'
                u = np.asarray(tr[k], dtype=np.float64)
                o = rtr[k]
                if u.shape != o.shape and u.shape == (1,) + o.shape:
                    u = u[0]
                e, note, i = err_of(kind, u, o, tol, '측정 갱신 n', 0)
                if i is not None and np.ndim(o) >= 1 and len(o) == len(rtr['qprior']):
                    note += f' (t = {61 + i} s)'
                if first_ref is not None and e > tol and k in first_ref[1]:
                    e1 = float(per_sample(kind, u, first_ref[1][k]).max())
                    if e1 <= tol:
                        note += '; 1차 근사 Φ 기준과 같음'
                return e, note
            check(rep, g, f'{label}: trace {k} ({UNIT[kind] or "절대"})', tol, one, optional=not req)


def test_run_demo(rep, U, R, demo, tol, first):
    g = '4 종단'
    for m in ('raw_mekf', 'sensor_nn_mekf'):
        args = demo.arrays(m)
        init = demo.initial(m)
        try:
            q, tr = call_run(U, *args, demo.sig, init)
        except Exception as ex:
            rep.add(g, f'demo {m}: run_mekf 실행', None, tol, f'예외 {type(ex).__name__}: {str(ex)[:170]}')
            continue
        rq, rtr = R.run(*args, demo.sig, init, first=first)
        alt = None if first else R.run(*args, demo.sig, init, first=True)
        compare_trace(rep, g, f'demo {m}{" (1차 근사 Φ 기준)" if first else ""}', q, tr, rq, rtr, tol, alt)
        if first:
            q0, _ = R.run(*args, demo.sig, init)
            rep.add(g, f'demo {m}: 참고 내 qhat − 닫힌꼴 원본', float(per_sample('quat', q, q0).max()), None,
                    '닫힌꼴로 바꾸면 이 차이가 1e-10 아래로 내려가야 함', status='INFO')


# ----------------------------------------------------------------------------- 5 raw60
def compare_raw60(mine, ref, tol, ratio=None):
    e_pre = per_sample('quat', mine['q_prefix'], ref['q_prefix'])
    lim = np.full(60, tol)
    lim[list(EARLY_SECONDS)] = max(EARLY_TOL, tol)
    over = np.flatnonzero(e_pre > lim)
    late = float(e_pre[10:].max())
    early = float(e_pre[list(EARLY_SECONDS)].max())
    e60 = float(per_sample('quat', mine['q60'], ref['q60'])[0])
    eP = float(per_sample('cov', mine['P60'], ref['P60'])[0])
    eb = float(np.abs(mine['bias60'] - ref['bias60']).max())
    return dict(pre0=float(e_pre[0]), early=early, late=late, over=over, q60=e60, P60=eP, b60=eb, e_pre=e_pre)


def test_raw60(rep, U, R, demo, data_dir, n_windows, tol):
    g = '5 raw60'
    if demo is not None:
        def on_demo():
            mine = call_raw60(U, demo.inp['gyro_raw_rad_s'][:600], demo.inp['mag_raw_uT'][:60], demo.inp['B_I_uT'][:60], demo.sig)
            z = demo.pred['raw_mekf']
            ref = dict(q_prefix=z['qhat_wxyz'][:60], q60=z['initial_q60_wxyz'], P60=z['initial_P60'], bias60=np.zeros(3))
            c = compare_raw60(mine, ref, tol)
            return c, mine
        try:
            c, mine = on_demo()
        except Exception as ex:
            rep.add(g, 'demo: initialize_raw60 실행', None, tol, f'예외 {type(ex).__name__}: {str(ex)[:170]}')
            c = None
        if c is not None:
            rep.add(g, 'demo: q_prefix j = 0 (첫 1초, align_vector)', c['pre0'], tol)
            rep.add(g, f'demo: q_prefix j = 1..9 (조건 나쁨, 허용 {EARLY_TOL:.0e})', c['early'], max(EARLY_TOL, tol))
            rep.add(g, 'demo: q_prefix j = 10..59', c['late'], tol,
                    '' if not c['over'].size else f'처음 넘는 초 j = {int(c["over"][0])} (t = {int(c["over"][0]) + 1} s)')
            rep.add(g, 'demo: q60 = initial_q60_wxyz (±q)', c['q60'], tol)
            rep.add(g, 'demo: P60 = initial_P60 (블록 상대)', c['P60'], tol, raw60_P_hint(mine, demo, R) if c['P60'] > tol else '')
            rep.add(g, 'demo: bias60 = 0', c['b60'], 0.0)

    # 내 데이터셋 창에서 원본 common_acquisition과
    ids = []
    if data_dir is not None and (data_dir / 'manifest.json').exists():
        man = json.loads((data_dir / 'manifest.json').read_text(encoding='utf-8'))
        recs = man['records']
        if n_windows > 0:
            step = max(1, len(recs) // n_windows)
            ids = [r['id'] for r in recs[::step]][:n_windows]
        sigs = man['profile_sigmas']
        profiles = [p for p in PROFILES if p in sigs]
        worst = dict(pre0=0.0, early=0.0, late=0.0, q60=0.0, P60=0.0, b60=0.0)
        where = {}
        fails = []
        t0 = time.perf_counter()
        n_done = 0
        minratio = np.inf
        for i in ids:
            for p in profiles:
                d = data_dir / 'windows' / f'{i:04d}'
                z = np.load(d / f'{p}.npz')
                fr = np.load(d / 'field_reference.npz')
                gy, mg, B = z['gyro_raw_rad_s'][:600], z['mag_raw_uT'][:60], fr['B_I_uT'][:60]
                try:
                    mine = call_raw60(U, gy, mg, B, sigs[p])
                except Exception as ex:
                    fails.append(f'창 {i:04d} {SHORT[p]}: {type(ex).__name__}: {str(ex)[:80]}')
                    continue
                ref = R.raw60(gy, mg, B, sigs[p])
                minratio = min(minratio, float(ref['singular_values'][1] / ref['singular_values'][0]))
                c = compare_raw60(mine, ref, tol)
                n_done += 1
                for k in worst:
                    if c[k] > worst[k]:
                        worst[k], where[k] = c[k], f'창 {i:04d} {SHORT[p]}'
        secs = time.perf_counter() - t0
        if fails:
            rep.add(g, f'내 데이터셋: 실행 ({len(fails)}개 실패)', None, tol, fails[0])
        if n_done:
            lab = f'데이터셋 {len(ids)}창 × {len(profiles)}'
            rep.add(g, f'{lab}: q_prefix j = 0', worst['pre0'], tol, where.get('pre0', ''))
            rep.add(g, f'{lab}: q_prefix j = 1..9 (허용 {EARLY_TOL:.0e})', worst['early'], max(EARLY_TOL, tol), where.get('early', ''))
            rep.add(g, f'{lab}: q_prefix j = 10..59', worst['late'], tol, where.get('late', ''))
            rep.add(g, f'{lab}: q60 (±q)', worst['q60'], tol, where.get('q60', ''))
            rep.add(g, f'{lab}: P60 (블록 상대)', worst['P60'], tol, where.get('P60', ''))
            rep.add(g, f'{lab}: bias60 = 0', worst['b60'], 0.0, where.get('b60', ''))
            rep.add(g, f'{lab}: 참고', status='INFO',
                    note=f'60초 교차 행렬 s₂/s₁ 최소 {minratio:.1e} (관측 조건), 한 창 평균 {1000 * secs / max(n_done, 1):.0f} ms (원본 포함)')

    # 관측이 안 되는 입력은 거부해야 한다 (원본은 RuntimeError)
    def degenerate():
        B = np.tile([20., -10., 30.], (60, 1))
        gy = np.zeros((600, 3))
        mg = B.copy()
        try:
            R.raw60(gy, mg, B, dict(gyro_rad_s=1e-4, mag_uT=.3))
            ref_raised = False
        except RuntimeError:
            ref_raised = True
        try:
            call_raw60(U, gy, mg, B, dict(gyro_rad_s=1e-4, mag_uT=.3))
        except Exception as ex:
            return 0.0, f'거부함 ({type(ex).__name__}). 원본도 거부: {ref_raised}'
        return float('inf'), '60초 동안 자기장 방향이 한 번도 안 바뀌어도 결과를 냄 (원본은 RuntimeError로 거부)'
    check(rep, g, '자기장 방향이 그대로면 거부 (s₂ ≈ 0)', 0.0, degenerate, optional=True)

    if demo is not None:
        def causal():
            a = call_raw60(U, demo.inp['gyro_raw_rad_s'][:600], demo.inp['mag_raw_uT'][:60], demo.inp['B_I_uT'][:60], demo.sig)
            gy = demo.inp['gyro_raw_rad_s'].copy()
            mg = demo.inp['mag_raw_uT'].copy()
            gy[600:] += 1.0
            mg[60:] += 50.0
            try:
                b = call_raw60(U, gy, mg, demo.inp['B_I_uT'], demo.sig)
            except Exception as ex:
                return 0.0, f'60초보다 긴 입력은 거부함 ({type(ex).__name__}): 앞 60초만 넘겨야 함', None, 'INFO'
            e = max(float(np.abs(a[k] - b[k]).max()) for k in ('q_prefix', 'q60', 'P60', 'bias60'))
            return e, '60초 뒤 표본을 크게 바꿔도 결과가 같음' if e == 0 else '60초 뒤 표본을 씀'
        check(rep, g, '90초 입력을 넘겨도 처음 60초만 씀', 0.0, causal, optional=True)

    if U['align_vector'] is not None:
        def av():
            rng = np.random.default_rng(5)
            a = rng.standard_normal((200, 3)) * 30
            b = rng.standard_normal((200, 3)) * 30
            b[:5] = -a[:5] * 1.3  # 반대 방향 (원본은 따로 처리)
            e = 0.0
            for i in range(len(a)):
                e = max(e, float(per_sample('quat', fit(U['align_vector'](a[i], b[i]), (4,)), R.repair.align_vector(a[i][None], b[i][None])[0])[0]))
            return e, '무작위 200쌍, 반대 방향 5쌍 포함'
        check(rep, g, 'align_vector = 원본 (±q)', tol, av, optional=True)
    if U['wahba'] is not None:
        def wb():
            rng = np.random.default_rng(6)
            e = 0.0
            for _ in range(200):
                C = rng.standard_normal((3, 3)) * 100
                u, s, vt = np.linalg.svd(C)
                d = np.eye(3)
                d[2, 2] = np.linalg.det(u @ vt)
                e = max(e, float(np.abs(fit(U['wahba'](C), (3, 3)) - u @ d @ vt).max()))
            return e, '무작위 교차 행렬 200개, U·diag(1, 1, det(UVᵀ))·Vᵀ'
        check(rep, g, 'wahba = SVD 해 (det 보정 포함)', tol, wb, optional=True)


def raw60_P_hint(mine, demo, R):
    """P60이 틀릴 때 흔한 원인을 짚어 본다."""
    try:
        z = demo.pred['raw_mekf']
        P = z['initial_P60']
        d = mine['P60'] - P
        if np.abs(d[3:, 3:]).max() > 1e-10 * np.abs(P[3:, 3:]).max():
            return '바이어스 블록이 다름 (원본 σ_g²·I)'
        sg = demo.sig['gyro_rad_s']
        rw = np.eye(3) * sg ** 2 * .1
        for k, lab in ((60, None), (0, 'gyro 잡음 항 σ_g²·0.1·60·I가 빠짐'), (59, '잡음 항을 59초로 셈')):
            if lab and np.abs(mine['P60'][:3, :3] + (60 - k) * rw - P[:3, :3]).max() < 1e-12 * np.abs(P[:3, :3]).max():
                return lab
        return '자세 블록이 다름: inv(Rᵀ·info·R + I/rad(60)²) (몸체 좌표로 돌린 정보 행렬)을 확인'
    except Exception:
        return ''


def test_end_to_end_demo(rep, U, R, demo, tol):
    g = '종단'
    try:
        init = call_raw60(U, demo.inp['gyro_raw_rad_s'][:600], demo.inp['mag_raw_uT'][:60], demo.inp['B_I_uT'][:60], demo.sig)
        q, tr = call_run(U, demo.inp['gyro_raw_rad_s'], demo.inp['mag_raw_uT'], demo.inp['B_I_uT'], demo.sig, init)
    except Exception as ex:
        rep.add(g, 'demo raw_mekf: initialize_raw60 + run_mekf 실행', None, tol, f'예외 {type(ex).__name__}: {str(ex)[:170]}')
        return
    z = demo.pred['raw_mekf']
    rtr = {k: z['trace_' + k] for k in list(TRACE) + list(EXTRA)}
    compare_trace(rep, g, 'demo raw_mekf = 패키지', q, tr, z['qhat_wxyz'], rtr, tol)


# ----------------------------------------------------------------------------- 데이터셋
def harness_run_input(window_dir, profile):
    raw = np.load(window_dir / f'{profile}.npz')
    fld = np.load(window_dir / 'field_reference.npz')
    T = len(raw['mag_t_s'])
    return dict(gyro_t_s=np.arange(1, 10 * T + 1) / 10, gyro_raw_rad_s=raw['gyro_raw_rad_s'],
                mag_t_s=np.arange(1, T + 1, dtype=np.float64), mag_raw_uT=raw['mag_raw_uT'], B_I_uT=fld['B_I_uT'])


def test_dataset(rep, U, R, data_dir, args, work, tol):
    g = '데이터셋'
    man = json.loads((data_dir / 'manifest.json').read_text(encoding='utf-8'))
    W = int(man['window_s'])
    sigs = man['profile_sigmas']
    profiles = [p for p in PROFILES if p in sigs] if args.profiles == 'all' else args.profiles.split(',')
    for p in profiles:
        def same_sigma(p=p):
            mine, pkg = sigs[p], R.noise_sigmas(p)
            e = max(abs(mine['gyro_rad_s'] - pkg['gyro_rad_s']) / pkg['gyro_rad_s'], abs(mine['mag_uT'] - pkg['mag_uT']) / pkg['mag_uT'])
            return e, f'manifest σ_g {mine["gyro_rad_s"]:.6e}, σ_m {mine["mag_uT"]} = 패키지 noise_sigmas (run이 쓰는 Q, R)'
        check(rep, g, f'{SHORT[p]}: 데이터셋 σ = 패키지 --profile σ', 0.0, same_sigma)
    recs = {r['id']: r for r in man['records']}
    if args.windows:
        ids = [int(x) for x in args.windows.split(',')]
    else:
        order = sorted(recs)
        n = args.n_windows
        ids = [order[int(round(f * (len(order) - 1)))] for f in np.linspace(.1, .9, n)] if n > 0 else []
    jobs = []
    for i in ids:
        for p in profiles:
            d = data_dir / 'windows' / f'{i:04d}'
            if U['to_run_input'] is not None:
                inp = U['to_run_input'](d, p)
                if isinstance(inp, (str, Path)):
                    inp = dict(np.load(inp))
                ref_inp = harness_run_input(d, p)
                bad = [k for k in RUN_KEYS if np.abs(np.asarray(inp[k], float) - ref_inp[k]).max() > (1e-9 if k.endswith('_t_s') else 0)]
                if bad:
                    rep.add(g, f'창 {i:04d} {SHORT[p]}: to_run_input', status='FAIL', note='하네스 변환과 다른 키: ' + ', '.join(bad))
                    continue
                inp = {k: np.asarray(inp[k], dtype=np.float64) for k in RUN_KEYS}
            else:
                inp = harness_run_input(d, p)
            ip = work / f'in_{i:04d}_{SHORT[p]}.npz'
            np.savez_compressed(ip, **inp)
            jobs.append((i, p, ip, work / f'out_{i:04d}_{SHORT[p]}', inp))

    def run_pkg(job):
        i, p, ip, od, _ = job
        t0 = time.perf_counter()
        r = subprocess.run(pkg_python() + [str(PKG / 'run.py'), 'run', '--input', str(ip), '--output', str(od), '--profile', p,
                                           '--weights-set', f'{W}s', '--method', 'raw_mekf', '--trace'],
                           capture_output=True, text=True, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
        return r, time.perf_counter() - t0

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        results = list(ex.map(run_pkg, jobs))
    pkg_secs = time.perf_counter() - t0
    mine_secs = 0.0
    errs = []
    for (i, p, ip, od, inp), (r, secs) in zip(jobs, results):
        lab = f'창 {i:04d} {recs[i]["split"]} {SHORT[p]}'
        if r.returncode or not (od / 'raw_mekf' / 'prediction.npz').exists():
            rep.add(g, f'{lab}: 패키지 run', status='FAIL', note=(r.stderr or r.stdout)[-200:])
            continue
        z = dict(np.load(od / 'raw_mekf' / 'prediction.npz'))
        try:
            t1 = time.perf_counter()
            init = call_raw60(U, inp['gyro_raw_rad_s'][:600], inp['mag_raw_uT'][:60], inp['B_I_uT'][:60], sigs[p])
            q, tr = call_run(U, inp['gyro_raw_rad_s'], inp['mag_raw_uT'], inp['B_I_uT'], sigs[p], init)
            mine_secs += time.perf_counter() - t1
        except Exception as e:
            rep.add(g, f'{lab}: 내 raw60 + MEKF 실행', status='FAIL', note=f'{type(e).__name__}: {str(e)[:150]}')
            continue
        e = {}
        e['q60'] = float(per_sample('quat', init['q60'], z['initial_q60_wxyz'])[0])
        e['P60'] = float(per_sample('cov', init['P60'], z['initial_P60'])[0])
        e['qhat'] = float(per_sample('quat', q, z['qhat_wxyz']).max())
        first_bad = None
        for k, kind in list(TRACE.items()) + list(EXTRA.items()):
            if k not in tr:
                if k in TRACE:
                    e[k] = float('inf')
                continue
            ek, _, ib = err_of(kind, np.asarray(tr[k], float), z['trace_' + k], tol, '', 0)
            e[k] = ek
            if ib is not None and k in TRACE and (first_bad is None or ib < first_bad[0]):
                first_bad = (ib, k)
        worst_key = max(e, key=e.get)
        tru = np.load(data_dir / 'windows' / f'{i:04d}' / 'truth.npz')['q_true_wxyz'][1:]
        ang = np.degrees(R.fm.qangle(z['qhat_wxyz'], tru))
        note = f'최대 {worst_key}. 참고: 패키지 60초 {ang[59]:.2f}°, 60–{W}초 RMS {np.sqrt(np.mean(ang[60:] ** 2)):.2f}°'
        if first_bad is not None:
            note = f'처음 넘는 측정 갱신 n = {first_bad[0]} (t = {61 + first_bad[0]} s, {first_bad[1]}); ' + note
        errs.append(max(e.values()))
        rep.add(g, f'{lab}: q60·P60·qhat·trace {len(TRACE)}+{len(EXTRA)}키', max(e.values()), tol, note)
    if jobs:
        rep.add(g, '실행 시간', status='INFO',
                note=f'패키지 run {len(jobs)}번 {pkg_secs:.1f}초 (동시 {args.jobs}), 내 raw60 + MEKF 합계 {mine_secs:.1f}초, 창 {W}초')


# ----------------------------------------------------------------------------- 실행
def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='replace')
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--module', action='append', default=[], help='내 파일(.py). 여러 번 가능. 없으면 srcs 아래 .py 전부')
    ap.add_argument('--srcs', default=str(ME / 'srcs'), help='내 코드 폴더 (기본 my_filter\\srcs). 안의 파일은 패키지 모듈로 불러온다')
    ap.add_argument('--name', action='append', default=[], help='표준이름=내이름 (여러 번 가능)')
    ap.add_argument('--phi', choices=['exact', 'first'], default='exact',
                    help='전파 Φ 기준: exact(원본 닫힌꼴, 기본) 또는 first(1차 근사 I − [ω·dt]×, −dt·I로 먼저 짠 단계)')
    ap.add_argument('--tol', type=float, default=1e-10)
    ap.add_argument('--n', type=int, default=300, help='무작위 부품 검사 표본 수')
    ap.add_argument('--seed', type=int, default=20261125)
    ap.add_argument('--dataset', default=str(DATA600) if DATA600.exists() else None, help='내 데이터셋 폴더 (기본 data\\sensor_600s)')
    ap.add_argument('--raw60-windows', type=int, default=20, help='raw60을 원본과 비교할 데이터셋 창 수 (프로파일마다)')
    ap.add_argument('--n-windows', type=int, default=3, help='패키지 run과 비교할 데이터셋 창 수 (프로파일마다)')
    ap.add_argument('--windows', help='패키지 run과 비교할 창 번호 (쉼표로). 주면 --n-windows 대신')
    ap.add_argument('--profiles', default='all', help='프로파일 (쉼표로) 또는 all')
    ap.add_argument('--jobs', type=int, default=3, help='패키지 run 동시 실행 수')
    ap.add_argument('--no-dataset', action='store_true', help='데이터셋 묶음(패키지 run) 생략')
    ap.add_argument('--work', help='임시 폴더 (기본: 시스템 임시 폴더, 끝나면 지움)')
    ap.add_argument('--keep', action='store_true', help='임시 폴더를 지우지 않음')
    ap.add_argument('--verbose', action='store_true')
    ap.add_argument('--out', help='결과를 이 텍스트 파일에도 저장')
    args = ap.parse_args()
    first = args.phi == 'first'

    n_core, bad0 = original_core_changes()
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

    rep.say(f'4·5단계 MEKF·raw60 하네스  tol={args.tol:g}  Φ 기준={"1차 근사" if first else "닫힌꼴(원본)"}  n={args.n}  seed={args.seed}')
    rep.say(f'내 코드: {srcs}  (모듈 {len(modules)}개)')
    rep.say('대응: ' + ', '.join(found))
    rep.say(f'원본: {ORIG}')
    rep.say(f'패키지 실행: {" ".join(pkg_python())}')
    rep.say('')

    missing = demo_available()
    demo = Demo() if not missing else None
    if missing:
        rep.add('기준', '0단계 기준 출력', status='SKIP', note='파일 없음: ' + missing[0])
    else:
        test_reference(rep, R, demo)
    D = Inputs(args.seed, args.n)
    if any(U[k] is not None for k in ('phi_qd', 'reset_jacobian', 'mekf_propagate', 'mekf_update')):
        test_parts(rep, U, R, D, args.tol, first)
    else:
        rep.add('4 부품', 'phi_qd, reset_jacobian, mekf_propagate, mekf_update', status='SKIP', note='함수 없음 (권장·선택)')
    if U['run_mekf'] is None:
        rep.add('4 종단', 'run_mekf', status='SKIP', note='함수 없음 (4단계 필수)')
    elif demo is not None:
        test_run_demo(rep, U, R, demo, args.tol, first)
    data_dir = Path(args.dataset).resolve() if args.dataset else None
    if first:
        rep.add('5 raw60', '--phi first', status='SKIP', note='raw60, 종단, 데이터셋 묶음은 닫힌꼴 Φ로 바꾼 뒤')
    else:
        if U['initialize_raw60'] is None:
            rep.add('5 raw60', 'initialize_raw60', status='SKIP', note='함수 없음 (5단계 필수)')
        else:
            test_raw60(rep, U, R, demo, data_dir, args.raw60_windows, args.tol)
        if U['run_mekf'] is not None and U['initialize_raw60'] is not None:
            if demo is not None:
                test_end_to_end_demo(rep, U, R, demo, args.tol)
            if data_dir is not None and not args.no_dataset and (data_dir / 'manifest.json').exists():
                work = Path(args.work).resolve() if args.work else Path(tempfile.mkdtemp(prefix='stage45_harness_'))
                work.mkdir(parents=True, exist_ok=True)
                try:
                    test_dataset(rep, U, R, data_dir, args, work, args.tol)
                finally:
                    if not args.keep and not args.work:
                        shutil.rmtree(work, ignore_errors=True)
                    elif args.keep:
                        rep.say(f'임시 폴더 남김: {work}')
            else:
                rep.add('데이터셋', '패키지 run 비교', status='SKIP', note='--no-dataset 또는 데이터셋 없음')

    present = [f for f in U.values() if f is not None]
    mutated = [f.name for f in present if f.mutated]
    rep.add('공통', '입력 배열을 바꾸지 않음', status='PASS' if not mutated else 'FAIL', note=', '.join(mutated))
    odd = [f'{f.name}({",".join(sorted(f.dtypes))})' for f in present if f.dtypes - {'float64'}]
    rep.add('공통', '출력 dtype float64', status='PASS' if not odd else 'FAIL', note=' '.join(odd))
    n1, bad1 = original_core_changes()
    new_cache = pycache_dirs() - cache0
    rep.add('패키지', f'original_core SHA-256 {n_core}개 (시작·끝)', status='PASS' if not (bad0 or bad1) else 'FAIL',
            note=', '.join(sorted(set(bad0 + bad1))))
    rep.add('패키지', '새 __pycache__ 없음', status='PASS' if not new_cache else 'FAIL', note=', '.join(sorted(new_cache)))

    counts = {s: sum(r['status'] == s for r in rep.rows) for s in ('PASS', 'FAIL', 'WARN', 'SKIP', 'INFO')}
    rep.say('')
    rep.say('결과: ' + '  '.join(f'{s} {c}' for s, c in counts.items()))

    def clean(groups):
        return not any(r['status'] == 'FAIL' for r in rep.rows if r['group'] in groups)
    verdict = []
    if U['run_mekf'] is not None and clean({'4 부품', '4 종단'}):
        verdict.append('4단계 통과' + (' (1차 근사 Φ 기준. 닫힌꼴로 바꾼 뒤 기본 모드로 다시)' if first else ''))
    if not first and U['initialize_raw60'] is not None and clean({'5 raw60'}):
        verdict.append('5단계 통과')
    if (not first and U['run_mekf'] is not None and U['initialize_raw60'] is not None
            and clean({'4 부품', '4 종단', '5 raw60', '종단', '데이터셋'})
            and any(r['group'] == '데이터셋' and r['status'] == 'PASS' and '창' in r['label'] for r in rep.rows)):
        verdict.append('raw_mekf 완성 (demo와 내 데이터셋 창에서 패키지와 같음)')
    absent = [f'{k}({REQUIRED[k]}단계)' for k in REQUIRED if U[k] is None]
    rep.say('판정: ' + ('; '.join(verdict) if verdict else '아직 아님')
            + (f'. 없는 필수 함수: {", ".join(absent)}' if absent else '')
            + ('. 실패 있음: --verbose로 자세히' if counts['FAIL'] else ''))
    if args.out:
        Path(args.out).write_text('\n'.join(rep.lines) + '\n', encoding='utf-8')
    return 1 if counts['FAIL'] else 0


if __name__ == '__main__':
    sys.exit(main())
