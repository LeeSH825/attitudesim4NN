r"""1단계(쿼터니언) 비교 하네스.

직접 짠 쿼터니언 함수를 패키지의 원본 함수, scipy, 수학적 성질, 기준 trace와 비교한다.
원본은 읽기만 한다. 바이트코드를 쓰지 않고, 시작과 끝에 original_core SHA-256을 확인한다.
규약과 수식: my_filter\1단계_쿼터니언_수식.md

srcs 안의 파일은 패키지 모듈(srcs.quaternion)로 불러오므로, 내 코드는 상대 import만 쓰면 된다.

실행 (my_filter 폴더에서, 기본 대상은 srcs\quaternion.py):
    .venv\Scripts\python.exe -B checks\check_stage1_quaternion.py
    .venv\Scripts\python.exe -B checks\check_stage1_quaternion.py --module 다른파일.py --name qconj=inv --backend torch --verbose

찾는 함수 (없으면 SKIP, 이름이 다르면 --name 표준이름=내이름):
    qmul(a, b)      (N,4),(N,4) -> (N,4)    Hamilton 곱, wxyz              필수
    qconj(q)        (N,4) -> (N,4)          켤레 (단위 q의 역)               필수
    qnormalize(q)   (N,4) -> (N,4)                                        필수
    qexp(phi)       (N,3) -> (N,4)                                        필수
    qlog(q)         (N,4) -> (N,3)                                        필수
    skew(v)         (N,3) -> (N,3,3)                                      필수
    body(q, B)      (N,4),(N,3) -> (N,3)    R(q)^T B                       필수
    rotmat(q)       (N,4) -> (N,3,3)        R(q), body -> inertial         선택
    qangle(q, ref)  (N,4),(N,4) -> (N,)     자세 오차 각 [rad]               선택

종료 코드: FAIL이 하나라도 있으면 1, 아니면 0.
"""
import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

try:
    import torch  # noqa: E402
except Exception:  # torch 없이도 numpy 원본과는 비교할 수 있다
    torch = None

try:
    from scipy.spatial.transform import Rotation  # noqa: E402
except Exception:
    Rotation = None

HERE = Path(__file__).resolve().parent
ME = HERE.parent
PKG = ME.parent / 'BEE1012_Standalone_20261123'
ORIG = PKG / 'reference' / 'original_bee_20261116'
REF = ME / 'reference_outputs'

REQUIRED = ['qmul', 'qconj', 'qnormalize', 'qexp', 'qlog', 'skew', 'body']
OPTIONAL = ['rotmat', 'qangle']
CANDIDATES = {
    'qmul': ['qmul', 'multiply', 'mul', 'quat_mul', 'qmult'],
    'qconj': ['qconj', 'conj', 'conjugate', 'qinv', 'inv', 'inverse'],
    'qnormalize': ['qnormalize', 'normalize', 'normalise', 'qnorm'],
    'qexp': ['qexp', 'exp', 'Exp', 'quat_exp'],
    'qlog': ['qlog', 'log', 'Log', 'quat_log'],
    'skew': ['skew', 'hat', 'cross_matrix'],
    'body': ['body', 'body_field', 'body_prediction', 'to_body'],
    'rotmat': ['rotmat', 'rotation_matrix', 'dcm', 'as_matrix', 'to_matrix', 'R'],
    'qangle': ['qangle', 'angle_error', 'attitude_error_angle'],
}
TINY = 1e-300
METHODS = ['raw_mekf', 'sensor_nn_mekf', 'raw_split', 'frozen_sensor_split', 'proposed']


# ----------------------------------------------------------------------------- 불러오기
def load_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_user(target, srcs):
    """srcs 폴더 안의 .py는 패키지 모듈(srcs.quaternion …)로, 밖의 .py는 그 파일 하나로 불러온다.

    패키지로 불러오므로 내 코드는 상대 import(from .x import y)만 쓰면 된다.
    .py가 아닌 이름(예: srcs.quaternion)은 my_filter 기준 모듈 이름으로 본다.
    """
    p = Path(target)
    if p.suffix == '.py':
        p = p.resolve()
        if p.is_relative_to(srcs):
            sys.path.insert(0, str(srcs.parent))
            parts = p.relative_to(srcs).with_suffix('').parts
            if parts[-1] == '__init__':
                parts = parts[:-1]
            return importlib.import_module('.'.join((srcs.name, *parts)))
        sys.path.insert(0, str(p.parent))
        return load_path('stage1_user_' + p.stem, p)
    sys.path.insert(0, str(ME))
    return importlib.import_module(target)


def original_core_changes():
    manifest = json.loads((PKG / 'SOURCE_ASSET_MANIFEST.json').read_text(encoding='utf-8'))
    files = [e for e in manifest['files'] if e['group'] == 'original_core']
    bad = [e['path'] for e in files
           if hashlib.sha256((PKG / e['path']).read_bytes()).hexdigest() != e['sha256']]
    return len(files), bad


def pycache_dirs():
    return {str(d) for base in (PKG / 'bee1012', ORIG, ORIG / 'code') for d in base.glob('__pycache__')}


def torch_ref(f):
    def g(*args):
        return f(*[torch.from_numpy(np.array(a, dtype=np.float64, copy=True)) for a in args]).numpy()
    return g


def references():
    fm = load_path('stage1_orig_fast_mekf_reference', ORIG / 'fast_mekf_reference.py')
    pq = load_path('stage1_pkg_quaternion', PKG / 'bee1012' / 'quaternion.py')
    refs = {
        'qmul': [('fast_mekf_reference.qmul', fm.qmul), ('bee1012.quaternion.multiply', pq.multiply)],
        'qconj': [],
        'qnormalize': [('bee1012.quaternion.normalize', pq.normalize)],
        'qexp': [('fast_mekf_reference.qexp', fm.qexp), ('bee1012.quaternion.exp', pq.exp)],
        'qlog': [],
        'skew': [('fast_mekf_reference.skew', fm.skew)],
        'body': [('fast_mekf_reference.body_prediction', fm.body_prediction),
                 ('bee1012.quaternion.body_field', pq.body_field)],
        'qangle': [('fast_mekf_reference.qangle', fm.qangle)],
    }
    if torch is not None:
        m = load_path('stage1_orig_model', ORIG / 'code' / 'model.py')
        refs['qmul'].insert(1, ('model.qmul', torch_ref(m.qmul)))
        refs['qconj'].append(('model.qinv', torch_ref(m.qinv)))
        refs['qnormalize'].insert(0, ('model.qnorm', torch_ref(m.qnorm)))
        refs['qexp'].insert(1, ('model.qexp', torch_ref(m.qexp)))
        refs['qlog'].append(('model.qlog', torch_ref(m.qlog)))
        refs['skew'].append(('model.skew', torch_ref(m.skew)))
        refs['body'].insert(1, ('model.body', torch_ref(m.body)))
    return fm, refs


class UserFn:
    """사용자 함수 감싸기: 입력 복사, 입력 변경 감지, 출력 dtype 기록, numpy로 변환."""

    def __init__(self, key, name, fn, backend):
        self.key, self.name, self.fn, self.backend = key, name, fn, backend
        self.mutated = False
        self.dtypes = set()

    def __call__(self, *args):
        base = [np.array(a, dtype=np.float64, copy=True) for a in args]
        work = [b.copy() for b in base]
        ins = [torch.from_numpy(w) for w in work] if self.backend == 'torch' else work
        out = self.fn(*ins)
        if any(not np.array_equal(b, w, equal_nan=True) for b, w in zip(base, work)):
            self.mutated = True
        if torch is not None and isinstance(out, torch.Tensor):
            self.dtypes.add(str(out.dtype).replace('torch.', ''))
            return out.detach().cpu().numpy()
        out = np.asarray(out)
        self.dtypes.add(str(out.dtype))
        return out


# ----------------------------------------------------------------------------- 오차와 보고
def rowwise_err(u, o, floor, sign=False):
    """표본별 max|u-o| / max(max|o|, floor)의 최댓값과 그 표본 번호. sign=True면 ±o 중 가까운 쪽."""
    u = np.asarray(u, dtype=np.float64)
    o = np.asarray(o, dtype=np.float64)
    if u.shape != o.shape:
        raise ValueError(f'출력 모양 {u.shape}, 기준 모양 {o.shape}')
    n = o.shape[0] if o.ndim else 1
    U, O = u.reshape(n, -1), o.reshape(n, -1)
    d = np.abs(U - O).max(axis=1)
    if sign:
        d = np.minimum(d, np.abs(U + O).max(axis=1))
    size = np.abs(O).max(axis=1)
    r = d / np.where(size == 0, 1.0, np.maximum(size, floor))  # 기준이 정확히 0인 표본은 절대 오차
    r = np.where(np.isfinite(r), r, np.inf)
    i = int(np.argmax(r))
    return float(r[i]), i


def mode_err(u, o, mode):
    if mode == 'abs':
        return rowwise_err(u, o, 1.0)
    if mode == 'abs±':
        return rowwise_err(u, o, 1.0, sign=True)
    if mode == 'rel':
        return rowwise_err(u, o, TINY)
    if mode == 'rel±':
        return rowwise_err(u, o, TINY, sign=True)
    if mode == 'quat':  # w는 절대, 벡터부는 상대
        u, o = np.asarray(u, dtype=np.float64), np.asarray(o, dtype=np.float64)
        if u.shape != o.shape:
            raise ValueError(f'출력 모양 {u.shape}, 기준 모양 {o.shape}')
        a = rowwise_err(u[..., :1], o[..., :1], 1.0)
        b = rowwise_err(u[..., 1:], o[..., 1:], TINY)
        return a if a[0] >= b[0] else b
    raise KeyError(mode)


class Report:
    def __init__(self, tol, verbose):
        self.tol, self.verbose, self.rows, self.lines = tol, verbose, [], []

    def say(self, text=''):
        print(text)
        self.lines.append(text)

    def add(self, group, label, err=None, note='', status=None, optional=False, detail=None):
        if status is None:
            ok = err is not None and err <= self.tol
            status = 'PASS' if ok else ('WARN' if optional else 'FAIL')
        self.rows.append(dict(group=group, label=label, err=err, status=status, note=note))
        e = '' if err is None else f'{err:9.2e}'
        self.say(f'{status:4s}  {group:10s} {label:52s} {e:>9s}  {note}')
        if detail and (self.verbose and status in ('FAIL', 'WARN')):
            for line in detail:
                self.say('            ' + line)


def check(rep, group, label, fn, optional=False):
    """fn() -> (err, note[, detail]). 예외는 FAIL(선택 검사는 WARN)로 기록."""
    try:
        res = fn()
    except Exception as ex:
        rep.add(group, label, None, f'예외 {type(ex).__name__}: {str(ex)[:150]}', optional=optional)
        return
    if res is None:
        return
    err, note = res[0], res[1]
    detail = res[2] if len(res) > 2 else None
    rep.add(group, label, err, note, optional=optional, detail=detail)


def over(sets, user, ref, mode):
    """sets = [(대역 이름, 인자 튜플)]. user/ref 둘 다 호출해 가장 큰 오차와 위치를 낸다."""
    worst, where, detail = -1.0, '', None
    for band, args in sets:
        u, o = user(*args), ref(*args)
        e, i = mode_err(u, o, mode)
        if e > worst:
            worst, where = e, f'최악: {band}, 표본 {i}'
            detail = [f'입력 {k}: {np.array2string(np.asarray(a)[i], precision=17)}' for k, a in enumerate(args)]
            detail += [f'내 출력: {np.array2string(np.asarray(u)[i], precision=17)}',
                       f'기준:   {np.array2string(np.asarray(o)[i], precision=17)}']
    return worst, where, detail


# ----------------------------------------------------------------------------- 입력
class Inputs:
    def __init__(self, seed, n, fm):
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

        self.dirs, self.logu, self.unit = dirs, logu, unit
        # 회전벡터 대역 (θ ≤ π)
        self.rv = [('θ=0', np.zeros((8, 3)))]
        for lo, hi in [(1e-20, 1e-12), (1e-12, 1e-9), (1e-9, 1e-7), (1e-7, 1e-4), (1e-4, 1e-1)]:
            self.rv.append((f'θ {lo:.0e}..{hi:.0e}', dirs(n) * logu(lo, hi, n)[:, None]))
        self.rv.append(('θ 0.1..3', dirs(n) * rng.uniform(.1, 3., n)[:, None]))
        self.rv.append(('θ π-1e-3..π-1e-9', dirs(n) * (np.pi - logu(1e-9, 1e-3, n))[:, None]))
        self.rv_big = [('θ π..4π', dirs(n) * rng.uniform(np.pi, 4 * np.pi, n)[:, None])]
        # 쿼터니언과 벡터
        self.uq, self.uq2, self.uq3 = unit(n), unit(n), unit(n)
        self.nq = rng.standard_normal((n, 4)) * 10 ** rng.uniform(-3, 3, (n, 1))
        self.nq2 = rng.standard_normal((n, 4)) * 10 ** rng.uniform(-3, 3, (n, 1))
        self.scale = logu(.1, 10., n)[:, None]
        self.B = dirs(n) * rng.uniform(20., 60., n)[:, None]
        self.v = rng.standard_normal((n, 3)) * 10 ** rng.uniform(-3, 3, (n, 1))
        self.v2 = rng.standard_normal((n, 3)) * 10 ** rng.uniform(-3, 3, (n, 1))
        self.near_id = fm.qexp(dirs(n) * logu(1e-12, 1e-4, n)[:, None])
        self.near_id2 = fm.qexp(dirs(n) * logu(1e-12, 1e-4, n)[:, None])
        # 검사 안에서 쓰는 난수도 여기서 미리 뽑는다(어떤 함수가 빠져도 같은 seed면 같은 입력)
        self.d4, self.dn, self.dn2 = dirs(4), dirs(n), dirs(n)
        self.prop = [(unit(32), dirs(32)) for _ in range(3)]


# ----------------------------------------------------------------------------- 검사
def test_qmul(rep, U, R, D, fm):
    f = U['qmul']
    sets = [('단위×단위', (D.uq, D.uq2)), ('임의 크기', (D.nq, D.nq2)),
            ('항등 근처', (D.near_id, D.near_id2)), ('단위×항등 근처', (D.uq, D.near_id))]
    for name, ref in R['qmul']:
        check(rep, 'qmul', f'원본 {name}', lambda ref=ref: over(sets, f, ref, 'abs'))

    def hamilton():
        r = f(np.array([[0., 1, 0, 0]]), np.array([[0., 0, 1, 0]]))
        e, _ = rowwise_err(r, [[0., 0, 0, 1]], 1.0)
        note = ''
        if np.allclose(r, [[0, 0, 0, -1]]):
            note = 'i⊗j = −k: JPL 곱이거나 인자 순서가 바뀜'
        return e, note

    def identity_left():
        r = f(np.tile([1., 0, 0, 0], (len(D.uq), 1)), D.uq)
        e, _ = rowwise_err(r, D.uq, 1.0)
        return e, '' if e <= rep.tol else '(1,0,0,0)이 항등이 아님: xyzw 순서일 수 있음'

    check(rep, 'qmul', 'Hamilton: i⊗j = k', hamilton)
    check(rep, 'qmul', 'wxyz: (1,0,0,0)⊗q = q', identity_left)
    check(rep, 'qmul', '결합법칙 (a⊗b)⊗c = a⊗(b⊗c)',
          lambda: over([('단위', (D.uq, D.uq2, D.uq3))], lambda a, b, c: f(f(a, b), c),
                       lambda a, b, c: f(a, f(b, c)), 'abs'))


def test_qconj(rep, U, R, D, fm):
    f = U['qconj']
    sets = [('단위', (D.uq,)), ('임의 크기', (D.nq,))]
    for name, ref in R['qconj']:
        check(rep, 'qconj', f'원본 {name}', lambda ref=ref: over(sets, f, ref, 'abs'))
    check(rep, 'qconj', 'q⊗q* = (|q|²,0,0,0) (곱은 원본)',
          lambda: over(sets, lambda q: fm.qmul(q, f(q)),
                       lambda q: np.c_[np.sum(q * q, axis=1), np.zeros((len(q), 3))], 'abs'))


def test_qnormalize(rep, U, R, D, fm):
    f = U['qnormalize']
    sets = [('임의 크기 1e-3..1e3', (D.nq,)), ('단위', (D.uq,))]
    for name, ref in R['qnormalize']:
        check(rep, 'qnormalize', f'원본 {name}', lambda ref=ref: over(sets, f, ref, 'abs'))

    def shape_hint():
        r = f(D.nq[:3])
        if r.shape != (3, 4):
            return float('inf'), f'출력 모양 {r.shape}: 크기(노름)를 반환하는 함수일 수 있음, --name qnormalize=...'
        return over(sets, lambda q: np.linalg.norm(f(q), axis=1, keepdims=True),
                    lambda q: np.ones((len(q), 1)), 'abs')

    check(rep, 'qnormalize', '|normalize(q)| = 1', shape_hint)


def test_qexp(rep, U, R, D, fm):
    f = U['qexp']
    sets = [(b, (phi,)) for b, phi in D.rv]
    for name, ref in R['qexp']:
        check(rep, 'qexp', f'원본 {name} (θ≤π; w 절대, 벡터부 상대)',
              lambda ref=ref: over(sets, f, ref, 'quat'))

    def big(ref):
        e, where, detail = over([(b, (phi,)) for b, phi in D.rv_big], f, ref, 'abs')
        if e <= rep.tol:
            return e, where
        e2, _, _ = over([(b, (phi,)) for b, phi in D.rv_big], f, ref, 'abs±')
        if e2 <= rep.tol:
            return e, '같은 회전이지만 부호가 원본과 다름(원본은 θ>π에서 w<0을 그대로 둠)', detail
        return e, where, detail

    for name, ref in R['qexp'][:1]:
        check(rep, 'qexp', f'원본 {name} (θ π..4π)', lambda ref=ref: big(ref), optional=True)

    def zero():
        r = f(np.zeros((4, 3)))
        e, _ = rowwise_err(r, np.tile([1., 0, 0, 0], (4, 1)), 1.0)
        if np.array_equal(r, np.tile([1., 0, 0, 0], (4, 1))):
            return e, ''
        if not np.all(np.isfinite(r)):
            return e, 'NaN/inf: θ=0에서 0/0'
        if np.allclose(r, np.tile([0., 0, 0, 1], (4, 1))):
            return e, '(0,0,0,1): xyzw 순서로 보임'
        return e, '정확히 (1,0,0,0)이 아님'

    def order():
        r = f(np.array([[.5, 0, 0]]))
        e, _ = rowwise_err(r, [[np.cos(.25), np.sin(.25), 0, 0]], 1.0)
        note = 'xyzw 순서로 보임' if np.allclose(r, [[np.sin(.25), 0, 0, np.cos(.25)]]) else ''
        return e, note

    check(rep, 'qexp', 'Exp(0) = (1,0,0,0) 정확히', zero)
    check(rep, 'qexp', 'wxyz: Exp((0.5,0,0)) = (cos .25, sin .25, 0, 0)', order)
    check(rep, 'qexp', '|Exp(φ)| = 1',
          lambda: over(sets + [(b, (p,)) for b, p in D.rv_big],
                       lambda p: np.linalg.norm(f(p), axis=1, keepdims=True),
                       lambda p: np.ones((len(p), 1)), 'abs'))
    if Rotation is not None:
        check(rep, 'qexp', 'scipy from_rotvec (± 같은 회전)',
              lambda: over(sets, f, lambda p: Rotation.from_rotvec(p).as_quat()[:, [3, 0, 1, 2]], 'abs±'))


def test_qlog(rep, U, R, D, fm):
    f = U['qlog']
    forms = {
        'Exp(φ)': lambda q, s: q,
        '−Exp(φ)': lambda q, s: -q,
        's·Exp(φ), s∈[0.1,10]': lambda q, s: s[:len(q)] * q,
        '−s·Exp(φ)': lambda q, s: -s[:len(q)] * q,
    }
    notes = {'−Exp(φ)': 'w<0에서 부호를 뒤집지 않는 것 같음',
             's·Exp(φ), s∈[0.1,10]': '정규화하지 않는 것 같음'}
    for name, ref in R['qlog']:
        base = {}
        for form, g in forms.items():
            sets = [(b, (g(fm.qexp(phi), D.scale),)) for b, phi in D.rv]

            def run(sets=sets, ref=ref, form=form):
                e, where, detail = over(sets, f, ref, 'rel')
                base.setdefault('e', e)  # 첫 형태(Exp(φ))의 오차
                if e > rep.tol and form in notes and base['e'] <= rep.tol:  # Exp(φ)는 맞는데 이 형태만 틀릴 때
                    where = notes[form] + '; ' + where
                return e, where, detail
            check(rep, 'qlog', f'원본 {name}: {form} (상대)', run)

        def special(ref=ref):
            n = D.d4
            q = np.vstack([[1., 0, 0, 0], [-1., 0, 0, 0], np.c_[-1e-12 * np.ones(4), n * np.sqrt(1 - 1e-24)]])
            e, where, detail = over([('항등, −항등, w=−1e-12', (q,))], f, ref, 'abs')
            note = '' if e <= rep.tol else 'w<0인 180° 근처에서 원본은 부호를 뒤집음; ' + where
            return e, note, detail
        check(rep, 'qlog', f'원본 {name}: 항등, −항등, w=−1e-12', special)
    check(rep, 'qlog', 'w=0 (정확히 180°): ±π·n 둘 다 허용',
          lambda: over([('w=0', (np.c_[np.zeros(len(D.dn)), D.dn],))], f,
                       lambda q: np.pi * q[:, 1:], 'abs±'))
    check(rep, 'qlog', 'Log(Exp(φ)) = φ (Exp는 원본, 상대)',
          lambda: over([(b, (phi,)) for b, phi in D.rv], lambda p: f(fm.qexp(p)), lambda p: p, 'rel'))
    if Rotation is not None:
        check(rep, 'qlog', 'scipy as_rotvec (상대)',
              lambda: over([(b, (fm.qexp(phi),)) for b, phi in D.rv], f,
                           lambda q: Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_rotvec(), 'rel'))


def test_skew(rep, U, R, D, fm):
    f = U['skew']
    sets = [('크기 1e-3..1e3', (D.v,)), ('0', (np.zeros((4, 3)),))]
    for name, ref in R['skew']:
        check(rep, 'skew', f'원본 {name}', lambda ref=ref: over(sets, f, ref, 'abs'))
    check(rep, 'skew', 'skew(a) b = a × b',
          lambda: over([('임의', (D.v, D.v2))], lambda a, b: (f(a) @ b[..., None])[..., 0], np.cross, 'abs'))
    check(rep, 'skew', 'skew(a)ᵀ = −skew(a)',
          lambda: over([('임의', (D.v,))], lambda a: np.swapaxes(f(a), -1, -2), lambda a: -f(a), 'abs'))


def test_rotmat(rep, U, R, D, fm):
    f = U['rotmat']
    sets = [('단위', (D.uq,)), ('항등 근처', (D.near_id,))]
    if Rotation is not None:
        check(rep, 'rotmat', 'scipy from_quat(xyzw).as_matrix()',
              lambda: over(sets, f, lambda q: Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix(), 'abs'))
    check(rep, 'rotmat', 'R(p⊗q) = R(p) R(q) (곱은 원본)',
          lambda: over([('단위', (D.uq, D.uq2))], lambda p, q: f(fm.qmul(p, q)),
                       lambda p, q: f(p) @ f(q), 'abs'))
    check(rep, 'rotmat', 'RᵀR = I',
          lambda: over(sets, lambda q: np.swapaxes(f(q), -1, -2) @ f(q),
                       lambda q: np.broadcast_to(np.eye(3), (len(q), 3, 3)), 'abs'))
    check(rep, 'rotmat', 'det R = 1',
          lambda: over(sets, lambda q: np.linalg.det(f(q))[:, None], lambda q: np.ones((len(q), 1)), 'abs'))
    check(rep, 'rotmat', 'R(−q) = R(q)', lambda: over(sets, lambda q: f(-q), f, 'abs'))
    check(rep, 'rotmat', 'R(q)ᵀB = 원본 body_prediction(q, B)',
          lambda: over([('단위', (D.uq, D.B))], lambda q, b: (np.swapaxes(f(q), -1, -2) @ b[..., None])[..., 0],
                       fm.body_prediction, 'abs'))


def test_body(rep, U, R, D, fm):
    f = U['body']
    sets = [('단위 q, |B| 20..60', (D.uq, D.B)), ('항등 근처 q', (D.near_id, D.B)),
            ('단위 q, 단위 B', (D.uq2, D.dn2))]
    for name, ref in R['body']:
        check(rep, 'body', f'원본 {name}', lambda ref=ref: over(sets, f, ref, 'abs'))
    if Rotation is not None:
        check(rep, 'body', 'scipy Rotation(q).inv().apply(B)',
              lambda: over(sets, f, lambda q, b: Rotation.from_quat(q[:, [1, 2, 3, 0]]).inv().apply(b), 'abs'))

    def direction():
        q = fm.qexp(np.array([[0., 0, np.pi / 2]]))
        r = f(q, np.array([[1., 0, 0]]))
        e, _ = rowwise_err(r, [[0., -1, 0]], 1.0)
        note = 'R(q)B를 계산함(전치가 빠졌거나 켤레를 씀)' if np.allclose(r, [[0, 1, 0]]) else ''
        return e, note

    check(rep, 'body', 'z축 90°: body(q, x_I) = (0,−1,0)', direction)
    check(rep, 'body', 'body(p⊗q, B) = body(q, body(p, B)) (곱은 원본)',
          lambda: over([('단위', (D.uq, D.uq2, D.B))], lambda p, q, b: f(fm.qmul(p, q), b),
                       lambda p, q, b: f(q, f(p, b)), 'abs'))
    check(rep, 'body', 'body(−q, B) = body(q, B)', lambda: over(sets[:1], lambda q, b: f(-q, b), f, 'abs'))


def test_qangle(rep, U, R, D, fm):
    f = U['qangle']
    small = [(b, (D.uq[:len(phi)], fm.qmul(D.uq[:len(phi)], fm.qexp(phi)))) for b, phi in D.rv[1:-1]]
    sets = [('임의 쌍', (D.uq, D.uq2)), ('부호 반전 q', (-D.uq, D.uq2)), ('부호 반전 ref', (D.uq, -D.uq2))] + small
    # 절대 오차 [rad]: 아주 작은 상대 회전은 입력 자체의 반올림(1e-16) 수준이라 상대 비교가 의미 없다.
    for name, ref in R['qangle']:
        check(rep, 'qangle', f'원본 {name} (절대, rad)', lambda ref=ref: over(sets, f, ref, 'abs'))
    check(rep, 'qangle', 'qangle(q, q) = 0',
          lambda: over([('같은 q', (D.uq, D.uq))], f, lambda a, b: np.zeros(len(a)), 'abs'))


def test_propagation(rep, U, D, fm):
    need = ['qmul', 'qexp', 'qnormalize']
    if any(U[k] is None for k in need):
        rep.add('전파', '6000번 전파', status='SKIP', note='qmul, qexp, qnormalize가 모두 있어야 함')
        return
    mul, ex, nrm = U['qmul'], U['qexp'], U['qnormalize']
    steps, dt = 6000, .1
    rates = [('태양지향 2e-5 °/s', np.deg2rad(2e-5)), ('지구지향 0.063 °/s', np.deg2rad(.063)),
             ('slew 0.95 °/s', np.deg2rad(.95))]
    for (label, rate), (q0, d) in zip(rates, D.prop):
        def run(rate=rate, q0=q0, d=d):
            w = d * rate
            qu, qr = q0.copy(), q0.copy()
            for _ in range(steps):
                qu = nrm(mul(qu, ex(w * dt)))
                qr = fm.qmul(qr, fm.qexp(w * dt))
                qr = qr / np.linalg.norm(qr, axis=1, keepdims=True)
            e1, _ = rowwise_err(qu, qr, 1.0)
            e2, _ = rowwise_err(qu, fm.qmul(q0, fm.qexp(w * dt * steps)), 1.0)
            return max(e1, e2), f'원본 전파와 {e1:.1e}, 닫힌꼴 q0⊗Exp(ω·600s)와 {e2:.1e}'
        check(rep, '전파', f'q⊗Exp(ω·0.1) 6000번, {label}', run)


def test_traces(rep, U):
    need = ['qmul', 'qexp', 'qnormalize', 'body']
    if any(U[k] is None for k in need):
        rep.add('실데이터', 'reference_outputs trace', status='SKIP', note='qmul, qexp, qnormalize, body가 모두 있어야 함')
        return
    files = [REF / 'demo' / n for n in ('demo_input.npz', 'clean_input.npz', 'truth.npz')]
    files += [REF / 'demo_run' / m / 'prediction.npz' for m in METHODS]
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        rep.add('실데이터', 'reference_outputs trace', status='SKIP', note='파일 없음: ' + missing[0])
        return
    mul, ex, nrm, body = U['qmul'], U['qexp'], U['qnormalize'], U['body']
    inp, cl, tr = (np.load(p) for p in files[:3])
    runs = {m: np.load(REF / 'demo_run' / m / 'prediction.npz') for m in METHODS}
    j = 60 + np.arange(30)

    def worst(fn):
        out = [(fn(d), m) for m, d in runs.items()]
        e, m = max(out, key=lambda x: x[0])
        return e, f'최악: {m}'

    def post(d):
        return rowwise_err(nrm(mul(d['trace_qprior'], ex(d['trace_correction_rad']))), d['trace_qpost'], 1.0)[0]

    def prior(d):
        g = d['gyro_used_rad_s']
        bias = d['trace_bias_post_rad_s'] if 'trace_bias_post_rad_s' in d.files else np.zeros((30, 3))
        q = np.vstack([d['initial_q60_wxyz'][None], d['trace_qpost'][:-1]])
        b = np.vstack([np.zeros((1, 3)), bias[:-1]])
        for i in range(10):
            q = nrm(mul(q, ex((g[600 + 10 * np.arange(30) + i] - b) * .1)))
        return rowwise_err(q, d['trace_qprior'], 1.0)[0]

    def innov(d):
        return rowwise_err(d['mag_used_uT'][j] - body(d['trace_qprior'], inp['B_I_uT'][j]),
                           d['trace_innovation_uT'], 1.0)[0]

    def truth_mag():
        return rowwise_err(body(tr['q_true_wxyz'], cl['B_I_uT']), cl['mag_true_B_uT'], 1.0)[0], ''

    def truth_int():
        q = tr['q_true_wxyz'][:-1]
        g = cl['gyro_true_rad_s']
        for i in range(10):
            q = nrm(mul(q, ex(g[10 * (np.arange(89) + 1) + i] * .1)))
        return rowwise_err(q, tr['q_true_wxyz'][1:], 1.0)[0], ''

    check(rep, '실데이터', '5방법 qpost = normalize(qprior⊗Exp(correction))', lambda: worst(post))
    check(rep, '실데이터', '5방법 qprior = 직전 qpost에서 gyro 10번 전파', lambda: worst(prior))
    check(rep, '실데이터', '5방법 innovation = m − body(qprior, B_I) [µT]', lambda: worst(innov))
    check(rep, '실데이터', '데모 참값 m_B = body(q_true, B_I) [µT]', truth_mag)
    check(rep, '실데이터', '데모 참값 q를 gyro_true로 89초 전파', truth_int)


def test_shapes(rep, U, D):
    args = {
        'qmul': (D.uq[:10], D.uq2[:10]), 'qconj': (D.uq[:10],), 'qnormalize': (D.nq[:10],),
        'qexp': (D.rv[4][1][:10],), 'qlog': (D.uq[:10],), 'skew': (D.v[:10],), 'body': (D.uq[:10], D.B[:10]),
        'rotmat': (D.uq[:10],), 'qangle': (D.uq[:10], D.uq2[:10]),
    }
    single, multi = [], []
    for k, a in args.items():
        f = U[k]
        if f is None:
            continue
        try:
            full = np.asarray(f(*a))
        except Exception:  # (N,·) 배치부터 안 되면 그 함수의 다른 검사에서 이미 FAIL
            single.append(k + '(배치부터 실패)')
            continue
        try:
            if rowwise_err(np.asarray(f(*[x[0] for x in a]))[None], full[:1], 1.0)[0] > rep.tol:
                single.append(k)
        except Exception:
            single.append(k)
        try:
            r = f(*[x.reshape((2, 5) + x.shape[1:]) for x in a])
            if rowwise_err(np.asarray(r).reshape(full.shape), full, 1.0)[0] > rep.tol:
                multi.append(k)
        except Exception:
            multi.append(k)
    rep.add('모양', '배치 없는 입력 (4,), (3,)', 0.0 if not single else float('inf'),
            '안 되는 함수: ' + ', '.join(single) if single else '', optional=True)
    rep.add('모양', '2차원 배치 (2,5,·)', 0.0 if not multi else float('inf'),
            '안 되는 함수: ' + ', '.join(multi) if multi else '', optional=True)


def test_originals(rep, R, D):
    """원본끼리 같은지 (기준 자체가 일관적인지). INFO로만 표시."""
    sets = {
        'qmul': [(D.uq, D.uq2), (D.nq, D.nq2)], 'qnormalize': [(D.nq,)],
        'qexp': [(phi,) for _, phi in D.rv], 'skew': [(D.v,)], 'body': [(D.uq, D.B)],
    }
    for k, argsets in sets.items():
        refs = R[k]
        if len(refs) < 2:
            continue
        e = 0.0
        for args in argsets:
            base = refs[0][1](*args)
            for _, r in refs[1:]:
                e = max(e, mode_err(r(*args), base, 'abs')[0])
        rep.add('원본끼리', f'{k}: ' + ' / '.join(n for n, _ in refs), e, status='INFO')


# ----------------------------------------------------------------------------- 실행
def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='replace')
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--module', default=None,
                    help='내 쿼터니언 파일(.py) 또는 my_filter 기준 모듈 이름 (기본 <srcs>\\quaternion.py)')
    ap.add_argument('--srcs', default=str(ME / 'srcs'),
                    help='내 코드 폴더. 이 안의 .py는 패키지 모듈(srcs.quaternion …)로 불러온다 (기본 my_filter\\srcs)')
    ap.add_argument('--name', action='append', default=[], help='표준이름=내이름 (여러 번 가능)')
    ap.add_argument('--backend', choices=['numpy', 'torch'], default='numpy', help='내 함수에 넘길 배열 종류')
    ap.add_argument('--tol', type=float, default=1e-10)
    ap.add_argument('--n', type=int, default=2000, help='대역마다 표본 수')
    ap.add_argument('--seed', type=int, default=20261124)
    ap.add_argument('--verbose', action='store_true', help='실패한 검사의 최악 표본을 출력')
    ap.add_argument('--out', help='결과를 이 텍스트 파일에도 저장')
    args = ap.parse_args()
    if args.backend == 'torch' and torch is None:
        sys.exit('torch를 불러올 수 없어 --backend torch를 쓸 수 없음')

    n_core, bad0 = original_core_changes()
    cache0 = pycache_dirs()
    rep = Report(args.tol, args.verbose)
    srcs = Path(args.srcs).resolve()
    if args.module is None:
        args.module = str(srcs / 'quaternion.py')
    user = load_user(args.module, srcs)
    fm, R = references()

    overrides = dict(s.split('=', 1) for s in args.name)
    unknown = set(overrides) - set(REQUIRED + OPTIONAL)
    if unknown:
        sys.exit('--name의 표준 이름이 아님: ' + ', '.join(sorted(unknown)))

    def library(nm, obj):  # `from numpy import exp` 같은 라이브러리 함수는 자동 대응에서 뺀다
        libs = [np, math] + ([torch] if torch is not None else [])
        return any(getattr(lib, nm, None) is obj for lib in libs)

    U, found = {}, []
    for key in REQUIRED + OPTIONAL:
        explicit = key in overrides
        names = [overrides[key]] if explicit else CANDIDATES[key]
        fn = next(((nm, getattr(user, nm)) for nm in names if callable(getattr(user, nm, None))
                   and (explicit or not library(nm, getattr(user, nm)))), None)
        if explicit and fn is None:
            sys.exit(f'--name {key}={overrides[key]}: 내 모듈에 그런 함수가 없음')
        U[key] = UserFn(key, fn[0], fn[1], args.backend) if fn else None
        found.append(f'{key}={fn[0]}' if fn else f'{key}=없음')

    rep.say(f'1단계 쿼터니언 하네스  tol={args.tol:g}  n={args.n}  seed={args.seed}  backend={args.backend}')
    rep.say(f'내 모듈: {getattr(user, "__file__", args.module)}')
    rep.say('대응: ' + ', '.join(found))
    rep.say(f'원본: {ORIG}')
    if torch is None:
        rep.say('주의: torch가 없어 model.py 원본(qlog, qinv 포함)과는 비교하지 않음')
    rep.say('')

    D = Inputs(args.seed, args.n, fm)
    test_originals(rep, R, D)
    tests = {'qmul': test_qmul, 'qconj': test_qconj, 'qnormalize': test_qnormalize, 'qexp': test_qexp,
             'qlog': test_qlog, 'skew': test_skew, 'body': test_body, 'rotmat': test_rotmat,
             'qangle': test_qangle}
    for key, t in tests.items():
        if U[key] is None:
            rep.add(key, '함수 없음', status='SKIP', note='선택' if key in OPTIONAL else '필수')
        else:
            t(rep, U, R, D, fm)
    test_propagation(rep, U, D, fm)
    test_traces(rep, U)
    test_shapes(rep, U, D)

    present = [f for f in U.values() if f is not None]
    mutated = [f.name for f in present if f.mutated]
    rep.add('공통', '입력 배열을 바꾸지 않음', 0.0 if not mutated else float('inf'),
            '바꾼 함수: ' + ', '.join(mutated) if mutated else '')
    odd = [f'{f.name}({",".join(sorted(f.dtypes))})' for f in present if f.dtypes - {'float64'}]
    rep.add('공통', '출력 dtype float64', 0.0 if not odd else float('inf'), ' '.join(odd))
    n_core1, bad1 = original_core_changes()
    new_cache = pycache_dirs() - cache0
    rep.add('패키지', f'original_core SHA-256 {n_core}개 (시작·끝)', 0.0 if not (bad0 or bad1) else float('inf'),
            ', '.join(sorted(set(bad0 + bad1))))
    rep.add('패키지', '__pycache__가 새로 생기지 않음', 0.0 if not new_cache else float('inf'),
            ', '.join(sorted(new_cache)))

    count = {s: sum(r['status'] == s for r in rep.rows) for s in ('PASS', 'FAIL', 'WARN', 'SKIP', 'INFO')}
    missing = [k for k in REQUIRED if U[k] is None]
    rep.say('')
    rep.say('결과: ' + '  '.join(f'{s} {c}' for s, c in count.items()))
    if count['FAIL'] == 0 and not missing:
        rep.say('판정: 1단계 통과 (필수 함수 7개 모두 있고 실패 없음)')
    elif count['FAIL'] == 0:
        rep.say('판정: 아직 아님. 없는 필수 함수: ' + ', '.join(missing))
    else:
        rep.say('판정: 실패 있음. --verbose로 최악 표본을 볼 수 있음')
    if args.out:
        Path(args.out).write_text('\n'.join(rep.lines) + '\n', encoding='utf-8')
    return 1 if count['FAIL'] else 0


if __name__ == '__main__':
    sys.exit(main())
