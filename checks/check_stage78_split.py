r"""7·8단계(Split-KalmanNet, 은닉 특징 + FiLM) 비교 하네스.

직접 짠 이득망, 상태 전달, FiLM을 패키지 원본(model.Adapter, native_adapter.Native.update/advance,
af_core.Gain)과 0단계 기준 출력에 비교한다. 원본은 읽기만 한다. 바이트코드를 쓰지 않고, 시작과 끝에
original_core와 models\inference의 SHA-256을 확인한다.
수식과 규약: my_filter\7-8단계_Split_FiLM_수식.md (하네스 사용법은 10절)

    기준        패키지 run_split이 0단계 demo 세 방법을 비트 단위로 다시 내는지. 수식 문서의 식(하네스 안 함수)이
                원본 Adapter와 같은지(갱신 한 번, demo 종단). 체크포인트 사실
    7 불러오기  특징 없는 이득 체크포인트 12개(RAW_SPLIT, FROZEN_SENSOR_SPLIT × 3 프로파일 × 600s·3600s)를
                strict로 불러 키·모양·dtype·값·eval. build_gain(norm, context)의 키 집합
    8 불러오기  PROPOSED 체크포인트 6개 (FiLM 키 포함)
    7 부품      측정 갱신 한 번(첫 갱신, 이후 갱신, 배치 3): 특징, 이득, 새 상태 8개를 원본과 비교.
                틀리면 흔한 실수 중 어느 것과 같은지 알려 준다. 은닉 특징을 바꿔도 결과가 그대로인지
    8 부품      PROPOSED에서 같은 검사 + 투영 z_g, z_m. 은닉 특징을 바꾸면 결과가 바뀌는지
    7 묶음      run_split: demo raw_split·frozen_sensor_split의 qhat, 보정 배열, trace 전부. 합성 200초에서
                묶음 10/17/30초/전체가 같은지, 70초 이후 입력을 바꿔도 앞 70초가 그대로인지
    8 묶음      같은 검사를 proposed로
    9단계 준비  (WARN) split_advance 배치 3, 자동미분 기울기, 새로 만들 때의 초기값, 특징 켬 + 고정 센서 조합
    데이터셋    내 데이터셋 창 몇 개를 패키지 run --method all --trace의 세 Split 방법과 비교.
                동봉 가중치는 NOISE_ONLY 데이터로 학습됐으므로 수치 비교일 뿐이다

실행 (my_filter 폴더에서):
    .venv\Scripts\python.exe -B checks\check_stage78_split.py
    .venv\Scripts\python.exe -B checks\check_stage78_split.py --no-dataset --verbose
    .venv\Scripts\python.exe -B checks\check_stage78_split.py --dataset data\sensor_3600s --n-windows 1

내 함수 (표준 이름. 다르면 --name 표준이름=내이름). torch float64, 배치 차원 B가 맨 앞:
    build_gain(norm, context=False) -> nn.Module                                           필수
        state_dict 키 = 원본 Gain (split.l1.0.weight …). context=True일 때만 project_g·project_m·mod_g·mod_m
    load_gain(path) -> 모듈 (strict, eval)                                                  권장
    split_initial_state(gain, q60 (B,4)) -> 상태 (q, h1, h2, ppq, pq, oq, pm, count)        필수 (또는 gain.initial_state)
    split_update(gain, state, m, B_I, hg, hm) -> 새 상태 또는 (새 상태, 기록 dict)          필수 (또는 gain.update)
        state의 q는 사전 자세. m, B_I (B,3) [µT], hg (B,240), hm (B,192)
    split_features(gain, q, m, B_I, ppq, pq, oq, pm, count) -> (f1, f2, J, innovation)       선택 (또는 gain.features)
    split_factors(gain, f1, f2, J, h1, h2, hg, hm) -> (G1, G2, K, h1, h2)                   선택 (또는 gain.factors)
    split_advance(gain, state, gyro, mag, B_I, hg, hm) -> (사후 자세 (B,L,4), 새 상태)       권장 (9단계)
        gyro (B,10L,3), hg (B,10L,240), mag·B_I (B,L,3), hm (B,L,192). history 없이 활성 구간만
    run_split(data, sigmas, gain, sensor=None, chunk_s=30, trace=False) -> dict              필수
        data는 패키지 run 입력 5키 dict. dict(qhat_wxyz, gyro_used_rad_s, mag_used_uT, trace, initial)
    build_sensor / load_sensor (6단계 것), to_run_input (3단계 것)

종료 코드: FAIL이 하나라도 있으면 1, 아니면 0.
"""
import argparse
import concurrent.futures
import copy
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
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
ME = HERE.parent
PKG = ME.parent / 'BEE1012_Standalone_20261123'
ORIG = PKG / 'reference' / 'original_bee_20261116'
REF = ME / 'reference_outputs'
DATA600 = ME / 'data' / 'sensor_600s'
DEMO_PROFILE = 'BNO086_RAW_REFERENCE'
PROFILES = ['ST_COMPOSED_LSM6DSV320X_LIS2MDL', 'BNO086_RAW_REFERENCE', 'MTI2_COMMON_SPEC']
SHORT = {'ST_COMPOSED_LSM6DSV320X_LIS2MDL': 'ST', 'BNO086_RAW_REFERENCE': 'BNO', 'MTI2_COMMON_SPEC': 'MTi'}
GAIN_ARMS = {'RAW_SPLIT': 'raw_split', 'FROZEN_SENSOR_SPLIT': 'frozen_sensor_split', 'PROPOSED': 'proposed'}
STAGE = {'RAW_SPLIT': 7, 'FROZEN_SENSOR_SPLIT': 7, 'PROPOSED': 8}
RUN_KEYS = ['gyro_t_s', 'gyro_raw_rad_s', 'mag_t_s', 'mag_raw_uT', 'B_I_uT']
HISTORY = 510
FILM_KEYS = {'split.project_g.weight', 'split.project_g.bias', 'split.project_m.weight', 'split.project_m.bias',
             'split.mod_g.weight', 'split.mod_g.bias', 'split.mod_m.weight', 'split.mod_m.bias'}

# trace 키: 종류 (quat ±q, vec 상대, mat 측정 갱신마다 상대, exact 절대)
TRACE = {'qprior': 'quat', 'qpost': 'quat', 'innovation_normalized': 'vec', 'innovation_uT': 'vec',
         'gain_normalized': 'mat', 'gain_rad_per_uT': 'mat', 'correction_rad': 'vec',
         'projected_gyro': 'vec', 'projected_mag': 'vec'}
TRACE_EXTRA = {'time': 'exact', 'preceding_segment_dt': 'exact', 'gyro_available_time': 'exact'}
STATE_NAMES = ['q', 'h1', 'h2', 'ppq', 'pq', 'oq', 'pm', 'count']

CANDIDATES = {
    'build_gain': ['build_gain', 'make_gain', 'fresh_gain', 'new_gain', 'gain_from_norm', 'SplitGain', 'GainNet',
                   'SplitKalmanNet', 'Gain'],
    'load_gain': ['load_gain', 'load_gain_checkpoint', 'gain_from_checkpoint'],
    'split_initial_state': ['split_initial_state', 'initial_state', 'initial_split_state'],
    'split_update': ['split_update', 'split_measurement_update', 'gain_update', 'update_split'],
    'split_features': ['split_features', 'gain_features', 'features'],
    'split_factors': ['split_factors', 'gain_factors', 'factors'],
    'split_advance': ['split_advance', 'advance_split', 'split_segment', 'advance'],
    'run_split': ['run_split', 'run_split_kalmannet', 'split_run', 'run_split_filter', 'run_split_window'],
    'build_sensor': ['build_sensor', 'make_sensor', 'JointSensors'],
    'load_sensor': ['load_sensor', 'load_sensor_checkpoint'],
    'to_run_input': ['to_run_input'],
}
REQUIRED = ['build_gain', 'split_initial_state', 'split_update', 'run_split']

# 흔한 실수 (하네스 안 식에 하나씩 넣어, 틀린 출력이 어느 것과 같은지 알려 줄 때 쓴다)
PART_VARIANTS = [
    '자세 차분 기준 반대 (pq⁻¹⊗q⁻)', '첫 갱신에서 차분을 0으로 두지 않음', '혁신 부호 반대 (hp − m/s)',
    'Δm에 mag_scale 없음', 'hp에 mag_scale 없음 (body(q, B_I))', 'J에 D 없음', 'J를 열 우선으로 펼침',
    'f1 순서 (xp−xo, xp−xa)', 'G1·J·G2 (Jᵀ 대신 J)', 'G2·Jᵀ·G1 (순서 반대)', 'G를 열 우선으로 (전치)',
    'dx에 D 없음', '왼쪽 주입 Exp(dx)⊗q⁻', '사후 자세 정규화 없음', 'oq = q⁺ (이전 pq 대신)', 'ppq = q⁺ (q⁻ 대신)',
    'pm 갱신 안 함', 'count 갱신 안 함', 'FiLM을 ReLU 뒤에', 'FiLM scale에 1+ 없음', 'bounded 대신 tanh만',
    '특징 정규화 없음', 'mod_m 입력 순서 [z_m, z_g]', 'FiLM 없음 (특징을 안 씀)', 'GRU 1층만']
FILM_VARIANTS = ['FiLM을 ReLU 뒤에', 'FiLM scale에 1+ 없음', 'bounded 대신 tanh만', '특징 정규화 없음', 'mod_m 입력 순서 [z_m, z_g]',
                 'FiLM 없음 (특징을 안 씀)']
RUN_VARIANTS = ['전파 dt 0.005 (예전 forward 경로)', '측정 갱신의 hg를 그 초의 첫 gyro 구간에서', 'hm을 한 초 앞 것으로',
                'B_I를 한 초 뒤 것으로', '묶음마다 상태를 initial_state로', '묶음마다 GRU hidden만 initial로', 'GRU hidden 초기값 0',
                '처음 60초 뒤 첫 전파 빠짐', '보정 전 raw gyro로 전파', '보정 전 raw Mag로 측정 갱신']


# ----------------------------------------------------------------------------- 불러오기와 패키지 보호
def load_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_user_file(path, srcs):
    """srcs 안의 파일은 패키지 모듈(srcs.filters.split …)로, 밖의 파일은 그 파일 하나로 불러온다."""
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
    return load_path('stage78_user_' + path.stem, path)


def find_functions(modules, overrides, user_dirs):
    def mine(obj):
        mod = sys.modules.get(getattr(obj, '__module__', None) or '')
        path = getattr(mod, '__file__', None)
        return path is not None and any(Path(path).resolve().is_relative_to(d) for d in user_dirs)

    U, found = {}, []
    for key in CANDIDATES:
        names = [overrides[key]] if key in overrides else CANDIDATES[key]
        hit = None
        for nm in names:
            for mod in modules:
                obj = getattr(mod, nm, None)
                if callable(obj) and (key in overrides or mine(obj)):
                    # 클래스 이름 후보는 build 계열에만
                    if inspect.isclass(obj) and key not in ('build_gain', 'build_sensor'):
                        continue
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


def inference_changes():
    cat = json.loads((PKG / 'models' / 'catalog.json').read_text(encoding='utf-8'))['models']
    rows = [e for e in cat if e.get('inference_checkpoint')]
    bad = [e['inference_checkpoint'] for e in rows if sha_file(PKG / e['inference_checkpoint']) != e['inference_sha256']]
    return len(rows), bad


def pycache_dirs():
    return {str(d) for d in PKG.rglob('__pycache__')}


def pkg_python():
    exe = shutil.which('py')
    return [exe, '-3.13', '-B'] if exe else [sys.executable, '-B']


# ----------------------------------------------------------------------------- 사용자 함수 감싸기
def _copy(x):
    if isinstance(x, dict):
        return {k: _copy(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return type(x)(_copy(v) for v in x) if not hasattr(x, '_fields') else type(x)(*(_copy(v) for v in x))
    if isinstance(x, np.ndarray):
        return x.copy()
    if isinstance(x, torch.Tensor):
        return x.detach().clone()
    return x


def _same(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return isinstance(b, (tuple, list)) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.shape == b.shape and np.array_equal(a, b, equal_nan=True)
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.shape == b.shape and torch.equal(a.detach(), b.detach())
    return True


class Wrapped:
    """입력 변경 감지(사본과 비교), 출력 dtype 기록, 자동미분 모드가 바뀌는지 기록."""

    def __init__(self, key, name, fn):
        self.key, self.name, self.fn = key, name, fn
        self.mutated = False
        self.dtypes = set()
        self.grad_mode_changed = False

    def is_class(self):
        return inspect.isclass(self.fn)

    def accepts(self, param):
        try:
            ps = inspect.signature(self.fn).parameters
        except (TypeError, ValueError):
            return False
        return param in ps or any(p.kind == p.VAR_KEYWORD for p in ps.values())

    def n_required(self):
        try:
            ps = inspect.signature(self.fn).parameters.values()
        except (TypeError, ValueError):
            return 1
        return sum(p.default is p.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in ps)

    def __call__(self, *args, **kw):
        base = [_copy(a) for a in args]
        grad0 = torch.is_grad_enabled()
        out = self.fn(*args, **kw)
        if torch.is_grad_enabled() != grad0:
            self.grad_mode_changed = True
            torch.set_grad_enabled(grad0)
        for b, a in zip(base, args):
            if isinstance(a, torch.nn.Module):
                continue
            if not _same(b, a):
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
        elif isinstance(out, torch.Tensor) and out.is_floating_point():
            self.dtypes.add(str(out.dtype).replace('torch.', ''))


def to_np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().astype(np.float64, copy=False)
    return np.asarray(x, dtype=np.float64)


def fit(u, shape, what=''):
    u = to_np(u)
    if u.shape == tuple(shape):
        return u
    if u.shape == (1,) + tuple(shape):
        return u[0]
    raise ValueError(f'{what} 모양 {u.shape}, 기대 {tuple(shape)}')


def strip_trace(tr):
    if tr is None:
        return {}
    return {(k[6:] if k.startswith('trace_') else k): v for k, v in dict(tr).items()}


# ----------------------------------------------------------------------------- 오차
def per_sample(kind, u, o):
    u, o = np.asarray(u, dtype=np.float64), np.asarray(o, dtype=np.float64)
    if u.shape != o.shape:
        raise ValueError(f'모양 {u.shape}, 기준 {o.shape}')
    if kind == 'quat':
        if u.ndim == 1:
            u, o = u[None], o[None]
        return np.minimum(np.abs(u - o).max(-1), np.abs(u + o).max(-1))
    if u.ndim == 1:
        u, o = u[:, None], o[:, None]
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


def rel(u, o, scale=None):
    """최대 절대 차이 / 기준 최대 크기 (scale을 주면 그것으로 나눔). 모양이 다르면 inf."""
    u, o = to_np(u), to_np(o)
    if u.shape != o.shape:
        return float('inf')
    s = float(np.abs(o).max()) if scale is None else float(scale)
    d = np.abs(u - o)
    if not np.isfinite(d).all():
        return float('inf')
    return float(d.max()) / (s if s > 0 else 1.0) if d.size else 0.0


def qdiff(u, o):
    """쿼터니언 배열 차이 (±q 중 작은 쪽)의 최대값."""
    u, o = to_np(u), to_np(o)
    if u.shape != o.shape:
        return float('inf')
    return float(np.minimum(np.abs(u - o).max(-1), np.abs(u + o).max(-1)).max())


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
        self.say(f'{status:4s}  {group:9s} {label:58s} {e:>9s} {lim:>7s}  {note}')
        if detail and (self.verbose or status in ('FAIL', 'WARN')):
            for line in detail[:12 if not self.verbose else None]:
                self.say('                 ' + line)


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


# ----------------------------------------------------------------------------- 수식 문서의 식 (하네스 안 함수)
def qmul(a, b):
    aw, av, bw, bv = a[..., :1], a[..., 1:], b[..., :1], b[..., 1:]
    return torch.cat((aw * bw - (av * bv).sum(-1, keepdim=True), aw * bv + bw * av + torch.cross(av, bv, dim=-1)), -1)


def qinv(q):
    return torch.cat((q[..., :1], -q[..., 1:]), -1)


def qnorm(q):
    return q / torch.linalg.vector_norm(q, dim=-1, keepdim=True)


def qexp(v):
    a = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    return torch.cat((torch.cos(0.5 * a), 0.5 * torch.sinc(a / (2 * math.pi)) * v), -1)


def qlog(q):
    p = qnorm(q)
    p = torch.where(p[..., :1] < 0, -p, p)
    a = torch.linalg.vector_norm(p[..., 1:], dim=-1, keepdim=True)
    scale = 2 * torch.atan2(a, p[..., :1]) / a.clamp_min(1e-15)
    scale = torch.where(a < 1e-8, 2 + p[..., 1:].square().sum(-1, keepdim=True) / 3, scale)
    return scale * p[..., 1:]


def skew(v):
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack((o, -z, y, z, o, -x, -y, x, o), -1).reshape(v.shape[:-1] + (3, 3))


def body(q, B):
    u = q[..., 1:]
    a = torch.cross(u, B, dim=-1)
    return B - 2 * q[..., :1] * a + 2 * torch.cross(u, a, dim=-1)


def bounded(u, variant=''):
    if variant == 'bounded 대신 tanh만':
        return torch.tanh(u)
    return torch.tanh(u / torch.sqrt(1 + u.square().mean(-1, keepdim=True)))


def lin(sd, k, x):
    return x @ sd[k + '.weight'].T + sd[k + '.bias']


def gru(sd, name, x, h, variant=''):
    """nn.GRU(480, 36, 2), 길이 1 시퀀스. x (B, 480), h (2, B, 36) -> (마지막 층 출력 (B,36), 새 h (2,B,36))."""
    hs, inp = [], x
    for layer in range(2):
        gi = inp @ sd[f'{name}.weight_ih_l{layer}'].T + sd[f'{name}.bias_ih_l{layer}']
        gh = h[layer] @ sd[f'{name}.weight_hh_l{layer}'].T + sd[f'{name}.bias_hh_l{layer}']
        ir, iz, i_n = gi.chunk(3, -1)
        hr, hz, h_n = gh.chunk(3, -1)
        r, z = torch.sigmoid(ir + hr), torch.sigmoid(iz + hz)
        n = torch.tanh(i_n + r * h_n)
        new = (1 - z) * n + z * h[layer]
        if variant == 'GRU 1층만' and layer == 1:
            new = h[layer]
            hs.append(new)
            break
        hs.append(new)
        inp = new
    return inp, torch.stack(hs)


def ref_initial_state(sd, q, variant=''):
    n = q.shape[0]
    h1 = sd['split.hidden1_initial'].expand(-1, n, -1).clone()
    h2 = sd['split.hidden2_initial'].expand(-1, n, -1).clone()
    if variant == 'GRU hidden 초기값 0':
        h1, h2 = torch.zeros_like(h1), torch.zeros_like(h2)
    return (q, h1, h2, q.clone(), q.clone(), q.clone(), q.new_zeros((n, 3)), q.new_zeros((n, 1)))


def ref_features(sd, q, m, BI, ppq, pq, oq, pm, count, variant=''):
    """수식 문서 4절. -> (f1 (B,18), f2 (B,18), J (B,3,3), innovation (B,3))."""
    D, s = sd['split.D'], sd['split.mag_scale']
    if variant.startswith('자세 차분 기준 반대'):
        xp, xa, xo = (qlog(qmul(qinv(x), q)) / D for x in (pq, ppq, oq))
    else:
        qi = qinv(q)
        xp, xa, xo = (qlog(qmul(qi, x)) / D for x in (pq, ppq, oq))
    d1, d2 = xp - xa, xp - xo
    if variant.startswith('f1 순서'):
        d1, d2 = d2, d1
    first = count == 0
    if variant != '첫 갱신에서 차분을 0으로 두지 않음':
        d1 = torch.where(first, torch.zeros_like(d1), d1)
        d2 = torch.where(first, torch.zeros_like(d2), d2)
    hp = body(q, BI) if variant.startswith('hp에 mag_scale 없음') else body(q, BI / s)
    J = skew(hp) if variant == 'J에 D 없음' else skew(hp) * D
    innovation = hp - m / s if variant.startswith('혁신 부호 반대') else m / s - hp
    dm = (m - pm) if variant == 'Δm에 mag_scale 없음' else (m - pm) / s
    if variant != '첫 갱신에서 차분을 0으로 두지 않음':
        dm = torch.where(first, torch.zeros_like(dm), dm)
    Jf = J.transpose(1, 2).flatten(1) if variant == 'J를 열 우선으로 펼침' else J.flatten(1)
    return torch.cat((d1, d2, hp, Jf), -1), torch.cat((innovation, dm, hp, Jf), -1), J, innovation


def ref_context(sd, hg, hm, variant=''):
    """수식 문서 8절. -> (z_g (B,8), z_m (B,8), u (B,960), v (B,960))."""
    if variant == '특징 정규화 없음':
        xg, xm = hg, hm
    else:
        xg = (hg - sd['split.gmean']) / sd['split.gscale']
        xm = (hm - sd['split.mmean']) / sd['split.mscale']
    zg = bounded(lin(sd, 'split.project_g', xg), variant)
    zm = bounded(lin(sd, 'split.project_m', xm), variant)
    u = lin(sd, 'split.mod_g', zg)
    v = lin(sd, 'split.mod_m', torch.cat((zm, zg) if variant.startswith('mod_m 입력 순서') else (zg, zm), -1))
    return zg, zm, u, v


def film(a, u, variant=''):
    if variant == 'FiLM scale에 1+ 없음':
        return u[:, :480] * a + u[:, 480:]
    return (1 + u[:, :480]) * a + u[:, 480:]


def ref_factors(sd, f1, f2, J, h1, h2, hg, hm, context, variant=''):
    """수식 문서 5, 8절. -> (G1, G2, K, h1, h2, z_g, z_m)."""
    a1, a2 = lin(sd, 'split.l1.0', f1), lin(sd, 'split.l3.0', f2)
    zg, zm = hg.new_zeros((hg.shape[0], 8)), hm.new_zeros((hm.shape[0], 8))
    if context and variant != 'FiLM 없음 (특징을 안 씀)':
        zg, zm, u, v = ref_context(sd, hg, hm, variant)
        if variant == 'FiLM을 ReLU 뒤에':
            r1, r2 = film(torch.relu(a1), u), film(torch.relu(a2), v)
        else:
            r1, r2 = torch.relu(film(a1, u, variant)), torch.relu(film(a2, v, variant))
    else:
        r1, r2 = torch.relu(a1), torch.relu(a2)
    z1, h1 = gru(sd, 'split.GRU1', r1, h1, variant)
    z2, h2 = gru(sd, 'split.GRU2', r2, h2, variant)
    G1 = lin(sd, 'split.l2.2', torch.relu(lin(sd, 'split.l2.0', z1))).reshape(-1, 3, 3)
    G2 = lin(sd, 'split.l4.2', torch.relu(lin(sd, 'split.l4.0', z2))).reshape(-1, 3, 3)
    if variant == 'G를 열 우선으로 (전치)':
        G1, G2 = G1.transpose(1, 2), G2.transpose(1, 2)
    if variant.startswith('G1·J·G2'):
        K = G1 @ J @ G2
    elif variant.startswith('G2·Jᵀ·G1'):
        K = G2 @ J.transpose(1, 2) @ G1
    else:
        K = G1 @ J.transpose(1, 2) @ G2
    return G1, G2, K, h1, h2, zg, zm


def ref_update(sd, state, m, BI, hg, hm, context, variant=''):
    """수식 문서 6절. 측정 갱신 한 번 -> (새 상태, 기록)."""
    q, h1, h2, ppq, pq, oq, pm, count = state
    f1, f2, J, innovation = ref_features(sd, q, m, BI, ppq, pq, oq, pm, count, variant)
    G1, G2, K, h1, h2, zg, zm = ref_factors(sd, f1, f2, J, h1, h2, hg, hm, context, variant)
    D, s = sd['split.D'], sd['split.mag_scale']
    dx = (K @ innovation[:, :, None])[:, :, 0]
    if variant != 'dx에 D 없음':
        dx = dx * D
    post = qmul(qexp(dx), q) if variant.startswith('왼쪽 주입') else qmul(q, qexp(dx))
    if variant != '사후 자세 정규화 없음':
        post = qnorm(post)
    new = (post, h1, h2,
           post if variant.startswith('ppq = q⁺') else q,
           post,
           post if variant.startswith('oq = q⁺') else pq,
           pm if variant == 'pm 갱신 안 함' else m,
           count if variant == 'count 갱신 안 함' else count + 1)
    rec = dict(f1=f1, f2=f2, J=J, innovation_normalized=innovation, innovation_uT=innovation * s,
               gain_normalized=K, gain_rad_per_uT=D[None, :, None] * K / s, correction_rad=dx, qprior=q, qpost=post,
               projected_gyro=zg, projected_mag=zm, G1=G1, G2=G2)
    return new, rec


def ref_propagate(q, g, dt=0.1):
    return qnorm(qmul(q, qexp(g * dt)))


def ref_run(sd, context, feats, B_I, q60, chunk_s=30, variant='', raw_gyro=None, raw_mag=None):
    """수식 문서 7절. feats = 묶음별 [(off, n, ĝ 활성 (10n,3), hg 활성 (10n,240), m̂ (n,3), hm (n,192))].
    -> (사후 자세 (T−60, 4), trace dict)."""
    T = len(B_I)
    q60 = torch.as_tensor(q60, dtype=torch.float64)[None]
    state = ref_initial_state(sd, q60, variant)
    posts, recs = [], []
    for off, n, g, hg, m, hm in feats:
        if variant.startswith('묶음마다 상태를') and off > 60:
            state = ref_initial_state(sd, state[0], variant)
        if variant.startswith('묶음마다 GRU hidden만') and off > 60:
            fresh = ref_initial_state(sd, state[0], variant)
            state = (state[0], fresh[1], fresh[2]) + tuple(state[3:])
        if variant == '보정 전 raw gyro로 전파':
            g = torch.as_tensor(raw_gyro[10 * off:10 * (off + n)], dtype=torch.float64)
        if variant == '보정 전 raw Mag로 측정 갱신':
            m = torch.as_tensor(raw_mag[off:off + n], dtype=torch.float64)
        for j in range(n):
            q = state[0]
            for k in range(10):
                i = 10 * j + k
                if variant.startswith('처음 60초 뒤 첫 전파 빠짐') and off == 60 and i == 0:
                    continue
                if variant.startswith('전파 dt 0.005'):
                    q = ref_propagate(q, g[i:i + 1], 0.005)
                else:
                    q = ref_propagate(q, g[i:i + 1])
            state = (q,) + tuple(state[1:])
            gi = 10 * j if variant.startswith('측정 갱신의 hg를') else 10 * j + 9
            mj = max(j - 1, 0) if variant.startswith('hm을 한 초 앞') else j
            bj = min(off + j + 1, T - 1) if variant.startswith('B_I를 한 초 뒤') else off + j
            BI = torch.as_tensor(B_I[bj:bj + 1], dtype=torch.float64)
            state, rec = ref_update(sd, state, m[j:j + 1], BI, hg[gi:gi + 1], hm[mj:mj + 1], context,
                                    variant if variant in PART_VARIANTS else '')
            posts.append(state[0][0])
            recs.append(rec)
    tr = {k: torch.stack([r[k][0] for r in recs]).numpy() for k in TRACE}
    return torch.stack(posts).numpy(), tr


# ----------------------------------------------------------------------------- 원본 기준
class Reference:
    """패키지 모듈. bee1012.model_assets.load_model이 SHA 검사 뒤 runner.fresh_models + strict 복원을 한다."""

    def __init__(self):
        if str(PKG) not in sys.path:
            sys.path.append(str(PKG))
        from bee1012 import correction, initialization, input_adapter, model_assets, sensor_model, split_filter
        from bee1012.core import load_core
        self.runner, _ = load_core()
        self.af = importlib.import_module('af_core')
        self.native = importlib.import_module('native_adapter')
        self.model_mod = importlib.import_module('model')
        self.model_assets, self.correction, self.split_filter = model_assets, correction, split_filter
        self.validate_arrays = input_adapter.validate_arrays
        self.initialize_raw60 = initialization.initialize_raw60
        self.noise_sigmas = sensor_model.noise_sigmas
        self.catalog = json.loads((PKG / 'models' / 'catalog.json').read_text(encoding='utf-8'))['models']
        self._models = {}

    def checkpoints(self):
        out = []
        for ws in ('600s', '3600s'):
            for p in PROFILES:
                for arm, method in GAIN_ARMS.items():
                    e = next(x for x in self.catalog if x['profile'] == p and x['weights_set'] == ws and x['arm'] == arm)
                    out.append(dict(ws=ws, profile=p, arm=arm, method=method, path=PKG / e['inference_checkpoint'],
                                    sha=e['inference_sha256'], stage=STAGE[arm]))
        return out

    def model(self, ws, profile, method):
        key = (ws, profile, method)
        if key not in self._models:
            self._models[key] = self.model_assets.load_model(profile, ws, method)
        return self._models[key]

    def data(self, inp):
        return self.validate_arrays({k: np.asarray(inp[k], dtype=np.float64) for k in RUN_KEYS})

    def run(self, inp, sig, gain, sensor, chunk_s=30, trace=True):
        """패키지 split_filter.run_split (원본 Gain.advance). -> (qhat, gyro_used, mag_used, trace, initial)."""
        d = self.data(inp)
        init = self.initialize_raw60(d, sig)
        model = self.model_assets.LoadedModel(gain, sensor, {}, None)
        q, gu, mu, tr = self.split_filter.run_split(d, model, init, chunk_s, trace)
        return q, gu, mu, tr, init

    def features(self, inp, sensor, chunk_s=30):
        """묶음별 활성 구간 특징 [(off, n, ĝ, hg, m̂, hm)] (패키지 packet과 같은 history)."""
        d = self.data(inp)
        out = []
        with torch.no_grad():
            for off in range(60, d.seconds, chunk_s):
                n = min(chunk_s, d.seconds - off)
                p = self.correction.packet(d, off, n, np.array([1.0, 0, 0, 0]))
                ft = self.runner.raw_features(p) if sensor is None else sensor(p)
                a = p['active_start']
                out.append((off, n, ft[0][0, a:], ft[1][0, a:], ft[2][0], ft[3][0]))
        return out

    def fresh_gain(self, norm, context):
        return self.af.Gain(copy.deepcopy(norm), 11, context, norm['alpha'])


# ----------------------------------------------------------------------------- 내 모듈 부르기
def build_gain(U, norm, context):
    f = U['build_gain']
    if f.accepts('context'):
        return f(copy.deepcopy(norm), context=context)
    return f(copy.deepcopy(norm), context)


def user_gain(U, path, z=None):
    """load_gain이 있으면 그것으로, 없으면 build_gain(norm, context) + strict + eval. split. 접두사가 없으면 떼고 불러 본다."""
    if U['load_gain'] is not None:
        return U['load_gain'](str(path)), 'load_gain'
    z = z if z is not None else torch.load(path, map_location='cpu', weights_only=True)
    context = any(k in FILM_KEYS for k in z['gain'])
    g = build_gain(U, z['norm'], context)
    sd = z['gain']
    if not any(k.startswith('split.') for k in g.state_dict()):
        sd = {k[6:]: v for k, v in sd.items()}
    g.load_state_dict(sd, strict=True)
    g.eval()
    return g, 'build_gain + strict'


def user_sensor(U, R, ws, profile, method):
    """6단계 내 센서. 없으면 패키지 센서 (그때는 note로 알린다)."""
    if method == 'raw_split':
        return None, ''
    M = R.model(ws, profile, method)
    path = PKG / M.entry['inference_checkpoint']
    if U['load_sensor'] is not None:
        return U['load_sensor'](str(path)), ''
    if U['build_sensor'] is not None:
        z = torch.load(path, map_location='cpu', weights_only=True)
        f = U['build_sensor']
        s = f() if f.is_class() and f.n_required() <= 1 else f(copy.deepcopy(z['norm']))
        s.load_state_dict(z['sensor'], strict=True)
        return s.eval(), ''
    return M.sensor, ' (6단계 센서가 없어 패키지 센서 사용)'


def as_state(out):
    """split_update 출력 -> (상태 8개, 기록 dict)."""
    if isinstance(out, dict):
        st = out.get('state')
        return tuple(st), {k: v for k, v in out.items() if k != 'state'}
    out = tuple(out)
    if len(out) == 2 and isinstance(out[0], (tuple, list)) and len(out[0]) == 8:
        return tuple(out[0]), dict(out[1] or {})
    if len(out) == 8:
        return out, {}
    raise ValueError(f'split_update 출력 {len(out)}개: 상태 8개 또는 (상태, 기록)이어야 함')


def call_initial_state(U, gain, q):
    if U['split_initial_state'] is not None:
        return tuple(U['split_initial_state'](gain, q))
    for obj in (gain, getattr(gain, 'split', None)):
        if obj is not None and hasattr(obj, 'initial_state'):
            return tuple(obj.initial_state(q))
    raise AttributeError('split_initial_state 함수도 gain.initial_state 메서드도 없음')


def call_update(U, gain, state, m, BI, hg, hm):
    if U['split_update'] is not None:
        step = U['split_update']
        interval = {'dt': m.new_ones(len(m))} if step.accepts('dt') else {}
        return as_state(step(gain, state, m, BI, hg, hm, **interval))
    if hasattr(gain, 'update'):
        return as_state(gain.update(state, m, BI, hg, hm))
    raise AttributeError('split_update 함수도 gain.update 메서드도 없음')


def first_param(f):
    try:
        ps = list(inspect.signature(f.fn if isinstance(f, Wrapped) else f).parameters)
    except (TypeError, ValueError):
        return ''
    return ps[0] if ps else ''


def find_method(U, key, gain, name):
    """표준 서명(gain, …)의 함수, 없으면 gain(또는 gain.split)의 메서드. 첫 인자가 이득망이 아닌 함수는 쓰지 않는다."""
    if U[key] is not None:
        if first_param(U[key]) not in ('gain', 'model', 'net', 'module', 'split', 'self'):
            return 'signature'
        return lambda *a: U[key](gain, *a)
    for obj in (gain, getattr(gain, 'split', None)):
        if obj is not None and callable(getattr(obj, name, None)):
            return getattr(obj, name)
    return None


def call_run_split(U, inp, sig, gain, sensor, chunk_s=30, trace=True):
    """-> (qhat (T,4), gyro_used, mag_used, trace dict, initial dict)."""
    f = U['run_split']
    kw = {}
    if f.accepts('chunk_s'):
        kw['chunk_s'] = chunk_s
    if f.accepts('trace'):
        kw['trace'] = trace
    if f.accepts('initial'):
        kw['initial'] = 'raw60'   # 원본과 같은 초기화를 명시 (사용자 run_split의 기본값은 2026-11-26부터 'direct')
    if f.accepts('sensor'):
        kw['sensor'] = sensor
        out = f(inp, sig, gain, **kw)
    else:
        out = f(inp, sig, gain, sensor, **kw)
    T = len(inp['mag_t_s'])
    if isinstance(out, dict):
        ini = out.get('initial', {}) or {}
        init = dict(q60=ini.get('q60', out.get('initial_q60_wxyz')), P60=ini.get('P60', out.get('initial_P60')))
        tr = strip_trace(out.get('trace', {k: v for k, v in out.items() if k.startswith('trace_')}))
        q = out.get('qhat_wxyz', out.get('qhat'))
        gu, mu = out.get('gyro_used_rad_s'), out.get('mag_used_uT')
    else:
        q, gu, mu, tr = out[:4]
        init = {}
        tr = strip_trace(tr)
    return (fit(q, (T, 4), 'qhat'), fit(gu, (10 * T, 3), 'gyro_used'), fit(mu, (T, 3), 'mag_used'), tr, init)


# ----------------------------------------------------------------------------- 무작위 상태
def random_update_case(rng, norm, sd, case):
    """측정 갱신 한 번의 입력 (상태, m, B_I, hg, hm)."""
    B = 3 if case == '배치 3' else 1
    t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float64)  # noqa: E731
    q = t(rng.standard_normal((B, 4)))
    q = qnorm(q)
    small = lambda deg: qexp(t(np.radians(deg) * rng.standard_normal((B, 3))))  # noqa: E731
    pq, ppq, oq = qmul(q, small(0.6)), qmul(q, small(0.9)), qmul(q, small(1.2))
    fs = float(norm['fieldscale'])
    BI = t(rng.standard_normal((B, 3)))
    BI = BI / torch.linalg.vector_norm(BI, dim=-1, keepdim=True) * t(rng.uniform(0.6, 1.4, (B, 1))) * fs
    q_true = qmul(q, small(1.5))
    m = body(q_true, BI) + t(0.01 * fs * rng.standard_normal((B, 3)))
    pm = m + t(0.01 * fs * rng.standard_normal((B, 3)))
    h1 = t(0.8 * np.tanh(rng.standard_normal((2, B, 36))))
    h2 = t(0.8 * np.tanh(rng.standard_normal((2, B, 36))))
    count = torch.zeros((B, 1), dtype=torch.float64) if case == '첫 갱신' else t(np.arange(1, B + 1)[:, None] * 7.0)
    hg = sd['split.gmean'] + sd['split.gscale'] * t(rng.standard_normal((B, 240)))
    hm = sd['split.mmean'] + sd['split.mscale'] * t(rng.standard_normal((B, 192)))
    return (q, h1, h2, ppq, pq, oq, pm, count), m, BI, hg, hm


def state_errors(u, o):
    """상태 8개의 오차 dict. 쿼터니언은 ±q, h는 절대, pm은 상대, count는 절대."""
    e = {}
    for name, a, b in zip(STATE_NAMES, u, o):
        a, b = to_np(a), to_np(b)
        if a.shape != b.shape:
            if a.size == b.size:
                a = a.reshape(b.shape)
            else:
                e[name] = float('inf')
                continue
        if name in ('q', 'ppq', 'pq', 'oq'):
            e[name] = qdiff(a, b)
        elif name in ('h1', 'h2', 'count'):
            e[name] = float(np.abs(a - b).max())
        else:
            e[name] = rel(a, b)
    return e


def rec_errors(rec, ref):
    e = {}
    for k in ('innovation_normalized', 'gain_normalized', 'correction_rad', 'projected_gyro', 'projected_mag'):
        if k in rec:
            e[k] = rel(rec[k], ref[k])
    return e


# ----------------------------------------------------------------------------- 기준
def test_reference(rep, R, ckpts, demo, tol):
    g = '기준'
    if demo is not None:
        for method in demo['pred']:
            def one(method=method):
                M = R.model('600s', DEMO_PROFILE, method)
                z = demo['pred'][method]
                q, gu, mu, tr, init = R.run(demo['inp'], demo['sig'], M.gain, M.sensor)
                e = max(float(np.abs(q - z['qhat_wxyz']).max()), float(np.abs(gu - z['gyro_used_rad_s']).max()),
                        float(np.abs(mu - z['mag_used_uT']).max()),
                        max(float(np.abs(np.asarray(tr[k], float) - z['trace_' + k]).max()) for k in TRACE))
                return e, 'qhat, 보정 배열, trace 9키 (비트 단위)'
            check(rep, g, f'0단계 demo {method}: 패키지 run_split으로 다시', 0.0, one)

    def equations():
        rng = np.random.default_rng(3)
        worst, at = 0.0, ''
        for c in ckpts:
            M = R.model(c['ws'], c['profile'], c['method'])
            sd = M.gain.state_dict()
            ctx = c['arm'] == 'PROPOSED'
            for case in ('첫 갱신', '이후 갱신', '배치 3'):
                st, m, BI, hg, hm = random_update_case(rng, M.norm, sd, case)
                with torch.no_grad():
                    o = R.native.Native.update(M.gain, st, m, BI, hg, hm)
                    u, rec = ref_update(sd, st, m, BI, hg, hm, ctx)
                e = max(state_errors(u, o).values())
                if ctx:
                    M.gain.trace = []
                    M.gain._trace_event = {}
                    with torch.no_grad():
                        M.gain.update(st, m, BI, hg, hm)
                    tz = M.gain.trace[0]
                    M.gain.trace = None
                    e = max(e, rel(rec['projected_gyro'], tz['projected_gyro']), rel(rec['projected_mag'], tz['projected_mag']))
                if e > worst:
                    worst, at = e, f'{c["ws"]} {SHORT[c["profile"]]} {c["arm"]} {case}'
        return worst, f'체크포인트 {len(ckpts)}개 × 3가지. 최대: {at}'
    check(rep, g, '수식 문서의 식 = 원본 Native.update (하네스 안 함수)', 1e-13, equations)

    if demo is not None:
        def ref_end():
            worst, parts = 0.0, []
            for method in demo['pred']:
                M = R.model('600s', DEMO_PROFILE, method)
                z = demo['pred'][method]
                q, tr = ref_run(M.gain.state_dict(), method == 'proposed', demo['feats'][method],
                                demo['inp']['B_I_uT'], z['initial_q60_wxyz'])
                e = max(qdiff(q, z['qhat_wxyz'][60:]), max(rel(tr[k], z['trace_' + k]) for k in TRACE))
                parts.append(f'{method} {e:.1e}')
                worst = max(worst, e)
            return worst, ', '.join(parts)
        check(rep, g, f'수식 문서의 식으로 demo {len(demo["pred"])}개 방법 종단 = 0단계 기준', 1e-12, ref_end)

    def facts():
        notes, bad = [], []
        h = {}
        for c in ckpts:
            z = torch.load(c['path'], map_location='cpu', weights_only=True)
            sd = z['gain']
            film = FILM_KEYS & set(sd)
            if (c['arm'] == 'PROPOSED') != (len(film) == 8):
                bad.append(f'{c["arm"]} FiLM 키 {len(film)}개')
            if float(sd['split.mag_scale']) != float(z['norm']['fieldscale']):
                bad.append(f'{c["arm"]} mag_scale ≠ fieldscale')
            if not torch.equal(sd['split.D'], torch.full((3,), math.pi / 90, dtype=torch.float64)):
                bad.append('D ≠ π/90')
            if c['arm'] != 'PROPOSED' and (sd['split.gmean'].abs().max() > 0 or (sd['split.gscale'] - 1).abs().max() > 0):
                bad.append(f'{c["arm"]} gmean/gscale가 0/1이 아님')
            for k in ('split.hidden1_initial', 'split.hidden2_initial'):
                v = sd[k]
                if not torch.equal(v, v.float().double()):
                    bad.append(f'{k}가 float32로 만든 값이 아님')
                h.setdefault(k, set()).add(hashlib.sha256(v.numpy().tobytes()).hexdigest())
        same_h = all(len(v) == 1 for v in h.values())
        notes.append(f'FiLM 키는 PROPOSED에만, mag_scale = norm fieldscale, D = π/90, GRU 초기 hidden 18개 모두 같음: {same_h}')
        return (0.0 if not bad else float('inf')), '; '.join(bad[:4] or notes)
    check(rep, g, '체크포인트 사실 (FiLM 키, mag_scale, D, 초기 hidden)', 0.0, facts)


# ----------------------------------------------------------------------------- 7·8 불러오기
def test_load(rep, U, R, ckpts):
    loaded = {}
    for c in ckpts:
        g = f'{c["stage"]} 불러오기'
        lab = f'{c["ws"]:5s} {SHORT[c["profile"]]:3s} {c["arm"]}'

        def one(c=c):
            z = torch.load(c['path'], map_location='cpu', weights_only=True)
            sd = z['gain']
            context = c['arm'] == 'PROPOSED'
            fresh = build_gain(U, z['norm'], context)
            keys = set(fresh.state_dict())
            want = set(sd) if any(k.startswith('split.') for k in keys) else {k[6:] for k in sd}
            if keys != want:
                miss, extra = sorted(want - keys), sorted(keys - want)
                return float('inf'), f'build_gain(norm, context={context}): strict=True면 실패하는 키 차이', [
                    f'없는 키 {len(miss)}개: {", ".join(miss[:8])}', f'남는 키 {len(extra)}개: {", ".join(extra[:8])}']
            gain, how = user_gain(U, c['path'], z)
            loaded[(c['ws'], c['profile'], c['arm'])] = gain
            mine = gain.state_dict()
            ref = sd if any(k.startswith('split.') for k in mine) else {k[6:]: v for k, v in sd.items()}
            if set(mine) != set(ref):
                return float('inf'), f'{how}: 키 집합이 다름', [', '.join(sorted(set(mine) ^ set(ref))[:10])]
            bad = [k for k in ref if mine[k].shape != ref[k].shape or mine[k].dtype != ref[k].dtype]
            if bad:
                return float('inf'), f'{how}: 모양/dtype 다름: ' + ', '.join(f'{k} {tuple(mine[k].shape)} {mine[k].dtype}' for k in bad[:4])
            diff = [k for k in ref if not torch.equal(mine[k], ref[k])]
            if diff:
                return float('inf'), f'{how}: 값이 체크포인트와 다름: ' + ', '.join(diff[:6])
            train = [n or '최상위' for n, mod in gain.named_modules() if mod.training]
            if train:
                return float('inf'), f'{how}: train 모드인 모듈 {len(train)}개 ({", ".join(train[:4])}) → eval()'
            n_par = sum(p.numel() for p in gain.parameters())
            return 0.0, f'{how}, 키 {len(ref)}개 (파라미터 {n_par:,}개), 값·dtype 같음, eval'
        check(rep, g, f'{lab}: strict 불러오기, 키·값·eval', 0.0, one)

    def flag():
        z = torch.load(ckpts[0]['path'], map_location='cpu', weights_only=True)
        off = set(build_gain(U, z['norm'], False).state_dict())
        on = set(build_gain(U, z['norm'], True).state_dict())
        extra = {k.replace('split.', '') for k in on - off}
        want = {k.replace('split.', '') for k in FILM_KEYS}
        if extra != want or off - on:
            return float('inf'), f'켬 − 끔 = {sorted(extra)[:8]} (기대: project_g·project_m·mod_g·mod_m의 weight·bias 8개)'
        return 0.0, 'context만 바꾸면 FiLM 키 8개만 더해짐 (센서·학습 방식과 독립인 플래그)'
    if any(c['arm'] == 'PROPOSED' for c in ckpts):
        check(rep, '8 불러오기', 'build_gain(norm, context=False/True)의 키 집합 차이', 0.0, flag)
    return loaded


# ----------------------------------------------------------------------------- 7·8 부품
def diagnose(sd, st, m, BI, hg, hm, ctx, u_state, tol):
    hits = []
    for v in PART_VARIANTS:
        if not ctx and v in FILM_VARIANTS:
            continue
        with torch.no_grad():
            o, _ = ref_update(sd, st, m, BI, hg, hm, ctx, v)
        if max(state_errors(u_state, o).values()) <= tol:
            hits.append(v)
    return hits


def test_parts(rep, U, R, ckpts, loaded, tol, seed):
    rng = np.random.default_rng(seed)
    for c in ckpts:
        g = f'{c["stage"]} 부품'
        key = (c['ws'], c['profile'], c['arm'])
        gain = loaded.get(key)
        lab = f'{c["ws"]:5s} {SHORT[c["profile"]]:3s} {c["arm"]}'
        if gain is None:
            rep.add(g, f'{lab}: 측정 갱신 한 번', status='SKIP', note='불러오기 실패')
            continue
        ctx = c['arm'] == 'PROPOSED'

        def one(c=c, gain=gain, ctx=ctx):
            M = R.model(c['ws'], c['profile'], c['method'])
            sd = M.gain.state_dict()
            worst, at, detail = 0.0, '', []
            for case in ('첫 갱신', '이후 갱신', '배치 3'):
                st, m, BI, hg, hm = random_update_case(rng, M.norm, sd, case)
                with torch.no_grad():
                    o, rec0 = ref_update(sd, st, m, BI, hg, hm, ctx)
                    u, rec = call_update(U, gain, st, m, BI, hg, hm)
                if len(u) != 8:
                    return float('inf'), f'{case}: 상태 {len(u)}개 (8개여야 함: {", ".join(STATE_NAMES)})'
                e = state_errors(u, o)
                e.update({'기록 ' + k: v for k, v in rec_errors(rec, rec0).items()})
                k = max(e, key=e.get)
                if e[k] > worst:
                    worst, at = e[k], f'{case} {k}'
                if e[k] > tol:
                    detail.append(f'{case}: ' + ', '.join(f'{n} {x:.1e}' for n, x in e.items() if x > tol))
                    hits = diagnose(sd, st, m, BI, hg, hm, ctx, u, tol)
                    if hits:
                        detail.append('  이 실수와 같음: ' + ', '.join(hits))
            return worst, f'최대 {at}', detail
        check(rep, g, f'{lab}: 측정 갱신 한 번 (첫, 이후, 배치 3) 새 상태 8개', tol, one)

    # 부분 함수 (선택): 특징과 이득을 따로
    picks = [c for c in ckpts if c['ws'] == '600s' and c['profile'] == DEMO_PROFILE and c['arm'] in ('FROZEN_SENSOR_SPLIT', 'PROPOSED')]
    for c in picks:
        gain = loaded.get((c['ws'], c['profile'], c['arm']))
        if gain is None:
            continue
        g = f'{c["stage"]} 부품'
        ctx = c['arm'] == 'PROPOSED'
        M = R.model(c['ws'], c['profile'], c['method'])
        sd = M.gain.state_dict()
        feat = find_method(U, 'split_features', gain, 'features')
        fac = find_method(U, 'split_factors', gain, 'factors')

        def features(feat=feat, sd=sd, M=M):
            worst, parts = 0.0, []
            names = ['f1 Δ(xp−xa)', 'f1 Δ(xp−xo)', 'f1 hp', 'f1 J', 'f2 혁신', 'f2 Δm', 'f2 hp', 'f2 J']
            sl = [(0, 0, 3), (0, 3, 6), (0, 6, 9), (0, 9, 18), (1, 0, 3), (1, 3, 6), (1, 6, 9), (1, 9, 18)]
            for case in ('첫 갱신', '이후 갱신'):
                st, m, BI, hg, hm = random_update_case(rng, M.norm, sd, case)
                q, h1, h2, ppq, pq, oq, pm, count = st
                with torch.no_grad():
                    o = ref_features(sd, q, m, BI, ppq, pq, oq, pm, count)
                    u = feat(q, m, BI, ppq, pq, oq, pm, count)
                for nm, (i, a, b) in zip(names, sl):
                    ref = to_np(o[i])[:, a:b]
                    e = rel(to_np(u[i])[:, a:b], ref, None if np.abs(ref).max() > 0 else 1.0)
                    if e > worst:
                        worst, parts = e, [f'{case} {nm}']
                e2 = max(rel(u[2], o[2]), rel(u[3], o[3]))
                if e2 > worst:
                    worst, parts = e2, [f'{case} J/혁신']
            return worst, '최대 ' + ', '.join(parts) if parts else '18 + 18 + J + 혁신'
        sig_note = '서명이 하네스 표준과 다름 (첫 인자가 이득망이 아님). 측정 갱신 한 번 검사가 같은 값을 새 상태·기록으로 확인함'
        if feat == 'signature':
            rep.add(g, f'{c["arm"]}: 특징 f1·f2 (블록별 상대), J, 혁신', status='SKIP', note='split_features ' + sig_note)
        elif feat is not None:
            check(rep, g, f'{c["arm"]}: 특징 f1·f2 (블록별 상대), J, 혁신', tol, features, optional=True)

        def factors(fac=fac, sd=sd, M=M, ctx=ctx):
            st, m, BI, hg, hm = random_update_case(rng, M.norm, sd, '이후 갱신')
            q, h1, h2, ppq, pq, oq, pm, count = st
            with torch.no_grad():
                f1, f2, J, inn = ref_features(sd, q, m, BI, ppq, pq, oq, pm, count)
                o = ref_factors(sd, f1, f2, J, h1, h2, hg, hm, ctx)
                u = fac(f1, f2, J, h1, h2, hg, hm)
            e = {'G1': rel(u[0], o[0]), 'G2': rel(u[1], o[1]), 'K': rel(u[2], o[2]),
                 'h1': rel(u[3], o[3], 1.0), 'h2': rel(u[4], o[4], 1.0)}
            k = max(e, key=e.get)
            return e[k], ', '.join(f'{n} {x:.1e}' for n, x in e.items())
        if fac == 'signature':
            rep.add(g, f'{c["arm"]}: 이득 G1, G2, K = G1·Jᵀ·G2, GRU hidden', status='SKIP', note='split_factors ' + sig_note)
        elif fac is not None:
            check(rep, g, f'{c["arm"]}: 이득 G1, G2, K = G1·Jᵀ·G2, GRU hidden', tol, factors, optional=True)

        def sensitivity(gain=gain, sd=sd, M=M, ctx=ctx):
            st, m, BI, hg, hm = random_update_case(rng, M.norm, sd, '이후 갱신')
            with torch.no_grad():
                a, _ = call_update(U, gain, st, m, BI, hg, hm)
                b, _ = call_update(U, gain, st, m, BI, hg + 3 * sd['split.gscale'], hm + 3 * sd['split.mscale'])
            d = qdiff(a[0], b[0])
            if ctx:
                return (0.0 if d > 1e-12 else float('inf')), f'은닉 특징을 3척도 옮기면 q⁺가 {d:.1e} 바뀜' + ('' if d > 1e-12 else ' (FiLM이 꺼져 있음)')
            return d, f'은닉 특징을 3척도 옮겨도 q⁺ 차이 {d:.1e}' + ('' if d == 0 else ' (특징 없는 이득이 특징을 씀)')
        check(rep, g, f'{c["arm"]}: 은닉 특징이 {"쓰임" if ctx else "안 쓰임"}', 0.0, sensitivity)


# ----------------------------------------------------------------------------- 7·8 묶음
def synthetic_input(seed, T=200, fs=35.0):
    """합성 T초 입력: 느린 회전 + 잡음 gyro, 천천히 도는 B_I, m = body(q, B_I) + 잡음."""
    rng = np.random.default_rng(seed)
    t = torch.float64
    w = torch.tensor(np.radians([0.02, -0.015, 0.03]), dtype=t)
    q = torch.tensor([[0.9, 0.1, -0.3, 0.2]], dtype=t)
    q = qnorm(q)
    gyro, mag, BI = [], [], []
    for s in range(T):
        for k in range(10):
            wk = w * (1 + 0.3 * math.sin(0.02 * (10 * s + k)))
            q = ref_propagate(q, wk[None])
            gyro.append(wk.numpy() + 5e-4 * rng.standard_normal(3))
        ang = 0.003 * (s + 1)
        b = fs * np.array([math.cos(ang), math.sin(ang) * 0.8, 0.6 * math.sin(0.7 * ang) + 0.3])
        BI.append(b)
        mag.append(body(q, torch.tensor(b[None], dtype=t)).numpy()[0] + 0.5 * rng.standard_normal(3))
    return dict(gyro_t_s=np.arange(1, 10 * T + 1) / 10, gyro_raw_rad_s=np.array(gyro), mag_t_s=np.arange(1, T + 1, dtype=np.float64),
                mag_raw_uT=np.array(mag), B_I_uT=np.array(BI))


def compare_run(rep, g, label, out, ref, tol, ctx, optional_projected):
    """out = 내 (q, gu, mu, tr, init), ref = 패키지 (q, gu, mu, tr, init)."""
    q, gu, mu, tr, init = out
    rq, rgu, rmu, rtr, rinit = ref

    def head():
        e = {}
        if init.get('q60') is not None:
            e['q60'] = qdiff(fit(init['q60'], (4,), 'q60'), rinit['q60'][0])
        e['qhat 처음 60개'] = qdiff(q[:60], rq[:60])
        e['gyro_used'] = rel(gu, rgu)
        e['mag_used'] = rel(mu, rmu)
        k = max(e, key=e.get)
        return e[k], ', '.join(f'{n} {x:.1e}' for n, x in e.items())
    check(rep, g, f'{label}: q60, 처음 60초, 보정 배열', tol, head)

    def qh():
        e, note, i = err_of('quat', q, rq, tol, '초', 1)
        return e, note
    check(rep, g, f'{label}: qhat (T, 4), ±q', tol, qh)
    for k, kind in list(TRACE.items()) + list(TRACE_EXTRA.items()):
        req = k in TRACE and not (optional_projected and k.startswith('projected'))
        def one(k=k, kind=kind):
            if k not in tr:
                return float('inf'), 'trace에 이 키가 없음'
            u = np.asarray(to_np(tr[k]), dtype=np.float64)
            o = np.asarray(rtr[k], dtype=np.float64)
            if u.shape != o.shape and u.shape == (1,) + o.shape:
                u = u[0]
            e, note, i = err_of(kind, u, o, tol, '측정 갱신 n', 0)
            if i is not None:
                note += f' (t = {61 + i} s)'
            return e, note
        unit = {'quat': '±q', 'vec': '상대', 'mat': '갱신마다 상대', 'exact': '절대'}[kind]
        check(rep, g, f'{label}: trace {k} ({unit})', tol, one, optional=not req)


def diagnose_run(R, method, demo, u_q, tol):
    """틀린 qhat이 흔한 실수 하나를 넣은 하네스 식의 qhat과 같으면 그 이름들. demo에서 결과가 바뀌지 않는 실수는 뺀다."""
    M = R.model('600s', DEMO_PROFILE, method)
    sd = M.gain.state_dict()
    z = demo['pred'][method]
    ctx = method == 'proposed'
    hits = []
    for v in RUN_VARIANTS + PART_VARIANTS:
        if not ctx and (v in FILM_VARIANTS or v.startswith(('측정 갱신의 hg를', 'hm을 한 초 앞'))):
            continue
        try:
            with torch.no_grad():
                q, _ = ref_run(sd, ctx, demo['feats'][method], demo['inp']['B_I_uT'], z['initial_q60_wxyz'], 30, v,
                               demo['inp']['gyro_raw_rad_s'], demo['inp']['mag_raw_uT'])
        except Exception:
            continue
        if qdiff(q, z['qhat_wxyz'][60:]) <= max(tol, 1e-9):
            continue
        if qdiff(u_q[60:], q) <= max(tol, 1e-9):
            hits.append(v)
    return hits


def test_runs(rep, U, R, loaded, sensors, demo, tol, seed, methods):
    for method in methods:
        arm = next(a for a, m in GAIN_ARMS.items() if m == method)
        g = f'{STAGE[arm]} 묶음'
        gain = loaded.get(('600s', DEMO_PROFILE, arm))
        if gain is None:
            rep.add(g, f'{method}', status='SKIP', note='체크포인트를 불러오지 못함')
            continue
        s_user, s_note = sensors[('600s', DEMO_PROFILE, method)]
        M = R.model('600s', DEMO_PROFILE, method)
        ctx = arm == 'PROPOSED'
        if demo is not None:
            z = demo['pred'][method]
            ref = (z['qhat_wxyz'], z['gyro_used_rad_s'], z['mag_used_uT'],
                   {k: z['trace_' + k] for k in list(TRACE) + list(TRACE_EXTRA)},
                   dict(q60=z['initial_q60_wxyz'][None]))
            try:
                out = call_run_split(U, demo['inp'], demo['sig'], gain, s_user)
            except Exception as ex:
                rep.add(g, f'demo {method}: run_split 실행', None, tol, f'예외 {type(ex).__name__}: {str(ex)[:170]}')
                continue
            compare_run(rep, g, f'demo {method}' + s_note, out, ref, tol, ctx, optional_projected=not ctx)
            if qdiff(out[0], z['qhat_wxyz']) > tol:
                hits = diagnose_run(R, method, demo, out[0], tol)
                if hits:
                    rep.say('                 qhat이 이 실수와 같음: ' + ', '.join(hits))

        # 합성 200초: 묶음 크기, 인과성 (패키지 run_split 기준)
        syn = synthetic_input(seed, 200, float(M.norm['fieldscale']))
        sig = R.noise_sigmas(DEMO_PROFILE)
        base = {}

        def pkg_equal():
            ref = R.run(syn, sig, M.gain, M.sensor)
            out = call_run_split(U, syn, sig, gain, s_user)
            base['out'] = out
            e = max(qdiff(out[0], ref[0]), max(rel(out[3][k], ref[3][k]) for k in TRACE if k in out[3]))
            return e, f'합성 200초 (마지막 묶음 20초) qhat·trace = 패키지 run_split'
        check(rep, g, f'{method}: 합성 200초 = 패키지', tol, pkg_equal)

        def chunks():
            if 'out' not in base:
                return None
            worst, parts = 0.0, []
            for ch in (10, 17, 140):
                out = call_run_split(U, syn, sig, gain, s_user, chunk_s=ch)
                e = qdiff(out[0], base['out'][0])
                parts.append(f'{ch}초 {e:.1e}')
                worst = max(worst, e)
            return worst, '30초 묶음 대비 qhat: ' + ', '.join(parts) + ' (140초 = 전체)'
        check(rep, g, f'{method}: 묶음 10/17/전체초로 바꿔도 qhat 같음 (상태 전달)', tol, chunks)

        def causal():
            if 'out' not in base:
                return None
            s2 = {k: v.copy() for k, v in syn.items()}
            s2['gyro_raw_rad_s'][700:] += 3e-3
            s2['mag_raw_uT'][70:] += 5.0
            out = call_run_split(U, s2, sig, gain, s_user)
            a = qdiff(out[0][:70], base['out'][0][:70])
            moved = qdiff(out[0][70:], base['out'][0][70:])
            if moved == 0:
                return float('inf'), '70초 이후 입력을 바꿨는데 qhat이 그대로 (입력을 쓰지 않음)'
            return a, f'앞 70초 qhat 차이 {a:.1e} ({"비트 단위로 같음" if a == 0 else "반올림 차이"}), 뒤 {moved:.1e}'
        check(rep, g, f'{method}: 70초 이후 입력을 바꿔도 앞 70초 qhat 그대로', tol, causal)


# ----------------------------------------------------------------------------- 9단계 준비 (WARN)
def test_training_ready(rep, U, R, loaded, sensors, demo, tol, seed):
    g = '9단계 준비'
    rng = np.random.default_rng(seed + 7)
    arm = 'PROPOSED'
    gain = loaded.get(('600s', DEMO_PROFILE, arm))
    M = R.model('600s', DEMO_PROFILE, 'proposed')
    sd = M.gain.state_dict()

    def segment(B=3, L=10):
        g_ = torch.tensor(1e-4 * rng.standard_normal((B, 10 * L, 3)))
        hg = sd['split.gmean'] + sd['split.gscale'] * torch.tensor(rng.standard_normal((B, 10 * L, 240)))
        hm = sd['split.mmean'] + sd['split.mscale'] * torch.tensor(rng.standard_normal((B, L, 192)))
        BI = torch.tensor(rng.standard_normal((B, L, 3))) * 20 + torch.tensor([30.0, 0, 10])
        q0 = qnorm(torch.tensor(rng.standard_normal((B, 4))))
        m = torch.stack([body(q0, BI[:, j]) for j in range(L)], 1) + torch.tensor(0.5 * rng.standard_normal((B, L, 3)))
        return q0, g_, m, BI, hg, hm

    def orig_advance(gn, state, g_, m, BI, hg, hm):
        L = m.shape[1]
        events = [(.1, k, (k + 1) // 10 - 1 if (k + 1) % 10 == 0 else -1, (k + 1) % 10 == 0, (k + 1) / 10, (k + 1) / 10)
                  for k in range(10 * L)]
        qs, _, st, _, _ = gn.advance(dict(BI=BI), (g_, hg, m, hm), events, state, state[0])
        return torch.stack(qs, 1), st

    if U['split_advance'] is not None and gain is not None:
        def advance(state, g_, m, BI, hg, hm):
            step = U['split_advance']
            clock = {'mag_dt_s': m.new_ones(m.shape[:2])} if step.accepts('mag_dt_s') else {}
            return step(gain, state, g_, m, BI, hg, hm, **clock)

        def adv():
            q0, g_, m, BI, hg, hm = segment()
            with torch.no_grad():
                qo, so = orig_advance(M.gain, M.gain.split.initial_state(q0), g_, m, BI, hg, hm)
                qo2, so2 = orig_advance(M.gain, so, g_, m, BI, hg, hm)
                su = call_initial_state(U, gain, q0)
                qu, su1 = advance(su, g_, m, BI, hg, hm)
                qu2, su2 = advance(tuple(su1), g_, m, BI, hg, hm)
            e = max(qdiff(qu, qo), qdiff(qu2, qo2), max(state_errors(tuple(su2), so2).values()))
            return e, f'배치 3, 10초 묶음 두 번 이어서: 사후 자세와 상태 8개 = 원본 Gain.advance'
        check(rep, g, 'split_advance(배치 3, 상태 이어 받기) = 원본', tol, adv, optional=True)

        def grad():
            q0, g_, m, BI, hg, hm = segment()
            truth = qmul(q0[:, None], qexp(torch.tensor(np.radians(0.5) * rng.standard_normal((3, 10, 3)))))
            gn_o = M.gain
            for p in gn_o.parameters():
                p.requires_grad_(True)
            gn_o.zero_grad(set_to_none=True)
            qo, _ = orig_advance(gn_o, gn_o.split.initial_state(q0), g_, m, BI, hg, hm)
            lo = R.model_mod.geodesic2(qo, truth).mean()
            lo.backward()
            go = {n: p.grad.detach().clone() for n, p in gn_o.named_parameters() if p.grad is not None}
            for p in gn_o.parameters():
                p.requires_grad_(False)
                p.grad = None
            for p in gain.parameters():
                p.requires_grad_(True)
            gain.zero_grad(set_to_none=True)
            qu, _ = advance(call_initial_state(U, gain, q0), g_, m, BI, hg, hm)
            lu = R.model_mod.geodesic2(qu, truth).mean()
            lu.backward()
            gu = {n: p.grad.detach().clone() for n, p in gain.named_parameters() if p.grad is not None}
            for p in gain.parameters():
                p.requires_grad_(False)
                p.grad = None
            if not gu:
                return float('inf'), '기울기가 하나도 없음 (no_grad 또는 detach)'
            norm = lambda n: n if n.startswith('split.') else 'split.' + n  # noqa: E731
            gu = {norm(n): v for n, v in gu.items()}
            missing = sorted(set(go) - set(gu))
            worst = max(rel(gu[n], go[n]) for n in go if n in gu)
            note = f'파라미터 {len(go)}개의 기울기, 손실 차이 {abs(float(lu.detach()) - float(lo.detach())):.1e}'
            if missing:
                return float('inf'), f'기울기가 없는 파라미터 {len(missing)}개: ' + ', '.join(missing[:4])
            return worst, note
        check(rep, g, '자동미분 기울기 (PROPOSED, 배치 3, 10초) = 원본', 1e-9, grad, optional=True)
    else:
        rep.add(g, 'split_advance', status='SKIP', note='함수 없음 (9단계 학습에서 묶음 단위로 필요, 권장)')

    def fresh():
        z = torch.load(PKG / M.entry['inference_checkpoint'], map_location='cpu', weights_only=True)
        bad = []
        for ctx in (False, True):
            ref = R.fresh_gain(z['norm'], ctx).state_dict()
            torch.manual_seed(11)
            mine = build_gain(U, z['norm'], ctx).state_dict()
            pre = (lambda k: k) if any(k.startswith('split.') for k in mine) else (lambda k: k[6:])
            diff = [k for k in ref if pre(k) not in mine or mine[pre(k)].shape != ref[k].shape or not torch.equal(mine[pre(k)], ref[k])]
            if diff:
                bad.append(f'context={ctx}: {len(diff)}개 다름 ({", ".join(k.replace("split.", "") for k in diff[:5])})')
        return (0.0 if not bad else float('inf')), ('torch.manual_seed(11) 뒤 build_gain = 원본 Gain(norm, 11, context, alpha) (context 끔·켬)'
                                                    if not bad else '; '.join(bad))
    if U['build_gain'] is not None:
        check(rep, g, '새로 만들 때 초기값 = 원본 규칙 (seed 11, float32로 만든 뒤 float64)', 0.0, fresh, optional=True)

    def shared():
        z = torch.load(PKG / M.entry['inference_checkpoint'], map_location='cpu', weights_only=True)
        torch.manual_seed(11)
        a = build_gain(U, z['norm'], False).state_dict()
        torch.manual_seed(11)
        b = build_gain(U, z['norm'], True).state_dict()
        diff = [k for k in a if not torch.equal(a[k], b[k])]
        return (0.0 if not diff else float('inf')), ('context 끔·켬의 공통 파라미터 초기값이 같음 (FiLM은 따로 뽑음)' if not diff
                                                     else f'공통 키 {len(diff)}개가 다름: ' + ', '.join(diff[:4]))
    if U['build_gain'] is not None:
        check(rep, g, '특징 켬·끔에서 공통 부분 초기값이 같음 (10단계 공정 비교)', 0.0, shared, optional=True)

    if demo is not None and gain is not None:
        def combo():
            sF, note = sensors[('600s', DEMO_PROFILE, 'frozen_sensor_split')]
            MF = R.model('600s', DEMO_PROFILE, 'frozen_sensor_split')
            ref = R.run(demo['inp'], demo['sig'], M.gain, MF.sensor)
            out = call_run_split(U, demo['inp'], demo['sig'], gain, sF)
            e = max(qdiff(out[0], ref[0]), max(rel(out[3][k], ref[3][k]) for k in TRACE if k in out[3]))
            return e, 'PROPOSED 이득(특징 켬) + FROZEN 센서: 패키지 부품으로 같은 조합을 만든 것과 비교' + note
        check(rep, g, '조합: 특징 켬 + 고정 센서 (10단계 5번)', tol, combo, optional=True)


# ----------------------------------------------------------------------------- 데이터셋
def harness_run_input(window_dir, profile):
    raw = np.load(window_dir / f'{profile}.npz')
    fld = np.load(window_dir / 'field_reference.npz')
    T = len(raw['mag_t_s'])
    return dict(gyro_t_s=np.arange(1, 10 * T + 1) / 10, gyro_raw_rad_s=raw['gyro_raw_rad_s'],
                mag_t_s=np.arange(1, T + 1, dtype=np.float64), mag_raw_uT=raw['mag_raw_uT'], B_I_uT=fld['B_I_uT'])


def qangle_deg(a, b):
    d = np.abs(np.sum(a * b, axis=-1)).clip(0, 1)
    return np.degrees(2 * np.arccos(d))


def test_dataset(rep, U, R, loaded, sensors_for, data_dir, args, work, tol, methods):
    g = '데이터셋'
    man = json.loads((data_dir / 'manifest.json').read_text(encoding='utf-8'))
    W = int(man['window_s'])
    ws = f'{W}s'
    sigs = man['profile_sigmas']
    profiles = [p for p in PROFILES if p in sigs] if args.profiles == 'all' else args.profiles.split(',')
    recs = {r['id']: r for r in man['records']}
    if args.windows:
        ids = [int(x) for x in args.windows.split(',')]
    else:
        order = sorted(recs)
        n = args.n_windows
        ids = [order[int(round(f * (len(order) - 1)))] for f in np.linspace(.15, .85, n)] if n > 0 else []
    rep.add(g, f'창 {", ".join(f"{i:04d}" for i in ids)} × {len(profiles)} 프로파일 × {len(methods)} 방법, 가중치 {ws}',
            status='INFO', note='동봉 가중치는 NOISE_ONLY 데이터로 학습됨. 내 센서 모델 데이터에서는 수치 비교일 뿐 성능 비교가 아님')
    jobs = []
    for i in ids:
        for p in profiles:
            d = data_dir / 'windows' / f'{i:04d}'
            ref_inp = harness_run_input(d, p)
            if U['to_run_input'] is not None:
                inp = U['to_run_input'](d, p)
                if isinstance(inp, (str, Path)):
                    inp = dict(np.load(inp))
                bad = [k for k in RUN_KEYS if np.abs(np.asarray(inp[k], float) - ref_inp[k]).max() > (1e-9 if k.endswith('_t_s') else 0)]
                if bad:
                    rep.add(g, f'창 {i:04d} {SHORT[p]}: to_run_input', status='FAIL', note='하네스 변환과 다른 키: ' + ', '.join(bad))
                    continue
                inp = {k: np.asarray(inp[k], dtype=np.float64) for k in RUN_KEYS}
            else:
                inp = ref_inp
            ip = work / f'in_{i:04d}_{SHORT[p]}.npz'
            np.savez_compressed(ip, **inp)
            jobs.append((i, p, ip, work / f'out_{i:04d}_{SHORT[p]}', inp))

    def run_pkg(job):
        i, p, ip, od, _ = job
        t0 = time.perf_counter()
        r = subprocess.run(pkg_python() + [str(PKG / 'run.py'), 'run', '--input', str(ip), '--output', str(od), '--profile', p,
                                           '--weights-set', ws, '--method', 'all', '--trace'],
                           capture_output=True, text=True, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
        return r, time.perf_counter() - t0

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        results = list(ex.map(run_pkg, jobs))
    pkg_secs = time.perf_counter() - t0
    mine_secs = 0.0
    for (i, p, ip, od, inp), (r, secs) in zip(jobs, results):
        tru = np.load(data_dir / 'windows' / f'{i:04d}' / 'truth.npz')['q_true_wxyz'][1:]
        for method in methods:
            arm = next(a for a, m in GAIN_ARMS.items() if m == method)
            lab = f'창 {i:04d} {recs[i]["split"]:5s} {SHORT[p]:3s} {method}'
            pred = od / method / 'prediction.npz'
            if r.returncode or not pred.exists():
                rep.add(g, f'{lab}: 패키지 run', status='FAIL', note=(r.stderr or r.stdout)[-200:])
                continue
            z = dict(np.load(pred))
            gain = loaded.get((ws, p, arm))
            if gain is None:
                rep.add(g, lab, status='SKIP', note='이득 체크포인트를 불러오지 못함')
                continue
            s_user, s_note = sensors_for(ws, p, method)
            try:
                t1 = time.perf_counter()
                q, gu, mu, tr, init = call_run_split(U, inp, sigs[p], gain, s_user)
                mine_secs += time.perf_counter() - t1
            except Exception as e:
                rep.add(g, f'{lab}: 내 run_split 실행', status='FAIL', note=f'{type(e).__name__}: {str(e)[:150]}')
                continue
            e = {'qhat': float(per_sample('quat', q, z['qhat_wxyz']).max()),
                 'gyro_used': rel(gu, z['gyro_used_rad_s']), 'mag_used': rel(mu, z['mag_used_uT'])}
            if init.get('q60') is not None:
                e['q60'] = qdiff(fit(init['q60'], (4,), 'q60'), z['initial_q60_wxyz'])
            first_bad = None
            for k, kind in TRACE.items():
                if k not in tr:
                    if not (k.startswith('projected') and method != 'proposed'):
                        e[k] = float('inf')
                    continue
                ek, _, ib = err_of(kind, np.asarray(to_np(tr[k]), float), z['trace_' + k], tol, '', 0)
                e[k] = ek
                if ib is not None and (first_bad is None or ib < first_bad[0]):
                    first_bad = (ib, k)
            worst_key = max(e, key=e.get)
            ang = qangle_deg(z['qhat_wxyz'], tru)
            note = f'최대 {worst_key}. 참고(패키지): 60–{W}초 RMS {np.sqrt(np.mean(ang[60:] ** 2)):.2f}°' + s_note
            if first_bad is not None:
                note = f'처음 넘는 측정 갱신 n = {first_bad[0]} (t = {61 + first_bad[0]} s, {first_bad[1]}); ' + note
            rep.add(g, f'{lab}: qhat·보정 배열·trace', max(e.values()), tol, note)
    if jobs:
        rep.add(g, '실행 시간', status='INFO',
                note=f'패키지 run --method all {len(jobs)}번 {pkg_secs:.1f}초 (동시 {args.jobs}), 내 run_split 합계 {mine_secs:.1f}초 '
                     f'({len(jobs) * len(methods)}번, 창 {W}초)')


# ----------------------------------------------------------------------------- 실행
def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='replace')
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--module', action='append', default=[], help='srcs 밖의 내 파일(.py)을 더 불러온다. 여러 번 가능')
    ap.add_argument('--srcs', default=str(ME / 'srcs'), help='내 코드 폴더 (기본 my_filter\\srcs). 안의 파일은 패키지 모듈로 불러온다')
    ap.add_argument('--name', action='append', default=[], help='표준이름=내이름 (여러 번 가능)')
    ap.add_argument('--tol', type=float, default=1e-10)
    ap.add_argument('--seed', type=int, default=20261126)
    ap.add_argument('--stage', choices=['7', '8', 'all'], default='all', help='7이면 특징 없는 두 방법만 (8 묶음·proposed 생략)')
    ap.add_argument('--dataset', default=str(DATA600) if DATA600.exists() else None, help='내 데이터셋 폴더 (기본 data\\sensor_600s)')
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

    n_core, bad0 = original_core_changes()
    n_inf, badi0 = inference_changes()
    cache0 = pycache_dirs()
    rep = Report(args.verbose)
    R = Reference()
    torch.set_num_threads(1)
    threads = torch.get_num_threads()

    srcs = Path(args.srcs).resolve()
    targets = [Path(m).resolve() for m in args.module] + sorted(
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

    methods = ['raw_split', 'frozen_sensor_split'] + (['proposed'] if args.stage != '7' else [])
    rep.say(f'7·8단계 Split-KalmanNet 하네스  tol={args.tol:g}  seed={args.seed}  torch {torch.__version__} 스레드 {threads}')
    rep.say(f'내 코드: {srcs}  (모듈 {len(modules)}개)')
    rep.say('대응: ' + ', '.join(found))
    rep.say(f'원본: {ORIG}')
    rep.say(f'패키지 실행: {" ".join(pkg_python())}')
    rep.say('')

    ckpts = [c for c in R.checkpoints() if c['method'] in methods]
    demo = None
    files = [REF / 'demo' / 'demo_input.npz'] + [REF / 'demo_run' / m / 'prediction.npz' for m in methods]
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        rep.add('기준', '0단계 기준 출력', status='SKIP', note='파일 없음: ' + missing[0])
    else:
        demo = dict(inp=dict(np.load(REF / 'demo' / 'demo_input.npz')),
                    pred={m: dict(np.load(REF / 'demo_run' / m / 'prediction.npz')) for m in methods},
                    sig=json.loads((REF / 'demo_run' / 'raw_split' / 'metadata.json').read_text(encoding='utf-8'))['noise_sigmas'])
        demo['feats'] = {m: R.features(demo['inp'], R.model('600s', DEMO_PROFILE, m).sensor) for m in methods}
    test_reference(rep, R, ckpts, demo, args.tol)

    loaded = {}
    if U['build_gain'] is None:
        rep.add('7 불러오기', 'build_gain', status='SKIP', note='함수 없음 (7단계 필수)')
    else:
        loaded = test_load(rep, U, R, ckpts)
    have_all = len(loaded) == len(ckpts)
    can_step = loaded and (U['split_update'] is not None or any(hasattr(v, 'update') for v in loaded.values()))
    if can_step:
        test_parts(rep, U, R, ckpts, loaded, args.tol, args.seed)
    else:
        rep.add('7 부품', 'split_update', status='SKIP', note='함수 없음 또는 체크포인트를 불러오지 못함 (7단계 필수)')

    sensor_cache = {}

    def sensors_for(ws, profile, method):
        key = (ws, profile, method)
        if key not in sensor_cache:
            sensor_cache[key] = user_sensor(U, R, ws, profile, method)
        return sensor_cache[key]
    sensors = {}
    for m in methods:
        try:
            sensors[('600s', DEMO_PROFILE, m)] = sensors_for('600s', DEMO_PROFILE, m)
        except Exception as ex:
            rep.say(f'6단계 센서 불러오기 실패 ({m}): {type(ex).__name__}: {ex}')
            M = R.model('600s', DEMO_PROFILE, m)
            sensors[('600s', DEMO_PROFILE, m)] = (M.sensor, ' (6단계 센서 불러오기 실패, 패키지 센서 사용)')

    if U['run_split'] is None or not loaded:
        rep.add('7 묶음', 'run_split', status='SKIP', note='함수 없음 또는 체크포인트를 불러오지 못함 (7단계 필수)')
    else:
        test_runs(rep, U, R, loaded, sensors, demo, args.tol, args.seed, methods)
        if 'proposed' in methods:
            test_training_ready(rep, U, R, loaded, sensors, demo, args.tol, args.seed)
        data_dir = Path(args.dataset).resolve() if args.dataset else None
        if data_dir is not None and not args.no_dataset and (data_dir / 'manifest.json').exists() and have_all:
            work = Path(args.work).resolve() if args.work else Path(tempfile.mkdtemp(prefix='stage78_harness_'))
            work.mkdir(parents=True, exist_ok=True)
            try:
                test_dataset(rep, U, R, loaded, sensors_for, data_dir, args, work, args.tol, methods)
            finally:
                if not args.keep and not args.work:
                    shutil.rmtree(work, ignore_errors=True)
                elif args.keep:
                    rep.say(f'임시 폴더 남김: {work}')
        else:
            rep.add('데이터셋', '패키지 run 비교', status='SKIP', note='--no-dataset, 데이터셋 없음, 또는 체크포인트를 다 불러오지 못함')

    present = [f for f in U.values() if f is not None]
    mutated = [f.name for f in present if f.mutated]
    rep.add('공통', '입력(배열·상태 튜플)을 바꾸지 않음', status='PASS' if not mutated else 'FAIL', note=', '.join(mutated))
    odd = [f'{f.name}({",".join(sorted(f.dtypes))})' for f in present if f.dtypes - {'float64'}]
    rep.add('공통', '출력 dtype float64', status='PASS' if not odd else 'FAIL', note=' '.join(odd))
    gm = [f.name for f in present if f.grad_mode_changed]
    rep.add('공통', '호출 뒤 자동미분 모드가 그대로 (9단계)', status='PASS' if not gm else 'WARN',
            note=('torch.set_grad_enabled를 바꾸고 되돌리지 않음: ' + ', '.join(gm)) if gm else '')
    n1, bad1 = original_core_changes()
    n_inf1, badi1 = inference_changes()
    new_cache = pycache_dirs() - cache0
    rep.add('패키지', f'original_core SHA-256 {n_core}개 (시작·끝)', status='PASS' if not (bad0 or bad1) else 'FAIL',
            note=', '.join(sorted(set(bad0 + bad1))))
    rep.add('패키지', f'models\\inference SHA-256 {n_inf}개 = catalog (시작·끝)', status='PASS' if not (badi0 or badi1) else 'FAIL',
            note=', '.join(sorted(set(badi0 + badi1))))
    rep.add('패키지', '새 __pycache__ 없음', status='PASS' if not new_cache else 'FAIL', note=', '.join(sorted(new_cache)))

    counts = {s: sum(r['status'] == s for r in rep.rows) for s in ('PASS', 'FAIL', 'WARN', 'SKIP', 'INFO')}
    rep.say('')
    rep.say('결과: ' + '  '.join(f'{s} {c}' for s, c in counts.items()))

    def clean(groups):
        return not any(r['status'] == 'FAIL' for r in rep.rows if r['group'] in groups)

    def ran(group):
        return any(r['group'] == group and r['status'] == 'PASS' for r in rep.rows)

    def done_method(method):
        rows = [r for r in rep.rows if r['group'] == '데이터셋' and method in r['label']]
        return rows and not any(r['status'] in ('FAIL', 'SKIP') for r in rows)
    missing_req = [k for k in REQUIRED if U[k] is None and not (k in ('split_initial_state', 'split_update') and loaded)]
    verdict = []
    if missing_req:
        verdict.append('아직 아님. 없는 필수 함수: ' + ', '.join(missing_req))
    else:
        s7 = ['7 불러오기', '7 부품', '7 묶음', '기준']
        if clean(s7) and ran('7 불러오기') and ran('7 부품') and ran('7 묶음'):
            verdict.append('7단계 통과')
            for m in ('raw_split', 'frozen_sensor_split'):
                if done_method(m):
                    verdict.append(f'{m} 완성')
        if 'proposed' in methods:
            s8 = ['8 불러오기', '8 부품', '8 묶음', '기준']
            if clean(s8) and ran('8 불러오기') and ran('8 부품') and ran('8 묶음'):
                verdict.append('8단계 통과')
                if done_method('proposed'):
                    verdict.append('proposed 완성')
        if not verdict:
            verdict.append('아직 아님 (FAIL을 먼저 고치세요)')
    rep.say('판정: ' + '; '.join(verdict))
    if args.out:
        Path(args.out).write_text('\n'.join(rep.lines) + '\n', encoding='utf-8')
    return 1 if counts['FAIL'] else 0


if __name__ == '__main__':
    sys.exit(main())
