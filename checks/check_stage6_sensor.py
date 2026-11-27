r"""6단계(센서 보정 NN 추론) 비교 하네스.

직접 짠 Gyro CNN, Mag affine + MLP, 은닉 특징을 패키지 원본 모듈(JointSensors)과 0단계 기준 출력에 비교한다.
원본은 읽기만 한다. 바이트코드를 쓰지 않고, 시작과 끝에 original_core와 models\inference의 SHA-256을 확인한다.
수식과 규약: my_filter\6단계_센서_보정_NN_수식.md (하네스 사용법은 10절)

    기준        패키지 모듈로 demo의 gyro_used·mag_used가 비트 단위로 다시 나오는지. 수식 문서의 식(하네스 안 함수)이
                원본 모듈과 같은지. 체크포인트 18개의 SHA-256
    6 불러오기  센서가 든 models\inference 체크포인트 18개(3 방법 × 3 프로파일 × 600s·3600s)를 내 모듈에
                strict=True로 불러, 키·모양·dtype·값이 체크포인트와 같은지, eval 모드인지
    6 부품      무작위 입력 3가지(보통, 포화, 510표본보다 짧음)에서 보정 gyro·Mag와 은닉 특징(240, 192)을
                원본 모듈과 비교. 틀리면 흔한 실수 중 어느 것과 같은지 알려 준다. 배치 3과 자동미분(7–9단계 준비)은 WARN
    6 묶음      corrected_arrays를 패키지 corrected_arrays와 비교 (demo 세 방법, 무작위 200초). 처음 60초가 raw인지,
                묶음 크기를 바꿔도 같은지, 전체 열을 한 번에 돌려도 61초 이후가 같은지, 70초 이후 입력을 바꿔도 앞이
                그대로인지, history가 510표본인지
    6 종단      raw60(raw) + 보정 배열 + 내 MEKF = 패키지 demo sensor_nn_mekf (qhat, trace 14키)
    데이터셋    내 데이터셋 창 몇 개를 패키지 run --method sensor_nn_mekf --trace와 비교. frozen·proposed 센서의
                보정 배열도 같은 창에서 비교. 동봉 가중치는 NOISE_ONLY 데이터로 학습됐으므로 수치 비교일 뿐이다

실행 (my_filter 폴더에서):
    .venv\Scripts\python.exe -B checks\check_stage6_sensor.py
    .venv\Scripts\python.exe -B checks\check_stage6_sensor.py --verbose --name corrected_arrays=apply_sensor
    .venv\Scripts\python.exe -B checks\check_stage6_sensor.py --dataset data\sensor_3600s --n-windows 1

내 함수 (표준 이름. 다르면 --name 표준이름=내이름). float64, torch:
    build_sensor(norm) -> torch.nn.Module                                  필수 (또는 인자 없는 nn.Module 클래스)
        state_dict 키가 원본 JointSensors와 같아야 한다 (gyro.cnn.1.weight …, mag.axes.0.hidden.0.weight …, mmean …)
    load_sensor(path) -> 모듈 (strict=True로 불러 eval)                     권장 (없으면 하네스가 build_sensor + strict)
    모듈 호출: sensor(dict(g=(B,Ng,3), m=(B,Nm,3))) 또는 sensor(g, m)
        -> (보정 gyro (B,Ng,3), 은닉 gyro (B,Ng,240), 보정 Mag (B,Nm,3), 은닉 Mag (B,Nm,192))
        다른 모양으로 짰으면 sensor_features(sensor, g, m) -> 같은 4개
    corrected_arrays(sensor, gyro, mag, chunk_s=30) -> (gyro_used (10T,3), mag_used (T,3))   필수
        처음 600표본·60표본은 raw. 30초 묶음마다 앞 510표본 history를 붙여 돌린다
    run_sensor_nn_mekf(data, sigmas, sensor, trace=False) -> dict                         선택
        data는 패키지 run 입력 5키 dict. 없으면 4·5단계 표준 이름(initialize_raw60, run_mekf)으로 조립한다.
        run_mekf가 없으면 checks\stage45_adapter.py를 자동으로 불러온다
    to_run_input(window_dir, profile)                                                      3단계 것 (데이터셋 묶음)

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
import torch.nn.functional as F  # noqa: E402

HERE = Path(__file__).resolve().parent
ME = HERE.parent
PKG = ME.parent / 'BEE1012_Standalone_20261123'
ORIG = PKG / 'reference' / 'original_bee_20261116'
REF = ME / 'reference_outputs'
DATA600 = ME / 'data' / 'sensor_600s'
ADAPTER45 = HERE / 'stage45_adapter.py'
DEMO_PROFILE = 'BNO086_RAW_REFERENCE'
PROFILES = ['ST_COMPOSED_LSM6DSV320X_LIS2MDL', 'BNO086_RAW_REFERENCE', 'MTI2_COMMON_SPEC']
SHORT = {'ST_COMPOSED_LSM6DSV320X_LIS2MDL': 'ST', 'BNO086_RAW_REFERENCE': 'BNO', 'MTI2_COMMON_SPEC': 'MTi'}
NN_ARMS = {'SENSOR_NN_MEKF': 'sensor_nn_mekf', 'FROZEN_SENSOR_SPLIT': 'frozen_sensor_split', 'PROPOSED': 'proposed'}
RUN_KEYS = ['gyro_t_s', 'gyro_raw_rad_s', 'mag_t_s', 'mag_raw_uT', 'B_I_uT']
HISTORY = 510
GYRO_BLOCKS = [('블록1(16)', 0, 16), ('블록2(32)', 16, 48), ('블록3(64)', 48, 112), ('블록4(128)', 112, 240)]
MAG_BLOCKS = [('x축(64)', 0, 64), ('y축(64)', 64, 128), ('z축(64)', 128, 192)]

TRACE = {'qprior': 'quat', 'qpost': 'quat', 'innovation_uT': 'vec', 'gain_rad_per_uT': 'mat',
         'gain_bias_per_uT': 'mat', 'correction_rad': 'vec', 'bias_prior_rad_s': 'vec', 'bias_post_rad_s': 'vec',
         'covariance_prior': 'cov', 'covariance_post': 'cov'}
EXTRA = {'time_s_after60': 'exact', 'bias_after60_rad_s': 'vec', 'covariance_after60': 'cov', 'final_P': 'cov'}
UNIT = {'quat': '', 'vec': '상대', 'mat': '상대', 'cov': '블록 상대', 'exact': ''}

CANDIDATES = {
    'build_sensor': ['build_sensor', 'make_sensor', 'fresh_sensor', 'new_sensor', 'sensor_from_norm',
                     'JointSensors', 'SensorNet', 'Sensors', 'SensorCalibrator'],
    'load_sensor': ['load_sensor', 'load_sensor_checkpoint', 'sensor_from_checkpoint'],
    'sensor_features': ['sensor_features', 'sensor_forward', 'run_sensor'],
    'corrected_arrays': ['corrected_arrays', 'correct_arrays', 'calibrated_arrays', 'calibrate_arrays',
                         'sensor_corrected_arrays'],
    'run_sensor_nn_mekf': ['run_sensor_nn_mekf', 'sensor_nn_mekf', 'run_calibrated_mekf'],
    'initialize_raw60': ['initialize_raw60', 'raw60', 'raw60_initialize', 'acquire_raw60', 'common_acquisition'],
    'run_mekf': ['run_mekf', 'mekf_run', 'continue_mekf', 'track_mekf'],
    'to_run_input': ['to_run_input'],
}
REQUIRED = ['build_sensor', 'corrected_arrays']

# 흔한 실수 (하네스 안 함수에 하나씩 넣어, 틀린 출력이 어느 것과 같은지 알려 줄 때 쓴다)
VARIANTS = ['GELU tanh 근사', 'BN eps 없음', 'BN 학습 모드(배치 통계)', '0으로 채움 (ReplicationPad 대신)',
            'gyro 입력 정규화 없음', '은닉 특징을 conv 출력에서', '은닉 특징을 BN 출력에서', '은닉 특징 앞 N개 (뒤 N개 대신)',
            'cap 없음 (raw + gyro_std·y)', 'gyro_std 곱 없음', 'Mag 입력 정규화 없음', 'Mag 은닉 특징을 ReLU 전에서',
            'log-variance 머리 (평균 대신)', 'affine C 전치 안 함 (m @ C)', 'Mag NN 항 빠짐 (affine만)']


# ----------------------------------------------------------------------------- 불러오기와 패키지 보호
def load_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_user_file(path, srcs):
    """srcs 안의 파일은 패키지 모듈(srcs.calibration.gyro …)로, 밖의 파일은 그 파일 하나로 불러온다."""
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
    return load_path('stage6_user_' + path.stem, path)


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
    if isinstance(x, np.ndarray):
        return x.copy()
    if isinstance(x, torch.Tensor):
        return x.clone()
    return x


def _same(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.shape == b.shape and np.array_equal(a, b, equal_nan=True)
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.shape == b.shape and torch.equal(a, b)
    return True


class Wrapped:
    """입력 복사, 입력 변경 감지, 출력 dtype 기록, 자동미분 모드가 바뀌는지 기록."""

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
        work = [_copy(a) if isinstance(a, (np.ndarray, dict)) else a for a in args]
        grad0 = torch.is_grad_enabled()
        out = self.fn(*work, **kw)
        if torch.is_grad_enabled() != grad0:
            self.grad_mode_changed = True
            torch.set_grad_enabled(grad0)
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
        self.say(f'{status:4s}  {group:8s} {label:58s} {e:>9s} {lim:>7s}  {note}')
        if detail and (self.verbose or status == 'FAIL'):
            for line in detail[:12 if not self.verbose else None]:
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


# ----------------------------------------------------------------------------- 수식 문서의 식 (하네스 안 함수)
def ref_forward(sd, g, m, variant=''):
    """state_dict와 입력 텐서 (B,Ng,3), (B,Nm,3) → (보정 gyro, 은닉 gyro, 보정 Mag, 은닉 Mag). 수식 문서 3–5절."""
    N = g.shape[1]
    x = g if variant == 'gyro 입력 정규화 없음' else (g - sd['gyro.mean_u']) / sd['gyro.std_u']
    y = x.transpose(1, 2)
    first = torch.zeros_like(y[..., :1]) if variant.startswith('0으로 채움') else y[..., :1]
    y = torch.cat([first.expand(*y.shape[:-1], HISTORY), y], -1)
    hs = []
    for c, d in zip((1, 5, 9, 13), (1, 4, 16, 64)):
        conv = F.conv1d(y, sd[f'gyro.cnn.{c}.weight'], sd[f'gyro.cnn.{c}.bias'], dilation=d)
        b = f'gyro.cnn.{c + 1}.'
        if variant == 'BN 학습 모드(배치 통계)':
            mean, var = conv.mean((0, 2)), conv.var((0, 2), unbiased=False)
        else:
            mean, var = sd[b + 'running_mean'], sd[b + 'running_var']
        eps = 0.0 if variant == 'BN eps 없음' else 1e-5
        bn = (conv - mean[:, None]) / torch.sqrt(var[:, None] + eps) * sd[b + 'weight'][:, None] + sd[b + 'bias'][:, None]
        act = F.gelu(bn, approximate='tanh' if variant == 'GELU tanh 근사' else 'none')
        h = {'은닉 특징을 conv 출력에서': conv, '은닉 특징을 BN 출력에서': bn}.get(variant, act)
        hs.append((h[..., :N] if variant.startswith('은닉 특징 앞 N개') else h[..., -N:]).transpose(1, 2))
        y = act
    out = F.conv1d(y, sd['gyro.cnn.17.weight'], sd['gyro.cnn.17.bias']).transpose(1, 2)
    delta = out if variant == 'gyro_std 곱 없음' else sd['gyro.gyro_std'] * out
    cap = sd['gyro.residual_cap']
    gc = g + delta if variant.startswith('cap 없음') else g + cap * torch.tanh(delta / cap)

    xm = m if variant == 'Mag 입력 정규화 없음' else (m - sd['mmean']) / sd['mstd']
    hm, mu = [], []
    for a in range(3):
        h = xm
        for k in range(4):
            pre = h @ sd[f'mag.axes.{a}.hidden.{k}.weight'].T + sd[f'mag.axes.{a}.hidden.{k}.bias']
            h = torch.relu(pre)
        hm.append(pre if variant == 'Mag 은닉 특징을 ReLU 전에서' else h)
        o = h @ sd[f'mag.axes.{a}.output.weight'].T + sd[f'mag.axes.{a}.output.bias']
        mu.append(o[..., 1 if variant.startswith('log-variance') else 0])
    C = sd['affine_C']
    aff = m @ (C if variant.startswith('affine C 전치 안 함') else C.T) + sd['affine_d']
    mc = aff if variant.startswith('Mag NN 항 빠짐') else aff + torch.stack(mu, -1)
    return gc, torch.cat(hs, -1), mc, torch.cat(hm, -1)


def output_errors(u, o, raw_g, cap):
    """네 출력의 오차 dict. gyro는 보정량(보정 − raw)을 cap으로, 은닉 특징은 블록마다 그 블록 최대 크기로 나눈다."""
    e = {}
    gu, go = to_np(u[0]), to_np(o[0])
    e['보정 gyro (보정량/cap)'] = rel(gu - raw_g, go - raw_g, cap) if gu.shape == go.shape else float('inf')
    hu, ho = to_np(u[1]), to_np(o[1])
    for nm, a, b in GYRO_BLOCKS:
        e[f'은닉 gyro {nm}'] = rel(hu[..., a:b], ho[..., a:b]) if hu.shape == ho.shape else float('inf')
    e['보정 Mag'] = rel(u[2], o[2])
    mu_, mo = to_np(u[3]), to_np(o[3])
    for nm, a, b in MAG_BLOCKS:
        e[f'은닉 Mag {nm}'] = rel(mu_[..., a:b], mo[..., a:b]) if mu_.shape == mo.shape else float('inf')
    return e


def shape_note(u, o):
    names = ['보정 gyro', '은닉 gyro', '보정 Mag', '은닉 Mag']
    bad = [f'{n} {tuple(to_np(a).shape)} (기준 {tuple(to_np(b).shape)})' for n, a, b in zip(names, u, o)
           if to_np(a).shape != to_np(b).shape]
    return '; '.join(bad)


# ----------------------------------------------------------------------------- 원본 기준
class Reference:
    """패키지 모듈. bee1012.model_assets.load_model이 SHA 검사 뒤 runner.fresh_models + strict 복원을 한다."""

    def __init__(self):
        if str(PKG) not in sys.path:
            sys.path.append(str(PKG))
        from bee1012 import correction, initialization, input_adapter, mekf, model_assets, sensor_model
        self.model_assets, self.correction = model_assets, correction
        self.validate_arrays = input_adapter.validate_arrays
        self.initialize_raw60 = initialization.initialize_raw60
        self.run_mekf = mekf.run_mekf
        self.noise_sigmas = sensor_model.noise_sigmas
        self.catalog = json.loads((PKG / 'models' / 'catalog.json').read_text(encoding='utf-8'))['models']
        self._models = {}

    def checkpoints(self):
        out = []
        for ws in ('600s', '3600s'):
            for p in PROFILES:
                for arm, method in NN_ARMS.items():
                    e = next(x for x in self.catalog if x['profile'] == p and x['weights_set'] == ws and x['arm'] == arm)
                    out.append(dict(ws=ws, profile=p, arm=arm, method=method, path=PKG / e['inference_checkpoint'],
                                    sha=e['inference_sha256']))
        return out

    def model(self, ws, profile, method):
        key = (ws, profile, method)
        if key not in self._models:
            self._models[key] = self.model_assets.load_model(profile, ws, method)
        return self._models[key]

    def data(self, gyro, mag, B=None):
        T = len(mag)
        return self.validate_arrays(dict(gyro_t_s=np.arange(1, 10 * T + 1) / 10, gyro_raw_rad_s=gyro,
                                         mag_t_s=np.arange(1, T + 1, dtype=np.float64), mag_raw_uT=mag,
                                         B_I_uT=np.ones((T, 3)) if B is None else B))

    def corrected(self, sensor, gyro, mag, chunk_s=30):
        init = dict(q60=np.array([[1.0, 0, 0, 0]]))
        return self.correction.corrected_arrays(self.data(gyro, mag), sensor, init, chunk_s)


# ----------------------------------------------------------------------------- 내 모듈 부르기
def user_sensor(U, path, z=None):
    """load_sensor가 있으면 그것으로, 없으면 build_sensor(norm) + load_state_dict(strict=True) + eval."""
    if U['load_sensor'] is not None:
        return U['load_sensor'](str(path)), 'load_sensor'
    z = z if z is not None else torch.load(path, map_location='cpu', weights_only=True)
    s = build(U, z['norm'])
    s.load_state_dict(z['sensor'], strict=True)
    s.eval()
    return s, 'build_sensor + strict'


def build(U, norm):
    f = U['build_sensor']
    if f.is_class() and f.n_required() <= 1:
        return f()
    return f(copy.deepcopy(norm))


def call_forward(U, s, g, m):
    gt = torch.as_tensor(g, dtype=torch.float64)
    mt = torch.as_tensor(m, dtype=torch.float64)
    if gt.ndim == 2:
        gt, mt = gt[None], mt[None]
    if U['sensor_features'] is not None:
        out = U['sensor_features'](s, gt, mt)
    else:
        try:
            n = sum(p.default is p.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
                    for p in inspect.signature(s.forward).parameters.values())
        except (TypeError, ValueError):
            n = 1
        out = s(dict(g=gt, m=mt)) if n <= 1 else s(gt, mt)
    if isinstance(out, dict):
        pick = lambda *ks: next(out[k] for k in ks if k in out)  # noqa: E731
        out = (pick('g', 'gyro', 'gyro_corrected'), pick('hg', 'hidden_gyro', 'gyro_hidden'),
               pick('m', 'mag', 'mag_corrected'), pick('hm', 'hidden_mag', 'mag_hidden'))
    out = tuple(out)[:4]
    if len(out) < 4:
        raise ValueError(f'출력 {len(out)}개, 기대 4개 (보정 gyro, 은닉 gyro, 보정 Mag, 은닉 Mag)')
    for o in out:
        if isinstance(o, torch.Tensor) and o.is_floating_point() and o.dtype != torch.float64:
            raise TypeError(f'출력 dtype {o.dtype} (float64여야 함)')
    return out


def call_corrected(U, s, gyro, mag, chunk_s=30):
    f = U['corrected_arrays']
    out = f(s, gyro, mag, chunk_s=chunk_s) if f.accepts('chunk_s') else f(s, gyro, mag, chunk_s)
    if isinstance(out, dict):
        out = (out.get('gyro_used_rad_s', out.get('gyro')), out.get('mag_used_uT', out.get('mag')))
    return fit(out[0], gyro.shape, 'gyro_used'), fit(out[1], mag.shape, 'mag_used')


def call_sensor_nn_mekf(U, inp, sig, s):
    """(initial dict, gyro_used, mag_used, qhat, trace). run_sensor_nn_mekf가 없으면 4·5단계 표준 이름으로 조립."""
    T = len(inp['mag_t_s'])
    if U['run_sensor_nn_mekf'] is not None:
        f = U['run_sensor_nn_mekf']
        out = f(inp, sig, s, trace=True) if f.accepts('trace') else f(inp, sig, s)
        if not isinstance(out, dict):
            raise TypeError('run_sensor_nn_mekf는 dict를 돌려줘야 함 (qhat_wxyz, gyro_used_rad_s, mag_used_uT, trace, initial)')
        ini = out.get('initial', {})
        init = dict(q60=fit(ini.get('q60', out.get('initial_q60_wxyz')), (4,), 'q60'),
                    P60=fit(ini.get('P60', out.get('initial_P60')), (6, 6), 'P60'))
        tr = strip_trace(out.get('trace', {k: v for k, v in out.items() if k.startswith('trace_')}))
        if 'final_P' in out and 'final_P' not in tr:
            tr['final_P'] = out['final_P']
        return (init, fit(out['gyro_used_rad_s'], (10 * T, 3), 'gyro_used'), fit(out['mag_used_uT'], (T, 3), 'mag_used'),
                fit(out.get('qhat_wxyz', out.get('qhat')), (T, 4), 'qhat'), tr)
    raw_g, raw_m, B = (np.asarray(inp[k], dtype=np.float64) for k in ('gyro_raw_rad_s', 'mag_raw_uT', 'B_I_uT'))
    z = U['initialize_raw60'](raw_g[:600], raw_m[:60], B[:60], sig)
    init = dict(q_prefix=fit(z['q_prefix'], (60, 4), 'q_prefix'), q60=fit(z['q60'], (4,), 'q60'),
                P60=fit(z['P60'], (6, 6), 'P60'), bias60=fit(z.get('bias60', np.zeros(3)), (3,), 'bias60'))
    gu, mu = call_corrected(U, s, raw_g, raw_m)
    f = U['run_mekf']
    out = f(gu, mu, B, sig, init, trace=True) if f.accepts('trace') else f(gu, mu, B, sig, init)
    if isinstance(out, dict):
        q = out.get('qhat', out.get('qhat_wxyz'))
        tr = {k: v for k, v in out.items() if k not in ('qhat', 'qhat_wxyz')}
    else:
        q, tr = out[0], (out[1] if len(out) > 1 else {})
    return init, gu, mu, fit(q, (T, 4), 'qhat'), strip_trace(tr)


# ----------------------------------------------------------------------------- 입력
def random_case(rng, norm, case):
    gm, gs = np.array(norm['gmean']), np.array(norm['gstd'])
    mm, ms = np.array(norm['mmean']), np.array(norm['mstd'])
    if case == '보통':
        B, Ng, Nm, kg, km = 1, HISTORY + 300, 60, 1.0, 1.0
    elif case == '포화':
        B, Ng, Nm, kg, km = 1, HISTORY + 300, 60, 40.0, 4.0
    elif case == '짧음':
        B, Ng, Nm, kg, km = 1, 120, 12, 1.0, 1.0
    else:
        B, Ng, Nm, kg, km = 3, HISTORY + 90, 30, 3.0, 1.5
    g = gm + kg * gs * rng.standard_normal((B, Ng, 3))
    m = mm + km * ms * rng.standard_normal((B, Nm, 3))
    return g, m


# ----------------------------------------------------------------------------- 기준
def test_reference(rep, R, ckpts, demo):
    g = '기준'
    if demo is not None:
        for method in NN_ARMS.values():
            def one(method=method):
                M = R.model('600s', DEMO_PROFILE, method)
                z = demo['pred'][method]
                gu, mu = R.corrected(M.sensor, demo['inp']['gyro_raw_rad_s'], demo['inp']['mag_raw_uT'])
                e = max(float(np.abs(gu - z['gyro_used_rad_s']).max()), float(np.abs(mu - z['mag_used_uT']).max()))
                return e, 'gyro_used, mag_used (비트 단위)'
            check(rep, g, f'0단계 demo {method}: 패키지 corrected_arrays로 다시', 0.0, one)

    def equations():
        rng = np.random.default_rng(1)
        worst, at = 0.0, ''
        for c in ckpts:
            M = R.model(c['ws'], c['profile'], c['method'])
            sd = M.sensor.state_dict()
            for case in ('보통', '포화', '짧음', '배치'):
                gg, mm = random_case(rng, M.norm, case)
                gt, mt = torch.tensor(gg), torch.tensor(mm)
                with torch.no_grad():
                    o = M.sensor(dict(g=gt, m=mt))
                    u = ref_forward(sd, gt, mt)
                e = max(output_errors(u, o, gg, float(sd['gyro.residual_cap'])).values())
                if e > worst:
                    worst, at = e, f'{c["ws"]} {SHORT[c["profile"]]} {c["arm"]} {case}'
        return worst, f'체크포인트 {len(ckpts)}개 × 입력 4가지. 최대: {at}'
    check(rep, g, '수식 문서의 식 = 원본 JointSensors (하네스 안 함수)', 1e-13, equations)

    def ckpt_facts():
        caps, bn, nbt = {}, 0.0, set()
        for c in ckpts:
            z = torch.load(c['path'], map_location='cpu', weights_only=True)
            s = z['sensor']
            caps[SHORT[c['profile']]] = float(s['gyro.residual_cap'])
            for k, v in s.items():
                if k.endswith('running_mean'):
                    bn = max(bn, float(v.abs().max()))
                elif k.endswith('running_var'):
                    bn = max(bn, float((v - 1).abs().max()))
                elif k.endswith('num_batches_tracked'):
                    nbt.add(int(v))
        sig = {SHORT[p]: 3 * R.noise_sigmas(p)['gyro_rad_s'] for p in PROFILES}
        e = max(abs(caps[k] - sig[k]) / sig[k] for k in caps)
        return e, (f'cap = 3σ_g ({", ".join(f"{k} {v:.3e}" for k, v in caps.items())} rad/s). '
                   f'BN running_mean 0·var 1에서 최대 {bn:.0e}, num_batches_tracked {sorted(nbt)}')
    check(rep, g, '체크포인트 사실: residual_cap = 3σ_g, BN 버퍼', 1e-15, ckpt_facts)


# ----------------------------------------------------------------------------- 6 불러오기
def test_load(rep, U, R, ckpts):
    g = '6 불러오기'
    loaded = {}
    for c in ckpts:
        lab = f'{c["ws"]:5s} {SHORT[c["profile"]]:3s} {c["arm"]}'

        def one(c=c):
            z = torch.load(c['path'], map_location='cpu', weights_only=True)
            sd = z['sensor']
            notes, detail = [], []
            # 하네스가 직접 strict로 (build_sensor가 있으면)
            fresh = build(U, z['norm'])
            res = fresh.load_state_dict(sd, strict=False)
            if res.missing_keys or res.unexpected_keys:
                detail = [f'없는 키 {len(res.missing_keys)}개: {", ".join(res.missing_keys[:8])}',
                          f'남는 키 {len(res.unexpected_keys)}개: {", ".join(res.unexpected_keys[:8])}']
                return float('inf'), 'strict=True면 실패하는 키 차이', detail
            s, how = user_sensor(U, c['path'], z)
            loaded[(c['ws'], c['profile'], c['arm'])] = s
            mine = s.state_dict()
            if set(mine) != set(sd):
                return float('inf'), f'{how}: 키 집합이 다름', [', '.join(sorted(set(mine) ^ set(sd))[:10])]
            bad = [k for k in sd if mine[k].shape != sd[k].shape or mine[k].dtype != sd[k].dtype]
            if bad:
                return float('inf'), f'{how}: 모양/dtype 다름: ' + ', '.join(f'{k} {tuple(mine[k].shape)} {mine[k].dtype}' for k in bad[:4])
            diff = [k for k in sd if not torch.equal(mine[k], sd[k])]
            if diff:
                return float('inf'), f'{how}: 값이 체크포인트와 다름: ' + ', '.join(diff[:6])
            train = [n or '최상위' for n, mod in s.named_modules() if mod.training]
            if train:
                return float('inf'), f'{how}: train 모드인 모듈 {len(train)}개 ({", ".join(train[:4])}) → eval()'
            n_par = sum(p.numel() for p in s.parameters())
            notes.append(f'{how}, 키 {len(sd)}개 (파라미터 {n_par:,}개), 값·dtype 모두 같음, eval')
            return 0.0, '; '.join(notes)
        check(rep, g, f'{lab}: strict 불러오기, 키·값·eval', 0.0, one)

    # 9단계용: build_sensor(norm)이 원본 fresh 초기값 규칙을 따르는지 (WARN)
    def fresh_rule():
        c = ckpts[0]
        z = torch.load(c['path'], map_location='cpu', weights_only=True)
        if U['build_sensor'].is_class() and U['build_sensor'].n_required() <= 1:
            return None
        s = build(U, z['norm'])
        sd = s.state_dict()
        norm = z['norm']
        bad = []
        for key, nk in (('gyro.mean_u', 'gmean'), ('gyro.std_u', 'gstd'), ('mmean', 'mmean'), ('mstd', 'mstd'),
                        ('affine_C', 'affine_C'), ('affine_d', 'affine_d')):
            if key in sd and not torch.equal(sd[key], torch.tensor(norm[nk], dtype=torch.float64)):
                bad.append(key)
        if 'gyro.residual_cap' in sd and float(sd['gyro.residual_cap']) != float(norm['gyro_cap_rad_s']):
            bad.append('residual_cap ≠ gyro_cap_rad_s')
        if 'gyro.cnn.17.weight' in sd and (sd['gyro.cnn.17.weight'].abs().max() > 0 or sd['gyro.cnn.17.bias'].abs().max() > 0):
            bad.append('마지막 1×1 conv가 0이 아님')
        for a in range(3):
            k = f'mag.axes.{a}.output.'
            if k + 'weight' in sd and (sd[k + 'weight'][0].abs().max() > 0 or sd[k + 'bias'][0].abs().max() > 0):
                bad.append(f'Mag {a}축 평균 머리(output 0행)가 0이 아님')
        g32 = (torch.tensor([1, 2, 5]) * torch.pi / 180).double()
        if 'gyro.gyro_std' in sd and not torch.equal(sd['gyro.gyro_std'], g32):
            bad.append(f'gyro_std {sd["gyro.gyro_std"].tolist()} (원본 초기값은 float32로 만든 {g32.tolist()})')
        if 'gyro.gyro_Rot' in sd and sd['gyro.gyro_Rot'].abs().max() > 0:
            bad.append('gyro_Rot이 0이 아님')
        return (0.0 if not bad else float('inf')), ('원본 make_sensor와 같은 초기값' if not bad else '; '.join(bad[:4]))
    check(rep, g, '참고(9단계): build_sensor(norm) 초기값 = 원본 make_sensor 규칙', 0.0, fresh_rule, optional=True)
    return loaded


# ----------------------------------------------------------------------------- 6 부품
def diagnose(sd, gt, mt, u, raw_g, cap, tol):
    """틀린 출력이 흔한 실수 하나를 넣은 식과 같으면 그 이름들."""
    hits = []
    for v in VARIANTS:
        with torch.no_grad():
            o = ref_forward(sd, gt, mt, v)
        if max(output_errors(u, o, raw_g, cap).values()) <= tol:
            hits.append(v)
    return hits


def test_parts(rep, U, R, ckpts, loaded, tol, seed):
    g = '6 부품'
    rng = np.random.default_rng(seed)
    batch_rows = []
    for c in ckpts:
        key = (c['ws'], c['profile'], c['arm'])
        s = loaded.get(key)
        lab = f'{c["ws"]:5s} {SHORT[c["profile"]]:3s} {c["arm"]}'
        if s is None:
            rep.add(g, f'{lab}: 무작위 입력 3가지', status='SKIP', note='불러오기 실패')
            continue

        def one(c=c, s=s, cases=('보통', '포화', '짧음')):
            M = R.model(c['ws'], c['profile'], c['method'])
            sd = M.sensor.state_dict()
            cap = float(sd['gyro.residual_cap'])
            worst, worst_at, detail = 0.0, '', []
            for case in cases:
                gg, mm = random_case(rng, M.norm, case)
                gt, mt = torch.tensor(gg), torch.tensor(mm)
                with torch.no_grad():
                    o = M.sensor(dict(g=gt, m=mt))
                    u = call_forward(U, s, gg, mm)
                sn = shape_note(u, o)
                if sn:
                    return float('inf'), f'{case}: 모양이 다름: {sn}'
                e = output_errors(u, o, gg, cap)
                k = max(e, key=e.get)
                if e[k] > worst:
                    worst, worst_at = e[k], f'{case} {k}'
                if e[k] > tol:
                    detail.append(f'{case}: ' + ', '.join(f'{n} {x:.1e}' for n, x in e.items() if x > tol))
                    hits = diagnose(sd, gt, mt, u, gg, cap, tol)
                    if hits:
                        detail.append(f'  {case}: 이 실수와 같음: ' + ', '.join(hits))
            note = f'최대 {worst_at}' if worst > 0 else '네 출력 모두 비트 단위로 같음'
            hint = [d for d in detail if '이 실수와 같음' in d]
            if hint:
                note += '; ' + hint[0].strip()
            return worst, note, detail
        check(rep, g, f'{lab}: 무작위 입력 3가지 (보정·은닉 특징)', tol, one)
        batch_rows.append((lab, lambda one=one: one(cases=('배치',))))

    # 배치 3 (9단계 학습은 배치 128). 필터 하나로만 짰으면 WARN
    def batch_all():
        worst, at = 0.0, ''
        for lab, fn in batch_rows:
            r = fn()
            if r[0] > worst:
                worst, at = r[0], f'{lab}: {r[1]}'
        return worst, f'체크포인트 {len(batch_rows)}개, B = 3' + (f'. 최대 {at}' if worst > 0 else ', 모두 비트 단위로 같음')
    if batch_rows:
        check(rep, g, '배치 입력 (B = 3, 7–9단계 준비)', tol, batch_all, optional=True)

    # 결정론 (Dropout·DropConnect가 꺼졌는지)
    def determinism():
        c = ckpts[0]
        s = loaded[(c['ws'], c['profile'], c['arm'])]
        M = R.model(c['ws'], c['profile'], c['method'])
        gg, mm = random_case(np.random.default_rng(seed + 1), M.norm, '보통')
        with torch.no_grad():
            a = call_forward(U, s, gg, mm)
            b = call_forward(U, s, gg, mm)
        same = all(torch.equal(torch.as_tensor(x), torch.as_tensor(y)) for x, y in zip(a, b))
        train = [n for n, mod in s.named_modules() if mod.training]
        e = 0.0 if same and not train else float('inf')
        return e, ('같은 입력 두 번 → 비트 단위로 같음, 호출 뒤에도 eval' if e == 0 else
                   f'두 번 결과 같음 {same}, train 모드 모듈 {train[:3]} (Dropout·DropConnect가 켜짐)')
    check(rep, g, '같은 입력이면 같은 출력 (Dropout·DropConnect 꺼짐)', 0.0, determinism)

    # 서브모듈 (선택): sensor.gyro(raw) = GyroNet.forward, sensor.mag(x) = MagHNN.forward
    def submodules():
        c = ckpts[0]
        s = loaded[(c['ws'], c['profile'], c['arm'])]
        M = R.model(c['ws'], c['profile'], c['method'])
        gg, mm = random_case(np.random.default_rng(seed + 2), M.norm, '보통')
        out = []

        def first(x):
            return (x[0], ' (튜플의 첫 값)') if isinstance(x, (tuple, list)) else (x, '')
        with torch.no_grad():
            gt = torch.tensor(gg)
            xm = (torch.tensor(mm[0]) - M.sensor.mmean) / M.sensor.mstd
            try:
                u, how = first(s.gyro(gt))
                eg = rel(u, M.sensor.gyro(gt))
                out.append(f'gyro(raw){how} {eg:.1e}')
            except Exception as ex:
                eg = None
                out.append(f'gyro(raw) 부를 수 없음 ({type(ex).__name__})')
            try:
                u, how = first(s.mag(xm))
                em = rel(u, M.sensor.mag(xm))
                out.append(f'mag(정규화 m){how} {em:.1e}')
            except Exception as ex:
                em = None
                out.append(f'mag(x) 부를 수 없음 ({type(ex).__name__})')
        es = [e for e in (eg, em) if e is not None]
        if not es:
            return None, ', '.join(out) + ' (필요 없음. 원본 gyro.py 손실을 9단계에서 그대로 쓸 때만)', None, 'SKIP'
        return max(es), ', '.join(out)
    check(rep, g, '선택: sensor.gyro(raw), sensor.mag(x) = GyroNet·MagHNN forward', tol, submodules, optional=True)

    # 7–9단계 준비: 자동미분 (WARN)
    def autograd():
        c = ckpts[0]
        s = copy.deepcopy(loaded[(c['ws'], c['profile'], c['arm'])])
        ref = copy.deepcopy(R.model(c['ws'], c['profile'], c['method']).sensor)
        for mod in (s, ref):
            for p in mod.parameters():
                p.requires_grad_(True)
        r = np.random.default_rng(seed + 3)
        gg, mm = random_case(r, R.model(c['ws'], c['profile'], c['method']).norm, '보통')
        gt, mt = torch.tensor(gg), torch.tensor(mm)
        w = [torch.tensor(r.standard_normal(sh)) for sh in ((1, gg.shape[1], 3), (1, gg.shape[1], 240), (1, mm.shape[1], 3), (1, mm.shape[1], 192))]
        with torch.enable_grad():
            o = ref(dict(g=gt, m=mt))
            sum((a * b).sum() for a, b in zip(o, w)).backward()
            u = call_forward(U, s, gg, mm)
            if not all(isinstance(x, torch.Tensor) and x.requires_grad for x in u):
                return float('inf'), '출력에 기울기가 없음 (forward 안의 no_grad·numpy 변환). 7–9단계 학습에서 필요'
            sum((a * b).sum() for a, b in zip(u, w)).backward()
        rp = dict(ref.named_parameters())
        worst, at, missing = 0.0, '', []
        for n, p in s.named_parameters():
            if n not in rp:
                continue
            if p.grad is None:
                missing.append(n)
                continue
            e = rel(p.grad, rp[n].grad)
            if e > worst:
                worst, at = e, n
        if missing:
            return float('inf'), f'기울기가 없는 파라미터 {len(missing)}개: {", ".join(missing[:4])}'
        return worst, f'파라미터 {len(rp)}개의 기울기를 원본 모듈과 비교' + (f' (최대 {at})' if at else ', 비트 단위로 같음')
    check(rep, g, '7–9단계 준비: 자동미분 기울기 = 원본 (파라미터 전부)', 1e-9, autograd, optional=True)


# ----------------------------------------------------------------------------- 6 묶음
def test_packets(rep, U, R, ckpts, loaded, demo, tol, seed):
    g = '6 묶음'
    if demo is not None:
        for arm, method in NN_ARMS.items():
            def one(arm=arm, method=method):
                s = loaded[('600s', DEMO_PROFILE, arm)]
                z = demo['pred'][method]
                gu, mu = call_corrected(U, s, demo['inp']['gyro_raw_rad_s'], demo['inp']['mag_raw_uT'])
                cap = float(R.model('600s', DEMO_PROFILE, method).sensor.gyro.residual_cap)
                raw = demo['inp']['gyro_raw_rad_s']
                eg = rel(gu - raw, z['gyro_used_rad_s'] - raw, cap)
                em = rel(mu, z['mag_used_uT'])
                return max(eg, em), f'gyro (보정량/cap) {eg:.1e}, Mag {em:.1e}'
            check(rep, g, f'demo {method}: gyro_used·mag_used = 0단계 기준 출력', tol, one)

    rng = np.random.default_rng(seed + 10)
    T = 200
    for c in [c for c in ckpts if c['arm'] == 'SENSOR_NN_MEKF']:
        def one(c=c):
            s = loaded[(c['ws'], c['profile'], c['arm'])]
            M = R.model(c['ws'], c['profile'], c['method'])
            gyro = np.asarray(M.norm['gmean']) + 2 * np.asarray(M.norm['gstd']) * rng.standard_normal((10 * T, 3))
            mag = np.asarray(M.norm['mmean']) + np.asarray(M.norm['mstd']) * rng.standard_normal((T, 3))
            ru, rm = R.corrected(M.sensor, gyro, mag)
            gu, mu = call_corrected(U, s, gyro, mag)
            cap = float(M.sensor.gyro.residual_cap)
            eg, note_g, i = err_of('exact', (gu - gyro) / cap, (ru - gyro) / cap, tol, 'gyro 표본')
            em = rel(mu, rm)
            note = f'gyro {eg:.1e}, Mag {em:.1e}'
            if note_g:
                note += f'; {note_g} (구간 {i / 10:.1f}–{(i + 1) / 10:.1f} s)'
            return max(eg, em), note
        check(rep, g, f'{c["ws"]:5s} {SHORT[c["profile"]]:3s} 무작위 200초 (마지막 묶음 20초) = 패키지', tol, one)

    # 아래는 demo의 sensor_nn_mekf 센서와 무작위 200초로
    c0 = next(c for c in ckpts if c['ws'] == '600s' and c['profile'] == DEMO_PROFILE and c['arm'] == 'SENSOR_NN_MEKF')
    s0 = loaded[(c0['ws'], c0['profile'], c0['arm'])]
    M0 = R.model(c0['ws'], c0['profile'], c0['method'])
    cap0 = float(M0.sensor.gyro.residual_cap)
    gyro = np.asarray(M0.norm['gmean']) + 2 * np.asarray(M0.norm['gstd']) * rng.standard_normal((10 * T, 3))
    mag = np.asarray(M0.norm['mmean']) + np.asarray(M0.norm['mstd']) * rng.standard_normal((T, 3))
    base = {}

    def first60():
        gu, mu = call_corrected(U, s0, gyro, mag)
        base['gu'], base['mu'] = gu, mu
        a = float(np.abs(gu[:600] - gyro[:600]).max())
        b = float(np.abs(mu[:60] - mag[:60]).max())
        changed = float(np.abs(gu[600:] - gyro[600:]).max())
        note = f'처음 600표본·60표본 차이 gyro {a:.1e}, Mag {b:.1e}'
        if changed == 0:
            note += '; 60초 이후도 raw 그대로 (보정을 안 함)'
            return float('inf'), note
        return max(a, b), note
    check(rep, g, '처음 60초는 raw 그대로 (gyro 600표본, Mag 60표본)', 0.0, first60)

    def chunks():
        if 'gu' not in base:
            return None
        worst, parts = 0.0, []
        for ch in (10, 17, T - 60):
            gu, mu = call_corrected(U, s0, gyro, mag, chunk_s=ch)
            e = max(rel(gu - gyro, base['gu'] - gyro, cap0), rel(mu, base['mu']))
            parts.append(f'{ch}초 {e:.1e}')
            worst = max(worst, e)
        return worst, '30초 묶음 대비: ' + ', '.join(parts)
    check(rep, g, '묶음 크기 10/17/전체초로 바꿔도 같음', tol, chunks)

    def full_sequence():
        if 'gu' not in base:
            return None
        with torch.no_grad():
            u = call_forward(U, s0, gyro, mag)
            o = M0.sensor(dict(g=torch.tensor(gyro)[None], m=torch.tensor(mag)[None]))
        gf, mf = fit(u[0], gyro.shape, 'gyro'), fit(u[2], mag.shape, 'mag')
        e1 = rel(gf[600:] - gyro[600:], base['gu'][600:] - gyro[600:], cap0)
        e2 = rel(mf[60:], base['mu'][60:])
        go = fit(o[0], gyro.shape, 'gyro')
        e3 = rel(gf[HISTORY:] - gyro[HISTORY:], go[HISTORY:] - gyro[HISTORY:], cap0)
        return max(e1, e2, e3), (f'전체 열 한 번 − 묶음 경로 (61초 이후) gyro {e1:.1e}, Mag {e2:.1e}; '
                                 f'전체 열 내 − 원본 (표본 {HISTORY} 이후) {e3:.1e}')
    check(rep, g, '전체 열을 한 번에 돌려도 61초 이후가 묶음 경로와 같음', tol, full_sequence)

    def causal():
        if 'gu' not in base:
            return None
        g2, m2 = gyro.copy(), mag.copy()
        g2[700:] += 50 * np.asarray(M0.norm['gstd'])
        m2[70:] += 20.0
        gu, mu = call_corrected(U, s0, g2, m2)
        a = float(np.abs(gu[:700] - base['gu'][:700]).max())
        b = float(np.abs(mu[:70] - base['mu'][:70]).max())
        moved = float(np.abs(gu[700:] - base['gu'][700:]).max())
        e = max(a, b) / cap0
        if moved == 0:
            return float('inf'), '70초 이후 입력을 바꿨는데 출력이 그대로 (입력을 쓰지 않음)'
        return e, f'앞 70초 gyro {a:.1e} rad/s, Mag {b:.1e} µT ({"비트 단위로 같음" if a == b == 0 else "반올림 차이"})'
    check(rep, g, '70초 이후 입력을 바꿔도 앞 70초 출력은 그대로', tol, causal)

    def history():
        if 'gu' not in base:
            return None
        res = {}
        for k in (89, 90):
            g2 = gyro.copy()
            g2[k] += 50 * np.asarray(M0.norm['gstd'])
            gu, _ = call_corrected(U, s0, g2, mag)
            res[k] = float(np.abs(gu[600] - base['gu'][600]).max()) / cap0
        ok = res[89] <= tol and res[90] > 1e-6
        note = f'표본 89를 바꾸면 표본 600의 보정이 {res[89]:.1e}, 표본 90을 바꾸면 {res[90]:.1e} (cap 대비)'
        if res[90] <= 1e-6:
            note += '; 표본 90이 안 쓰임 (history가 510보다 짧거나 receptive field가 다름)'
        if res[89] > tol:
            note += '; 표본 89가 쓰임 (receptive field가 511보다 넓음)'
        return (0.0 if ok else float('inf')), note
    check(rep, g, 'history 510표본: 표본 600의 보정은 표본 90–600만 씀', 0.0, history)


# ----------------------------------------------------------------------------- 6 종단
def compare_trace(rep, g, label, q, tr, rq, rtr, tol):
    def qh():
        e, note, i = err_of('quat', q, rq, tol, '초', 1)
        return e, note
    check(rep, g, f'{label}: qhat (T, 4), ±q', tol, qh)
    for keys, req in ((TRACE, True), (EXTRA, False)):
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
                return e, note
            check(rep, g, f'{label}: trace {k} ({UNIT[kind] or "절대"})', tol, one, optional=not req)


def can_run_end_to_end(U):
    return U['run_sensor_nn_mekf'] is not None or (U['initialize_raw60'] is not None and U['run_mekf'] is not None)


def test_end_to_end(rep, U, R, loaded, demo, tol):
    g = '6 종단'
    z = demo['pred']['sensor_nn_mekf']
    s = loaded.get(('600s', DEMO_PROFILE, 'SENSOR_NN_MEKF'))
    try:
        init, gu, mu, q, tr = call_sensor_nn_mekf(U, demo['inp'], demo['sig'], s)
    except Exception as ex:
        rep.add(g, 'demo sensor_nn_mekf: 실행', None, tol, f'예외 {type(ex).__name__}: {str(ex)[:170]}')
        return
    raw = demo['inp']['gyro_raw_rad_s']
    cap = float(R.model('600s', DEMO_PROFILE, 'sensor_nn_mekf').sensor.gyro.residual_cap)
    rep.add(g, 'demo sensor_nn_mekf: q60 (±q), P60 (블록 상대) = 패키지 initial',
            max(float(per_sample('quat', init['q60'], z['initial_q60_wxyz'])[0]), float(per_sample('cov', init['P60'], z['initial_P60'])[0])),
            tol, 'raw60은 raw gyro·Mag로 (보정 전)')
    rep.add(g, 'demo sensor_nn_mekf: gyro_used (보정량/cap), mag_used',
            max(rel(gu - raw, z['gyro_used_rad_s'] - raw, cap), rel(mu, z['mag_used_uT'])), tol)
    rtr = {k: z['trace_' + k] for k in list(TRACE) + list(EXTRA)}
    compare_trace(rep, g, 'demo sensor_nn_mekf = 패키지', q, tr, z['qhat_wxyz'], rtr, tol)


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


def test_dataset(rep, U, R, loaded, data_dir, args, work, tol):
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
    rep.add(g, f'창 {", ".join(f"{i:04d}" for i in ids)} × {len(profiles)} 프로파일, 가중치 {ws}', status='INFO',
            note='동봉 가중치는 NOISE_ONLY 데이터로 학습됨. 내 센서 모델 데이터에서는 수치 비교일 뿐 성능 비교가 아님')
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
                                           '--weights-set', ws, '--method', 'sensor_nn_mekf', '--trace'],
                           capture_output=True, text=True, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
        return r, time.perf_counter() - t0

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        results = list(ex.map(run_pkg, jobs))
    pkg_secs = time.perf_counter() - t0
    mine_secs = 0.0
    for (i, p, ip, od, inp), (r, secs) in zip(jobs, results):
        lab = f'창 {i:04d} {recs[i]["split"]:5s} {SHORT[p]:3s}'
        pred = od / 'sensor_nn_mekf' / 'prediction.npz'
        if r.returncode or not pred.exists():
            rep.add(g, f'{lab}: 패키지 run', status='FAIL', note=(r.stderr or r.stdout)[-200:])
            continue
        z = dict(np.load(pred))
        s = loaded.get((ws, p, 'SENSOR_NN_MEKF'))
        try:
            t1 = time.perf_counter()
            init, gu, mu, q, tr = call_sensor_nn_mekf(U, inp, sigs[p], s)
            mine_secs += time.perf_counter() - t1
        except Exception as e:
            rep.add(g, f'{lab}: 내 sensor_nn_mekf 실행', status='FAIL', note=f'{type(e).__name__}: {str(e)[:150]}')
            continue
        raw = inp['gyro_raw_rad_s']
        cap = float(R.model(ws, p, 'sensor_nn_mekf').sensor.gyro.residual_cap)
        e = {'q60': float(per_sample('quat', init['q60'], z['initial_q60_wxyz'])[0]),
             'P60': float(per_sample('cov', init['P60'], z['initial_P60'])[0]),
             'gyro_used': rel(gu - raw, z['gyro_used_rad_s'] - raw, cap),
             'mag_used': rel(mu, z['mag_used_uT']),
             'qhat': float(per_sample('quat', q, z['qhat_wxyz']).max())}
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
        ang = qangle_deg(z['qhat_wxyz'], tru)
        dg = (z['gyro_used_rad_s'] - raw)[600:]
        sat = float(np.mean(np.abs(dg) > 0.99 * cap))
        note = (f'최대 {worst_key}. 참고(패키지): 60–{W}초 RMS {np.sqrt(np.mean(ang[60:] ** 2)):.2f}°, '
                f'gyro 보정 |δ| 중앙값 {np.median(np.abs(dg)) / cap:.2f} cap, 포화(>0.99 cap) {100 * sat:.0f}%')
        if first_bad is not None:
            note = f'처음 넘는 측정 갱신 n = {first_bad[0]} (t = {61 + first_bad[0]} s, {first_bad[1]}); ' + note
        rep.add(g, f'{lab}: q60·P60·보정 배열·qhat·trace', max(e.values()), tol, note)
    if jobs:
        rep.add(g, '실행 시간', status='INFO',
                note=f'패키지 run {len(jobs)}번 {pkg_secs:.1f}초 (동시 {args.jobs}), 내 sensor_nn_mekf 합계 {mine_secs:.1f}초, 창 {W}초')

    # frozen·proposed 센서의 보정 배열 (패키지 run 없이 같은 모듈 비교)
    for p in profiles:
        if not ids:
            break
        def one(p=p):
            i = ids[0]
            inp = harness_run_input(data_dir / 'windows' / f'{i:04d}', p)
            raw, mag = inp['gyro_raw_rad_s'], inp['mag_raw_uT']
            worst, parts = 0.0, []
            for arm in ('FROZEN_SENSOR_SPLIT', 'PROPOSED'):
                M = R.model(ws, p, NN_ARMS[arm])
                ru, rm = R.corrected(M.sensor, raw, mag)
                gu, mu = call_corrected(U, loaded[(ws, p, arm)], raw, mag)
                cap = float(M.sensor.gyro.residual_cap)
                e = max(rel(gu - raw, ru - raw, cap), rel(mu, rm))
                parts.append(f'{arm} {e:.1e}')
                worst = max(worst, e)
            return worst, f'창 {ids[0]:04d}: ' + ', '.join(parts)
        check(rep, g, f'{SHORT[p]}: frozen·proposed 센서의 보정 배열 = 패키지', tol, one)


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
    auto = ''
    if U['run_sensor_nn_mekf'] is None and U['run_mekf'] is None and ADAPTER45.exists() and ADAPTER45.resolve() not in targets:
        try:
            modules.insert(0, load_user_file(ADAPTER45, srcs))
            user_dirs.add(HERE)
            U, found = find_functions(modules, overrides, user_dirs)
            auto = f'  (run_mekf가 없어 {ADAPTER45.relative_to(ME)}를 자동으로 불러옴)'
        except Exception as ex:
            rep.say(f'4·5단계 연결 파일 불러오기 실패: {type(ex).__name__}: {ex}')

    rep.say(f'6단계 센서 보정 NN 하네스  tol={args.tol:g}  seed={args.seed}  torch {torch.__version__} 스레드 {threads}')
    rep.say(f'내 코드: {srcs}  (모듈 {len(modules)}개)')
    rep.say('대응: ' + ', '.join(found) + auto)
    rep.say(f'원본: {ORIG}')
    rep.say(f'패키지 실행: {" ".join(pkg_python())}')
    rep.say('')

    demo = None
    files = [REF / 'demo' / 'demo_input.npz'] + [REF / 'demo_run' / m / 'prediction.npz' for m in NN_ARMS.values()]
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        rep.add('기준', '0단계 기준 출력', status='SKIP', note='파일 없음: ' + missing[0])
    else:
        demo = dict(inp=dict(np.load(REF / 'demo' / 'demo_input.npz')),
                    pred={m: dict(np.load(REF / 'demo_run' / m / 'prediction.npz')) for m in NN_ARMS.values()},
                    sig=json.loads((REF / 'demo_run' / 'sensor_nn_mekf' / 'metadata.json').read_text(encoding='utf-8'))['noise_sigmas'])
    ckpts = R.checkpoints()
    test_reference(rep, R, ckpts, demo)

    loaded = {}
    if U['build_sensor'] is None:
        rep.add('6 불러오기', 'build_sensor', status='SKIP', note='함수 없음 (6단계 필수)')
    else:
        loaded = test_load(rep, U, R, ckpts)
        if loaded:
            test_parts(rep, U, R, ckpts, loaded, args.tol, args.seed)
    have_all = len(loaded) == len(ckpts)
    if U['corrected_arrays'] is None:
        rep.add('6 묶음', 'corrected_arrays', status='SKIP', note='함수 없음 (6단계 필수)')
    elif not have_all:
        rep.add('6 묶음', 'corrected_arrays', status='SKIP', note='체크포인트를 다 불러오지 못함')
    else:
        test_packets(rep, U, R, ckpts, loaded, demo, args.tol, args.seed)
    if U['corrected_arrays'] is not None and have_all and can_run_end_to_end(U):
        if demo is not None:
            test_end_to_end(rep, U, R, loaded, demo, args.tol)
        data_dir = Path(args.dataset).resolve() if args.dataset else None
        if data_dir is not None and not args.no_dataset and (data_dir / 'manifest.json').exists():
            work = Path(args.work).resolve() if args.work else Path(tempfile.mkdtemp(prefix='stage6_harness_'))
            work.mkdir(parents=True, exist_ok=True)
            try:
                test_dataset(rep, U, R, loaded, data_dir, args, work, args.tol)
            finally:
                if not args.keep and not args.work:
                    shutil.rmtree(work, ignore_errors=True)
                elif args.keep:
                    rep.say(f'임시 폴더 남김: {work}')
        else:
            rep.add('데이터셋', '패키지 run 비교', status='SKIP', note='--no-dataset 또는 데이터셋 없음')
    else:
        rep.add('6 종단', 'sensor_nn_mekf 종단', status='SKIP',
                note='corrected_arrays, 체크포인트 전부, 그리고 run_sensor_nn_mekf 또는 initialize_raw60 + run_mekf가 필요')

    present = [f for f in U.values() if f is not None]
    mutated = [f.name for f in present if f.mutated]
    rep.add('공통', '입력 배열을 바꾸지 않음', status='PASS' if not mutated else 'FAIL', note=', '.join(mutated))
    odd = [f'{f.name}({",".join(sorted(f.dtypes))})' for f in present if f.dtypes - {'float64'}]
    rep.add('공통', '출력 dtype float64', status='PASS' if not odd else 'FAIL', note=' '.join(odd))
    gm = [f.name for f in present if f.grad_mode_changed]
    rep.add('공통', '호출 뒤 자동미분 모드가 그대로 (7–9단계)', status='PASS' if not gm else 'WARN',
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
    verdict = []
    if all(U[k] is not None for k in REQUIRED) and have_all and clean({'6 불러오기', '6 부품', '6 묶음'}) and ran('6 묶음'):
        verdict.append('6단계 통과')
        if clean({'6 종단', '데이터셋'}) and ran('6 종단') and any(
                r['group'] == '데이터셋' and r['status'] == 'PASS' and r['label'].startswith('창') for r in rep.rows):
            verdict.append('sensor_nn_mekf 완성 (demo와 내 데이터셋 창에서 패키지와 같음)')
    absent = [k for k in REQUIRED if U[k] is None]
    rep.say('판정: ' + ('; '.join(verdict) if verdict else '아직 아님')
            + (f'. 없는 필수 함수: {", ".join(absent)}' if absent else '')
            + ('. 실패 있음: --verbose로 자세히' if counts['FAIL'] else ''))
    if args.out:
        Path(args.out).write_text('\n'.join(rep.lines) + '\n', encoding='utf-8')
    return 1 if counts['FAIL'] else 0


if __name__ == '__main__':
    sys.exit(main())
