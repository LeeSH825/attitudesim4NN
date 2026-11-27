r"""9단계(학습: 9a fit, 9b 센서 사전학습, 9c refit_context, 9d 이득 학습·반복 연계 학습) 비교 하네스.

내 학습 코드를 원본 학습 코드(study.py, runner.py, joint_core.py)를 내 데이터셋에 돌린 결과와 비교한다.
원본은 checks\stage9_reference.py가 py -3.13 -B로 따로 돌리고, 결과(reference.pt)를 캐시 폴더에 둔다.
원본 파일은 읽기만 한다. 시작과 끝에 original_core SHA-256과 새 __pycache__가 없는지 확인한다.
수식과 규약: my_filter\9단계_학습_수식.md (하네스 사용법은 12절)

    9 기준      원본 결과의 사실: 2·4·5·6·7번 사전학습 센서가 같은지, study.train과 runner.train의 순서가 같은지,
                972 round·18묶음·검증 round
    9a 데이터   open_training_data, make_batch 네 경우(off 60, 123, 5, 0)를 study.batch와 비교. TEST 창을 거부하는지,
                (WARN) manifest SHA가 틀린 창을 거부하는지
    9a fit      fit_norm: gmean, gstd, mmean, mstd, affine_C, affine_d, fieldscale, alpha, cap
    9 초기값    (WARN) torch.manual_seed(11) 뒤 build_sensor(norm), build_gain(norm, context)가 원본과 비트 단위로 같은지.
                9d 루프가 처음부터 원본을 재현하려면 필요하다. 9d round는 원본 상태를 불러오므로 상관없다
    9b 손실     sensor_losses: lg, lm과 센서 파라미터 기울기 (처음 센서, 흔든 센서). 틀리면 흔한 실수 이름
    9b 척도     loss_scales: s0, s1, s2 (사전학습 전)
    9b 사전학습 pretrain_sensor: 배치 128로 P회 (창·offset·목적·기울기 노름·파라미터), 배치 4로 100회 (선택 규칙)
    9c refit    refit_context: gmean·gscale·mmean·mscale, 이어서 loss_scales: s1, s2 (사전학습 뒤)
    9d round    train_round: 10단계 3–7번을 원본과 같은 시작 상태·같은 묶음으로 R round. 기록(목적, 손실, 기울기 노름,
                clip), round마다 파라미터, 넘기는 자세 q. 기울기가 그 단계의 파라미터에만 가는지, 고정 센서와 쉬는 가지가
                그대로인지, 같은 입력으로 두 번 돌려 같은지
    9d 검증     validate: R round 뒤 모델로 VAL 선택 16창의 RMS
    9d 일정     (선택) training_schedule: 972 round 전체의 창 묶음·offset·상태 초기화·검증 round
    9d 루프     (권장) train(..., rounds=R): fit부터 사전학습·refit·R round까지 처음부터 돌려 원본과 비교

내 함수 (표준 이름. 다르면 --name 표준이름=내이름). torch float64, 배치 차원 B가 맨 앞:
    open_training_data(path, profile) -> ds                                                   필수
    make_batch(ds, ids, off_s, length_s) -> (inputs, labels)                                   필수
        inputs: g (B, a+10L, 3) raw gyro (앞 a = 10·off − max(0, 10·off − 510)표본은 history), m (B,L,3), BI (B,L,3),
                qinit (B,4) (off ≥ 60이면 raw60 q60, 아니면 [1,0,0,0]), active_start = a
        labels: q (B,L+1,4) 참값 off..off+L초, mag (B,L,3) 참값 m_B
    fit_norm(ds) -> dict                                                                       필수
    sensor_losses(sensor, inputs, labels) -> (lg, lm)  자동미분 가능한 스칼라                    필수
    loss_scales(sensor, ds) -> (s0, s1, s2)                                                    필수
    pretrain_sensor(sensor, ds, scales, updates=300, lr=1e-4, batch=128) -> dict               필수
        dict(selected_step, records=[dict(step, objective, gradient_norm, window_ids, offset_s)],
             validation=[dict(step, value)]). 끝나면 sensor는 고른 체크포인트 값
    refit_context(gain, sensor, ds) -> 아무것                                                  필수
    make_optimizers(gain, sensor) -> (opt_gain, opt_sensor 또는 None)                          권장
    train_round(gain, sensor, optimizers, inputs, labels, state, round_index,
                joint=bool, warmup=int, scales=(s0,s1,s2)) -> (다음 state, [단계 기록 dict])    필수
        sensor None이면 raw 입력(3번). state None이면 inputs['qinit']에서 시작. 단계 기록:
        dict(phase='gain'|'sensor', objective, gradient_norm, clip[, losses=(att, lg, lm)])
    validate(gain, sensor, ds, ids) -> (평균 RMS°, 창별 RMS°)                                  권장
    training_schedule(train_ids, batch=128, passes=1, window_s=600) -> [dict(round, epoch, window_ids, offset_s, reset)]   선택
    train(ds, out_dir, sensor_nn=, features=, joint=, rounds=R, pretrain_updates=P, warmup=W) -> dict(rounds=[dict(round,
          window_ids, offset_s, phases)], gain, sensor)                                         권장
    build_sensor(norm), build_gain(norm, context) (6·8단계 것)

실행 (my_filter 폴더에서):
    .venv\Scripts\python.exe -B checks\check_stage9_training.py
    .venv\Scripts\python.exe -B checks\check_stage9_training.py --threads 6 --skip loop
종료 코드: FAIL이 하나라도 있으면 1, 아니면 0.
"""
import argparse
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
DATA600 = ME / 'data' / 'sensor_600s'
REF_SCRIPT = HERE / 'stage9_reference.py'
SHORT = {'ST_COMPOSED_LSM6DSV320X_LIS2MDL': 'ST', 'BNO086_RAW_REFERENCE': 'BNO', 'MTI2_COMMON_SPEC': 'MTi'}

CONFIGS = {
    3: dict(sensor_nn=False, features=False, joint=False, name='raw_split'),
    4: dict(sensor_nn=True, features=False, joint=False, name='frozen_sensor_split'),
    5: dict(sensor_nn=True, features=True, joint=False, name='특징 + 센서 고정'),
    6: dict(sensor_nn=True, features=False, joint=True, name='연계, 특징 없음'),
    7: dict(sensor_nn=True, features=True, joint=True, name='proposed'),
}
CANDIDATES = {
    'open_training_data': ['open_training_data', 'open_dataset', 'TrainingData', 'load_training_data'],
    'make_batch': ['make_batch', 'training_batch'],
    'fit_norm': ['fit_norm', 'fit_normalization'],
    'sensor_losses': ['sensor_losses', 'sensor_aux_losses', 'aux_losses'],
    'loss_scales': ['loss_scales', 'objective_scales'],
    'pretrain_sensor': ['pretrain_sensor', 'pretrain_sensors'],
    'refit_context': ['refit_context', 'fit_context', 'context_refit'],
    'make_optimizers': ['make_optimizers', 'build_optimizers'],
    'train_round': ['train_round', 'training_round', 'joint_step', 'train_step'],
    'validate': ['validate', 'validate_windows'],
    'training_schedule': ['training_schedule', 'round_schedule'],
    'train': ['train', 'train_config', 'run_training'],
    'build_sensor': ['build_sensor', 'make_sensor'],
    'build_gain': ['build_gain', 'make_gain'],
}
REQUIRED = ['open_training_data', 'make_batch', 'fit_norm', 'sensor_losses', 'loss_scales', 'pretrain_sensor',
            'refit_context', 'train_round', 'build_sensor', 'build_gain']
NORM_KEYS = ['gmean', 'gstd', 'mmean', 'mstd', 'affine_C', 'affine_d', 'fieldscale', 'alpha', 'gyro_cap_rad_s']
CONTEXT_BUFFERS = ['split.gmean', 'split.gscale', 'split.mmean', 'split.mscale']
FILM_PREFIX = ('split.project_g.', 'split.project_m.', 'split.mod_g.', 'split.mod_m.')
BRANCH_PREFIX = {0: ('split.l1.', 'split.GRU1.', 'split.l2.'), 1: ('split.l3.', 'split.GRU2.', 'split.l4.')}


# ----------------------------------------------------------------------------- 불러오기와 패키지 보호
def load_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_user_file(path, srcs):
    """srcs 안의 파일은 패키지 모듈(srcs.training …)로, 밖의 파일은 그 파일 하나로 불러온다."""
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
    return load_path('stage9_user_' + path.stem, path)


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
                    if inspect.isclass(obj) and key not in ('open_training_data',):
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


def original_core():
    manifest = json.loads((PKG / 'SOURCE_ASSET_MANIFEST.json').read_text(encoding='utf-8'))
    return [e for e in manifest['files'] if e['group'] == 'original_core']


def original_core_changes():
    files = original_core()
    return len(files), [e['path'] for e in files if sha_file(PKG / e['path']) != e['sha256']]


def pycache_dirs():
    return {str(d) for d in PKG.rglob('__pycache__')}


def pkg_python():
    exe = shutil.which('py')
    return [exe, '-3.13', '-B'] if exe else [sys.executable, '-B']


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
    """입력 변경 감지(배열·텐서·dict, 모듈과 옵티마이저는 제외), 출력 dtype, 자동미분 모드 변화 기록."""

    def __init__(self, key, name, fn):
        self.key, self.name, self.fn = key, name, fn
        self.mutated = False
        self.dtypes = set()
        self.grad_mode_changed = False

    def accepts(self, param):
        try:
            ps = inspect.signature(self.fn).parameters
        except (TypeError, ValueError):
            return False
        return param in ps or any(p.kind == p.VAR_KEYWORD for p in ps.values())

    def __call__(self, *args, **kw):
        watch = [i for i, a in enumerate(args) if isinstance(a, (dict, np.ndarray, torch.Tensor))]
        base = {i: _copy(args[i]) for i in watch}
        grad0 = torch.is_grad_enabled()
        out = self.fn(*args, **kw)
        if torch.is_grad_enabled() != grad0:
            self.grad_mode_changed = True
            torch.set_grad_enabled(grad0)
        for i in watch:
            if not _same(base[i], args[i]):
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


# ----------------------------------------------------------------------------- 오차
def to_np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().astype(np.float64, copy=False)
    return np.asarray(x, dtype=np.float64)


def rel(u, o, scale=None):
    """최대 절대 차이 / 기준 최대 크기. 모양이 다르면 inf."""
    u, o = to_np(u), to_np(o)
    if u.shape != o.shape:
        return float('inf')
    d = np.abs(u - o)
    if not np.isfinite(d).all():
        return float('inf')
    s = float(np.abs(o).max()) if scale is None and o.size else (1.0 if scale is None else float(scale))
    return float(d.max()) / (s if s > 0 else 1.0) if d.size else 0.0


def qdiff(u, o):
    u, o = to_np(u), to_np(o)
    if u.shape != o.shape:
        return float('inf')
    return float(np.minimum(np.abs(u - o).max(-1), np.abs(u + o).max(-1)).max())


def state_rel(u, o, keys=None, skip=()):
    """state_dict 둘의 텐서별 상대 차이. -> (최대, 최대인 키, 키가 다름)."""
    keys = sorted(o) if keys is None else keys
    worst, wk = 0.0, ''
    if set(u) != set(o):
        return float('inf'), '키 다름: ' + ', '.join(sorted(set(u) ^ set(o)))[:120], True
    for k in keys:
        if k in skip or not torch.is_floating_point(o[k]):
            continue
        e = rel(u[k], o[k])
        if not e <= worst:
            worst, wk = e, k
    return worst, wk, False


def sd(module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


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
        self.say(f'{status:4s}  {group:10s} {label:56s} {e:>9s} {lim:>7s}  {note}')
        if detail and (self.verbose or status in ('FAIL', 'WARN')):
            for line in detail[:12 if not self.verbose else None]:
                self.say('                  ' + line)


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


# ----------------------------------------------------------------------------- 수식 문서의 식 (흔한 실수 이름 찾기용)
def qmul(a, b):
    aw, av, bw, bv = a[..., :1], a[..., 1:], b[..., :1], b[..., 1:]
    return torch.cat((aw * bw - (av * bv).sum(-1, keepdim=True), aw * bv + bw * av + torch.cross(av, bv, dim=-1)), -1)


def qinv(q):
    return torch.cat((q[..., :1], -q[..., 1:]), -1)


def qexp(v):
    a = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    return torch.cat((torch.cos(a * .5), .5 * torch.sinc(a / (2 * math.pi)) * v), -1)


def qlog(q):
    p = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True)
    p = torch.where(p[..., :1] < 0, -p, p)
    a = torch.linalg.vector_norm(p[..., 1:], dim=-1, keepdim=True)
    s = 2 * torch.atan2(a, p[..., :1]) / a.clamp_min(1e-15)
    s = torch.where(a < 1e-8, 2 + p[..., 1:].square().sum(-1, keepdim=True) / 3, s)
    return s * p[..., 1:]


AUX_VARIANTS = ['Huber δ 0.05', '×1e6 없음', '가중치 (0.5, 1) (1초·2초 바뀜)', '2초 항 없음', 'err = Log(pred⁻¹⊗truth) (곱 순서 반대)',
                'gyro 증분에 dt 0.005', 'Huber 대신 제곱', 'lv clamp 없음', '1e-4·lv² 없음', 'Mag 목표 = 참값 − raw (affine 빼지 않음)',
                'Mag 목표 = 참값 − 보정 Mag', 'NLL에서 exp(−lv) 대신 exp(lv)', '평균 대신 합']


def ref_aux(ft, mu, lv, inputs, labels, affine_C, affine_d, variant=''):
    """수식 문서 5.1·5.2절 그대로. ft = 센서 출력 (ĝ, hg, m̂, hm)."""
    a = inputs['active_start']
    active = ft[0][:, a:]
    B, L, _ = active.shape
    dt = .005 if variant == 'gyro 증분에 dt 0.005' else .1
    one = qexp(active * dt).reshape(B, L // 10, 10, 4)
    inc = one[:, :, 0]
    for j in range(1, 10):
        inc = qmul(inc, one[:, :, j])
    q = labels['q']
    lg = active.new_zeros(())
    weights = [(1, .5), (2, 1.)] if variant.startswith('가중치') else [(1, 1.), (2, .5)]
    for h, w in weights:
        if h == 2 and variant == '2초 항 없음':
            continue
        n = (L // 10 // h) * h
        pred = inc[:, :n:h]
        if h == 2:
            pred = qmul(pred, inc[:, 1:n:2])
        truth = qmul(qinv(q[:, :n:h]), q[:, h:n + 1:h])
        err = qlog(qmul(qinv(pred), truth)) if variant.startswith('err =') else qlog(qmul(truth, qinv(pred)))
        if variant == 'Huber 대신 제곱':
            term = err.square().mean()
        elif variant == '평균 대신 합':
            term = torch.nn.functional.huber_loss(err, torch.zeros_like(err), delta=.005, reduction='sum')
        else:
            term = torch.nn.functional.huber_loss(err, torch.zeros_like(err), delta=.05 if variant == 'Huber δ 0.05' else .005)
        lg = lg + w * term * (1. if variant == '×1e6 없음' else 1e6)
    if variant == 'lv clamp 없음':
        lv = lv[1]
    else:
        lv = lv[0]
    m = inputs['m']
    if variant.startswith('Mag 목표 = 참값 − raw'):
        target = labels['mag'] - m
    elif variant.startswith('Mag 목표 = 참값 − 보정'):
        target = labels['mag'] - ft[2]
    else:
        target = labels['mag'] - (m @ affine_C.T + affine_d)
    ex = torch.exp(lv) if variant.startswith('NLL에서') else torch.exp(-lv)
    terms = (target - mu).square() * ex + lv + (0. if variant == '1e-4·lv² 없음' else 1e-4) * lv.square()
    lm = terms.sum() if variant == '평균 대신 합' else terms.mean()
    return lg, lm


def sensor_heads(sensor, inputs):
    """센서 출력과 Mag 머리 두 개 (원본 joint_core.sensor). 내 6단계 모듈 이름을 쓴다."""
    ft = sensor(dict(g=inputs['g'], m=inputs['m']))
    x = (inputs['m'] - sensor.mmean) / sensor.mstd
    heads = []
    for axis in sensor.mag.axes:
        h = x
        for layer in axis.hidden:
            h = torch.relu(layer(h))
        heads.append(axis.output(h))
    heads = torch.stack(heads, -2)
    return ft, heads[..., 0], (heads[..., 1].clamp(-10, 3), heads[..., 1])


# ----------------------------------------------------------------------------- 기준(원본) 불러오기
def reference_key(args):
    h = hashlib.sha256()
    h.update(REF_SCRIPT.read_bytes())
    for e in original_core():
        h.update(e['sha256'].encode())
    data = Path(args.dataset)
    h.update(sha_file(data / 'manifest.json').encode())
    h.update(sha_file(data / 'split_lock.json').encode())
    h.update(json.dumps([args.profile, args.threads, args.rounds, args.warmup, args.pretrain_updates, args.select_updates,
                         args.select_batch, args.select_lr, args.batch, torch.__version__]).encode())
    return h.hexdigest()[:20]


def get_reference(rep, args):
    key = reference_key(args)
    root = Path(args.ref_dir) if args.ref_dir else Path(tempfile.gettempdir()) / 'bee1012_stage9_ref'
    folder = root / key
    path = folder / 'reference.pt'
    if not path.exists():
        if folder.exists():
            shutil.rmtree(folder, ignore_errors=True)
        cmd = pkg_python() + [str(REF_SCRIPT), '--data', str(args.dataset), '--profile', args.profile, '--threads', str(args.threads),
                              '--out', str(folder), '--rounds', str(args.rounds), '--warmup', str(args.warmup),
                              '--pretrain-updates', str(args.pretrain_updates), '--select-updates', str(args.select_updates),
                              '--select-batch', str(args.select_batch), '--select-lr', repr(args.select_lr), '--batch', str(args.batch)]
        rep.say(f'원본 기준값 만들기 (처음 한 번, 1스레드 약 4–5분): {" ".join(cmd[:3])} {REF_SCRIPT.name} …')
        t = time.time()
        res = subprocess.run(cmd, cwd=str(ME), capture_output=True, text=True, encoding='utf-8', errors='replace')
        if res.returncode != 0 or not path.exists():
            raise RuntimeError('기준값 만들기 실패:\n' + res.stdout[-2000:] + res.stderr[-3000:])
        rep.say(f'  {time.time() - t:.0f}초, {folder}')
    else:
        rep.say(f'원본 기준값 캐시: {folder}')
    return torch.load(path, map_location='cpu', weights_only=False), folder


# ----------------------------------------------------------------------------- 내 함수 부르기
def call(f, *args, **kw):
    kw = {k: v for k, v in kw.items() if f.accepts(k)}
    return f(*args, **kw)


def inputs_from(bt):
    inp = dict(g=bt['g'].clone(), m=bt['m'].clone(), BI=bt['BI'].clone(), qinit=bt['qinit'].clone(),
               active_start=int(bt['active_start']))
    inp['B_I'] = inp['BI']
    lab = dict(q=bt['q'].clone(), mag=bt['mag'].clone())
    if 'gyro' in bt:
        lab['gyro'] = bt['gyro'].clone()
    return inp, lab


def get(d, *names, default=None):
    for n in names:
        if isinstance(d, dict) and n in d:
            return d[n]
        if hasattr(d, n):
            return getattr(d, n)
    return default


def norm_record(rec):
    return dict(phase=get(rec, 'phase', 'name', default='gain'), objective=get(rec, 'objective', 'loss', 'obj'),
                gradient_norm=get(rec, 'gradient_norm', 'grad_norm', 'gn'), clip=get(rec, 'clip', 'clip_coef', 'coef'),
                losses=get(rec, 'losses', default=None), branch=get(rec, 'branch', default=None))


def user_sensor(U, norm, state=None):
    s = U['build_sensor'](copy.deepcopy(norm))
    if state is not None:
        s.load_state_dict(state, strict=True)
    return s.eval()


def user_gain(U, norm, context, state=None):
    f = U['build_gain']
    g = f(copy.deepcopy(norm), context=context) if f.accepts('context') else f(copy.deepcopy(norm), context)
    if state is not None:
        g.load_state_dict(state, strict=True)
    return g.eval()


def sensor_param_names(sensor):
    return [n for n, _ in sensor.named_parameters() if n.startswith('gyro.cnn.') or n.startswith('mag.')]


def default_optimizers(gain, sensor):
    go = torch.optim.Adam(gain.parameters(), lr=1e-3)
    so = None if sensor is None else torch.optim.Adam([p for n, p in sensor.named_parameters()
                                                       if n.startswith('gyro.cnn.') or n.startswith('mag.')], lr=1e-4)
    return go, so


def spy(opt, label, names, log):
    if opt is None:
        return
    orig = opt.step

    def step(*a, **k):
        have = set()
        for grp in opt.param_groups:
            for p in grp['params']:
                if p.grad is not None and bool(p.grad.abs().max() > 0):
                    have.add(names.get(id(p), '?'))
        log.append((label, have))
        return orig(*a, **k)
    opt.step = step


# ----------------------------------------------------------------------------- 묶음
def test_reference_facts(rep, ref, args):
    g = '9 기준'
    meta = ref['meta']
    rep.add(g, f"원본 기준값: {SHORT.get(meta['profile'], meta['profile'])}, 스레드 {meta['threads']}, R={meta['rounds']}, "
               f"W={meta['warmup']}, P={meta['pretrain_updates']}", status='INFO',
            note=f"torch {meta['torch']}, {meta['total_s']:.0f}초")
    cf = ref['configs']
    pre = {c: cf[c]['pretrained_sensor'] for c in cf if cf[c]['pretrained_sensor'] is not None}
    if len(pre) >= 2:
        first = next(iter(pre.values()))
        same = all(all(torch.equal(v[k], first[k]) for k in first) for v in pre.values())
        rep.add(g, f'원본 사전학습 센서가 {",".join(map(str, pre))}번에서 비트 단위로 같음', status='PASS' if same else 'FAIL',
                note='프로파일마다 하나를 같이 써도 원본과 같다' if same else '조합마다 다름: 공유하면 원본과 달라진다')
    sch = ref['schedule']
    rows = sch['study']['rows']
    same = [(r['window_ids'], r['offset_s'], r['reset']) for r in rows] == \
        [(r['window_ids'], r['offset_s'], r['reset']) for r in sch['runner']['rows']]
    rep.add(g, 'study.train과 runner.train의 round 순서가 같음', status='PASS' if same else 'FAIL')
    lanes = list(dict.fromkeys(tuple(r['window_ids']) for r in rows))
    resets = sum(r['reset'] for r in rows)
    rep.add(g, f"전체 {len(rows)} round, 묶음 {len(lanes)}개(마지막 {len(lanes[-1]) if lanes else 0}창), 상태 초기화 {resets}번, "
               f"검증 round {sch['study']['validation_after_rounds']}", status='INFO')
    for c in sorted(cf):
        phases = [len(r['records']) for r in cf[c]['rounds']]
        rep.add(g, f"{c}번 {CONFIGS[c]['name']}: round별 단계 수 {phases}, {len(phases)} round 뒤 VAL RMS {cf[c]['validation']['mean']:.4f}°",
                status='INFO', note=f"원본 {cf[c]['seconds']:.0f}초")


def test_data(rep, U, ref, args, ds_holder):
    g = '9a 데이터'
    t = time.time()
    ds = check_open(rep, U, args)
    ds_holder['ds'] = ds
    if ds is None:
        return
    rep.add(g, 'open_training_data', status='PASS', note=f'{time.time() - t:.1f}초')
    for i, bt in enumerate(ref['batches']):
        label = f"make_batch 창 {len(bt['ids'])}개, off {bt['off']} s, L {bt['length']} s"

        def one(bt=bt):
            inp, lab = U['make_batch'](ds, list(bt['ids']), bt['off'], bt['length'])
            detail, worst = [], 0.0
            for key, o, kind in [('g', bt['g'], 'rel'), ('m', bt['m'], 'rel'), ('BI', bt['BI'], 'rel'), ('qinit', bt['qinit'], 'q'),
                                 ('q', bt['q'], 'q'), ('mag', bt['mag'], 'rel')]:
                src = lab if key in ('q', 'mag') else inp
                u = get(src, key, 'B_I' if key == 'BI' else key)
                if u is None:
                    detail.append(f'{key}: 없음')
                    worst = float('inf')
                    continue
                e = qdiff(u, o) if kind == 'q' else rel(u, o)
                worst = max(worst, e)
                if e > args.tol:
                    detail.append(f'{key}: {e:.2e} (모양 {tuple(to_np(u).shape)}, 기준 {tuple(o.shape)})')
            a = get(inp, 'active_start')
            if a is None or int(a) != bt['active_start']:
                detail.append(f"active_start {a}, 기준 {bt['active_start']}")
                worst = float('inf')
            return worst, f"history {bt['active_start']}표본, qinit {'raw60' if bt['off'] >= 60 else '[1,0,0,0]'}", detail
        check(rep, g, label, args.tol, one)
    test_id = next(int(i) for i, r in ds_rows(args).items() if r['split'] == 'TEST')

    def refuse():
        try:
            U['make_batch'](ds, [test_id], 60, 10)
        except Exception as ex:
            return 0.0, f'TEST 창 {test_id}: {type(ex).__name__}'
        return float('inf'), f'TEST 창 {test_id}를 읽었다 (학습은 TEST를 읽으면 안 된다)'
    check(rep, g, 'TEST 창을 거부', 0, refuse)

    def tamper():
        work = Path(tempfile.mkdtemp(prefix='stage9_tamper_'))
        try:
            data = Path(args.dataset)
            tid = int(ref['batches'][0]['ids'][0])
            for name in ('split_lock.json', 'profiles.json'):
                shutil.copy2(data / name, work / name)
            shutil.copytree(data / 'windows' / f'{tid:04d}', work / 'windows' / f'{tid:04d}')

            def write(bad):
                man = json.loads((data / 'manifest.json').read_text(encoding='utf-8'))
                man['records'] = [r for r in man['records'] if r['id'] == tid]
                if bad:
                    man['records'][0]['profiles'][args.profile]['sha256'] = '0' * 64
                (work / 'manifest.json').write_text(json.dumps(man), encoding='ascii')
            write(False)
            try:
                U['make_batch'](call(U['open_training_data'], str(work), args.profile), [tid], 60, 10)
            except Exception as ex:
                return None if rep.add(g, 'manifest SHA가 틀린 창을 거부', status='SKIP',
                                       note=f'창 하나만 둔 사본을 읽지 못해 확인 못 함 ({type(ex).__name__})') is None else None
            write(True)
            try:
                U['make_batch'](call(U['open_training_data'], str(work), args.profile), [tid], 60, 10)
            except Exception as ex:
                return 0.0, f'{type(ex).__name__}'
            return float('inf'), 'manifest SHA가 틀린 창을 읽었다 (원본 study.Data는 거부)'
        finally:
            shutil.rmtree(work, ignore_errors=True)
    check(rep, g, 'manifest SHA가 틀린 창을 거부', 0, tamper, optional=True)


_ROWS = {}


def ds_rows(args):
    if not _ROWS:
        man = json.loads((Path(args.dataset) / 'manifest.json').read_text(encoding='utf-8'))
        _ROWS.update({r['id']: r for r in man['records']})
    return _ROWS


def check_open(rep, U, args):
    try:
        return call(U['open_training_data'], str(args.dataset), args.profile)
    except Exception as ex:
        rep.add('9a 데이터', 'open_training_data', None, None, f'예외 {type(ex).__name__}: {str(ex)[:170]}')
        return None


def fit_diagnosis(user, ref, args):
    """틀린 norm 값이 흔한 실수 중 어느 것과 같은지."""
    notes = []
    n_g, n_m = ref['norm']['samples']['gyro'], ref['norm']['samples']['mag']
    for key, n in (('gstd', n_g), ('mstd', n_m)):
        u, o = to_np(user[key]), to_np(ref['norm'][key])
        if rel(u, o * math.sqrt(n / (n - 1))) < 1e-9:
            notes.append(f'{key}: 표본 표준편차(ddof=1)와 같음. 원본은 모집단(÷N)')
    fields = []
    rows = ds_rows(args)
    for i in sorted(int(k) for k, r in rows.items() if r['split'] == 'TRAIN'):
        with np.load(Path(args.dataset) / rows[i]['field']) as z:
            fields.append(np.linalg.norm(z['B_I_uT'], axis=1))
    every = np.concatenate([f[::60] for f in fields])
    allf = np.concatenate(fields)
    fs = float(user['fieldscale'])
    cand = {'fieldscale = 평균 (중앙값 대신)': float(np.mean(every)), 'fieldscale = 1초마다 전부의 중앙값': float(np.median(allf))}
    for name, v in cand.items():
        if abs(fs - v) <= 1e-12 * abs(v):
            notes.append(name)
    o_fs = float(ref['norm']['fieldscale'])
    # alpha = 0.5 / ((rad(2)²·max|B|² + σ_m²) / fs²) → σ_m² 를 거꾸로 구해 변형과 비교
    a_ref = float(ref['norm']['alpha'])
    s2 = 0.5 * o_fs ** 2 / a_ref - math.radians(2) ** 2 * float(every.max()) ** 2
    for name, mx in (('alpha에 max 대신 중앙값', float(np.median(every))), ('alpha의 max를 1초마다 전부에서', float(allf.max()))):
        v = 0.5 / ((math.radians(2) ** 2 * mx ** 2 + s2) / o_fs ** 2)
        if abs(float(user['alpha']) - v) <= 1e-9 * abs(v):
            notes.append(name)
    return notes


def test_fit(rep, U, ref, args, ds):
    g = '9a fit'
    t = time.time()
    try:
        norm = U['fit_norm'](ds)
    except Exception as ex:
        rep.add(g, 'fit_norm', None, None, f'예외 {type(ex).__name__}: {str(ex)[:170]}')
        return None
    secs = time.time() - t
    bad = []
    for k in NORM_KEYS:
        if k not in norm:
            rep.add(g, k, None, None, '키 없음')
            bad.append(k)
            continue
        e = rel(norm[k], ref['norm'][k])
        rep.add(g, k, e, args.tol, f"{SHORT.get(args.profile, '')} {np.round(to_np(ref['norm'][k]).ravel()[:3], 6).tolist()}"
                + (f', {secs:.1f}초' if k == 'gmean' else ''))
        if not e <= args.tol:
            bad.append(k)
    if bad:
        notes = fit_diagnosis(norm, ref, args)
        if notes:
            rep.add(g, '흔한 실수와 같음', status='INFO', note='; '.join(notes))
    return norm


def test_init(rep, U, ref, args):
    g = '9 초기값'
    norm = ref['norm']

    def sensor():
        torch.manual_seed(11)
        s = U['build_sensor'](copy.deepcopy(norm))
        u, o = sd(s), ref['init']['sensor']
        if set(u) != set(o):
            return float('inf'), '키 다름: ' + ', '.join(sorted(set(u) ^ set(o)))[:150]
        diff = [k for k in o if not torch.equal(u[k].to(o[k].dtype), o[k]) or u[k].dtype != o[k].dtype]
        worst = max([rel(u[k], o[k]) for k in diff] + [0.0])
        return (0.0 if not diff else max(worst, 1e-300)), (f'다른 키 {len(diff)}/{len(o)}: ' + ', '.join(diff[:4]) if diff else '비트 단위로 같음')
    check(rep, g, 'torch.manual_seed(11) 뒤 build_sensor(norm) = 원본 make_sensor', 0, sensor, optional=True)
    for ctx, key in ((False, 'gain_plain'), (True, 'gain_context')):
        def gain(ctx=ctx, key=key):
            torch.manual_seed(11)
            m = user_gain(U, norm, ctx)
            u, o = sd(m), ref['init'][key]
            if set(u) != set(o):
                return float('inf'), '키 다름: ' + ', '.join(sorted(set(u) ^ set(o)))[:150]
            diff = [k for k in o if not torch.equal(u[k].to(o[k].dtype), o[k]) or u[k].dtype != o[k].dtype]
            return (0.0 if not diff else max([rel(u[k], o[k]) for k in diff] + [1e-300])), (
                f'다른 키 {len(diff)}/{len(o)}: ' + ', '.join(diff[:4]) if diff else '비트 단위로 같음')
        check(rep, g, f'build_gain(norm, context={ctx}) = 원본 Gain(norm, 11, {ctx}, alpha)', 0, gain, optional=True)


def test_losses(rep, U, ref, args):
    g = '9b 손실'
    norm = ref['norm']
    bt = ref['batches'][0]
    names = {'initial': '처음 센서', 'perturbed': '흔든 센서', 'large': '큰 회전 오차 (Huber 1차 구간)',
             'clamped': 'log-variance가 [−10, 3] 밖'}
    for name, a in ref['aux'].items():
        def one(a=a, name=name):
            s = user_sensor(U, norm, a['state'])
            params = [p for _, p in s.named_parameters()]
            for p in params:
                p.requires_grad_(True)
            inp, lab = inputs_from(bt)
            if a.get('labels_q') is not None:
                lab['q'] = a['labels_q'].clone()
            lg, lm = U['sensor_losses'](s, inp, lab)
            e = max(rel(lg, a['lg']), rel(lm, a['lm']))
            grads = torch.autograd.grad(lg + lm * 0.37, params, allow_unused=True)
            eg, gk = 0.0, ''
            for (n, p), gr in zip(s.named_parameters(), grads):
                o = a['grad'][n]
                u = torch.zeros_like(p) if gr is None else gr
                eg_n = rel(u, o) if float(o.abs().max()) > 0 else float(u.abs().max())
                if not eg_n <= eg:
                    eg, gk = eg_n, n
            detail = []
            if e > args.tol:
                ft, mu, lvs = sensor_heads(s, inp)
                for v in AUX_VARIANTS:
                    vg, vm = ref_aux(ft, mu, lvs, inp, lab, s.affine_C, s.affine_d, v)
                    if rel(lg, vg) <= 1e-9 and rel(lm, vm) <= 1e-9:
                        detail.append('이 실수와 같음: ' + v)
                    elif rel(lg, vg) <= 1e-9 and rel(lg, a['lg']) > 1e-9:
                        detail.append('lg가 이 실수와 같음: ' + v)
                    elif rel(lm, vm) <= 1e-9 and rel(lm, a['lm']) > 1e-9:
                        detail.append('lm이 이 실수와 같음: ' + v)
            lg_v, lm_v = float(lg.detach()), float(lm.detach())
            note = f"lg {lg_v:.6g} (기준 {a['lg']:.6g}), lm {lm_v:.6g} (기준 {a['lm']:.6g}), 기울기 {eg:.1e}" + (f' ({gk})' if eg > args.tol else '')
            return max(e, eg), note, detail
        check(rep, g, f'sensor_losses + 기울기, {names.get(name, name)}', args.tol, one)


def test_scales(rep, U, ref, args, ds):
    g = '9b 척도'

    def one():
        s = user_sensor(U, ref['norm'], ref['init']['sensor'])
        sc = [float(x) for x in U['loss_scales'](s, ds)]
        o = ref['scales_initial']
        return max(rel(sc[i], o[i]) for i in range(3)), f's0 {sc[0]:.4e}, s1 {sc[1]:.6g} (기준 {o[1]:.6g}), s2 {sc[2]:.6g} (기준 {o[2]:.6g})'
    check(rep, g, 'loss_scales(처음 센서): s0 = rad(1)², s1, s2', args.tol, one)


def compare_pretrain(res, rows_ref, sel_ref, P, sensor_state, tol):
    """pretrain_sensor 결과 dict와 원본 pretrain.jsonl을 비교."""
    recs = list(get(res, 'records', default=[]) or [])
    vals = list(get(res, 'validation', default=[]) or [])
    upd = [r for r in rows_ref if 'objective' in r]
    vref = [r for r in rows_ref if 'validation' in r]
    detail, worst = [], 0.0
    if len(recs) != len(upd):
        detail.append(f'기록 {len(recs)}개, 기준 {len(upd)}개')
        worst = float('inf')
    first_bad = None
    for u, o in zip(recs, upd):
        e = max(rel(get(u, 'objective'), o['objective']), rel(get(u, 'gradient_norm', 'grad_norm'), o['gradient_norm']))
        ids_ok = [int(x) for x in get(u, 'window_ids', 'ids', default=[])] == [int(x) for x in o['window_ids']]
        off_ok = int(get(u, 'offset_s', 'offset', 'off', default=-1)) == int(o['offset_s'])
        if not ids_ok or not off_ok:
            e = float('inf')
        worst = max(worst, e)
        if e > tol and first_bad is None:
            first_bad = o['step']
            detail.append(f"처음 어긋나는 갱신 {o['step']}: 목적 {get(u, 'objective')} (기준 {o['objective']}), "
                          f"기울기 노름 {get(u, 'gradient_norm', 'grad_norm')} (기준 {o['gradient_norm']}), "
                          f"창 {'같음' if ids_ok else '다름'}, offset {get(u, 'offset_s', 'offset', 'off')} (기준 {o['offset_s']})")
    vd = {int(get(v, 'step')): float(get(v, 'value', 'validation')) for v in vals}
    for o in vref:
        u = vd.get(int(o['step']))
        e = float('inf') if u is None else rel(u, o['validation'])
        worst = max(worst, e)
        if e > tol:
            detail.append(f"검증 step {o['step']}: {u} (기준 {o['validation']})")
    sel = get(res, 'selected_step')
    if sel is None or int(sel) != int(sel_ref):
        worst = float('inf')
        detail.append(f'고른 step {sel}, 기준 {sel_ref}')
    return worst, first_bad, detail


def test_pretrain(rep, U, ref, args, ds):
    g = '9b 사전학습'
    norm = ref['norm']
    c7 = ref['configs'].get(7) or ref['configs'].get(4)

    def main_run():
        s = user_sensor(U, norm, ref['init']['sensor'])
        t = time.time()
        res = call(U['pretrain_sensor'], s, ds, list(ref['scales_initial']), updates=args.pretrain_updates, lr=1e-4, batch=args.batch)
        secs = time.time() - t
        worst, first_bad, detail = compare_pretrain(res, c7['pretrain_rows'], args.pretrain_updates, args.pretrain_updates, None, args.tol)
        ep, k, _ = state_rel(sd(s), c7['pretrained_sensor'])
        if ep > args.tol:
            detail.append(f'끝난 뒤 센서 파라미터 최대 차이 {ep:.2e} ({k})')
        return max(worst, ep), f'배치 {args.batch}, {args.pretrain_updates}회, {secs:.1f}초, 파라미터 {ep:.1e}', detail
    check(rep, g, f'배치 {args.batch} × {args.pretrain_updates}회: 창·offset·목적·기울기 노름·검증·파라미터', args.tol, main_run)

    def select_run():
        s = user_sensor(U, norm, ref['init']['sensor'])
        t = time.time()
        res = call(U['pretrain_sensor'], s, ds, list(ref['scales_initial']), updates=args.select_updates, lr=args.select_lr,
                   batch=args.select_batch)
        secs = time.time() - t
        sel = ref['select']
        worst, first_bad, detail = compare_pretrain(res, sel['rows'], sel['selected_step'], args.select_updates, None, args.tol)
        ep, k, _ = state_rel(sd(s), sel['sensor'])
        if ep > args.tol:
            detail.append(f'끝난 뒤 센서가 고른 체크포인트와 다름 {ep:.2e} ({k})')
        vals = [(r['step'], round(r['validation'], 6)) for r in sel['rows'] if 'validation' in r]
        return max(worst, ep), f"고른 step {sel['selected_step']}, 검증 {vals}, {secs:.1f}초", detail
    check(rep, g, f'배치 {args.select_batch}, lr {args.select_lr:g} × {args.select_updates}회: 50회마다 검증, 가장 좋은 것 고르기',
          args.tol, select_run)


def test_refit(rep, U, ref, args, ds):
    g = '9c refit'
    c7 = ref['configs'].get(7)
    if c7 is None or c7['joint_initial'] is None:
        rep.add(g, 'refit_context', status='SKIP', note='기준에 7번이 없음')
        return
    ji = c7['joint_initial']
    norm = ref['norm']

    def one():
        s = user_sensor(U, norm, c7['pretrained_sensor'])
        gn = user_gain(U, norm, True)
        U['refit_context'](gn, s, ds)
        u = sd(gn)
        worst, detail = 0.0, []
        for k in CONTEXT_BUFFERS:
            e = rel(u[k], ji['gain_buffers'][k])
            worst = max(worst, e)
            if e > args.tol:
                detail.append(f'{k}: {e:.2e}')
        floors = ji['context_floor']
        at_floor = [int((ji['gain_buffers']['split.gscale'] == floors[0]).sum()), int((ji['gain_buffers']['split.mscale'] == floors[1]).sum())]
        return worst, f"표본 {ji['context_samples']}, 바닥값 {np.round(floors, 5).tolist()} (바닥에 붙은 채널 gyro {at_floor[0]}/240, Mag {at_floor[1]}/192)", detail
    check(rep, g, 'refit_context: gmean, gscale, mmean, mscale (사전학습 센서)', args.tol, one)

    def scales():
        s = user_sensor(U, norm, c7['pretrained_sensor'])
        sc = [float(x) for x in U['loss_scales'](s, ds)]
        o = ji['scales']
        return max(rel(sc[i], o[i]) for i in range(3)), f's1 {sc[1]:.6g} (기준 {o[1]:.6g}), s2 {sc[2]:.6g} (기준 {o[2]:.6g})'
    check(rep, g, 'loss_scales(사전학습 센서): s1, s2를 다시 잼', args.tol, scales)

    def plain():
        s = user_sensor(U, norm, c7['pretrained_sensor'])
        gn = user_gain(U, norm, False)
        U['refit_context'](gn, s, ds)
        return 0.0, '특징 없는 이득망(6번)에서도 예외 없음'
    check(rep, g, 'refit_context(context=False 이득망)', 0, plain)


def run_rounds(U, ref, cfg, args, start=None, rounds=None):
    """원본과 같은 시작 상태·같은 묶음으로 train_round를 R번. -> 기록."""
    norm = ref['norm']
    C = CONFIGS[cfg]
    rc = ref['configs'][cfg]
    st = rc['start'] if start is None else start
    gain = user_gain(U, norm, C['features'], st['gain'])
    sensor = user_sensor(U, norm, st['sensor']) if C['sensor_nn'] else None
    opts = call(U['make_optimizers'], gain, sensor) if U['make_optimizers'] is not None else default_optimizers(gain, sensor)
    names = {id(p): 'gain:' + n for n, p in gain.named_parameters()}
    if sensor is not None:
        names.update({id(p): 'sensor:' + n for n, p in sensor.named_parameters()})
    log = []
    spy(opts[0], 'gain', names, log)
    spy(opts[1] if len(opts) > 1 else None, 'sensor', names, log)
    scales = st['scales'] if st['scales'] is not None else [math.radians(1) ** 2, 1.0, 1.0]
    state = None
    out = []
    for r in range(args.rounds if rounds is None else rounds):
        inp, lab = inputs_from(ref['round_batches'][r])
        before = dict(gain=sd(gain), sensor=sd(sensor) if sensor is not None else None)
        n0 = len(log)
        t = time.time()
        state, recs = call(U['train_round'], gain, sensor, opts, inp, lab, state, r, joint=C['joint'],
                           warmup=args.warmup if C['joint'] else 10 ** 9, scales=list(scales))
        out.append(dict(secs=time.time() - t, records=[norm_record(x) for x in (recs if isinstance(recs, (list, tuple)) else [recs])],
                        before=before, gain=sd(gain), sensor=sd(sensor) if sensor is not None else None,
                        q=get(state, 'q', default=None) if not isinstance(state, (tuple, list)) else state[0],
                        steps=log[n0:]))
    return out, gain, sensor


def allowed_active(cfg, branch, phase, gain_names, sensor_names):
    """그 단계에서 기울기를 받아도 되는 파라미터 이름."""
    if phase == 'sensor':
        return {'sensor:' + n for n in sensor_names}
    allowed = {'gain:' + n for n in gain_names if n.startswith(BRANCH_PREFIX[branch])}
    if CONFIGS[cfg]['features']:
        allowed |= {'gain:' + n for n in gain_names if n.startswith(FILM_PREFIX)}
    return allowed


def ref_changed(rc, r, gain_names, sensor_names):
    """원본에서 round r에 값이 바뀐 파라미터. 처음 몇 round는 출력층(l2.2, l4.2, mod_*)이 0이라
    그 위쪽 기울기가 정확히 0이고 값도 그대로다. 반드시 기울기를 받아야 하는 것은 이 집합이다."""
    prev = rc['start'] if r == 0 else rc['rounds'][r - 1]
    cur = rc['rounds'][r]
    out = {'gain:' + n for n in gain_names if not torch.equal(prev['gain'][n], cur['gain'][n])}
    if cur['sensor'] is not None:
        out |= {'sensor:' + n for n in sensor_names if not torch.equal(prev['sensor'][n], cur['sensor'][n])}
    return out


def test_rounds(rep, U, ref, args, configs):
    g = '9d round'
    for cfg in configs:
        if cfg not in ref['configs']:
            continue
        C = CONFIGS[cfg]
        rc = ref['configs'][cfg]
        tag = f"{cfg}번 {C['name']}"
        try:
            got, gain, sensor = run_rounds(U, ref, cfg, args)
        except Exception as ex:
            rep.add(g, f'{tag}: train_round', None, None, f'예외 {type(ex).__name__}: {str(ex)[:170]}')
            continue
        secs = [x['secs'] for x in got]
        # 기록
        worst, detail = 0.0, []
        for r, (u, o) in enumerate(zip(got, rc['rounds'])):
            ou = [norm_record(x) for x in o['records']]
            if [x['phase'] for x in u['records']] != [x['phase'] for x in ou]:
                worst = float('inf')
                detail.append(f"round {r}: 단계 {[x['phase'] for x in u['records']]}, 기준 {[x['phase'] for x in ou]}")
                continue
            for x, y in zip(u['records'], ou):
                es = [rel(x['objective'], y['objective']), rel(x['gradient_norm'], y['gradient_norm']), rel(x['clip'], y['clip'])]
                if x['losses'] is not None and y['losses'] is not None:
                    es.append(rel(x['losses'], y['losses']))
                e = max(es)
                worst = max(worst, e)
                if e > args.tol and len(detail) < 6:
                    detail.append(f"round {r} {x['phase']}: 목적 {x['objective']} (기준 {y['objective']}), 기울기 노름 {x['gradient_norm']} "
                                  f"(기준 {y['gradient_norm']}), clip {x['clip']} (기준 {y['clip']})")
        first = rc['rounds'][0]['records'][0]
        rep.add(g, f'{tag}: 단계 기록 (목적, 손실, 기울기 노름, clip)', worst, args.tol,
                f"round 0 목적 {first['objective']:.6g}, round당 {np.median(secs):.2f}초", detail=detail)
        # 파라미터
        worst, detail, first_bad = 0.0, [], None
        for r, (u, o) in enumerate(zip(got, rc['rounds'])):
            e, k, _ = state_rel(u['gain'], o['gain'], skip=() if C['features'] else CONTEXT_BUFFERS)
            if u['sensor'] is not None:
                es, ks, _ = state_rel(u['sensor'], o['sensor'])
                if es > e:
                    e, k = es, 'sensor ' + ks
            worst = max(worst, e)
            if e > args.tol and first_bad is None:
                first_bad = r
                detail.append(f'처음 어긋나는 round {r}: {e:.2e} ({k})')
        rep.add(g, f'{tag}: round마다 이득·센서 파라미터', worst, args.tol, '' if first_bad is None else f'round {first_bad}부터', detail=detail)
        params_ok = first_bad is None
        # 넘기는 자세
        qs = [qdiff(u['q'], o['q']) for u, o in zip(got, rc['rounds'])]
        worst = max(qs)
        hint = ''
        if worst > args.tol:
            hint = f'round {next(i for i, e in enumerate(qs) if e > args.tol)}부터'
            if params_ok:
                hint += '. 파라미터는 같다: 갱신 뒤 파라미터로 묶음을 다시 돌려 상태를 만드는지 (원본은 no_grad 전진을 한 번 더)'
        rep.add(g, f'{tag}: 다음 round로 넘기는 자세 q', worst, args.tol, hint)
        # 기울기가 가는 곳
        gain_names = [n for n, _ in gain.named_parameters()]
        sens_names = sensor_param_names(sensor) if sensor is not None else []
        bad = []
        for r, u in enumerate(got):
            phases = [x['phase'] for x in u['records']]
            steps = u['steps']
            if len(steps) != len(phases):
                bad.append(f'round {r}: optimizer.step {len(steps)}번, 단계 {len(phases)}개')
                continue
            changed = ref_changed(rc, r, gain_names, sens_names)
            for (label, have), ph in zip(steps, phases):
                allowed = allowed_active(cfg, r % 2, ph, gain_names, sens_names)
                must = changed & allowed
                if label != ('sensor' if ph == 'sensor' else 'gain'):
                    bad.append(f'round {r} {ph}: {label} 옵티마이저가 step')
                extra, miss = sorted(have - allowed), sorted(must - have)
                if extra or miss:
                    bad.append(f"round {r} {ph}: 더 감 {extra[:3]}{'…' if len(extra) > 3 else ''} 빠짐 {miss[:3]}{'…' if len(miss) > 3 else ''}")
        rep.add(g, f'{tag}: 기울기가 그 단계의 파라미터에만 감', status='PASS' if not bad else 'FAIL',
                note='이득 단계 = branch(round%2)' + (' + FiLM' if C['features'] else '') + (', 센서 단계 = gyro.cnn.·mag.' if C['joint'] else ''),
                detail=bad)
        # 그대로여야 하는 것
        bad = []
        for r, u in enumerate(got):
            other = BRANCH_PREFIX[1 - r % 2]
            gain_only = [x['phase'] for x in u['records']] == ['gain']
            if gain_only:
                moved = [k for k in u['gain'] if k.startswith(other) and not torch.equal(u['gain'][k], u['before']['gain'][k])]
                if moved:
                    bad.append(f'round {r}: 쉬는 가지가 바뀜 {moved[:2]} (zero_grad(set_to_none=False)이면 Adam이 움직인다)')
            if u['sensor'] is not None and not C['joint']:
                moved = [k for k in u['sensor'] if not torch.equal(u['sensor'][k], u['before']['sensor'][k])]
                if moved:
                    bad.append(f'round {r}: 고정 센서가 바뀜 {moved[:2]}')
            if not C['features']:
                for k in CONTEXT_BUFFERS:
                    if not torch.equal(u['gain'][k], u['before']['gain'][k]):
                        bad.append(f'round {r}: {k}가 학습 중 바뀜')
        rep.add(g, f'{tag}: 쉬는 가지' + (', 고정 센서' if C['sensor_nn'] and not C['joint'] else '') + '가 비트 단위로 그대로',
                status='PASS' if not bad else 'FAIL', detail=bad)
    # 결정성
    cfg = 7 if 7 in configs and 7 in ref['configs'] else (configs[0] if configs else None)
    if cfg is not None and cfg in ref['configs']:
        def again():
            a, _, _ = run_rounds(U, ref, cfg, args, rounds=min(2, args.rounds))
            b, _, _ = run_rounds(U, ref, cfg, args, rounds=min(2, args.rounds))
            same = all(torch.equal(x['gain'][k], y['gain'][k]) for x, y in zip(a, b) for k in x['gain'])
            if a[0]['sensor'] is not None:
                same = same and all(torch.equal(x['sensor'][k], y['sensor'][k]) for x, y in zip(a, b) for k in x['sensor'])
            return (0.0 if same else float('inf')), '두 번 돌려 파라미터가 비트 단위로 같음' if same else '두 번 돌린 결과가 다름'
        check(rep, g, f'{cfg}번 같은 입력 두 번 = 비트 단위로 같음 (결정성)', 0, again)


def test_validate(rep, U, ref, args, ds, configs):
    g = '9d 검증'
    if U['validate'] is None:
        rep.add(g, 'validate', status='SKIP', note='함수 없음 (권장)')
        return
    norm = ref['norm']
    for cfg in configs:
        if cfg not in ref['configs']:
            continue
        C = CONFIGS[cfg]
        rc = ref['configs'][cfg]

        def one(C=C, rc=rc):
            last = rc['rounds'][-1]
            gain = user_gain(U, norm, C['features'], last['gain'])
            sensor = user_sensor(U, norm, last['sensor']) if C['sensor_nn'] else None
            t = time.time()
            mean, values = U['validate'](gain, sensor, ds, list(ref['val_ids']))
            e = max(rel(mean, rc['validation']['mean']), rel(values, rc['validation']['values']))
            return e, f"평균 {float(mean):.6f}° (기준 {rc['validation']['mean']:.6f}°), 창 {len(values)}개, {time.time() - t:.1f}초"
        check(rep, g, f"{cfg}번 {C['name']}: R round 뒤 VAL 16창 RMS (raw60 포함 600초)", args.tol, one)


def schedule_row(u):
    """dict(window_ids, offset_s, reset) 또는 (lane, off) 튜플."""
    if isinstance(u, (tuple, list)) and len(u) == 2 and not isinstance(u[0], (int, np.integer)):
        off = int(u[1])
        return dict(window_ids=[int(x) for x in u[0]], offset_s=off, reset=off == 60, from_tuple=True)
    off = int(get(u, 'offset_s', 'offset', 'off'))
    return dict(window_ids=[int(x) for x in get(u, 'window_ids', 'ids')], offset_s=off, reset=bool(get(u, 'reset', default=off == 60)))


def test_schedule(rep, U, ref, args):
    g = '9d 일정'
    if U['training_schedule'] is None:
        rep.add(g, 'training_schedule', status='SKIP', note='함수 없음 (선택)')
        return
    rows = ref['schedule']['study']['rows']

    def one():
        got = call(U['training_schedule'], list(ref['train_ids']), batch=args.batch, passes=1, window_s=ref['meta']['window_s'])
        got = [schedule_row(u) for u in got]
        if len(got) != len(rows):
            return float('inf'), f'{len(got)} round, 기준 {len(rows)}'
        bad = []
        for i, (u, o) in enumerate(zip(got, rows)):
            if u['window_ids'] != o['window_ids'] or u['offset_s'] != o['offset_s'] or u['reset'] != o['reset']:
                bad.append(f"round {i}: 창 {'같음' if u['window_ids'] == o['window_ids'] else '다름'}, "
                           f"offset {u['offset_s']} (기준 {o['offset_s']}), reset {u['reset']} (기준 {o['reset']})")
                if len(bad) > 4:
                    break
        tuples = '. (lane, off) 튜플은 off = 60이면 상태 초기화로 본다' if got and got[0].get('from_tuple') else ''
        return (0.0 if not bad else float('inf')), f'{len(rows)} round 전부' + tuples, bad
    check(rep, g, 'training_schedule: 창 묶음·offset·상태 초기화 (972 round)', 0, one)


def test_loop(rep, U, ref, args, ds, configs):
    g = '9d 루프'
    if U['train'] is None:
        rep.add(g, 'train', status='SKIP', note='함수 없음 (권장)')
        return
    rows = ref['schedule']['study']['rows']
    init_bad = any(r['group'] == '9 초기값' and 'build_sensor' in r['label'] and r['status'] != 'PASS' for r in rep.rows)
    for cfg in configs:
        if cfg not in ref['configs']:
            continue
        C = CONFIGS[cfg]
        rc = ref['configs'][cfg]

        def one(cfg=cfg, C=C, rc=rc):
            work = Path(tempfile.mkdtemp(prefix=f'stage9_loop{cfg}_'))
            try:
                t = time.time()
                res = call(U['train'], ds, str(work), sensor_nn=C['sensor_nn'], features=C['features'], joint=C['joint'],
                           rounds=args.rounds, pretrain_updates=args.pretrain_updates, warmup=args.warmup if C['joint'] else 10 ** 9,
                           validation_every=200, validate_every=200, batch=args.batch, threads=args.threads)
                secs = time.time() - t
                got = get(res, 'rounds', default=[])
                source = 'rounds'
                if not isinstance(got, (list, tuple)):
                    # round 기록을 돌려주지 않으면 출력 폴더의 training.jsonl을 읽는다
                    path = work / 'training.jsonl'
                    got = [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()] if path.exists() else []
                    source = 'training.jsonl'
            finally:
                shutil.rmtree(work, ignore_errors=True)
            detail, worst = [], 0.0
            if len(got) < args.rounds:
                return float('inf'), f'round 기록 {len(got)}개 ({source})', None
            for r in range(args.rounds):
                u, o, s = got[r], rc['rounds'][r], rows[r]
                if [int(x) for x in get(u, 'window_ids', 'ids')] != s['window_ids'] or int(get(u, 'offset_s', 'offset', 'off')) != s['offset_s']:
                    worst = float('inf')
                    detail.append(f'round {r}: 창·offset이 원본 순서와 다름')
                ph = [norm_record(x) for x in get(u, 'phases', 'records', default=[])]
                oh = [norm_record(x) for x in o['records']]
                if [x['phase'] for x in ph] != [x['phase'] for x in oh]:
                    worst = float('inf')
                    detail.append(f"round {r}: 단계 {[x['phase'] for x in ph]}, 기준 {[x['phase'] for x in oh]}")
                    continue
                for x, y in zip(ph, oh):
                    e = max(rel(x['objective'], y['objective']), rel(x['gradient_norm'], y['gradient_norm']))
                    worst = max(worst, e)
                    if e > args.tol and len(detail) < 5:
                        detail.append(f"round {r} {x['phase']}: 목적 {x['objective']} (기준 {y['objective']})")
            gain, sensor = get(res, 'gain'), get(res, 'sensor')
            if gain is not None:
                e, k, _ = state_rel(sd(gain), rc['rounds'][args.rounds - 1]['gain'], skip=() if C['features'] else CONTEXT_BUFFERS)
                worst = max(worst, e)
                if e > args.tol:
                    detail.append(f'끝 이득 파라미터 {e:.2e} ({k})')
            if sensor is not None and C['sensor_nn']:
                e, k, _ = state_rel(sd(sensor), rc['rounds'][args.rounds - 1]['sensor'])
                worst = max(worst, e)
                if e > args.tol:
                    detail.append(f'끝 센서 파라미터 {e:.2e} ({k})')
            if worst > args.tol and C['sensor_nn'] and init_bad:
                detail.insert(0, '9 초기값의 센서가 원본과 달라 사전학습부터 갈린다 (6단계 build_sensor의 새로 만들 때 초기값)')
            return worst, f'{secs:.0f}초, 기록은 {source}', detail
        check(rep, g, f"{cfg}번 {C['name']}: train(rounds={args.rounds})를 처음부터 = 원본", args.tol, one, optional=True)


# ----------------------------------------------------------------------------- 실행
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--module', action='append', default=[], help='srcs 밖의 내 파일(.py)을 더 불러온다. 여러 번 가능')
    ap.add_argument('--srcs', default=str(ME / 'srcs'), help='내 코드 폴더 (기본 my_filter\\srcs)')
    ap.add_argument('--name', action='append', default=[], help='표준이름=내이름 (여러 번 가능)')
    ap.add_argument('--tol', type=float, default=1e-10)
    ap.add_argument('--dataset', default=str(DATA600))
    ap.add_argument('--profile', default='MTI2_COMMON_SPEC')
    ap.add_argument('--threads', type=int, default=1, help='torch 스레드 수. 기준값도 같은 수로 만든다')
    ap.add_argument('--rounds', type=int, default=6, help='비교할 이득 학습 round 수 R')
    ap.add_argument('--warmup', type=int, default=2, help='비교용 warmup W (연계 학습이 round W부터 센서 단계)')
    ap.add_argument('--pretrain-updates', type=int, default=2, help='배치 128 사전학습 비교 횟수 P')
    ap.add_argument('--select-updates', type=int, default=150, help='선택 규칙 검사의 사전학습 횟수')
    ap.add_argument('--select-batch', type=int, default=1)
    ap.add_argument('--select-lr', type=float, default=1e-3, help='가장 좋은 step이 마지막이 아니게 되는 lr (MTi: 100 < 150)')
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--configs', default='3,4,5,6,7', help='비교할 10단계 조합 번호')
    ap.add_argument('--skip', action='append', default=[], help='건너뛸 묶음: data fit init losses scales pretrain refit rounds validate schedule loop')
    ap.add_argument('--ref-dir', help='원본 기준값 캐시 폴더 (기본: 시스템 임시 폴더\\bee1012_stage9_ref)')
    ap.add_argument('--verbose', action='store_true')
    ap.add_argument('--out', help='결과를 이 텍스트 파일에도 저장')
    args = ap.parse_args()
    args.dataset = str(Path(args.dataset).resolve())
    configs = [int(c) for c in args.configs.split(',') if c]

    n_core, bad0 = original_core_changes()
    cache0 = pycache_dirs()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    rep = Report(args.verbose)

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

    rep.say(f'9단계 학습 하네스  tol={args.tol:g}  torch {torch.__version__} 스레드 {torch.get_num_threads()}  '
            f'프로파일 {SHORT.get(args.profile, args.profile)}  R={args.rounds} W={args.warmup} P={args.pretrain_updates}')
    rep.say(f'내 코드: {srcs}  (모듈 {len(modules)}개)')
    rep.say('대응: ' + ', '.join(found))
    rep.say(f'원본: {ORIG}')
    missing = [k for k in REQUIRED if U[k] is None]
    if missing:
        rep.say('없는 필수 함수: ' + ', '.join(missing))
    rep.say('')

    ref, _ = get_reference(rep, args)
    test_reference_facts(rep, ref, args)

    holder = {}
    ds = None
    if 'data' not in args.skip and U['open_training_data'] is not None and U['make_batch'] is not None:
        test_data(rep, U, ref, args, holder)
        ds = holder.get('ds')
    elif U['open_training_data'] is not None:
        ds = check_open(rep, U, args)
    else:
        rep.add('9a 데이터', 'open_training_data, make_batch', status='SKIP', note='함수 없음 (필수)')

    def need(*keys):
        return all(U[k] is not None for k in keys)

    if 'fit' not in args.skip and ds is not None and need('fit_norm'):
        test_fit(rep, U, ref, args, ds)
    elif 'fit' not in args.skip:
        rep.add('9a fit', 'fit_norm', status='SKIP', note='함수 또는 ds 없음 (필수)')
    if 'init' not in args.skip and need('build_sensor', 'build_gain'):
        test_init(rep, U, ref, args)
    if 'losses' not in args.skip and need('build_sensor', 'sensor_losses'):
        test_losses(rep, U, ref, args)
    elif 'losses' not in args.skip:
        rep.add('9b 손실', 'sensor_losses', status='SKIP', note='함수 없음 (필수)')
    if 'scales' not in args.skip and ds is not None and need('build_sensor', 'loss_scales'):
        test_scales(rep, U, ref, args, ds)
    elif 'scales' not in args.skip:
        rep.add('9b 척도', 'loss_scales', status='SKIP', note='함수 또는 ds 없음 (필수)')
    if 'pretrain' not in args.skip and ds is not None and need('build_sensor', 'pretrain_sensor'):
        test_pretrain(rep, U, ref, args, ds)
    elif 'pretrain' not in args.skip:
        rep.add('9b 사전학습', 'pretrain_sensor', status='SKIP', note='함수 또는 ds 없음 (필수)')
    if 'refit' not in args.skip and ds is not None and need('build_sensor', 'build_gain', 'refit_context', 'loss_scales'):
        test_refit(rep, U, ref, args, ds)
    elif 'refit' not in args.skip:
        rep.add('9c refit', 'refit_context', status='SKIP', note='함수 또는 ds 없음 (필수)')
    if 'rounds' not in args.skip and need('build_sensor', 'build_gain', 'train_round'):
        test_rounds(rep, U, ref, args, configs)
    elif 'rounds' not in args.skip:
        rep.add('9d round', 'train_round', status='SKIP', note='함수 없음 (필수)')
    if 'validate' not in args.skip and ds is not None and need('build_sensor', 'build_gain'):
        test_validate(rep, U, ref, args, ds, configs)
    if 'schedule' not in args.skip:
        test_schedule(rep, U, ref, args)
    if 'loop' not in args.skip and ds is not None:
        test_loop(rep, U, ref, args, ds, configs)

    present = [f for f in U.values() if f is not None]
    mutated = [f.name for f in present if f.mutated]
    rep.add('공통', '입력(배열·텐서·dict)을 바꾸지 않음', status='PASS' if not mutated else 'FAIL', note=', '.join(mutated))
    odd = [f'{f.name}({",".join(sorted(f.dtypes))})' for f in present if f.dtypes - {'float64'}]
    rep.add('공통', '출력 dtype float64', status='PASS' if not odd else 'FAIL', note=' '.join(odd))
    gm = [f.name for f in present if f.grad_mode_changed]
    rep.add('공통', '호출 뒤 자동미분 모드가 그대로', status='PASS' if not gm else 'FAIL',
            note=('torch.set_grad_enabled를 바꾸고 되돌리지 않음: ' + ', '.join(gm)) if gm else '')
    n1, bad1 = original_core_changes()
    new_cache = pycache_dirs() - cache0
    rep.add('패키지', f'original_core SHA-256 {n_core}개 (시작·끝)', status='PASS' if not (bad0 or bad1) else 'FAIL',
            note=', '.join(sorted(set(bad0 + bad1))))
    rep.add('패키지', '새 __pycache__ 없음', status='PASS' if not new_cache else 'FAIL', note=', '.join(sorted(new_cache)))

    counts = {s: sum(r['status'] == s for r in rep.rows) for s in ('PASS', 'FAIL', 'WARN', 'SKIP', 'INFO')}
    rep.say('')
    rep.say('결과: ' + '  '.join(f'{s} {c}' for s, c in counts.items()))

    def clean(*groups):
        rows = [r for r in rep.rows if r['group'] in groups]
        return bool(rows) and not any(r['status'] in ('FAIL', 'SKIP') for r in rows) and any(r['status'] == 'PASS' for r in rows)
    verdict = []
    if clean('9a 데이터', '9a fit'):
        verdict.append('9a 통과')
    if clean('9b 손실', '9b 척도', '9b 사전학습'):
        verdict.append('9b 통과')
    if clean('9c refit'):
        verdict.append('9c 통과')
    rows_ok = [c for c in configs if any(r['group'] == '9d round' and r['label'].startswith(f'{c}번') for r in rep.rows)
               and not any(r['group'] in ('9d round', '9d 검증') and r['label'].startswith(f'{c}번') and r['status'] == 'FAIL'
                           for r in rep.rows)]
    if rows_ok and not any(r['group'] == '9d round' and r['status'] == 'FAIL' and '결정성' in r['label'] for r in rep.rows):
        verdict.append('9d 통과(' + '·'.join(map(str, rows_ok)) + '번)')
    loop_rows = [r for r in rep.rows if r['group'] == '9d 루프']
    init_rows = [r for r in rep.rows if r['group'] == '9 초기값']
    if init_rows and all(r['status'] == 'PASS' for r in init_rows) and loop_rows and all(r['status'] == 'PASS' for r in loop_rows):
        verdict.append('처음부터 원본 재현(' + '·'.join(r['label'].split('번')[0] for r in loop_rows) + '번)')
    rep.say('판정: ' + ('; '.join(verdict) if verdict else '아직 아님') + ('. 없는 필수 함수: ' + ', '.join(missing) if missing else ''))
    if args.out:
        Path(args.out).write_text('\n'.join(rep.lines) + '\n', encoding='utf-8')
    sys.exit(1 if counts['FAIL'] else 0)


if __name__ == '__main__':
    main()
