r"""2단계(시나리오 참값) 비교 하네스.

직접 짠 2a(궤도·환경), 2b(태양지향 자세 유도), 2c(참값 신호)를
원본 basilisk_parent 함수(bsk_core.py, generate.py)와 저장된 6000초 기준
(my_filter\env_check\basilisk_6000s), 원본 품질 검사 기준과 비교한다.
원본은 읽기만 한다. 바이트코드를 쓰지 않고, 시작과 끝에 원본 파일 SHA-256을 확인한다.
수식과 규약: my_filter\2단계_시나리오_참값_수식.md

실행 (my_filter 폴더에서, Basilisk가 든 가상환경 python):
    .venv\Scripts\python.exe -B checks\check_stage2_truth.py
    .venv\Scripts\python.exe -B checks\check_stage2_truth.py --module srcs\scenario.py --name truth_signals=make_truth --verbose
    .venv\Scripts\python.exe -B checks\check_stage2_truth.py --no-live      (원본 Basilisk 재실행 생략)
    .venv\Scripts\python.exe -B checks\check_stage2_truth.py --mode sun     (태양지향만)

검사 모드 (--mode, 기본 auto):
    full  원본 일정 [900, 1200, 3000, 3300]의 slew까지 비교. 기준은 저장된 truth_10hz_1hz.npz
    sun   태양지향만. 내 cfg의 schedule_s를 빈 목록 []으로 넘긴다. 기준은 원본 make_attitude에
          일정을 끝 뒤로 미뤄 넣어(slew 없음) 저장 env에서 다시 만든 참값
    auto  schedule_weight가 있으면 full, 없으면 sun

기본 대상은 srcs 폴더의 .py 전부(quaternion.py 포함)다. 표준 이름 함수를 모듈 순서대로 찾는다.
srcs 안의 파일은 패키지 모듈(srcs.api, srcs.attitude.pointing …)로 불러온다. 그래서 내 코드는
상대 import(from .x import y)만 쓰면 되고, `if __package__:` 같은 분기가 필요 없다.
srcs 밖의 파일(--module)은 그 파일 하나로 불러온다.
    propagate_environment(cfg)                    -> dict(t_s, r_I_m, v_I_m_s, sun_I_m, C_EarthFixed_from_I, B_I_uT)   2a 필수
    from_original_config(cfg)                     -> 내 cfg (원본 cfg를 내 형식으로 바꾸는 함수)                          선택
    environment_from_states(cfg, r_I_m, v_I_m_s)  -> dict(sun_I_m, C_EarthFixed_from_I, B_I_uT) 위치를 처방해 환경만 계산  선택
    tle_initial_state(line1, line2, start_utc)    -> (r_I_m (3,), v_I_m_s (3,)) J2000, start_utc 시각                    선택
    pointing_frames(r, v, sun)                    -> (R_sun, R_earth) 각 (N,3,3) body->inertial (Rotation도 됨)           2b 필수
                                                     sun 모드에서는 R_sun 하나만 내도 된다
    schedule_weight(t, schedule)                  -> (N,)                                                                 2b 필수 (sun 모드는 선택)
    phase_ids(t, schedule)                        -> (N,) 정수 0..4                                                       선택
    make_attitude(env, cfg)                       -> att: scipy RotationSpline, 그것으로 시작하는 tuple, 또는 att(t, order)  2b 필수
    gyro_mean(att, edges)                         -> (len(edges)-1, 3) 구간 평균 각속도 [rad/s]                           2c 필수
    truth_signals(att, env, left, right, previous_q=None) -> dict(참값 키 8개)                                           2c 필수

att(t, order)를 직접 만들었다면: order 0은 (N,4) wxyz 또는 Rotation, order 1은 (N,3) body 각속도 [rad/s].

종료 코드: FAIL이 하나라도 있으면 1, 아니면 0.
"""
import argparse
import copy
import datetime as dt
import hashlib
import importlib.util
import inspect
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
from scipy.interpolate import CubicHermiteSpline, CubicSpline  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

HERE = Path(__file__).resolve().parent
ME = HERE.parent
PKG = ME.parent / 'BEE1012_Standalone_20261123'
PARENT = PKG / 'reference' / 'basilisk_parent'
ORIG = PKG / 'reference' / 'original_bee_20261116'
REFDIR = ME / 'env_check' / 'basilisk_6000s'
TLE_FILE = ME / 'data' / 'tle' / 'bee1012_tle_history_20261124.tle'

ENV_KEYS = ['t_s', 'r_I_m', 'v_I_m_s', 'sun_I_m', 'C_EarthFixed_from_I', 'B_I_uT']
TRUTH_KEYS = ['t_gyro_edges_s', 'q_true_wxyz', 'omega_true_BI_B', 't_mag_s', 'mag_true_B_uT', 'B_I_uT', 'r_I_m',
              'mag_edge_indices_global']
REQUIRED = {'2a': ['propagate_environment'], '2b': ['pointing_frames', 'schedule_weight', 'make_attitude'],
            '2c': ['gyro_mean', 'truth_signals']}
OPTIONAL = ['from_original_config', 'environment_from_states', 'tle_initial_state', 'phase_ids']
ALL_NAMES = [n for v in REQUIRED.values() for n in v] + OPTIONAL
CANDIDATES = {
    'propagate_environment': ['propagate_environment', 'run_environment', 'make_environment'],
    'from_original_config': ['from_original_config', 'convert_original_config'],
    'environment_from_states': ['environment_from_states', 'environment_at_states'],
    'tle_initial_state': ['tle_initial_state', 'tle_state', 'initial_state_from_tle'],
    'pointing_frames': ['pointing_frames', 'pointing_frame'],
    'schedule_weight': ['schedule_weight', 'blend_weight'],
    'phase_ids': ['phase_ids', 'phase_id'],
    'make_attitude': ['make_attitude', 'attitude_spline', 'build_attitude'],
    'gyro_mean': ['gyro_mean', 'interval_mean_rate', 'mean_rate'],
    'truth_signals': ['truth_signals', 'make_truth', 'truth_chunk'],
}
# 원본 6000초 실측값 (env_check\basilisk_6000s\summary.json)
REF_DRIFT_DEG = 6.277531090421295e-07
REF_NORM_GAP_UT = 2.842170943040401e-14
# 원본 품질 검사 기준 (generate.numerical_checks)과 2c 검사 기준
LIMITS = {'sun': 1e-4, 'earth': 1e-4, 'fd': 1e-7, 'orth': 1e-12}
DRIFT_LIMIT_DEG = 1e-6
NORM_GAP_PASS, NORM_GAP_WARN = 3e-14, 1e-13


# ----------------------------------------------------------------------------- 불러오기와 패키지 보호
def load_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_user_file(path, srcs):
    """srcs 폴더 안의 파일은 패키지 모듈(srcs.api, srcs.attitude.pointing …)로 불러온다.

    그래서 내 코드는 상대 import(from .x import y)만 쓰면 된다. srcs 폴더 자체는 sys.path에 넣지 않는다.
    srcs 밖의 파일은 예전처럼 그 파일 하나로 불러오고, 그 폴더를 sys.path에 넣는다.
    """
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
    return load_path('stage2_user_' + path.stem, path)


def protected_changes():
    manifest = json.loads((PKG / 'SOURCE_ASSET_MANIFEST.json').read_text(encoding='utf-8'))
    files = [e for e in manifest['files'] if e['group'] in ('original_core', 'basilisk_parent_reference')]
    bad = [e['path'] for e in files
           if hashlib.sha256((PKG / e['path']).read_bytes()).hexdigest() != e['sha256']]
    return len(files), bad


def pycache_dirs():
    return {str(d) for base in (PARENT, ORIG, ORIG / 'code', PKG / 'bee1012') for d in base.glob('__pycache__')}


def original_cfg(duration=6000):
    cfg = json.loads((PARENT / 'config_bee1012_10hz_1hz.json').read_text())
    cfg = copy.deepcopy(cfg)
    cfg['duration_s'] = duration
    cfg['require_full_receipt_span'] = False
    cfg['run_role'] = 'STAGE2_HARNESS_FIRST_SPAN'
    cfg['chunk_s'] = duration
    return cfg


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
        self.say(f'{status:4s}  {group:6s} {label:50s} {e:>9s} {lim:>7s}  {note}')
        if detail and self.verbose and status in ('FAIL', 'WARN'):
            for line in detail:
                self.say('              ' + line)


def check(rep, group, label, limit, fn, optional=False):
    """fn() -> (err, note[, detail]) 또는 (err, note, detail, status). 예외는 FAIL(선택 검사는 WARN)."""
    try:
        res = fn()
    except Exception as ex:
        rep.add(group, label, None, limit, f'예외 {type(ex).__name__}: {str(ex)[:160]}', optional=optional)
        return None
    if res is None:
        return None
    err, note = res[0], res[1]
    detail = res[2] if len(res) > 2 else None
    status = res[3] if len(res) > 3 else None
    rep.add(group, label, err, limit, note, status=status, optional=optional, detail=detail)
    return err


def rows_err(u, o, mode):
    """표본(첫 축)별 최대 오차와 그 표본 번호.
    'rel': max|u−o| / max(max|o|, 1)   (값이 1보다 크면 상대 오차)
    'abs': max|u−o|
    'abs±': 쿼터니언 부호 무시 min(max|u−o|, max|u+o|)"""
    u = np.asarray(u, dtype=np.float64)
    o = np.asarray(o, dtype=np.float64)
    if u.shape != o.shape:
        raise ValueError(f'모양이 다름: 내 것 {u.shape}, 기준 {o.shape}')
    n = o.shape[0] if o.ndim else 1
    U, O = u.reshape(n, -1), o.reshape(n, -1)
    d = np.abs(U - O).max(axis=1)
    if mode == 'abs±':
        d = np.minimum(d, np.abs(U + O).max(axis=1))
    if mode == 'rel':
        d = d / np.maximum(np.abs(O).max(axis=1), 1.0)
    d = np.where(np.isfinite(d), d, np.inf)
    i = int(np.argmax(d))
    return float(d[i]), i


def compare(u, o, mode, t=None, what=''):
    e, i = rows_err(u, o, mode)
    where = f'최악 표본 {i}' + (f' (t = {t[i]:.3f} s)' if t is not None else '')
    detail = [f'{what}내 것: {np.array2string(np.asarray(u)[i], precision=17)}',
              f'{what}기준:  {np.array2string(np.asarray(o)[i], precision=17)}']
    return e, where, detail


def angle_deg(a, b):
    return np.rad2deg(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), np.sum(a * b, axis=1)))


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def frozen(d):
    return {k: np.array(v, copy=True) for k, v in d.items()}


def same_arrays(a, b):
    return all(np.array_equal(a[k], b[k], equal_nan=True) for k in a)


# ----------------------------------------------------------------------------- 사용자 함수와 att 감싸기
def call_user(fn, *args, **kwargs):
    return fn(*args, **kwargs)


def as_matrices(x):
    if isinstance(x, Rotation):
        return x.as_matrix().reshape(-1, 3, 3)
    return np.asarray(x, dtype=np.float64).reshape(-1, 3, 3)


def frames_of(out):
    """pointing_frames 결과를 [R_sun, (R_earth)] 목록으로. 하나만 내면 태양지향 프레임으로 본다."""
    if isinstance(out, (tuple, list)):
        return [as_matrices(m) for m in out]
    return [as_matrices(out)]


def sun_only_cfg(cfg):
    """원본 make_attitude로 태양지향만의 기준을 만들 때 쓰는 설정: 일정을 끝 뒤로 미룬다 (가중치가 늘 0)."""
    c = copy.deepcopy(cfg)
    T = float(c['duration_s'])
    c['schedule_s'] = [T + 1, T + 2, T + 3, T + 4]
    return c


class Att:
    """내 make_attitude 결과를 q(t) wxyz, rate(t) [rad/s], rot(t) Rotation으로 통일."""

    def __init__(self, obj, label):
        if isinstance(obj, tuple):
            obj = obj[0]
        if not callable(obj):
            raise TypeError(f'make_attitude 결과를 호출할 수 없음: {type(obj).__name__}')
        self.obj, self.label = obj, label

    def rot(self, t):
        out = self.obj(np.asarray(t, dtype=np.float64))
        if isinstance(out, Rotation):
            return out
        out = np.asarray(out, dtype=np.float64)
        if out.shape[-1] == 4 and out.ndim == 2:
            return Rotation.from_quat(out[:, [1, 2, 3, 0]])
        if out.shape[-2:] == (3, 3):
            return Rotation.from_matrix(out)
        raise ValueError(f'att(t)의 출력 모양 {out.shape}: (N,4) wxyz, (N,3,3), Rotation 중 하나여야 함')

    def q(self, t):
        out = self.obj(np.asarray(t, dtype=np.float64))
        if isinstance(out, Rotation):
            return out.as_quat()[:, [3, 0, 1, 2]]
        out = np.asarray(out, dtype=np.float64)
        if out.ndim == 2 and out.shape[-1] == 4:
            return out
        return self.rot(t).as_quat()[:, [3, 0, 1, 2]]

    def matrix(self, t):
        out = self.obj(np.asarray(t, dtype=np.float64))
        if isinstance(out, Rotation):
            return out.as_matrix()
        out = np.asarray(out, dtype=np.float64)
        if out.shape[-2:] == (3, 3):
            return out
        return self.rot(t).as_matrix()

    def rate(self, t):
        return np.asarray(self.obj(np.asarray(t, dtype=np.float64), 1), dtype=np.float64)


def qa_times(duration):
    """generate.numerical_checks와 같은 비격자 시각."""
    return np.unique(np.r_[np.linspace(.137, duration - .173, 4003),
                           np.linspace(.137, min(6000., duration) - .173, 2003)])


def attitude_qa(att, env, cfg, core):
    """원본 numerical_checks의 네 검사를 att에 대해 같은 식으로 계산한다."""
    duration = cfg['duration_s']
    times = qa_times(duration)
    rfun = CubicHermiteSpline(env['t_s'], env['r_I_m'], env['v_I_m_s'])
    sunfun = CubicSpline(env['t_s'], env['sun_I_m'])
    mat = att.matrix(times)
    phases = core.phase_ids(times, cfg['schedule_s'])
    sun = unit(sunfun(times) - rfun(times))
    nadir = -unit(rfun(times))
    sun_angle = angle_deg(mat[:, :, 0], sun)
    earth_angle = angle_deg(mat[:, :, 2], nadir)
    h = 1e-4 if duration <= 6000 else 1e-3
    fd = (att.rot(times - h).inv() * att.rot(times + h)).as_rotvec() / (2 * h)
    hold = (phases == 0) | (phases == 4)
    earth = phases == 2
    return dict(
        sun=(float(sun_angle[hold].max()), times[hold][int(np.argmax(sun_angle[hold]))]),
        earth=((float(earth_angle[earth].max()), times[earth][int(np.argmax(earth_angle[earth]))]) if earth.any() else None),
        fd=(float(np.linalg.norm(fd - att.rate(times), axis=1).max()),
            times[int(np.argmax(np.linalg.norm(fd - att.rate(times), axis=1)))]),
        orth=(float(np.abs(np.swapaxes(mat, 1, 2) @ mat - np.eye(3)).max()), None),
        sun_angle=sun_angle, times=times, phases=phases)


# ----------------------------------------------------------------------------- 검사 묶음
def ref_checks(rep, ref, live, core, gen, cfg):
    """기준 자체: 저장 기준 = 원본 함수(저장 env로 다시 계산), 저장 기준 = 원본 Basilisk 재실행."""
    spline, rfun, sunfun = core.make_attitude(ref['env'], cfg)
    bfun = CubicSpline(ref['env']['t_s'], ref['env']['B_I_uT'])
    rng = np.random.default_rng(0)
    _, truth, _, _ = gen.sensor_chunk(spline, rfun, bfun, cfg, 0, cfg['duration_s'], rng, rng, None)
    e = max(rows_err(truth[k], ref['truth'][k], 'rel')[0] for k in TRUTH_KEYS)
    rep.add('기준', '저장 truth = 원본 sensor_chunk(저장 env)', e, 0.0, '저장 기준이 원본 함수 출력과 같은지')
    if live is not None:
        e = max(rows_err(live[k], ref['env'][k], 'rel')[0] for k in ENV_KEYS)
        rep.add('기준', '저장 env = 원본 propagate_environment 재실행', e, 0.0, '같은 PC, 같은 Basilisk면 0')
    return spline, rfun, sunfun, bfun


def test_2a(rep, U, ref, cfg_user, live_secs):
    f = U['propagate_environment']
    env_ref = ref['env']
    if f is None:
        rep.add('2a', 'propagate_environment 없음', status='SKIP', note='필수')
        return None
    params = [p for p in inspect.signature(f).parameters.values()
              if p.default is inspect.Parameter.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    args = (cfg_user,) if len(params) <= 1 else (cfg_user, float(cfg_user.get('environment_step_s', 1.0)))
    cfg_before = copy.deepcopy(cfg_user)
    t0 = time.perf_counter()
    try:
        out = f(*args)
    except Exception as ex:
        rep.add('2a', 'propagate_environment(원본 설정 6000초) 실행', None, None, f'예외 {type(ex).__name__}: {str(ex)[:160]}')
        return None
    secs = time.perf_counter() - t0
    if isinstance(out, tuple):
        out = out[0]
    note = f'{secs:.1f}초' + (f' (원본 {live_secs:.1f}초)' if live_secs else '')
    missing = [k for k in ENV_KEYS if k not in out]
    rep.add('2a', 'propagate_environment(원본 설정 6000초) 실행', 0.0 if not missing else float('inf'), 0.0,
            note + ('' if not missing else '; 없는 키: ' + ', '.join(missing)))
    if missing:
        return None
    env = {k: np.asarray(out[k], dtype=np.float64) for k in ENV_KEYS}
    rep.add('2a', 'cfg를 바꾸지 않음', 0.0 if cfg_user == cfg_before else float('inf'), 0.0)
    t = env_ref['t_s']
    notes = {'t_s': '1초 격자 0..6000', 'r_I_m': '상대', 'v_I_m_s': '상대', 'sun_I_m': '상대 (지구 중심 → 태양)',
             'C_EarthFixed_from_I': 'J2000 → IAU_EARTH', 'B_I_uT': '상대, µT'}
    for k in ENV_KEYS:
        def one(k=k):
            e, where, detail = compare(env[k], env_ref[k], 'rel', t, f'{k} ')
            note = notes[k] + '; ' + where
            if k == 'B_I_uT' and e > 0.5:
                ratio = np.median(np.linalg.norm(env[k], axis=1) / np.linalg.norm(env_ref[k], axis=1))
                note += f'; 크기 비 {ratio:.3g} (단위 확인: T→µT는 ×1e6)'
            if k == 'r_I_m' and e > 1e-10:
                note += f'; 처음 표본 차이 {np.linalg.norm(env[k][0] - env_ref[k][0]):.3e} m (초기 조건 확인)'
            return e, note, detail
        check(rep, '2a', f'{k} = 기준', TOL[0], one)
    alt = (np.linalg.norm(env['r_I_m'], axis=1) - 6378137.) / 1e3
    bn = np.linalg.norm(env['B_I_uT'], axis=1)
    rep.add('2a', '범위 (원본 562.7–570.0 km, 18.1–47.6 µT)', status='INFO',
            note=f'고도 {alt.min():.1f}–{alt.max():.1f} km, |B| {bn.min():.1f}–{bn.max():.1f} µT')
    return env


def test_states(rep, U, ref, cfg_user):
    """위치 공급원을 바꿔 끼우는 구조: 기준 r, v를 처방해 넣으면 sun, C, B_I가 기준과 같아야 한다.
    (2026-11-25 확인: 원본 설정에서 transRefInMsg로 처방하면 세 값 모두 적분 실행과 비트 단위로 같음)"""
    f = U['environment_from_states']
    if f is None:
        rep.add('2a', 'environment_from_states 없음', status='SKIP', note='선택: 위치 공급원 교체용')
        return
    env = ref['env']
    r_in, v_in = env['r_I_m'].copy(), env['v_I_m_s'].copy()
    try:
        out = f(copy.deepcopy(cfg_user), r_in, v_in)
    except Exception as ex:
        rep.add('2a', 'environment_from_states(기준 r, v) 실행', None, None, f'예외 {type(ex).__name__}: {str(ex)[:160]}')
        return
    if isinstance(out, tuple):
        out = out[0]
    rep.add('2a', 'environment_from_states가 r, v를 바꾸지 않음',
            0.0 if np.array_equal(r_in, env['r_I_m']) and np.array_equal(v_in, env['v_I_m_s']) else float('inf'), 0.0)
    for k in ['sun_I_m', 'C_EarthFixed_from_I', 'B_I_uT']:
        check(rep, '2a', f'처방 위치로 {k} = 기준', TOL[0],
              lambda k=k: compare(out[k], env[k], 'rel', env['t_s'], f'{k} '))


def test_tle(rep, U):
    f = U['tle_initial_state']
    if f is None:
        rep.add('TLE', 'tle_initial_state 없음', status='SKIP', note='선택: TLE에서 초기 r, v')
        return
    try:
        from sgp4.api import Satrec, jday
        from Basilisk.utilities import tleHandling
    except Exception as ex:
        rep.add('TLE', 'sgp4 / Basilisk tleHandling 불러오기', None, None, f'예외 {ex}', optional=True)
        return
    lines = [ln.rstrip('\n') for ln in TLE_FILE.read_text().splitlines() if ln.strip()]
    l1, l2 = lines[0], lines[1]
    sat = Satrec.twoline2rv(l1, l2)
    epoch = dt.datetime(2000 + sat.epochyr, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(days=sat.epochdays - 1)

    def reference(t):
        jd, fr = jday(t.year, t.month, t.day, t.hour, t.minute, t.second + t.microsecond / 1e6)
        err, r, v = sat.sgp4(jd, fr)
        if err:
            raise RuntimeError(f'sgp4 오류 {err}')
        rt, vt = np.array(r) * 1e3, np.array(v) * 1e3
        rj, vj = tleHandling._teme2j2000(rt, vt, t)
        return np.asarray(rj), np.asarray(vj), rt, vt

    starts = [('TLE epoch 그대로', epoch),
              ('다음 정수 초', epoch.replace(microsecond=0) + dt.timedelta(seconds=1)),
              ('epoch + 1일 + 0.5초', epoch + dt.timedelta(days=1, seconds=0.5))]
    r_ep = reference(epoch)
    for label, t in starts:
        def one(t=t):
            r, v = call_user(f, l1, l2, t)
            r, v = np.asarray(r, dtype=np.float64).reshape(3), np.asarray(v, dtype=np.float64).reshape(3)
            rj, vj, rt, vt = reference(t)
            dr, dv = np.linalg.norm(r - rj), np.linalg.norm(v - vj)
            note = f'|Δr| {dr:.3e} m, |Δv| {dv:.3e} m/s (기준: sgp4 → Basilisk _teme2j2000)'
            if dr <= 1e-6 and dv <= 1e-9:
                note += '; 같은 변환식'
            elif np.linalg.norm(r - rt) < 10:
                note += '; TEME 그대로인 것 같음 (J2000 변환 빠짐)'
            elif t != epoch and np.linalg.norm(r - r_ep[0]) < 10:
                note += '; epoch 상태 그대로인 것 같음 (시작 시각으로 전파 안 함)'
            return max(dr, 1e3 * dv), note
        check(rep, 'TLE', f'첫 TLE, 시작 = {label}', 10.0, one)


def test_2b(rep, U, ref, cfg_orig, cfg_user, core, spline, mode):
    env = ref['env']
    out = {}
    f = U['pointing_frames']
    if f is None:
        rep.add('2b', 'pointing_frames 없음', status='SKIP', note='필수')
    else:
        rng = np.random.default_rng(20261125)
        n = 5000
        rr = unit(rng.standard_normal((n, 3))) * rng.uniform(6.6e6, 7.4e6, (n, 1))
        vv = np.cross(unit(rng.standard_normal((n, 3))), rr)
        vv = unit(vv + 0.05 * rng.standard_normal((n, 3)) * np.linalg.norm(vv, axis=1, keepdims=True)) * 7.6e3
        ss = unit(rng.standard_normal((n, 3))) * 1.496e11
        # 궤도 법선이 태양 방향과 거의 나란하면(|β| ≈ 90°) 원본이 일부러 거부하므로 뺀다
        keep = np.abs(np.sum(unit(np.cross(rr, vv)) * unit(ss - rr), axis=1)) < 0.99
        rr, vv, ss = rr[keep][:4000], vv[keep][:4000], ss[keep][:4000]
        sets = [('기준 env 6001개', (env['r_I_m'], env['v_I_m_s'], env['sun_I_m'])), ('무작위 기하 4000개', (rr, vv, ss))]
        try:
            n_frames = len(frames_of(call_user(f, *[a.copy() for a in sets[0][1]])))
        except Exception:
            n_frames = 2  # 아래 검사에서 예외가 그대로 보고된다
        for idx, name in enumerate(['태양지향', '지구지향']):
            if idx == 1 and n_frames < 2:
                if mode == 'sun':
                    rep.add('2b', 'pointing_frames 지구지향 행렬', status='SKIP', note='태양지향만 모드, 태양지향 프레임 하나만 냄')
                else:
                    rep.add('2b', 'pointing_frames 지구지향 행렬', float('inf'), 0.0, 'full 모드인데 프레임을 하나만 냄')
                continue

            def one(idx=idx, name=name):
                worst = (-1.0, '', None)
                for band, args in sets:
                    mine = frames_of(call_user(f, *[a.copy() for a in args]))[idx]
                    orig = core.pointing_frames(*args)[idx].as_matrix()
                    e, where, detail = compare(mine, orig, 'abs', None, '')
                    if e > worst[0]:
                        worst = (e, f'최악: {band}, {where}', detail)
                e, note, detail = worst
                if idx == 0 and e > TOL[0]:
                    mine = frames_of(call_user(f, *sets[0][1]))[0]
                    off = angle_deg(mine[:, :, 0], unit(env['sun_I_m'])).max()
                    if off < 1e-6:
                        note += '; +X가 지구→태양 방향: 위성→태양(sun − r)이어야 함 (시차 최대 0.0027°)'
                return e, note, detail
            check(rep, '2b', f'pointing_frames {name} 행렬 = 원본', TOL[0], one)

        def ortho():
            mats = frames_of(call_user(f, *sets[1][1]))
            e = max(float(np.abs(np.swapaxes(m, 1, 2) @ m - np.eye(3)).max()) for m in mats)
            d = max(float(np.abs(np.linalg.det(m) - 1).max()) for m in mats)
            return max(e, d), f'RᵀR = I, det R = 1 (무작위 기하); det 오차 {d:.1e}'
        check(rep, '2b', 'pointing_frames 직교·오른손', LIMITS['orth'], ortho)

    f = U['schedule_weight']
    if f is None:
        rep.add('2b', 'schedule_weight 없음', status='SKIP', note='필수' if mode == 'full' else '태양지향만 모드라 선택')
    else:
        def sched(schedule):
            a, b, c, d = schedule
            edges = np.array([a, b, c, d], dtype=float)
            near = np.r_[edges, np.nextafter(edges, -np.inf), np.nextafter(edges, np.inf)]
            t = np.unique(np.r_[np.linspace(0, cfg_orig['duration_s'], 600001), near, (a + b) / 2, (c + d) / 2])
            mine = np.asarray(call_user(f, t.copy(), list(schedule)), dtype=np.float64).reshape(-1)
            orig = core.schedule_weight(t, schedule)
            e, where, detail = compare(mine[:, None], orig[:, None], 'abs', t)
            note = where
            if e > TOL[0]:
                u = np.array([.25])
                cubic = 3 * u ** 2 - 2 * u ** 3
                m = float(np.asarray(call_user(f, np.array([a + .25 * (b - a)]), list(schedule))).reshape(-1)[0])
                if abs(m - cubic[0]) < 1e-12:
                    note += '; 3차 smoothstep(3u²−2u³)으로 보임: 5차 u³(10−15u+6u²)여야 함'
            return e, note, detail
        check(rep, '2b', 'schedule_weight 원본 일정 [900,1200,3000,3300]', TOL[0],
              lambda: sched(cfg_orig['schedule_s']))
        check(rep, '2b', 'schedule_weight 다른 일정 [100,250,400,700]', TOL[0], lambda: sched([100., 250., 400., 700.]))

    f = U['phase_ids']
    if f is None:
        rep.add('2b', 'phase_ids 없음', status='SKIP', note='선택')
    else:
        def ph():
            t = np.unique(np.r_[np.arange(0, 6001.), np.array(cfg_orig['schedule_s']) - 1e-9])
            mine = np.asarray(call_user(f, t.copy(), list(cfg_orig['schedule_s'])))
            orig = core.phase_ids(t, cfg_orig['schedule_s'])
            bad = np.flatnonzero(mine != orig)
            return (0.0 if len(bad) == 0 else float(len(bad))), ('' if len(bad) == 0 else f'다른 시각 {len(bad)}개, 처음 t = {t[bad[0]]}')
        check(rep, '2b', 'phase_ids = 원본 (0..4)', 0.0, ph, optional=True)

    f = U['make_attitude']
    if f is None:
        rep.add('2b', 'make_attitude 없음', status='SKIP', note='필수')
        return out
    env_in = frozen(env)
    try:
        att = Att(call_user(f, env_in, copy.deepcopy(cfg_user)), '내 make_attitude(기준 env)')
    except Exception as ex:
        rep.add('2b', 'make_attitude(기준 env) 실행', None, None, f'예외 {type(ex).__name__}: {str(ex)[:160]}')
        return out
    rep.add('2b', 'make_attitude가 env를 바꾸지 않음', 0.0 if same_arrays(env_in, env) else float('inf'), 0.0)
    out['att'] = att
    knots = np.arange(0, cfg_orig['duration_s'] + 1, dtype=np.float64)
    edges = np.arange(0, 10 * cfg_orig['duration_s'] + 1, dtype=np.float64) / 10
    offgrid = qa_times(cfg_orig['duration_s'])
    sets = [('1초 knot', knots), ('10 Hz 경계', edges), ('비격자 QA 시각', offgrid)]
    which = '원본 spline' if mode == 'full' else '원본 spline(태양지향만)'
    for band, t in sets:
        check(rep, '2b', f'q(t) = {which}, {band} (부호 무시)', TOL[0],
              lambda t=t: compare(att.q(t), core.q_wxyz(spline(t)), 'abs±', t))
    for band, t in sets:
        def rate(t=t):
            e, where, detail = compare(att.rate(t), spline(t, 1), 'abs', t, 'ω ')
            note = where + ' [rad/s]'
            if e > 1e-6:
                rot = spline(t)
                if rows_err(att.rate(t), rot.apply(spline(t, 1)), 'abs')[0] < 1e-9:
                    note += '; inertial 축 각속도로 보임: body 축이어야 함'
            return e, note, detail
        check(rep, '2b', f'ω(t) = {which}(t, 1), {band}', TOL[1], rate)
    if mode == 'sun':
        return out

    def guard():
        bad_cfg = copy.deepcopy(cfg_user)
        key_cfg = bad_cfg
        if 'schedule_s' in key_cfg:
            key_cfg['schedule_s'] = [1300., 1600., 3000., 3300.]
        else:
            return None
        try:
            call_user(f, frozen(env), bad_cfg)
        except ValueError:
            return 0.0, '상대 회전이 π를 지나는 일정 [1300,1600,…]에서 ValueError (원본과 같음)'
        except Exception as ex:
            return 0.0, f'{type(ex).__name__}로 거부 (원본은 ValueError)'
        return float('inf'), '상대 회전이 π를 지나는 일정 [1300,1600,…]을 받아들임: 원본은 거부'
    check(rep, '2b', 'π 근처 slew 거부', 0.0, guard, optional=True)
    return out


def qa_rows(rep, group, att, env, cfg, core, where, ref_qa):
    """ref_qa: 같은 식으로 원본 spline에서 잰 값 (비교용으로 note에 적는다)."""
    qa = attitude_qa(att, env, cfg, core)
    labels = {'sun': '태양지향 유지 +X–태양 각 최대 [°]', 'earth': '지구지향 유지 +Z–nadir 각 최대 [°]',
              'fd': 'q 유한차분 − ω 최대 [rad/s]', 'orth': '회전행렬 직교성 max|RᵀR − I|'}
    for k, label in labels.items():
        if qa[k] is None:
            continue
        v, t = qa[k]
        note = f'원본 {ref_qa[k][0]:.1e}' + (f'; t = {t:.3f} s' if t is not None else '') + f'; {where}'
        rep.add(group, label, v, LIMITS[k], note)
    return qa


REFERENCE_SAMPLING = {"truth": {"gyro_rate_hz": 10, "mag_rate_hz": 1}}


def test_2c(rep, U, ref, cfg_orig, core, gen, spline, out2b):
    f_mean, f_truth = U['gyro_mean'], U['truth_signals']
    env = ref['env']
    truth_ref = ref['truth']
    res = {}
    att_user = out2b.get('att')
    # 2c를 2b와 떼어 보려고 원본 spline을 먼저 넣어 본다. 안 받으면 내 make_attitude(기준 env) 결과를 쓴다.
    inputs = [('원본 spline', spline)] + ([('내 att(기준 env)', att_user.obj)] if att_user is not None else [])
    edges = truth_ref['t_gyro_edges_s']
    if f_mean is None:
        rep.add('2c', 'gyro_mean 없음', status='SKIP', note='필수')
    else:
        def mean():
            last = None
            for name, a in inputs:
                try:
                    w = np.asarray(call_user(f_mean, a, edges.copy()), dtype=np.float64)
                except Exception as ex:
                    last = ex
                    continue
                e, where, detail = compare(w, gen.gyro_mean(spline, edges), 'abs', edges[:-1], 'ω̄ ')
                note = f'입력: {name}; {where} [rad/s]'
                if e > TOL[1]:
                    mid = spline((edges[1:] + edges[:-1]) / 2, 1)
                    if rows_err(w, mid, 'abs')[0] < 1e-14:
                        note += '; 중점 1점 값으로 보임: 3점 Gauss–Legendre 평균이어야 함'
                    q = core.q_wxyz(spline(edges))
                    da = (Rotation.from_quat(q[:-1, [1, 2, 3, 0]]).inv() * Rotation.from_quat(q[1:, [1, 2, 3, 0]])).as_rotvec() / 0.1
                    if rows_err(w, da, 'abs')[0] < 1e-13:
                        note += '; Log(q_j⁻¹q_j+1)/dt로 보임: 각속도의 구간 평균이어야 함'
                return e, note, detail
            raise last
        check(rep, '2c', 'gyro_mean(10 Hz 경계) = 원본 gyro_mean', TOL[1], mean)

    if f_truth is None:
        rep.add('2c', 'truth_signals 없음', status='SKIP', note='필수')
        return res
    env_in = frozen(env)
    truth, used = None, None
    errors = []
    for name, a in inputs:
        try:
            truth = call_user(f_truth, a, env_in, 0, cfg_orig['duration_s'], cfg=REFERENCE_SAMPLING)
            used = (name, a)
            break
        except Exception as ex:
            errors.append(f'{name}: {type(ex).__name__}: {str(ex)[:120]}')
    if truth is None:
        rep.add('2c', 'truth_signals(att, 기준 env, 0, 6000) 실행', None, None, '예외 ' + ' / '.join(errors))
        return res
    rep.add('2c', 'truth_signals가 env를 바꾸지 않음', 0.0 if same_arrays(env_in, env) else float('inf'), 0.0,
            f'입력: {used[0]}')
    truth_rows(rep, '2c', truth, truth_ref, f'입력: {used[0]}')
    res['truth'] = truth

    def chunked():
        mid = 2500
        a = call_user(f_truth, used[1], frozen(env), 0, mid, cfg=REFERENCE_SAMPLING)
        b = call_user(f_truth, used[1], frozen(env), mid, cfg_orig['duration_s'], previous_q=np.asarray(a['q_true_wxyz'])[-1].copy(), cfg=REFERENCE_SAMPLING)
        worst, where = 0.0, ''
        for k in TRUTH_KEYS:
            if k in ('t_gyro_edges_s', 'q_true_wxyz'):
                joined = np.concatenate([np.asarray(a[k]), np.asarray(b[k])[1:]])
            else:
                joined = np.concatenate([np.asarray(a[k]), np.asarray(b[k])])
            e = rows_err(joined, truth[k], 'rel')[0]
            if e > worst:
                worst, where = e, k
        return worst, f'[0,2500] + [2500,6000] (previous_q 넘김) = [0,6000]' + (f'; 최악 키 {where}' if where else '')
    check(rep, '2c', '나눠 만든 참값 = 한 번에 만든 참값', TOL[0], chunked)
    return res


def truth_rows(rep, group, truth, truth_ref, where):
    missing = [k for k in TRUTH_KEYS if k not in truth]
    rep.add(group, '참값 키 8개', 0.0 if not missing else float('inf'), 0.0,
            '' if not missing else '없는 키: ' + ', '.join(missing))
    t_e, t_m = truth_ref['t_gyro_edges_s'], truth_ref['t_mag_s']
    spec = {
        't_gyro_edges_s': ('abs', None, 1e-9, '0, 0.1, …, 6000 (60001개), 원본은 j/10'),
        'q_true_wxyz': ('abs', t_e, TOL[0], '부호 규약까지 (첫 w ≥ 0, 이웃 내적 > 0)'),
        'omega_true_BI_B': ('abs', t_e, TOL[1], '[rad/s]'),
        't_mag_s': ('abs', None, 0.0, '1, 2, …, 6000'),
        'mag_true_B_uT': ('rel', t_m, TOL[0], 'R(q)ᵀ B_I, µT'),
        'B_I_uT': ('rel', t_m, TOL[0], 'Mag 시각의 B_I'),
        'r_I_m': ('rel', t_m, TOL[0], 'Mag 시각의 r'),
        'mag_edge_indices_global': ('abs', None, 0.0, '10·t_mag'),
    }
    for k, (mode, t, lim, note) in spec.items():
        if k not in truth:
            continue

        def one(k=k, mode=mode, t=t, note=note):
            mine = np.asarray(truth[k])
            e, wh, detail = compare(mine, truth_ref[k], mode, t, f'{k} ')
            text = f'{note}; {wh}; {where}'
            if k == 'q_true_wxyz' and e > TOL[0] and rows_err(mine, truth_ref[k], 'abs±')[0] <= TOL[0]:
                text = f'같은 회전이지만 부호 규약이 다름; {where}'
            if k == 't_mag_s' and mine.shape == truth_ref[k].shape and np.allclose(mine, truth_ref[k] - 1):
                text += '; 0..5999로 보임: Mag 시각은 (left, right]의 정수 초 1..6000'
            if k == 'mag_true_B_uT' and mine.shape == truth_ref[k].shape:
                if rows_err(mine, -truth_ref[k], 'rel')[0] > 0.5:
                    q = np.asarray(truth['q_true_wxyz'])[(t_m * 10).astype(int)] if 'q_true_wxyz' in truth else None
                    if q is not None:
                        rb = Rotation.from_quat(q[:, [1, 2, 3, 0]]).apply(truth_ref['B_I_uT'])
                        if rows_err(mine, rb, 'rel')[0] < 1e-9:
                            text += '; R(q)B로 보임: R(q)ᵀB여야 함'
            return e, text, detail
        check(rep, group, f'{k} = 기준', lim, one)


def drift_deg(q, w):
    """q_true[0]에서 q ⊗ Exp(ω̄·0.1)로 적분한 자세와 q_true의 각 차이 [°] (경계 시각마다)."""
    R = Rotation.from_quat(np.asarray(q, dtype=np.float64)[:, [1, 2, 3, 0]])
    acc = [R[0]]
    for wk in np.asarray(w, dtype=np.float64):
        acc.append(acc[-1] * Rotation.from_rotvec(wk * 0.1))
    return np.rad2deg((R.inv() * Rotation.concatenate(acc)).magnitude())


def truth_stats(truth):
    """기준 참값에서 잰 값: 적분 오차 [°], | |m_B| − |B_I| | [µT], 이웃 내적 최소."""
    q = np.asarray(truth['q_true_wxyz'], dtype=np.float64)
    gap = np.abs(np.linalg.norm(truth['mag_true_B_uT'], axis=1) - np.linalg.norm(truth['B_I_uT'], axis=1))
    return dict(drift=float(drift_deg(q, truth['omega_true_BI_B']).max()), gap=float(gap.max()),
                dot=float(np.sum(q[1:] * q[:-1], axis=1).min()))


def truth_qa(rep, group, truth, where, ref_stats):
    q = np.asarray(truth['q_true_wxyz'], dtype=np.float64)
    w = np.asarray(truth['omega_true_BI_B'], dtype=np.float64)
    mb = np.asarray(truth['mag_true_B_uT'], dtype=np.float64)
    bi = np.asarray(truth['B_I_uT'], dtype=np.float64)
    tm = np.asarray(truth['t_mag_s'], dtype=np.float64)

    def drift():
        d = drift_deg(q, w)
        i = int(np.argmax(d))
        return float(d[i]), f'원본 {ref_stats["drift"]:.2e}°; 최대 t = {i / 10:.1f} s; 끝 {d[-1]:.2e}°; {where}'
    check(rep, group, 'q ⊗ Exp(ω̄·0.1) 적분 − q 참값 최대 [°]', DRIFT_LIMIT_DEG, drift)

    def norm_gap():
        gap = np.abs(np.linalg.norm(mb, axis=1) - np.linalg.norm(bi, axis=1))
        e = float(gap.max())
        if e <= NORM_GAP_PASS:
            status, note = 'PASS', f'원본 {ref_stats["gap"]:.2e}'
        elif e <= NORM_GAP_WARN:
            status, note = 'WARN', f'원본 {ref_stats["gap"]:.2e}보다 크지만 반올림 수준 (|B| 47 µT의 1 ulp = 7.1e-15)'
        else:
            status, note = 'FAIL', '회전이 아닌 연산이 섞임 (정규화 안 된 q 등)'
        return e, note + f'; {where}', None, status
    check(rep, group, '| |m_B| − |B_I| | 최대 [µT]', NORM_GAP_PASS, norm_gap)

    def qnorm():
        return float(np.abs(np.linalg.norm(q, axis=1) - 1).max()), f'원본 2.2e-16; {where}'
    check(rep, group, '| |q| − 1 | 최대', 1e-12, qnorm)

    def adjacent():
        dmin = float(np.sum(q[1:] * q[:-1], axis=1).min())
        return ((0.0 if dmin > 0 and q[0, 0] >= 0 else float('inf')),
                f'이웃 내적 최소 {dmin:.10f} (원본 {ref_stats["dot"]:.10f}), 첫 w {q[0, 0]:+.3f}; {where}')
    check(rep, group, 'q 부호 연속 (이웃 내적 > 0, 첫 w ≥ 0)', 0.0, adjacent)

    def finite():
        bad = [k for k in TRUTH_KEYS if k in truth and not np.all(np.isfinite(np.asarray(truth[k], dtype=np.float64)))]
        idx = np.asarray(truth['mag_edge_indices_global'])
        ok_idx = idx.dtype.kind in 'iu' and np.array_equal(idx, (tm * 10).astype(np.int64))
        note = ('NaN/inf: ' + ', '.join(bad) + '; ' if bad else '') + ('' if ok_idx else 'mag_edge_indices_global ≠ 10·t_mag (정수형); ')
        return (0.0 if not bad and ok_idx else float('inf')), note + where
    check(rep, group, '유한값, Mag 인덱스 = 10·t_mag (정수)', 0.0, finite)

    def dtypes():
        odd = [f'{k}({np.asarray(truth[k]).dtype})' for k in TRUTH_KEYS if k in truth and k != 'mag_edge_indices_global'
               and np.asarray(truth[k]).dtype != np.float64]
        return (0.0 if not odd else float('inf')), ' '.join(odd)
    check(rep, group, '출력 dtype float64', 0.0, dtypes)


# ----------------------------------------------------------------------------- 실행
def find_functions(modules, overrides, user_dirs):
    def mine(obj):  # 내 폴더(하위 폴더 포함)의 파일에서 정의된 함수만 (numpy, scipy, 원본에서 가져온 것은 뺀다)
        mod = sys.modules.get(getattr(obj, '__module__', None) or '')
        path = getattr(mod, '__file__', None)
        return path is not None and any(Path(path).resolve().is_relative_to(d) for d in user_dirs)

    U, found = {}, []
    for key in ALL_NAMES:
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
        found.append(f'{key}={Path(hit[0].__file__).stem}.{hit[1]}' if hit else f'{key}=없음')
    return U, found


TOL = [1e-10, 1e-12]


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='replace')
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--module', action='append', default=[],
                    help='내 파일(.py). 여러 번 가능. 없으면 srcs\\*.py 전부')
    ap.add_argument('--srcs', default=str(ME / 'srcs'),
                    help='내 코드 폴더. 이 안의 파일은 패키지 모듈(srcs.api …)로 불러온다 (기본 my_filter\\srcs)')
    ap.add_argument('--name', action='append', default=[], help='표준이름=내이름 (여러 번 가능)')
    ap.add_argument('--tol', type=float, default=1e-10, help='q, 행렬, r, v, B 등 (값이 1보다 크면 상대)')
    ap.add_argument('--rate-tol', type=float, default=1e-12, help='각속도 절대 허용 오차 [rad/s]')
    ap.add_argument('--no-live', action='store_true', help='원본 Basilisk 재실행 생략 (저장 기준만 사용)')
    ap.add_argument('--skip-2a', action='store_true', help='내 propagate_environment를 돌리지 않음 (2b, 2c만)')
    ap.add_argument('--mode', choices=['auto', 'full', 'sun'], default='auto',
                    help='full: 원본 일정의 slew까지, sun: 태양지향만, auto: schedule_weight가 있으면 full')
    ap.add_argument('--verbose', action='store_true', help='실패한 검사의 최악 표본 출력')
    ap.add_argument('--out', help='결과를 이 텍스트 파일에도 저장')
    args = ap.parse_args()
    TOL[0], TOL[1] = args.tol, args.rate_tol

    n_prot, bad0 = protected_changes()
    cache0 = pycache_dirs()
    rep = Report(args.verbose)
    sys.path.insert(0, str(PARENT))
    import bsk_core as core
    import generate as gen

    srcs = Path(args.srcs).resolve()
    targets = [Path(m).resolve() for m in args.module] or sorted(srcs.glob('*.py'))
    user_dirs = {t.parent for t in targets}
    modules = []
    for p in targets:
        try:
            modules.append(load_user_file(p, srcs))
        except Exception as ex:
            rep.say(f'불러오기 실패: {p.name}: {type(ex).__name__}: {ex}')
    extra = [q for q in getattr(sys.modules.get(srcs.name), '__path__', []) if Path(q).resolve() != srcs]
    if extra:
        rep.say(f'주의: {srcs.name} 패키지에 다른 폴더도 섞임: ' + ', '.join(extra))
    overrides = dict(s.split('=', 1) for s in args.name)
    unknown = set(overrides) - set(ALL_NAMES)
    if unknown:
        sys.exit('--name의 표준 이름이 아님: ' + ', '.join(sorted(unknown)))
    U, found = find_functions(modules, overrides, user_dirs)
    mode = args.mode if args.mode != 'auto' else ('full' if U['schedule_weight'] is not None else 'sun')
    required = [k for part in REQUIRED.values() for k in part if not (mode == 'sun' and k == 'schedule_weight')]

    rep.say(f'2단계 시나리오 참값 하네스  tol={TOL[0]:g}  rate-tol={TOL[1]:g} rad/s')
    rep.say('내 모듈: ' + ', '.join(m.__name__ for m in modules))
    rep.say('대응: ' + ', '.join(found))
    rep.say(f'원본: {PARENT}')
    rep.say(f'저장 기준: {REFDIR}')
    if mode == 'full':
        rep.say('모드: full (원본 일정 [900, 1200, 3000, 3300]의 slew까지 비교)')
    else:
        rep.say('모드: sun (태양지향만). 내 cfg의 schedule_s = [] 로 넘기고, 기준 참값은 원본 함수에 일정을 끝 뒤로 미뤄 넣어 다시 만든다')
    rep.say('')

    ref = {'env': dict(np.load(REFDIR / 'environment_1s.npz')), 'truth': dict(np.load(REFDIR / 'truth_10hz_1hz.npz'))}
    cfg_orig = original_cfg(6000)
    cfg_user = copy.deepcopy(cfg_orig)
    if mode == 'sun':
        cfg_user['schedule_s'] = []
    if U['from_original_config'] is not None:
        cfg_user = U['from_original_config'](copy.deepcopy(cfg_orig))
        rep.say('from_original_config로 원본 설정을 내 형식으로 바꿔 넘긴다')

    live, live_secs = None, None
    if not args.no_live:
        t0 = time.perf_counter()
        live = core.propagate_environment(cfg_orig, cfg_orig['environment_step_s'])[0]
        live_secs = time.perf_counter() - t0
    spline, rfun, sunfun, bfun = ref_checks(rep, ref, live, core, gen, cfg_orig)
    if mode == 'full':
        cfg_ref, spline_ref, ref_mode = cfg_orig, spline, ref
        ref_stats = dict(drift=REF_DRIFT_DEG, gap=REF_NORM_GAP_UT, dot=0.9999996574455384)  # summary.json
    else:
        cfg_ref = sun_only_cfg(cfg_orig)
        spline_ref = core.make_attitude(ref['env'], cfg_ref)[0]
        rng = np.random.default_rng(0)
        _, truth_sun, _, _ = gen.sensor_chunk(spline_ref, rfun, bfun, cfg_ref, 0, cfg_orig['duration_s'], rng, rng, None)
        ref_mode = {'env': ref['env'], 'truth': truth_sun}
        ref_stats = truth_stats(truth_sun)
        rate = np.rad2deg(np.linalg.norm(truth_sun['omega_true_BI_B'], axis=1))
        rep.add('기준', '태양지향만 기준 = 원본 make_attitude(일정을 끝 뒤로) + sensor_chunk', status='INFO',
                note=f'저장 env에서 다시 계산; 각속도 {rate.min():.2e}–{rate.max():.2e} °/s, '
                     f'ω 적분 오차 {ref_stats["drift"]:.1e}°, | |m_B| − |B_I| | {ref_stats["gap"]:.1e} µT')

    env_user = None
    if args.skip_2a:
        rep.add('2a', 'propagate_environment', status='SKIP', note='--skip-2a')
    else:
        env_user = test_2a(rep, U, ref, cfg_user, live_secs)
        test_states(rep, U, ref, cfg_user)
    test_tle(rep, U)
    ref_qa = attitude_qa(Att(spline_ref, '원본'), ref['env'], cfg_ref, core)
    out2b = test_2b(rep, U, ref, cfg_orig, cfg_user, core, spline_ref, mode)
    if 'att' in out2b:
        qa_rows(rep, '2b', out2b['att'], ref['env'], cfg_ref, core, '기준 env', ref_qa)
    test_2c(rep, U, ref_mode, cfg_orig, core, gen, spline_ref, out2b)

    # 종단: 내 2a → 2b → 2c. 이 결과가 저장 기준과 맞으면 2단계 완료.
    have_all = all(U[k] is not None for k in ['propagate_environment', 'make_attitude', 'truth_signals'])
    if env_user is not None and have_all:
        try:
            att = Att(U['make_attitude'](frozen(env_user), copy.deepcopy(cfg_user)), '내 2a → 내 2b')
            qa_rows(rep, '종단', att, env_user, cfg_ref, core, '내 env', ref_qa)
            truth = U['truth_signals'](att.obj, frozen(env_user), 0, cfg_orig['duration_s'], cfg=REFERENCE_SAMPLING)
            truth_rows(rep, '종단', truth, ref_mode['truth'], '내 2a→2b→2c')
            if all(k in truth for k in TRUTH_KEYS):
                truth_qa(rep, '종단', truth, '내 2a→2b→2c', ref_stats)
        except Exception as ex:
            rep.add('종단', '내 2a → 2b → 2c 실행', None, None, f'예외 {type(ex).__name__}: {str(ex)[:160]}')
    else:
        reason = '2a 결과 없음' if env_user is None else '필수 함수가 다 있어야 함'
        rep.add('종단', '내 2a → 2b → 2c', status='SKIP', note=reason)

    n1, bad1 = protected_changes()
    new_cache = pycache_dirs() - cache0
    rep.add('패키지', f'원본 SHA-256 {n_prot}개 (시작·끝)', 0.0 if not (bad0 or bad1) else float('inf'), 0.0,
            ', '.join(sorted(set(bad0 + bad1))))
    rep.add('패키지', '__pycache__가 새로 생기지 않음', 0.0 if not new_cache else float('inf'), 0.0,
            ', '.join(sorted(new_cache)))

    count = {s: sum(r['status'] == s for r in rep.rows) for s in ('PASS', 'FAIL', 'WARN', 'SKIP', 'INFO')}
    missing = [k for k in required if U[k] is None]
    rep.say('')
    rep.say('결과: ' + '  '.join(f'{s} {c}' for s, c in count.items()))
    end_ok = any(r['group'] == '종단' and r['status'] == 'PASS' for r in rep.rows)
    if count['FAIL'] == 0 and not missing and end_ok:
        rep.say(f'판정: 2단계 통과 ({mode} 모드, 필수 함수 {len(required)}개, 종단 비교와 품질 검사 모두 통과)'
                + (' — WARN 확인' if count['WARN'] else ''))
    elif count['FAIL'] == 0:
        rep.say('판정: 아직 아님. 없는 필수 함수: ' + (', '.join(missing) if missing else '없음 (종단 비교가 돌지 않음)'))
    else:
        rep.say('판정: 실패 있음. --verbose로 최악 표본을 볼 수 있음')
    if args.out:
        Path(args.out).write_text('\n'.join(rep.lines) + '\n', encoding='utf-8')
    return 1 if count['FAIL'] else 0


if __name__ == '__main__':
    sys.exit(main())
