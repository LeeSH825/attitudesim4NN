r"""9단계 하네스의 기준값을 원본 학습 코드로 만든다 (py -3.13 -B 로 실행).

원본 study.py / runner.py / joint_core.py를 내 데이터셋(study.Data가 SHA 검사와 함께 읽음)에 그대로 돌리고,
처음 몇 round만 돈 뒤 멈춘다. 원본 파일은 읽기만 하고, 멈추게 하는 것은 이 프로세스 메모리 안에서
study.step / runner.gain_step / runner.pretrain / study.models를 감싸서 한다(파일을 고치지 않음).

    norm          study.fit
    batch         study.batch 네 경우 (off 60, 123, 5, 0)
    init          새로 만들 때의 센서(make_sensor), Gain(context 켬·끔)
    aux           study.aux: 처음 센서와 흔든 센서의 lg, lm, 기울기
    scales        study.initial의 s0, s1, s2
    select        study.pretrain_sensors (배치·횟수를 바꿔 선택 규칙을 본다)
    configs       10단계 3–7번을 원본 경로로 R round:
                    3 RAW_SPLIT             runner.train  (gain_step)
                    4 FROZEN_SENSOR_SPLIT   runner.train  (runner.pretrain만 짧게 바꿈)
                    5 특징 켬, 센서 고정     study.initial + study.train, warmup = 끝없음
                    6 연계, 특징 없음        study.initial + study.train, study.models의 Gain만 context=False
                    7 PROPOSED              study.initial + study.train
    schedule      원본 train 루프의 전체 순서 (step·batch·validate·save를 빈 함수로 바꿔 972 round)

사용: py -3.13 -B checks\stage9_reference.py --out 폴더 [--profile MTI2_COMMON_SPEC --threads 1 ...]
"""
import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ME = HERE.parent
PKG = ME.parent / 'BEE1012_Standalone_20261123'
ORIG = PKG / 'reference' / 'original_bee_20261116'


class Stop(Exception):
    pass


def sd(module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=str(ME / 'data' / 'sensor_600s'))
    ap.add_argument('--profile', default='MTI2_COMMON_SPEC')
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--out', required=True)
    ap.add_argument('--rounds', type=int, default=6)
    ap.add_argument('--warmup', type=int, default=2)
    ap.add_argument('--pretrain-updates', type=int, default=2)
    ap.add_argument('--select-updates', type=int, default=150)
    ap.add_argument('--select-batch', type=int, default=1)
    ap.add_argument('--select-lr', type=float, default=1e-3)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--configs', default='3,4,5,6,7')
    a = ap.parse_args()

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    window_s = json.loads((Path(a.data) / 'split_lock.json').read_text(encoding='utf-8'))['window_s']
    os.environ['BEE_WINDOW_S'] = str(window_s)
    os.environ['BEE_OUTPUT_ROOT'] = str(out / 'orig_root')
    for k in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
        os.environ[k] = str(a.threads)
    sys.path.insert(0, str(ORIG))
    import numpy as np
    import torch
    import study as b
    import runner as r
    from joint_core import sensor_params

    t_start = time.time()
    ref = dict(meta=dict(profile=a.profile, threads=a.threads, rounds=a.rounds, warmup=a.warmup,
                         pretrain_updates=a.pretrain_updates, select_updates=a.select_updates,
                         select_batch=a.select_batch, select_lr=a.select_lr, batch=a.batch, window_s=window_s,
                         torch=torch.__version__, numpy=np.__version__, python=sys.version))
    b.setup(seed=11, threads=a.threads)
    ds = b.Data(a.data, a.profile)
    ref['meta']['data_identity'] = ds.data_identity
    ref['meta']['split_sha256'] = ds.identity
    t = time.time()
    norm = b.fit(ds)
    ref['norm'] = copy.deepcopy(norm)
    ref['meta']['fit_s'] = time.time() - t
    train_ids = ds.ids('TRAIN')
    val_ids = ds.split['validation_selection_ids']
    ref['train_ids'] = list(train_ids)
    ref['val_ids'] = list(val_ids)
    order = np.random.default_rng(11).permutation(train_ids).tolist()
    ref['order0'] = order

    def pack(p, y):
        return dict(g=p['g'].clone(), m=p['m'].clone(), BI=p['BI'].clone(), qinit=p['qinit'].clone(),
                    active_start=int(p['active_start']), n_events=len(p['events']),
                    q=y['q'].clone(), mag=y['mag'].clone(), gyro=y['gyro'].clone())

    cases = [(order[0:4], 60, 10), (order[4:8], 123, 10), (order[8:12], 5, 10), (order[12:15], 0, 10)]
    ref['batches'] = []
    for ids, off, length in cases:
        p, y = b.batch(ds, ids, off, length, 'cpu')
        ref['batches'].append(dict(ids=list(ids), off=off, length=length, **pack(p, y)))

    # ---- 새로 만들 때의 초기값 (원본 main이 setup(seed=11) 뒤 처음 만드는 것과 같은 순서)
    b.setup(seed=11, threads=a.threads)
    s0 = r.make_sensor(norm, 'cpu')
    g_ctx = b.Gain(norm, 11, True, norm['alpha'])
    g_no = b.Gain(norm, 11, False, norm['alpha'])
    ref['init'] = dict(sensor=sd(s0), gain_context=sd(g_ctx), gain_plain=sd(g_no))

    # ---- aux 손실과 기울기: 처음 센서, 흔든 센서
    bt = ref['batches'][0]
    p = dict(g=bt['g'], m=bt['m'], BI=bt['BI'], qinit=bt['qinit'], active_start=bt['active_start'])
    p['events'] = b.batch(ds, bt['ids'], bt['off'], bt['length'], 'cpu')[0]['events']
    y = dict(q=bt['q'], mag=bt['mag'], gyro=bt['gyro'])
    aux = {}
    from model import qmul as mqmul, qexp as mqexp
    for name in ('initial', 'perturbed', 'large', 'clamped'):
        s = r.make_sensor(norm, 'cpu')
        s.load_state_dict(ref['init']['sensor'])
        yy = y
        if name == 'perturbed':
            gen = torch.Generator().manual_seed(5)
            with torch.no_grad():
                for prm in s.parameters():
                    prm.add_(0.02 * torch.randn(prm.shape, generator=gen, dtype=torch.float64))
        if name == 'large':
            # 참값을 초당 약 1.5°씩 더 돌려 1초 상대 회전 오차가 Huber δ(0.005 rad)를 넘게 한다
            rate = torch.tensor([0.01, -0.02, 0.015], dtype=torch.float64)
            tt = torch.arange(y['q'].shape[1], dtype=torch.float64)[None, :, None]
            yy = dict(y, q=mqmul(y['q'], mqexp(rate * tt)))
        if name == 'clamped':
            # log-variance 머리를 [−10, 3] 밖으로 (축 0은 위, 축 1은 아래)
            with torch.no_grad():
                for k, shift in enumerate((6.0, -14.0, 0.0)):
                    s.mag.axes[k].output.bias[1] += shift
        params = list(s.parameters())
        for prm in params:
            prm.requires_grad_(True)
        s.eval()
        ft, mu, lv = b.sensor(s, p)
        b.aux.sensor = s
        lg, lm = b.aux(p, yy, ft, mu, lv)
        grads = torch.autograd.grad(lg + lm * 0.37, params, allow_unused=True)
        aux[name] = dict(state=sd(s), lg=float(lg), lm=float(lm), labels_q=yy['q'].detach().clone() if name == 'large' else None,
                         grad={n: (torch.zeros_like(prm) if gr is None else gr.detach().clone())
                               for (n, prm), gr in zip(s.named_parameters(), grads)})
    ref['aux'] = aux

    # ---- s0, s1, s2 (study.initial): TRAIN 고르게 64창 중 처음 4창, 60–70초
    chosen = [train_ids[i] for i in np.linspace(0, len(train_ids) - 1, min(64, len(train_ids)), dtype=int)]
    ref['chosen'] = chosen
    b.setup(seed=11, threads=a.threads)
    g, s = b.models(norm, 'cpu')
    with torch.no_grad():
        pp, yy = b.batch(ds, chosen[:4], 60, 10, 'cpu')
        v = b.loss_segment(g, s, pp, yy)[0].numpy()
    scales0 = [math.radians(1) ** 2, max(abs(float(v[1])), 1e-8), max(abs(float(v[2])), 1e-8)]
    ref['scales_initial'] = scales0
    ref['scales_initial_raw'] = [float(x) for x in v]

    def args_for(output, **kw):
        base = dict(data=a.data, profile=a.profile, output=str(output), device='cpu', batch=a.batch, threads=a.threads,
                    passes=1, pretrain_updates=a.pretrain_updates, pretrain_lr=1e-4, gain_lr=1e-3, sensor_lr=1e-4,
                    warmup=a.warmup, validation_every=200, patience=4, split='TEST', shard=0, shards=1)
        base.update(kw)
        return SimpleNamespace(**base)

    # ---- 사전학습 선택 규칙: 작은 배치로 select_updates회 (50회마다 VAL 점수)
    t = time.time()
    b.setup(seed=11, threads=a.threads)
    sel_dir = out / 'select'
    g, s = b.models(norm, 'cpu')
    s.load_state_dict(ref['init']['sensor'])
    sargs = args_for(sel_dir, batch=a.select_batch, pretrain_updates=a.select_updates, pretrain_lr=a.select_lr)
    sel_dir.mkdir(parents=True, exist_ok=True)
    b.pretrain_sensors(g, s, ds, sargs, dict(scales=scales0), sel_dir)
    rows = [json.loads(x) for x in (sel_dir / 'pretrain.jsonl').read_text().splitlines()]
    selected = torch.load(sel_dir / 'pretrain_selected.pt', map_location='cpu', weights_only=False)
    ref['select'] = dict(rows=rows, selected_step=selected['selected_step'], validation=selected['validation'],
                         sensor=selected['sensor'])
    ref['meta']['select_s'] = time.time() - t

    # ---- 10단계 3–7번의 원본 경로
    R, W = a.rounds, a.warmup
    configs = [int(c) for c in a.configs.split(',') if c]
    ref['configs'] = {}
    batches_saved = {}

    def recorder(cfg, kind):
        box = dict(rounds=[], start=None)

        def wrap(fn):
            def inner(*args, **kw):
                if kind == 'study':
                    g, s, go, so, p, y, state, pure, round_, warmup, scales = args
                else:
                    g, s, go, p, y, state, pure, round_, arm = args
                    scales = None
                if box['start'] is None:
                    box['start'] = dict(gain=sd(g), sensor=sd(s) if s is not None else None,
                                        scales=list(scales) if scales is not None else None)
                if round_ not in batches_saved:
                    batches_saved[round_] = dict(g=p['g'].clone(), m=p['m'].clone(), BI=p['BI'].clone(),
                                                 qinit=p['qinit'].clone(), active_start=int(p['active_start']),
                                                 q=y['q'].clone(), mag=y['mag'].clone())
                res = fn(*args, **kw)
                st, pure2, recs = res
                recs = recs if isinstance(recs, list) else [recs]
                box['rounds'].append(dict(round=round_, state_was_none=state is None, records=copy.deepcopy(recs),
                                          gain=sd(g), sensor=sd(s) if s is not None else None,
                                          q=st[0].detach().clone(), h1=st[1].detach().clone()))
                if len(box['rounds']) >= R:
                    raise Stop()
                return res
            return inner
        return box, wrap

    for cfg in configs:
        t = time.time()
        cdir = out / f'config{cfg}'
        cdir.mkdir(parents=True, exist_ok=True)
        b.setup(seed=11, threads=a.threads)
        saved = dict(step=b.step, gain_step=r.gain_step, pretrain=r.pretrain, models=b.models)
        try:
            if cfg in (3, 4):
                arm = 'RAW_SPLIT' if cfg == 3 else 'FROZEN_SENSOR_SPLIT'
                args = args_for(cdir, arm=arm)

                def short_pretrain(args):
                    ds2 = b.Data(args.data, args.profile)
                    g2, s2, z2 = r.load_initial(args, ds2)
                    b.pretrain_sensors(g2, s2, ds2, args, z2, Path(args.output))
                r.pretrain = short_pretrain
                box, wrap = recorder(cfg, 'runner')
                r.gain_step = wrap(saved['gain_step'])
                try:
                    r.train(args)
                except Stop:
                    pass
                ds2 = b.Data(args.data, args.profile)
                g2, s2, z2 = r.load_initial(args, ds2)
                last = box['rounds'][-1]
                g2.load_state_dict(last['gain'])
                if s2 is not None:
                    s2.load_state_dict(last['sensor'])
                val = r.validation(g2, s2, ds, val_ids, arm, 'cpu', a.batch)
            else:
                warm = 10 ** 9 if cfg == 5 else W
                args = args_for(cdir, warmup=warm)
                if cfg == 6:
                    def models_plain(norm, device):
                        s_ = r.make_sensor(norm, device)
                        g_ = b.Gain(norm, 11, False, norm['alpha']).to(device).eval()
                        return g_, s_
                    b.models = models_plain
                b.initial(args)
                box, wrap = recorder(cfg, 'study')
                b.step = wrap(saved['step'])
                try:
                    b.train(args)
                except Stop:
                    pass
                g2, s2, z2 = b.load_initial(args)
                last = box['rounds'][-1]
                g2.load_state_dict(last['gain'])
                s2.load_state_dict(last['sensor'])
                val = b.validate(g2, s2, ds, val_ids, 'cpu', a.batch)
            pre = None
            if (cdir / 'pretrain.jsonl').exists():
                pre = [json.loads(x) for x in (cdir / 'pretrain.jsonl').read_text().splitlines()]
            pre_sel = None
            if (cdir / 'pretrain_selected.pt').exists():
                pre_sel = torch.load(cdir / 'pretrain_selected.pt', map_location='cpu', weights_only=False)['sensor']
            joint_init = None
            if (cdir / 'joint_initial.pt').exists():
                z = torch.load(cdir / 'joint_initial.pt', map_location='cpu', weights_only=False)
                joint_init = dict(scales=z['scales'], context_samples=z['context_samples'], context_floor=z['context_floor'],
                                  gain_buffers={k: z['gain'][k] for k in ('split.gmean', 'split.gscale', 'split.mmean', 'split.mscale')})
            ref['configs'][cfg] = dict(start=box['start'], rounds=box['rounds'], validation=dict(mean=val[0], values=val[1]),
                                       pretrain_rows=pre, pretrained_sensor=pre_sel, joint_initial=joint_init,
                                       seconds=time.time() - t)
        finally:
            b.step, r.gain_step, r.pretrain, b.models = saved['step'], saved['gain_step'], saved['pretrain'], saved['models']
        print(json.dumps(dict(config=cfg, seconds=round(time.time() - t, 1), val=val[0])), flush=True)
    ref['round_batches'] = batches_saved

    # ---- 원본 train 루프의 전체 순서 (study.train, runner.train 둘 다)
    t = time.time()
    sched = {}
    for kind in ('study', 'runner'):
        cdir = out / f'schedule_{kind}'
        rows = []
        vals = []
        saved = dict(step=b.step, gain_step=r.gain_step, batch=b.batch, validate=b.validate, validation=r.validation,
                     save=b.save, journal=b.journal, pretrain=r.pretrain)
        last = dict(lane=None, off=None)

        def fake_batch(ds_, ids, off, length, device):
            last['lane'], last['off'] = list(ids), off
            return dict(g=None), dict()
        dummy = (torch.zeros(1, 4),) * 8

        def fake_step(*args, **kw):
            state = args[6] if kind == 'study' else args[5]
            round_ = args[8] if kind == 'study' else args[7]
            rows.append(dict(round=round_, window_ids=last['lane'], offset_s=last['off'], reset=state is None))
            return dummy, torch.zeros(1, 4), [dict(phase='gain', objective=0.0)]

        def fake_validate(*args, **kw):
            vals.append(len(rows))
            return 0.0, []
        try:
            b.batch, b.save, b.journal = fake_batch, (lambda p, x: None), (lambda p, x: None)
            b.validate, r.validation = fake_validate, fake_validate
            b.setup(seed=11, threads=a.threads)
            if kind == 'study':
                # pretrain/refit는 7번 폴더의 결과를 그대로 읽는다 (같은 config)
                b.step = fake_step
                args = args_for(out / 'config7') if 7 in configs else None
                if args is None:
                    raise RuntimeError('schedule(study)에는 7번이 필요')
                try:
                    b.train(args)
                except FileNotFoundError:
                    pass
            else:
                r.gain_step = fake_step
                args = args_for(out / 'config3', arm='RAW_SPLIT') if 3 in configs else None
                if args is None:
                    raise RuntimeError('schedule(runner)에는 3번이 필요')
                try:
                    r.train(args)
                except FileNotFoundError:
                    pass
        finally:
            for k, v in saved.items():
                if k in ('step', 'batch', 'validate', 'save', 'journal'):
                    setattr(b, k, v)
            r.gain_step, r.validation, r.pretrain = saved['gain_step'], saved['validation'], saved['pretrain']
        sched[kind] = dict(rows=rows, validation_after_rounds=vals)
    ref['schedule'] = sched
    ref['meta']['schedule_s'] = time.time() - t
    ref['meta']['total_s'] = time.time() - t_start
    torch.save(ref, out / 'reference.pt')
    (out / 'reference.json').write_text(json.dumps(dict(meta=ref['meta'], seconds={k: v['seconds'] for k, v in ref['configs'].items()}),
                                                   indent=1, ensure_ascii=True), encoding='ascii')
    print(json.dumps(dict(done=True, total_s=round(ref['meta']['total_s'], 1))), flush=True)


if __name__ == '__main__':
    main()
