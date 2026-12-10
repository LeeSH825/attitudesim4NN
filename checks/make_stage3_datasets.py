r"""28일 3단계 데이터셋 생성 실행기 (2026-11-25).

사용자 코드(srcs.api)만 호출한다. 2단계 참값·환경을 메모리에서 만들고 write_dataset으로 저장한다.
센서 설정은 srcs\configs\sensor_model.jsonc(기본값), 수신 시각은 data\beacon 스냅샷이다.

    .venv\Scripts\python.exe -B checks\make_stage3_datasets.py --gyro-rate-hz 10 --mag-rate-hz 1
    .venv\Scripts\python.exe -B checks\make_stage3_datasets.py --gyro-rate-hz 8 --mag-rate-hz 1 --window 600
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
ME = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ME))

from srcs.api import iter_truth_chunks, make_attitude, propagate_environment, scenario_config, write_dataset  # noqa: E402

DURATION_S = 2_419_200   # 28일 (2단계 결정)
RECEIPTS = ME / 'data' / 'beacon' / 'bee1012_bcn_receipts_20261125.csv'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gyro-rate-hz', type=int, required=True, help='자이로 주파수 [Hz]')
    ap.add_argument('--mag-rate-hz', type=int, required=True, help='자력계 주파수 [Hz]')
    ap.add_argument('--window', type=int, action='append', choices=[600, 3600])
    ap.add_argument('--out-root', default=str(ME / 'data'))
    args = ap.parse_args()
    windows = args.window or [600, 3600]
    t0 = time.perf_counter()
    cfg = scenario_config(duration_s=DURATION_S, truth={"gyro_rate_hz": args.gyro_rate_hz,
                                                      "mag_rate_hz": args.mag_rate_hz})
    env = propagate_environment(cfg)
    att = make_attitude(env, cfg)
    print(json.dumps(dict(stage='stage2', epoch=cfg['epoch_utc_iso'], seconds=round(time.perf_counter() - t0, 1))), flush=True)
    for W in windows:
        t1 = time.perf_counter()
        out = Path(args.out_root) / f'sensor_{W}s'
        manifest = write_dataset(out, iter_truth_chunks(att, env, cfg=cfg), DURATION_S, window_s=W, epoch_utc=cfg['epoch_utc_iso'],
                                 env=env, timestamps_path=RECEIPTS)
        files = [p for p in out.rglob('*') if p.is_file()]
        print(json.dumps(dict(stage='dataset', window_s=W, out=str(out), seconds=round(time.perf_counter() - t1, 1),
                              records=len(manifest['records']), files=len(files), bytes=sum(p.stat().st_size for p in files),
                              manifest_sha256=sha(out / 'manifest.json'), split_lock_sha256=sha(out / 'split_lock.json'),
                              profiles_sha256=sha(out / 'profiles.json'))), flush=True)


if __name__ == '__main__':
    main()
