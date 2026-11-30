"""명령행에서 저장된 참값으로 센서 데이터셋을 생성한다."""

import argparse
from pathlib import Path

from .stage2 import write_stage2_dataset

if "." in __package__:
    from ..configs.stage3 import (DATASET_OUTPUT_DIR, NOISE_SCALE, RECEIPTS_PATH, SEED,
                                  SENSOR_MODEL_PATH, STAGE2_SOURCE_DIR, WINDOW_S)
else:
    from configs.stage3 import (DATASET_OUTPUT_DIR, NOISE_SCALE, RECEIPTS_PATH, SEED,
                                SENSOR_MODEL_PATH, STAGE2_SOURCE_DIR, WINDOW_S)


def main():
    """원본 폴더, 출력 폴더와 센서·수신 시각 설정을 받아 창 생성을 실행한다."""
    parser = argparse.ArgumentParser(prog=f"python -m {__package__}", description=__doc__, add_help=False)
    paths = parser.add_argument_group("입출력 경로")
    paths.add_argument("source", nargs="?", type=Path, default=STAGE2_SOURCE_DIR,
                       help="데이터 생성 작업 폴더 또는 results.zip을 푼 폴더 (STAGE2_SOURCE_DIR = %(default)s)")
    paths.add_argument("out", nargs="?", type=Path, default=DATASET_OUTPUT_DIR,
                       help="데이터셋 출력 폴더 (DATASET_OUTPUT_DIR = %(default)s)")
    options = parser.add_argument_group("선택 인자")
    options.add_argument("-h", "--help", action="help", help="사용법과 현재 설정값을 표시합니다.")
    options.add_argument("--window-s", type=int, default=WINDOW_S, help="창 길이 [초], 설정값 %(default)s")
    options.add_argument("--seed", type=int, default=SEED, help="센서 난수 시드, 설정값 %(default)s")
    options.add_argument("--noise-scale", type=float, default=NOISE_SCALE, help="백색 잡음 배율, 설정값 %(default)s")
    options.add_argument("--profiles", type=Path, default=SENSOR_MODEL_PATH, help="센서 프로파일 경로, 설정값 %(default)s")
    options.add_argument("--timestamps", type=Path, default=RECEIPTS_PATH, help="비콘 수신 CSV 경로, 설정값 %(default)s")
    args = parser.parse_args()
    if args.source is None or args.out is None:
        parser.error("입력·출력 폴더를 인자로 주거나 srcs/configs/stage3.py의 STAGE2_SOURCE_DIR, DATASET_OUTPUT_DIR을 설정하세요.")
    print(f"참값 입력 {args.source} → 센서 데이터셋 출력 {args.out}\n"
          f"센서 설정 {args.profiles}\n비콘 수신 CSV {args.timestamps}\n"
          f"창 {args.window_s}초, 시드 {args.seed}, 백색 잡음 배율 {args.noise_scale}", flush=True)
    write_stage2_dataset(args.source, args.out, window_s=args.window_s, seed=args.seed,
                         noise_scale=args.noise_scale, profiles=args.profiles, timestamps_path=args.timestamps)
    print(args.out / "manifest.json")


if __name__ == "__main__":
    main()
