"""센서 데이터셋으로 센서를 사전학습하거나 Split 필터를 학습한다."""

import argparse
from functools import partial
import json
import os
from pathlib import Path
import sys

from .options import (FEATURE_CONTROLS, FEATURE_NORMS, FEATURE_SOURCES, FIELDS, GYRO_MODES, INJECTIONS, GyroTimeInputNeedsCNN,
                      MAG_DISTURBANCE_LOSSES, MAG_MODES, NEW_REQUEST_GYRO_NN, RECORDED_STARTS, START_MODES,
                      canonical_feature_sources, option_fields, resolve_options)


def _parse_sources(text):
    try:
        return canonical_feature_sources([s.strip() for s in text.split(",")] if text.strip() else [])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _parse_initial_state(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError("초기 상태에 네 항목을 담은 JSON 객체를 입력하세요.") from exc

def _print_pretrain_record(updates, row):
    if "validation" in row:
        val = row["validation"]
        print(f"사전학습 {val['step']}/{updates}회 · VAL 목적함수 {val['value']:.6g}", file=sys.stderr, flush=True)
    else:
        print(f"사전학습 {row['step']}/{updates}회 · TRAIN 목적함수 {row['objective']:.6g}", file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(prog=f"python -m {__package__}", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, summary in (("pretrain", "공유할 센서 사전학습"), ("train", "Split 이득·센서 학습"),
                          ("resume", "저장한 round부터 이어 학습")):
        sub = commands.add_parser(name, help=summary)
        sub.add_argument("dataset", type=Path, help="센서 데이터셋의 manifest.json이 있는 폴더")
        sub.add_argument("out", type=Path, help="학습 실행의 출력 폴더")
        if name == "resume":
            continue
        sub.add_argument("--profile", default="MTI2_COMMON_SPEC", help="센서 프로파일 (기본 %(default)s)")
        sub.add_argument("--batch", type=int, default=128, help="창 묶음 크기의 상한 (기본 %(default)s)")
        sub.add_argument("--threads", type=int, default=1, help="CPU 스레드 수 (기본 1)")
        sub.add_argument("--cache-mib", type=int, help="메모리에 유지할 창 배열의 상한 [MiB], 0이면 캐시 끔")
        sub.add_argument("--pretrain-updates", type=int, help="이 실행에서 센서를 사전학습할 횟수 (기본 300)")
        sub.add_argument("--seed", type=int, default=FIELDS["seed"][0], help="학습 난수 시드 (기본 %(default)s)")
        sub.add_argument("--gyro-nn", choices=GYRO_MODES, default=argparse.SUPPRESS,
                         help=f"자이로 보정 방식 (보정 NN을 쓰면 기본 {NEW_REQUEST_GYRO_NN})")
        sub.add_argument("--gyro-cnn-scale-deg-s", type=float, nargs=3, default=argparse.SUPPRESS,
                         help="자이로 CNN 출력 크기 세 축 (°/s)")
        sub.add_argument("--attitude-scale-deg", type=float, default=argparse.SUPPRESS,
                         help="이득망 자세 단위 D (°)")
        sub.add_argument("--gyro-dt-input", metavar="방식", default=argparse.SUPPRESS,
                         help="자이로 보정 CNN의 시간 간격 입력")
        sub.add_argument("--mag-nn", choices=MAG_MODES, default=FIELDS["mag_nn"][0], help="자력계 손실 방식")
        sub.add_argument("--mag-disturbance-loss", choices=MAG_DISTURBANCE_LOSSES, default=argparse.SUPPRESS,
                         help="연계 학습의 보정 NN 손실에서 자력계 교란 초를 포함하거나 제외")
        sub.add_argument("--start", choices=START_MODES if name == "train" else ("raw60", "calibrated60", *RECORDED_STARTS),
                         default=argparse.SUPPRESS, help="필터 시작 방식")
        sub.add_argument("--initial-state", type=_parse_initial_state, default=argparse.SUPPRESS,
                         help="새 시작의 자세 표준편차(도), 바이어스(rad/s), 바이어스 표준편차(rad/s), "
                              "바이어스 랜덤워크(rad²/s³)를 담은 JSON 객체")
        if name == "train":
            sub.add_argument("--sensor-nn", action="store_true", help="센서 보정 사용")
            sub.add_argument("--features", action="store_true", help="이득망에 센서 특징 전달")
            sub.add_argument("--feature-sources", type=_parse_sources, default=argparse.SUPPRESS,
                             help=f"전달할 특징을 쉼표로 구분 ({', '.join(FEATURE_SOURCES)})")
            sub.add_argument("--feature-control", choices=FEATURE_CONTROLS, default=argparse.SUPPRESS,
                             help="같은 시각에 특징을 제공할 창 선택")
            sub.add_argument("--feature-norm", choices=FEATURE_NORMS, default=argparse.SUPPRESS,
                             help="특징 정규화 통계를 구할 구간 선택")
            sub.add_argument("--injection", choices=INJECTIONS, default=argparse.SUPPRESS,
                             help="투영한 센서 특징을 이득망에 전달하는 방식 (기본 film)")
            sub.add_argument("--joint", action="store_true", help="warmup 이후 센서도 교대 갱신")
            sub.add_argument("--pretrained", type=Path, help="같은 프로파일의 pretrain_selected.pt")
            sub.add_argument("--passes", type=int, default=1, help="전체 TRAIN 반복 수 (기본 %(default)s)")
            sub.add_argument("--rounds", type=int, help="전체 일정 중 실행할 처음 N개 round")
            sub.add_argument("--warmup", type=int, help="연계 학습의 이득 전용 round 수 (기본 100)")
            sub.add_argument("--validate-every", type=int, default=200, help="VAL 계산 간격 (기본 %(default)s round)")
    args = parser.parse_args()
    # 보정 NN을 쓰는 새 실행에서 자이로 방식을 생략하면 웹 서버와 같은 방식을 쓴다. 원시 센서 학습은 그대로 둔다.
    if args.command != "resume" and not hasattr(args, "gyro_nn") and (args.command == "pretrain" or args.sensor_nn):
        args.gyro_nn = NEW_REQUEST_GYRO_NN
    if any(hasattr(args, name) for name in ("gyro_dt_input", "initial_state", "start", "gyro_cnn_scale_deg_s", "attitude_scale_deg")):
        try:
            resolve_options(option_fields(vars(args)))
        except ValueError as exc:
            parser.error(str(exc))
        if hasattr(args, "gyro_dt_input") and args.command == "train" and not args.sensor_nn:
            parser.error(GyroTimeInputNeedsCNN.message)
    if args.command == "resume":
        config = json.loads((args.out / "config.json").read_bytes())
        threads, profile = config["threads"], config["dataset"]["profile"]
    else:
        threads, profile = args.threads, args.profile
    if threads < 1:
        parser.error("--threads는 1 이상이어야 합니다.")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = str(threads)

    from stage2_web.heldout_evaluation import evaluate_standalone
    from .data import DEFAULT_CACHE_MIB, TrainingData
    from .runner import DEFAULT_PRETRAIN_UPDATES, pretrain, resume_training, train

    if args.command == "resume":
        runtime = config["resume_history"][-1] if config.get("resume_history") else config
        cache_mib = runtime.get("cache_mib")
        if cache_mib is None:
            cache_mib = DEFAULT_CACHE_MIB
            print(f"이전 실행에 캐시 상한 기록이 없어 현재 기본값 {cache_mib} MiB로 재개합니다.", file=sys.stderr)
    else:
        cache_mib = DEFAULT_CACHE_MIB if args.cache_mib is None else args.cache_mib
    ds = TrainingData(args.dataset, profile, cache_mib=cache_mib)
    print(f"{profile} · CPU 스레드 {threads} · 창 캐시 {ds.cache_windows}개 (상한 {cache_mib} MiB)",
          file=sys.stderr, flush=True)
    if args.command == "resume":
        result = resume_training(ds, args.out)
    else:
        updates = DEFAULT_PRETRAIN_UPDATES if args.pretrain_updates is None else args.pretrain_updates
        common = dict(threads=threads, batch=args.batch, options=option_fields(vars(args)),
                      on_pretrain_record=partial(_print_pretrain_record, updates))
        if args.command == "pretrain":
            selected = pretrain(ds, args.out, **common, pretrain_updates=updates)
            evaluation = evaluate_standalone(args.dataset, args.out)
            print(selected, flush=True)
            print(json.dumps(evaluation, ensure_ascii=False), flush=True)
            return
        result = train(ds, args.out, args.sensor_nn, args.features, args.joint, **common,
                       pretrained=args.pretrained, pretrain_updates=args.pretrain_updates,
                       rounds=args.rounds, passes=args.passes, warmup=args.warmup,
                       validate_every=args.validate_every)
    if result["best_round"] is None:
        print("warmup 이후 선택 가능한 VAL round가 없어 best.pt를 생성하지 않았습니다.", file=sys.stderr, flush=True)
    else:
        evaluation = evaluate_standalone(args.dataset, args.out)
        print(json.dumps(evaluation, ensure_ascii=False), flush=True)
    print(json.dumps({k: result[k] for k in ("rounds", "best_round", "best_rms_deg")}), flush=True)


if __name__ == "__main__":
    main()
