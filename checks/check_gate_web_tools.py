"""실험 폴더의 기록과 앱의 자력계 배율 학습 결과를 대조한다."""

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np
import torch

from srcs.attitude.quaternion import qangle
from srcs.filters.split_filter import trusted_acquisition
from srcs.training.mag_gate_pretraining import fit_mag_gate
from srcs.filters.split_gain import load_gain
from srcs.sensors.calibration import load_sensor
from srcs.training.data import TrainingData
from srcs.training.rule_gate import FIRST, checks, fit_rule


def _stream(path, prefix):
    with np.load(path, allow_pickle=False) as arrays:
        mag, field, turn, size = (arrays[prefix + key] for key in ("mag", "field", "turn", "size"))
        # 대조할 실험 기록은 정수 초에 저장된 1 Hz 자료다.
        return mag, field, turn, np.ones_like(size, dtype=np.float64), size


def check_pretrain(args):
    folder = args.experiment / "streams" / "MTi_s11"
    gates = args.experiment / "gates"
    train = _stream(folder / "train.npz", "dist_")
    selection = _stream(folder / "sel.npz", "")
    scales = json.loads((gates / "scales_MTi_s11.json").read_bytes())["train"]
    reference = json.loads((gates / "B_form1_MTi_s11.json").read_bytes())
    expected_history = reference["history"]
    maximum = {"train_loss": 0., "selection_loss": 0., "parameters": 0.}

    def compare(row):
        cycle = row["cycle"]
        if cycle > len(expected_history):
            raise ValueError(f"앱 학습이 실험의 마지막 주기({len(expected_history)})를 넘었습니다.")
        expected = expected_history[cycle - 1]
        if expected["cycle"] != cycle or row["parameters"].keys() != expected["parameters"].keys():
            raise ValueError(f"{cycle}주기의 번호 또는 계수 이름이 다릅니다.")
        pairs = [(key, key, row[key], expected[key]) for key in ("train_loss", "selection_loss")]
        pairs.extend(("parameters", key, row["parameters"][key], target)
                     for key, target in expected["parameters"].items())
        for group, key, actual, target in pairs:
            np.testing.assert_allclose(actual, target, rtol=0, atol=1e-12, err_msg=f"{cycle}주기 {key}")
            maximum[group] = max(maximum[group], float(np.abs(np.asarray(actual) - target).max()))
        print(f"{cycle}/{len(expected_history)}주기 일치, 지금까지 최대 절대 차이 {max(maximum.values()):.4g}", flush=True)

    torch.set_num_threads(args.threads)
    _, source, history = fit_mag_gate(train, selection, form="log_linear", seed=11, scales=scales, on_cycle=compare)
    if (len(history), source["best_cycle"]) != (len(expected_history), reference["source"]["best_cycle"]):
        raise ValueError(f"주기 수 또는 선택 주기가 다릅니다. 앱 {len(history)}주기, 선택 {source['best_cycle']}주기")
    print(f"선택 {source['best_cycle']}주기, 최대 절대 차이 {json.dumps(maximum, ensure_ascii=False)}")


def _check_rule_case(experiment, training, short, seed, ds):
    name = f"{short}_s{seed}"
    checkpoint = training / "mag_gate" / "runs" / f"na_{name}" / "model" / "best.pt"
    fit = fit_rule(load_gain(checkpoint), load_sensor(checkpoint), ds)
    train = sorted(ds.ids("TRAIN"))
    if (len(train), fit["N"], fit["k"]) != (630, 630, 21) or fit["window_ids"] != train[::21][:30]:
        raise ValueError(f"{name}: 교란 없는 TRAIN 창 수·간격 또는 고른 창 번호가 다릅니다.")
    thresholds = (fit["d1_uT"], fit["d3_uT"])
    log = (experiment / "logs" / f"eval_{name}_rule.log").read_text(encoding="utf-8-sig")
    matches = re.findall(r"rule thresholds \(30 clean TRAIN\): d1=(\S+) d3=(\S+) uT", log)
    if len(matches) != 1:
        raise ValueError(f"{name}: 기록에서 임계값 한 쌍을 찾지 못했습니다.")
    np.testing.assert_allclose(thresholds, tuple(map(float, matches[0])), rtol=1e-7, atol=0,
                               equal_nan=False, err_msg=f"{name} 임계값")
    with (np.load(experiment / "streams" / name / "valid.npz", allow_pickle=False) as streams,
          np.load(experiment / "eval" / name / "rule.npz", allow_pickle=False) as reference):
        versions = ("clean", "late", "early")
        np.testing.assert_array_equal(reference["versions"], versions)
        np.testing.assert_array_equal(reference["ids"], streams["ids"])
        weights = reference["w"]
        if (reference["first"].item() != FIRST or weights.ndim != 3 or weights.shape[0] != len(versions)
                or weights.shape[1] != len(streams["ids"]) or weights.shape[2] <= FIRST + 1
                or not np.isfinite(weights).all()):
            raise ValueError(f"{name}: 저장한 배율의 창 수, 추적 시간 또는 값이 올바르지 않습니다.")
        for index, version in enumerate(versions):
            inputs = (streams[f"{version}_{key}"] for key in ("mag", "field", "turn"))
            closed = checks(*inputs, thresholds, mag_dt_s=np.ones(weights.shape[1:]))["closed"].numpy()
            np.testing.assert_array_equal(closed[:, FIRST + 1:], weights[index, :, FIRST + 1:] < 0.5,
                                          err_msg=f"{name} {version} 닫힌 초")
    print(f"{name}: TRAIN 630창 중 30개, 임계값 d1={thresholds[0]:.8g}, d3={thresholds[1]:.8g} µT, "
          "clean·late·early 닫힌 초 일치", flush=True)


def check_rule(args):
    torch.set_num_threads(args.threads)
    root = args.training / "disturbed_training" / "prepared" / "input"
    roots = json.loads((root / "member_roots.json").read_bytes())
    for short, profile in (("BNO", "BNO086_RAW_REFERENCE"), ("MTi", "MTI2_COMMON_SPEC")):
        ds = TrainingData(root, profile, member_roots=roots)
        for seed in (11, 13) if args.all else (11,):
            _check_rule_case(args.experiment, args.training, short, seed, ds)


def check_start(args):
    torch.set_num_threads(args.threads)
    stage = args.experiment / "stage2"
    # 실험 자료와 원본 도구는 읽기만 한다.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(stage / "tools"))
    from evaluate import validation_data
    from common2 import OFFSET, PLATES

    name = f"{args.sensor}_s{args.seed}"
    sensor = load_sensor(stage / "runs" / f"R1_{name}" / "model" / "best.pt").eval()
    gate = torch.load(args.experiment / "gates" / f"B_form1_{name}.pt", map_location="cpu", weights_only=True)
    if gate["kind"] != "mag_gate" or gate["form"] != 1:
        raise ValueError("시작용 배율에는 꼴 1 파일이 필요합니다.")
    start_gate = {**gate["state"], **gate["scales"], **gate["constants"]}
    reference = json.loads((args.experiment / "design_check" / f"acq_gate_{name}.json").read_bytes())
    ds, ids, _, _ = validation_data(args.sensor)
    np.testing.assert_array_equal(ids, reference["ids"])
    if len(ids) != 45:
        raise ValueError("실험 기록에 검증 창 45개가 필요합니다.")
    for k in (0, 2):
        plate = PLATES[k]
        expected = reference[plate]["gate1"]
        fallback_count, maximum = 0, 0.
        for base, stop, error in zip(ids, expected["stop"], expected["err_stop"], strict=True):
            wid = k * OFFSET + base
            result = trusted_acquisition(ds.measurements(wid), ds.sigmas, sensor, start_gate)
            if result["T"] != stop or result["fallback_all"] != bool(np.isnan(error)):
                raise AssertionError(f"{name} {plate} 창 {base}: 시작 시각 또는 모든 초 대체 여부가 다릅니다.")
            fallback_count += result["fallback_all"]
            if not result["fallback_all"]:
                actual = np.rad2deg(qangle(result["q_T"], ds.window(wid)["q_true_wxyz"][stop]))
                np.testing.assert_allclose(actual, error, rtol=0, atol=1e-9, equal_nan=False,
                                           err_msg=f"{name} {plate} 창 {base} 시작 오차")
                maximum = max(maximum, abs(actual - error))
        print(f"{name} {plate}: {len(ids)}개 창 시작 시각 일치, 시작 오차 차이 최대 {maximum:.12g}도, "
              f"모든 초로 시작한 창 {fallback_count}개", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pretrain = commands.add_parser("pretrain", help="꼴 1, 시드 11의 배율 사전학습을 대조합니다.")
    pretrain.add_argument("experiment", type=Path, help="gate_learning 실험 폴더")
    pretrain.add_argument("--threads", type=int, choices=(1, 2), default=1, help="CPU 스레드 수")
    pretrain.set_defaults(check=check_pretrain)
    rule = commands.add_parser("rule", help="규칙 배율의 학습 창, 임계값과 검증 창의 닫힌 초를 대조합니다.")
    rule.add_argument("experiment", type=Path, help="gate_learning 실험 폴더")
    rule.add_argument("training", type=Path, help="calib_feature_20261204 학습 자료 폴더")
    rule.add_argument("--all", action="store_true", help="BNO·MTi의 시드 11과 13을 모두 대조합니다.")
    rule.add_argument("--threads", type=int, choices=(1, 2), default=1, help="CPU 스레드 수")
    rule.set_defaults(check=check_rule)
    start = commands.add_parser("start", help="믿을 초 60개 시작의 창별 시작 시각과 자세를 대조합니다.")
    start.add_argument("experiment", type=Path, help="gate_learning 실험 폴더")
    start.add_argument("sensor", choices=("BNO", "MTi"))
    start.add_argument("seed", type=int)
    start.add_argument("--threads", type=int, choices=(1, 2), default=2, help="CPU 스레드 수")
    start.set_defaults(check=check_start)
    args = parser.parse_args()
    args.check(args)


if __name__ == "__main__":
    main()
