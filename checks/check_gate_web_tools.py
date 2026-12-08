"""실험 폴더의 기록과 앱의 자력계 배율 학습 결과를 대조한다."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from srcs.training.mag_gate_pretraining import fit_mag_gate


def _stream(path, prefix):
    with np.load(path, allow_pickle=False) as arrays:
        return tuple(arrays[prefix + key] for key in ("mag", "field", "turn", "size"))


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pretrain = commands.add_parser("pretrain", help="꼴 1, 시드 11의 배율 사전학습을 대조합니다.")
    pretrain.add_argument("experiment", type=Path, help="gate_learning 실험 폴더")
    pretrain.add_argument("--threads", type=int, choices=(1, 2), default=1, help="CPU 스레드 수")
    pretrain.set_defaults(check=check_pretrain)
    args = parser.parse_args()
    args.check(args)


if __name__ == "__main__":
    main()
