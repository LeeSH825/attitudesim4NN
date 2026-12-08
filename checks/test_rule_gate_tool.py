"""작은 체크포인트와 저장된 배열로 규칙 대조 명령의 입출력을 확인한다."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from checks.check_gate_web_tools import check_rule
from checks.compare_options_fixture import _dataset, PROFILE
from srcs.datasets.metadata import sha256_file, write_json
from srcs.filters.split_gain import build_gain
from srcs.sensors.calibration import build_sensor


def training_files(training):
    member = training / "member"
    _, (record,) = _dataset(member, 72, ["TRAIN"], False)
    prepared = training / "disturbed_training/prepared/input"
    prepared.mkdir(parents=True)
    train = list(range(630))
    lock = dict(train=train, valid=[], test=[], guard=[], validation_selection_ids=[], window_s=72)
    write_json(prepared / "split_lock.json", lock)
    manifest = json.loads((member / "manifest.json").read_bytes())
    manifest["profile_sigmas"]["BNO086_RAW_REFERENCE"] = manifest["profile_sigmas"][PROFILE]
    record["profiles"]["BNO086_RAW_REFERENCE"] = record["profiles"][PROFILE]
    manifest.update(records=[dict(record, id=i, source_dataset="member") for i in train],
                    split_sha256=sha256_file(prepared / "split_lock.json"))
    write_json(prepared / "manifest.json", manifest)
    write_json(prepared / "member_roots.json", {"member": str(member)})
    # 보정 자기장이 항상 0인 센서에서는 d1이 기준장 크기이고 d3은 0이다.
    norm = dict(gmean=[0.] * 3, gstd=[1.] * 3, gyro_cap_rad_s=.1, mmean=[0.] * 3, mstd=[1.] * 3,
                affine_C=torch.zeros(3, 3), affine_d=[0.] * 3, fieldscale=30., alpha=1.)
    with torch.random.fork_rng(devices=[]):
        gain = build_gain(norm)
        sensor = build_sensor(norm)
        checkpoint = dict(norm=norm, sensor=sensor.state_dict(), gain=gain.state_dict())
    with np.load(member / record["field"]) as field:
        threshold = np.linalg.norm(field["B_I_uT"][61:], axis=1).max()
    return checkpoint, threshold


def validation_files(experiment, name, threshold):
    inputs, evaluated = experiment / "streams" / name, experiment / "eval" / name
    inputs.mkdir(parents=True)
    evaluated.mkdir(parents=True)
    log = experiment / "logs" / f"eval_{name}_rule.log"
    log.write_text(f"[   1.0 s] rule thresholds (30 clean TRAIN): d1={threshold:.8g} d3=0 uT "
                   "HOLD=10 GROW=0.05 MAX_CLOSED=180 ALPHA=0.3\n", encoding="utf-8")
    versions = ("clean", "late", "early")
    streams = {"ids": [7, 9]}
    weights = np.ones((3, 2, 85))
    weights[:, :, :61] = 0
    for i, version in enumerate(versions):
        mag = np.zeros((2, 85, 3))
        turn = np.zeros((2, 85, 4))
        turn[:, :, 0] = 1
        if i:
            t = 70 if version == "late" else 61
            mag[i - 1, t, 0] = 1
            weights[i, i - 1, t:t + 11] = 0.01
        streams.update({f"{version}_mag": mag, f"{version}_field": np.zeros_like(mag), f"{version}_turn": turn})
    np.savez(inputs / "valid.npz", **streams)
    np.savez(evaluated / "rule.npz", versions=versions, ids=streams["ids"], first=60, w=weights)


class RuleGateToolTests(unittest.TestCase):
    def test_checkpoint_member_roots_logs_and_three_validation_streams(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as tmp:
            training, experiment = Path(tmp) / "training", Path(tmp) / "experiment"
            (experiment / "logs").mkdir(parents=True)
            checkpoint, threshold = training_files(training)
            for profile in ("BNO", "MTi"):
                for seed in (11, 13):
                    name = f"{profile}_s{seed}"
                    model = training / "mag_gate" / "runs" / ("na_" + name) / "model"
                    model.mkdir(parents=True)
                    torch.save(checkpoint, model / "best.pt")
                    validation_files(experiment, name, threshold)
            for all_seeds, count in ((False, 2), (True, 4)):
                out = StringIO()
                with redirect_stdout(out):
                    check_rule(SimpleNamespace(training=training, experiment=experiment, threads=1, all=all_seeds))
                self.assertEqual(out.getvalue().count("닫힌 초 일치"), count)


if __name__ == "__main__":
    unittest.main()
