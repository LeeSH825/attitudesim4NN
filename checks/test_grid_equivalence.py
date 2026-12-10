"""기존 격자에서 기준 코드의 학습 기록과 필터 출력을 비트 단위로 대조한다."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch


def comparable(value):
    if isinstance(value, dict):
        return {k: comparable(v) for k, v in value.items() if k != "code_sha256"}
    if isinstance(value, (tuple, list)):
        return tuple(map(comparable, value))
    if isinstance(value, np.ndarray):
        return (str(value.dtype), value.shape, value.tobytes())
    if isinstance(value, np.generic):
        return comparable(np.asarray(value))
    return value


def capture(dataset, out):
    from checks.compare_options_fixture import PROFILE
    from srcs.filters.mag_gate import MagGate
    from srcs.filters.sensor_nn_mekf import run_sensor_nn_mekf
    from srcs.filters.split_filter import run_split
    from srcs.filters.split_gain import build_gain
    from srcs.filters.tracking import run_mekf_window, run_raw60_mekf
    from srcs.sensors.calibration import build_sensor
    from srcs.training.data import TrainingData, calibrated_acquisition, fit_norm, make_batch
    from srcs.training.runner import train
    from stage2_web.valid_evaluation import _measure, _web_data

    torch.set_num_threads(1)
    torch.manual_seed(24)
    out.mkdir()
    ds = TrainingData(dataset, PROFILE)
    norm = fit_norm(ds)
    sensor = build_sensor(norm)
    gain = build_gain(norm, context=True)
    gated = build_gain(norm, mag_gate=MagGate("log_linear", scales=(1., 2.)))
    gain.start_gate = MagGate("log_linear", scales=(1., 2.)).state_dict()
    gain.start_gate["u"].zero_()
    w = _web_data(ds.window(1))
    initial = dict(q0=w["q_true_wxyz"][0], b0=np.zeros(3), P0=np.eye(6) * .001)
    result = dict(batch=make_batch(ds, [0, 1], 60, 10), norm=norm,
                  direct=run_mekf_window(w, ds.sigmas, initial=initial, trace=True),
                  raw60=run_raw60_mekf(w, ds.sigmas, trace=True),
                  corrected=run_sensor_nn_mekf(w, ds.sigmas, sensor, trace=True))
    calibrated = calibrated_acquisition(w, ds.sigmas, sensor)
    for name, model, start, extra in (
            ("direct", gain, "direct", {}), ("raw", gain, "raw60", {}),
            ("calibrated", gain, calibrated, {}), ("trusted", gain, "trusted60", {}),
            ("gate", gated, "raw60", {}), ("rule", gain, "raw60", {"rule_gate": {"d1_uT": 1., "d3_uT": .5}})):
        result["split_" + name] = run_split(w, ds.sigmas, model, sensor, initial=start, trace=True, **extra)
    records = {i: dict(dataset_id="test", epoch_utc=str(i), intervals_s=[]) for i in range(4)}
    result["valid"] = _measure(ds, ds.ids("VALID"), records, gain=gain, sensor=sensor, norm=norm, folder=out)
    for path in out.glob("*.npz"):
        with np.load(path) as archive:
            result[path.name] = dict(archive)
    train(ds, out / "train", sensor_nn=True, features=True, pretrain_updates=2, threads=1,
          batch=2, warmup=0, rounds=2, validate_every=1)
    for path in (out / "train").iterdir():
        if path.suffix == ".pt":
            result[path.name] = torch.load(path, map_location="cpu", weights_only=True)
        elif path.suffix == ".json":
            result[path.name] = json.loads(path.read_bytes())
        elif path.suffix == ".jsonl":
            result[path.name] = path.read_bytes()
    torch.save(comparable(result), out / "comparison.pt")


class GridEquivalence(unittest.TestCase):
    def test_training_tracking_and_validation(self):
        from checks.compare_default_training import compare_values
        from checks.stage0_runtime import BASE_COPIES
        from checks.compare_options_fixture import _dataset

        project = Path(__file__).resolve().parents[1]
        baseline = BASE_COPIES / "base-026e6cc"
        command = ("import runpy,sys; from pathlib import Path; "
                   "runpy.run_path(sys.argv[1])['capture'](Path(sys.argv[2]), Path(sys.argv[3]))")
        with TemporaryDirectory(dir=os.environ["TEMP"]) as scratch:
            root = Path(scratch)
            dataset = root / "data"
            _dataset(dataset, 80, ["TRAIN", "TRAIN", "VAL", "VAL", "TEST"], True)
            for code, output in ((baseline, "baseline"), (project, "current")):
                scratch_root = code / ".tmp"
                scratch_root.mkdir(exist_ok=True)
                with TemporaryDirectory(dir=scratch_root) as child_temp:
                    env = dict(os.environ, TEMP=child_temp, TMP=child_temp, TMPDIR=child_temp, PYTHONPATH="",
                               ORBIT_STUDIO_STATE_DIR=str(Path(child_temp) / "state"))
                    subprocess.run([sys.executable, "-B", "-c", command, __file__, str(dataset), str(root / output)],
                                   cwd=code, check=True, timeout=140, env=env)
            before, after = (torch.load(root / name / "comparison.pt", weights_only=True)
                             for name in ("baseline", "current"))
            from checks.compare_options_fixture import legacy_run_settings
            for key in ("config.json", "resume.pt", "pretrain_selected.pt"):
                cfg = after[key] if key == "config.json" else after[key]["config"]
                self.assertEqual(cfg.pop("run_settings"), legacy_run_settings(cfg, 1))
            mag_dt = after["batch"][0].pop("mag_dt_s")
            self.assertTrue(torch.equal(mag_dt, torch.ones(2, 10, dtype=torch.float64)))
            compare_values(before, after, "기존 격자")
