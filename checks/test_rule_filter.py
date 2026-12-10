"""규칙 배율의 창별 결정이 실제 체크포인트의 측정 이득과 재생 기록에 적용되는지 검사한다."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from checks.compare_options_fixture import PROFILE, _dataset
from srcs.configs.paths import StorageLayout, current_layout, set_layout
from srcs.datasets import to_run_input
from srcs.filters.split_filter import run_split_window
from srcs.filters.split_gain import build_gain
from srcs.sensors.calibration import build_sensor
from srcs.sensors.gyro_nn import GYRO_HISTORY_SAMPLES
from srcs.training.rule_gate import checks, gyro_turn
from stage2_web.experiment_metrics import evaluate_window
from stage2_web.filter_data import prepare_window
from stage2_web.filter_internals import _replay
from stage2_web.filter_options import parse_filter_config
from stage2_web.stage9_checkpoints import get_stage9_run, stage9_models


class RuleFilter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        cls.layout = StorageLayout(root / "runtime", root / "state", training=root / "training")
        cls.addClassCleanup(set_layout, current_layout())
        set_layout(cls.layout)
        dataset = root / "data"
        _dataset(dataset, 84, ["TRAIN", "TRAIN"], rotating=True, first=1)
        manifest = json.loads((dataset / "manifest.json").read_bytes())
        cls.windows = []
        for index, spike in enumerate((66, 73)):
            folder, cls.manifest = prepare_window(dataset, manifest, PROFILE, index)
            path = folder / f"{PROFILE}.npz"
            with np.load(path) as saved:
                arrays = dict(saved)
            arrays["mag_raw_uT"][spike, 0] += 90
            np.savez(path, **arrays)
            cls.windows.append(folder)

        norm = dict(gyro_nn="affine", gyro_S_inv=np.eye(3).tolist(), gyro_b=[0.001, -0.002, 0.0005],
                    mmean=[0.] * 3, mstd=[1.] * 3, affine_C=np.eye(3).tolist(), affine_d=[-0.3] * 3,
                    fieldscale=32., alpha=0.4)
        cls.rule = dict(d1_uT=12., d3_uT=12.)
        cls.params = {}
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(211)
            for name in ("raw60", "direct", "calibrated60", "cnn"):
                start = "raw60" if name == "cnn" else name
                model_norm = norm
                if name == "cnn":
                    model_norm = dict(norm, gyro_nn="affine_cnn", gyro_u_scale=[0.02]*3, gyro_u_cap=[0.01]*3)
                sensor = build_sensor(model_norm)
                folder = cls.layout.runs / name
                folder.mkdir(parents=True)
                options = dict(start=start, gyro_nn=model_norm["gyro_nn"], injection="shift", feature_sources=["mag_check"])
                gain = build_gain(model_norm, context=True, options=options)
                with torch.no_grad():
                    for head in (gain.split.l2, gain.split.l4):
                        head[-1].weight.normal_(std=0.1)
                    if name == "cnn":
                        sensor.gyro.cnn[-1].weight.normal_(std=0.07)
                        for axis in sensor.mag.axes:
                            axis.output.weight[0].normal_(std=0.04)
                        gain.split.mod_m.weight.normal_(std=0.05)
                cfg = dict(**options, sensor_nn=True, features=True, joint=False, rounds=1, pretrain_updates=1,
                           window_s=84, dataset=dict(profile=PROFILE, manifest_sha256="a"*64, split_sha256="b"*64))
                (folder / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
                torch.save(dict(round=1, norm=model_norm, options=options, gain=gain.state_dict(),
                                sensor=sensor.state_dict()), folder / "best.pt")
                run = get_stage9_run(name)
                cls.params[name] = dict(stage9_run=name, stage9_sha256=run.checkpoint_sha256, initial=start)

    def test_evaluation_and_replay(self):
        for start, first in (("direct", 0), ("raw60", 60), ("calibrated60", 60)):
            with self.subTest(start=start):
                params = self.params[start]
                config = dict(params, rule_gate=self.rule)
                _, plain = evaluate_window(self.windows[0], self.manifest, params, first)
                _, gated = evaluate_window(self.windows[0], self.manifest, config, first)
                replay = _replay(self.windows[0], self.manifest, parse_filter_config(config, 84), False, self.layout)
                np.testing.assert_array_equal(gated["q_est_wxyz"], replay["q_est_wxyz"])
                np.testing.assert_array_equal(plain["q_est_wxyz"][:66], gated["q_est_wxyz"][:66])
                expected = np.ones(84)
                expected[66:77] = 0
                np.testing.assert_array_equal(replay["gain_factor"], expected[first:])
                self.assertGreater(np.max(np.abs(plain["q_est_wxyz"][66] - gated["q_est_wxyz"][66])), 0)

    @torch.no_grad()
    def test_gain_and_batched_windows(self):
        for name in ("raw60", "cnn"):
            with self.subTest(model=name):
                self.compare_windows(*stage9_models(get_stage9_run(name)))

    def compare_windows(self, sensor, gain):
        windows = [to_run_input(folder, PROFILE) for folder in self.windows]
        individual = [run_split_window(data, self.manifest["profile_sigmas"][PROFILE], gain, sensor=sensor,
                                       initial="raw60", trace=True, rule_gate=self.rule) for data in windows]
        for result in individual:
            trace = result["trace"]
            closed = trace["gain_factor"][:, 0] == 0
            self.assertTrue(closed.any() and (~closed).any())
            self.assertTrue(np.any(trace["gain_rad_per_uT"][~closed]))
            self.assertFalse(np.any(trace["gain_rad_per_uT"][closed]))
            np.testing.assert_array_equal(trace["qpost"][closed], trace["qprior"][closed])

        def batch(key, offset):
            return torch.from_numpy(np.stack([data[key][offset:] for data in windows]))

        history = min(GYRO_HISTORY_SAMPLES, 600)
        outputs = sensor.outputs(batch("gyro_raw_rad_s", 600 - history), batch("mag_raw_uT", 60),
                                 active_start=history, return_hidden=False, details=True)
        field = batch("B_I_uT", 60)
        closed = checks(outputs.mag, field, gyro_turn(outputs.gyro),
                        (self.rule["d1_uT"], self.rule["d3_uT"]), first=0,
                        mag_dt_s=torch.ones_like(field[..., 0]))["closed"]
        state = gain.initial_state(np.stack([r["initial"]["q60"] for r in individual]))
        _, q, trace = gain(state, outputs.gyro, outputs.mag, field, trace=True, outputs=outputs, mag_dt_s=field.new_ones(field.shape[:2]),
                           rule_weights=(~closed).to(field))
        weights = torch.cat([r["gain_factor"] for r in trace], dim=1).numpy()
        self.assertFalse(np.array_equal(weights[0], weights[1]))
        for i, result in enumerate(individual):
            np.testing.assert_array_equal(weights[i], result["trace"]["gain_factor"][:, 0])
            np.testing.assert_array_equal(q[i].numpy(), result["qhat_wxyz"][60:])


if __name__ == "__main__":
    unittest.main()
