"""Capture one replay in its own interpreter, including optional PyTorch observations."""

from collections import defaultdict
from contextlib import ExitStack
from io import BytesIO
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import filter_analysis as analysis
from .filter_options import FilterConfig, RuleFilterConfig, SensorSelection


def _observations(stack, config, hidden, stride):
    values = defaultdict(list)
    if not config.calibrated and config.baseline != "split_kalmannet":
        return values

    import torch
    from srcs.filters import split_context
    from srcs.filters.split_gain import SplitGainNet
    from srcs.sensors.mag_nn import MagHNN

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    index = 0

    def observe(module, args, output):
        nonlocal index
        if isinstance(module, MagHNN):
            values["log_variance"].append(output[1][0].detach().cpu().numpy())
        elif hidden and isinstance(module, SplitGainNet):
            if index % stride == 0:
                for name, tensor in (("h1", output.h1), ("h2", output.h2), ("g1", output.g1),
                                     ("g2", output.g2), ("f1", args[0]), ("f2", args[1])):
                    values[name].append(tensor.detach().cpu().numpy().reshape(-1))
            index += 1

    if config.mag.model != "none" or (hidden and config.baseline == "split_kalmannet"):
        stack.enter_context(torch.nn.modules.module.register_module_forward_hook(observe))

    if config.baseline == "split_kalmannet" and config.film:
        original = split_context.context_blocks

        def record_blocks(*args, **kwargs):
            gyro, mag, window = original(*args, **kwargs)
            if "mag_check" in mag:
                values["mag_check"].append(mag["mag_check"][0].detach().cpu().numpy())
            return gyro, mag, window

        stack.enter_context(patch.object(split_context, "context_blocks", record_blocks))
    return values


def collect(folder, manifest, config, hidden):
    prepared = analysis.EvaluationWindow()
    stride = max(1, (manifest["window_s"] + 599) // 600)
    runner = analysis._FILTER_RUNNERS[config.baseline]
    run = None

    def record(*args, **kwargs):
        nonlocal run
        kwargs["trace"] = True
        run = runner(*args, **kwargs)
        return run

    with ExitStack() as stack:
        observed = _observations(stack, config, hidden, stride)
        # 이 요청 전용 프로세스에서 분석의 기존 초기화·실행 경로에 기록만 덧붙인다.
        stack.enter_context(patch.dict(analysis._FILTER_RUNNERS, {config.baseline: record}))
        analysis.analyze_window(folder, manifest, config=config, attitude_only=True, prepared=prepared)

    data = prepared.data
    trace = run["trace"]
    times = run["trace_mag_t_s"] if config.baseline == "mekf" else trace.get("time", np.empty(0))
    arrays = dict(time_s=times, attitude_time_s=data["mag_t_s"], q_est_wxyz=run["qhat_wxyz"])
    if not len(times):
        return arrays

    gain = np.rad2deg(trace["gain_rad_per_uT"])
    arrays.update(innovation_uT=trace["innovation_uT"], correction_deg=np.rad2deg(trace["correction_rad"]),
                  gain_diag_deg_per_uT=np.diagonal(gain, axis1=1, axis2=2),
                  gain_norm_deg_per_uT=np.linalg.norm(gain, axis=(1, 2)))
    if config.baseline == "mekf":
        sigma = np.rad2deg(np.sqrt(np.diagonal(trace["covariance_post"], axis1=1, axis2=2)))
        arrays.update(bias_deg_h=np.rad2deg(trace["bias_post_rad_s"]) * 3600,
                      attitude_std_deg=sigma[:, :3], bias_std_deg_h=sigma[:, 3:] * 3600)
    else:
        arrays.update({k: trace[k] for k in ("innovation_normalized", "projected_gyro", "projected_mag")})
        for key in ("gain_factor", "mag_gate_d1_uT", "mag_gate_d3_uT", "mag_gate_age_s"):
            if key in trace:
                arrays[key] = trace[key].reshape(-1)
        if "mag_check" in observed:
            arrays["mag_check"] = np.stack(observed["mag_check"])
        if hidden:
            arrays["hidden_time_s"] = times[::stride]
            for name in ("h1", "h2", "g1", "g2", "f1", "f2"):
                arrays["hidden_" + name] = np.stack(observed[name])

    positions = np.searchsorted(data["mag_t_s"], times)
    if config.gyro.model != "none":
        timing = analysis.window_timing(data)
        delta = data["gyro_raw_rad_s"] - run["gyro_used_rad_s"]
        if timing.legacy:
            correction = delta.reshape(-1, int(timing.nominal_hz), 3)[positions].mean(axis=1)
        else:
            correction = [delta[a:b].mean(axis=0) if a < b else np.full(3, np.nan)
                          for a, b in zip(np.maximum(timing.counts[positions], timing.history_count),
                                          timing.counts[positions + 1])]
        arrays["gyro_correction_deg_s"] = np.rad2deg(correction)
    if config.mag.model != "none":
        arrays["mag_correction_uT"] = (data["mag_raw_uT"] - run["mag_used_uT"])[positions]
        if "log_variance" in observed:
            logs = np.concatenate(observed["log_variance"])
            arrays["mag_variance_uT2"] = np.exp(logs[-len(times):])
    return arrays


def main():
    output = sys.stdout.buffer
    sys.stdout = sys.stderr
    try:
        job = json.load(sys.stdin.buffer)
        config = job["config"]
        for sensor in ("gyro", "mag"):
            config[sensor] = SensorSelection(**config[sensor])
        if config["q0"] is not None:
            config["q0"] = tuple(config["q0"])
        config_type = RuleFilterConfig if "rule_gate" in config else FilterConfig
        arrays = collect(Path(job["folder"]), job["manifest"], config_type(**config), job["hidden"])
        blob = BytesIO()
        np.savez_compressed(blob, **arrays)
        output.write(b"OK\n" + blob.getvalue())
    except Exception as exc:
        output.write(json.dumps({"error": str(exc) or type(exc).__name__}).encode("utf-8"))


if __name__ == "__main__":
    main()
