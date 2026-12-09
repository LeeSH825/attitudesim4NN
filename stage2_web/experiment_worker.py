"""Dedicated filter process with a single native thread and one active sensor window."""

from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys


from srcs.configs.paths import current_layout


class WorkerExited(RuntimeError):
    """A child process stopped before returning the current condition."""


class EvaluationProcess:
    def __init__(self, implementation):
        self.implementation = implementation
        self.process = None
        self.folder = None
        self.inputs = None

    def evaluate(self, folder, inputs, config, common_start, *, needs_torch):
        if self.process is None:
            env = current_layout().worker_env()
            # These runtimes read thread limits when first loaded in the process.
            for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                env[key] = "1"
            try:
                self.process = subprocess.Popen(
                    [sys.executable, "-B", "-m", "stage2_web.experiment_worker"], env=env,
                    cwd=Path(__file__).resolve().parent.parent, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except OSError as exc:
                raise WorkerExited(f"필터 계산 프로세스를 시작할 수 없습니다. {exc}") from exc
        request = {"config": config, "common_start": common_start, "needs_torch": needs_torch}
        if self.inputs is None:
            request["implementation"] = self.implementation
        if self.folder != folder or self.inputs is not inputs:
            request.update(folder=str(folder), inputs={k: v for k, v in inputs.items() if k != "records"})
        try:
            self.process.stdin.write(json.dumps(request, allow_nan=False).encode("utf-8") + b"\n")
            self.process.stdin.flush()
            self.folder, self.inputs = folder, inputs
            line = self.process.stdout.readline()
            if not line:
                raise EOFError
            result = json.loads(line)
            if "fatal" in result:
                raise WorkerExited(result["fatal"])
            if "error" in result:
                raise ValueError(result["error"])
            trace = self.process.stdout.read(result["trace_bytes"])
            if len(trace) != result["trace_bytes"]:
                raise EOFError
            return result["metrics"], trace
        except (EOFError, OSError, json.JSONDecodeError) as exc:
            raise WorkerExited("필터 계산 프로세스와의 연결이 끊겼습니다. 완료된 조건부터 이어서 평가할 수 있습니다.") from exc

    def close(self):
        if self.process is not None:
            try:
                self.process.stdin.close()
            except OSError:
                pass  # The child may have already exited.
            self.process.stdout.close()
            self.process.wait()


def main():
    output = sys.stdout.buffer
    sys.stdout = sys.stderr  # The pipe carries JSON records followed by a binary trace.
    import numpy as np
    from .experiment_metrics import evaluate_window
    from .experiments import _implementation_hash
    from .filter_analysis import EvaluationWindow, _filter_start, filter_settings
    from .filter_options import parse_filter_config

    torch_configured = False
    for line in sys.stdin.buffer:
        trace = b""
        try:
            request = json.loads(line)
            if "implementation" in request and _implementation_hash() != request["implementation"]:
                detail = "서버 시작 후 필터 구현이 변경되었습니다. 서버를 다시 시작하고 새 실험으로 평가하세요."
                output.write(json.dumps({"fatal": detail}).encode("utf-8") + b"\n")
                output.flush()
                return
            if "folder" in request:
                folder, inputs, prepared = Path(request["folder"]), request["inputs"], EvaluationWindow()
            if request["needs_torch"] and not torch_configured:
                import torch
                torch.set_num_threads(1)
                torch.set_num_interop_threads(1)
                torch_configured = True
            if request["common_start"] is None:
                config = parse_filter_config(request["config"], inputs["window_s"], manifest=inputs)
                settings = filter_settings(inputs, config=config)
                sigmas = dict(gyro_rad_s=settings["gyro_sigma_rad_s"], mag_uT=settings["mag_sigma_uT"])
                state = _filter_start(prepared.inputs(folder, config), sigmas, config, None, prepared)
                metrics = {"tracking_start_s": state["T"]}
            else:
                metrics, arrays = evaluate_window(folder, inputs, request["config"], request["common_start"],
                                                  prepared=prepared)
                buffer = BytesIO()
                np.savez_compressed(buffer, **arrays)
                trace = buffer.getvalue()
            result = {"metrics": metrics, "trace_bytes": len(trace)}
        except Exception as exc:
            result = {"error": str(exc) or type(exc).__name__}
        output.write(json.dumps(result, allow_nan=False).encode("utf-8") + b"\n")
        output.write(trace)
        output.flush()


if __name__ == "__main__":
    main()
