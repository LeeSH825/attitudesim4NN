"""Versions used to interpret CPU training results across runs."""
import platform


def platform_info():
    import torch

    return {"platform": platform.platform(), "python": platform.python_version(),
            "torch": str(torch.__version__), "cpu_capability": torch.backends.cpu.get_cpu_capability()}
