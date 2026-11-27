"""CPU allocation for independent attitude-filter window evaluations."""

import os


def worker_limits():
    # Respect the process CPU allowance on Python versions that expose it.
    logical = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    return {"default_workers": min(6, logical), "max_workers": logical}


def parse_worker_count(value):
    limits = worker_limits()
    if value is None:
        value = limits["default_workers"]
    maximum = limits["max_workers"]
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f"동시 평가 프로세스 수는 1~{maximum} 사이 정수여야 합니다.")
    return value
