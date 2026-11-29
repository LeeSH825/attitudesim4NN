"""Node-wide FIFO reservations for generation, training and evaluation workers."""

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
import os
from threading import Condition
from time import monotonic


GENERATION_CPU = 1
GENERATION_MEMORY_MIB = 1024
TRAINING_OVERHEAD_MIB = 1024
EVALUATION_MEMORY_PER_WORKER_MIB = 512
REPLAY_CPU = 1
REPLAY_MEMORY_MIB = 512
REPLAY_TIMEOUT_S = 30


class ResourceExceedsBudget(ValueError):
    reason = "resource_exceeds_budget"

    def __init__(self):
        super().__init__("이 작업에 필요한 CPU 또는 메모리가 노드 전체 계산 예산을 초과합니다.")


class ReservationCancelled(ValueError):
    def __init__(self):
        super().__init__("계산 자원 예약 대기가 취소되었습니다.")


class ResourceUnavailable(TimeoutError):
    def __init__(self):
        super().__init__("계산 자원이 부족합니다. 잠시 후 다시 시도하세요.")


@dataclass(eq=False, frozen=True)
class _Request:
    kind: str
    local_id: str
    cpu: int
    memory_mib: int

    def owner(self):
        return {"kind": self.kind, "local_id": self.local_id}


class ResourceLedger:
    def __init__(self, cpu_total, memory_total_mib):
        if any(type(n) is not int or n < 1 for n in (cpu_total, memory_total_mib)):
            raise ValueError("노드의 CPU 및 메모리 계산 예산은 양의 정수여야 합니다.")
        self.cpu_total = cpu_total
        self.memory_total_mib = memory_total_mib
        self._held = {}
        self._queue = deque()
        self._changed = Condition()
        self._closing = False

    @classmethod
    def from_environment(cls):
        import psutil

        def budget(key, default):
            value = os.environ.get("ORBIT_STUDIO_CLUSTER_" + key)
            if value is None:
                return default
            if not value.isascii() or not value.isdecimal():
                raise ValueError("노드의 CPU 및 메모리 계산 예산은 양의 정수여야 합니다.")
            return int(value)

        return cls(budget("CPU_BUDGET", psutil.cpu_count(logical=True) or 1),
                   budget("MEMORY_BUDGET_MIB", psutil.virtual_memory().total * 4 // (5 * 1024**2)))

    def check(self, cpu, memory_mib):
        if any(type(n) is not int or n < 1 for n in (cpu, memory_mib)):
            raise ValueError("계산 자원 예약량은 양의 정수여야 합니다.")
        if cpu > self.cpu_total or memory_mib > self.memory_total_mib:
            raise ResourceExceedsBudget()

    def _free(self):
        return (self.cpu_total - sum(r.cpu for r in self._held),
                self.memory_total_mib - sum(r.memory_mib for r in self._held))

    def available(self, cpu, memory_mib):
        with self._changed:
            free_cpu, free_memory = self._free()
            return not self._closing and not self._queue and cpu <= free_cpu and memory_mib <= free_memory

    @contextmanager
    def reserve(self, kind, local_id, cpu, memory_mib, *, cancelled=None, timeout=None):
        self.check(cpu, memory_mib)
        request = _Request(kind, local_id, cpu, memory_mib)
        deadline = monotonic() + timeout if timeout is not None else None
        with self._changed:
            self._queue.append(request)
        try:
            while True:
                # Call owner code without holding the ledger lock. Owner cancellation
                # and monitoring may take their own locks before inspecting this ledger.
                if cancelled is not None and cancelled():
                    raise ReservationCancelled()
                with self._changed:
                    if self._closing:
                        raise ReservationCancelled()
                    free_cpu, free_memory = self._free()
                    if self._queue[0] is request and cpu <= free_cpu and memory_mib <= free_memory:
                        self._queue.popleft()
                        self._held[request] = None
                        self._changed.notify_all()
                        break
                    wait = None if deadline is None else deadline - monotonic()
                    if wait is not None and wait <= 0:
                        raise ResourceUnavailable()
                    if cancelled is not None:
                        wait = min(.25, wait) if wait is not None else .25
                    self._changed.wait(wait)
            yield
        finally:
            with self._changed:
                if request in self._held:
                    del self._held[request]
                else:
                    self._queue.remove(request)
                self._changed.notify_all()

    def _waiting(self, request):
        cpu, memory = self._free()
        return {**request.owner(), "cpu_needed": request.cpu, "memory_needed_mib": request.memory_mib,
                "cpu_free": cpu, "memory_free_mib": memory, "holders": [r.owner() for r in self._held]}

    def waiting_for(self, local_id):
        with self._changed:
            return next((self._waiting(r) for r in self._queue if r.local_id == local_id), None)

    def evaluation_workers(self):
        with self._changed:
            return sum(r.cpu for r in self._held if r.kind in ("evaluation", "sensor_replay"))

    def heartbeat(self):
        with self._changed:
            cpu, memory = self._free()
            return {"cpu_total": self.cpu_total, "cpu_reserved": self.cpu_total - cpu,
                    "memory_total_mib": self.memory_total_mib, "memory_reserved_mib": self.memory_total_mib - memory,
                    "waiting": [self._waiting(r) for r in self._queue]}

    def status(self):
        with self._changed:
            return {**self.heartbeat(), "holders": [r.owner() for r in self._held]}

    def close(self):
        with self._changed:
            self._closing = True
            self._changed.notify_all()

    @contextmanager
    def replay(self, lock, local_id):
        deadline = monotonic() + REPLAY_TIMEOUT_S
        self.check(REPLAY_CPU, REPLAY_MEMORY_MIB)
        if not lock.acquire(timeout=REPLAY_TIMEOUT_S):
            raise ResourceUnavailable()
        try:
            with self.reserve("sensor_replay", local_id, REPLAY_CPU, REPLAY_MEMORY_MIB,
                              timeout=max(0, deadline - monotonic())):
                yield
        finally:
            lock.release()
