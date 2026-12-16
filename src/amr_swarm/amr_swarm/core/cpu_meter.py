"""CPU time spent in coordination code, for benchmarks.

Every node spins a single-threaded executor, so the calling thread's CPU clock (``time.thread_time``) measures the
work done inside a callback and is not inflated when other processes compete for the CPU. Nested sections count
once. Middleware work outside the callbacks (message (de)serialization, discovery) is not included.
"""

from __future__ import annotations

import time


class CpuMeter:
    def __init__(self) -> None:
        self.total = 0.0   # CPU seconds
        self.calls = 0
        self._depth = 0
        self._t0 = 0.0

    def __enter__(self) -> "CpuMeter":
        if self._depth == 0:
            self._t0 = time.thread_time()
        self._depth += 1
        return self

    def __exit__(self, *exc) -> bool:
        self._depth -= 1
        if self._depth == 0:
            self.total += time.thread_time() - self._t0
            self.calls += 1
        return False

    def wrap(self, fn):
        """``fn`` with its CPU time counted (for ROS callbacks)."""
        def wrapped(*args, **kwargs):
            with self:
                return fn(*args, **kwargs)
        return wrapped


__all__ = ["CpuMeter"]
