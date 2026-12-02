"""Per-stage latency instrumentation for Phase-5 ablation reports.

``TimingRecorder`` collects wall-clock samples per stage; ``summary()`` returns
count/mean/p50/p95 so latency claims come with dispersion, not just a mean.
Zero deps: uses ``time.perf_counter`` and the stdlib ``statistics`` module.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from statistics import mean, median


@dataclass
class TimingRecorder:
    stages: dict[str, list[float]] = field(default_factory=dict)

    def record(self, stage: str, ms: float) -> None:
        self.stages.setdefault(stage, []).append(ms)

    @contextmanager
    def time(self, stage: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.record(stage, (time.perf_counter() - t0) * 1000.0)

    def summary(self) -> dict[str, dict[str, float]]:
        """Per stage: {n, mean_ms, p50_ms, p95_ms}. Empty stages give zeros."""
        return {stage: _summarize(times) for stage, times in self.stages.items()}


def _summarize(times: list[float]) -> dict[str, float]:
    n = len(times)
    if n == 0:
        return {"n": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
    sorted_t = sorted(times)
    p95_idx = min(int(n * 0.95), n - 1)
    return {
        "n": n,
        "mean_ms": mean(times),
        "p50_ms": median(times),
        "p95_ms": sorted_t[p95_idx],
    }
