"""Timing and latency measurement utilities."""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from statistics import mean, stdev
from typing import Any


@dataclass
class Timer:
    """High-resolution timer for measuring latency."""

    _start: float = field(default_factory=time.perf_counter, init=False)
    _end: float | None = field(default=None, init=False)
    _laps: list[float] = field(default_factory=list, init=False)

    def start(self) -> Timer:
        """Start or restart the timer."""
        self._start = time.perf_counter()
        self._end = None
        return self

    def stop(self) -> float:
        """Stop the timer and return elapsed milliseconds."""
        self._end = time.perf_counter()
        return self.elapsed_ms

    def lap(self) -> float:
        """Record a lap time and return elapsed milliseconds since last lap/start."""
        now = time.perf_counter()
        last = self._laps[-1] if self._laps else self._start
        lap_ms = (now - last) * 1000
        self._laps.append(now)
        return lap_ms

    @property
    def elapsed_ms(self) -> float:
        """Return elapsed time in milliseconds."""
        end = self._end or time.perf_counter()
        return (end - self._start) * 1000

    @property
    def elapsed_s(self) -> float:
        """Return elapsed time in seconds."""
        return self.elapsed_ms / 1000


@contextmanager
def measure_latency() -> Timer:
    """Context manager for measuring block latency."""
    timer = Timer().start()
    try:
        yield timer
    finally:
        timer.stop()


@asynccontextmanager
async def measure_async_latency() -> Timer:
    """Async context manager for measuring latency."""
    timer = Timer().start()
    try:
        yield timer
    finally:
        timer.stop()


class LatencyTracker:
    """Track latency statistics across multiple operations."""

    def __init__(self):
        self._latencies: list[float] = []

    def add(self, latency_ms: float):
        """Add a latency measurement."""
        self._latencies.append(latency_ms)

    def add_timer(self, timer: Timer):
        """Add a timer's elapsed time."""
        self.add(timer.elapsed_ms)

    def stats(self) -> dict[str, float]:
        """Return latency statistics."""
        if not self._latencies:
            return {}

        sorted_latencies = sorted(self._latencies)
        n = len(sorted_latencies)

        return {
            "count": n,
            "mean_ms": mean(sorted_latencies),
            "median_ms": sorted_latencies[n // 2],
            "p50_ms": sorted_latencies[int(n * 0.50)],
            "p90_ms": sorted_latencies[int(n * 0.90)],
            "p95_ms": sorted_latencies[int(n * 0.95)],
            "p99_ms": sorted_latencies[int(n * 0.99)],
            "min_ms": min(sorted_latencies),
            "max_ms": max(sorted_latencies),
            "stdev_ms": stdev(sorted_latencies) if n > 1 else 0.0,
        }

    def reset(self):
        """Clear all measurements."""
        self._latencies.clear()


async def gather_with_latency(*coros) -> tuple[list[Any], LatencyTracker]:
    """Run coroutines concurrently and track individual latencies."""
    tracker = LatencyTracker()

    async def timed(coro):
        timer = Timer().start()
        result = await coro
        tracker.add_timer(timer)
        return result

    results = await asyncio.gather(*[timed(c) for c in coros])
    return results, tracker
