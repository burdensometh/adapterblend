"""Reproducible benchmark comparing low-rank and explicit materialization paths."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from adapterblend.compose.materialize import materialize
from adapterblend.model.graph import BaseModel
from adapterblend.routing.binding import RequestBinding
from adapterblend.runtime.cache import NumericCache
from adapterblend.runtime.executor import execute_one


@dataclass(frozen=True)
class BenchmarkResult:
    requests: int
    low_rank_seconds: float
    cached_low_rank_seconds: float
    materialize_seconds: float
    explicit_seconds: float
    checksum: float

    def as_payload(self) -> dict[str, object]:
        return {
            "requests": self.requests,
            "low_rank_seconds": self.low_rank_seconds,
            "cached_low_rank_seconds": self.cached_low_rank_seconds,
            "materialize_seconds": self.materialize_seconds,
            "explicit_seconds": self.explicit_seconds,
            "checksum": self.checksum,
        }


def _timed(operation: Callable[[], float], repeats: int) -> tuple[float, float]:
    started = time.perf_counter()
    checksum = 0.0
    for _ in range(repeats):
        checksum += operation()
    return time.perf_counter() - started, checksum


def benchmark_binding(
    model: BaseModel,
    binding: RequestBinding,
    *,
    repeats: int = 100,
) -> BenchmarkResult:
    if repeats <= 0:
        raise ValueError("benchmark repeats must be positive")

    def low_rank() -> float:
        return sum(execute_one(model, binding).output)

    low_rank_seconds, checksum = _timed(low_rank, repeats)
    cache = NumericCache(4)

    def cached() -> float:
        return sum(execute_one(model, binding, cache).output)

    cached_seconds, cached_checksum = _timed(cached, repeats)
    started = time.perf_counter()
    explicit_model = materialize(model, binding.composition.resolved)
    materialize_seconds = time.perf_counter() - started

    def explicit() -> float:
        return sum(explicit_model.run(binding.input_vector))

    explicit_seconds, explicit_checksum = _timed(explicit, repeats)
    if abs(checksum - cached_checksum) > 1e-8 or abs(checksum - explicit_checksum) > 1e-8:
        raise AssertionError("benchmark paths produced different checksums")
    return BenchmarkResult(
        requests=repeats,
        low_rank_seconds=low_rank_seconds,
        cached_low_rank_seconds=cached_seconds,
        materialize_seconds=materialize_seconds,
        explicit_seconds=explicit_seconds,
        checksum=checksum,
    )
