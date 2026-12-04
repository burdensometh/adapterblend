"""Differential checks across low-rank, materialized, cached, and reordered paths."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from adapterblend.model.graph import BaseModel
from adapterblend.model.tensor import max_abs_difference
from adapterblend.routing.binding import RequestBinding
from adapterblend.routing.planner import plan_batch
from adapterblend.runtime.cache import NumericCache
from adapterblend.runtime.executor import execute_batch, execute_one

from .reference import explicit_reference


@dataclass(frozen=True)
class DifferentialCase:
    request_id: str
    direct_vs_explicit: float
    direct_vs_cached: float
    direct_vs_reordered: float

    @property
    def maximum_error(self) -> float:
        return max(self.direct_vs_explicit, self.direct_vs_cached, self.direct_vs_reordered)

    def as_payload(self) -> dict[str, object]:
        return {
            "request_id": self.request_id,
            "direct_vs_explicit": self.direct_vs_explicit,
            "direct_vs_cached": self.direct_vs_cached,
            "direct_vs_reordered": self.direct_vs_reordered,
            "maximum_error": self.maximum_error,
        }


def compare_paths(
    model: BaseModel,
    bindings: Iterable[RequestBinding],
) -> tuple[DifferentialCase, ...]:
    values = tuple(bindings)
    plan = plan_batch(values)
    direct = execute_batch(model, plan)
    cache = NumericCache(max(1, len(values)))
    execute_batch(model, plan, cache)
    cached = execute_batch(model, plan, cache)
    reversed_bindings = tuple(reversed(values))
    reversed_records = execute_batch(model, plan_batch(reversed_bindings))
    reordered = {
        (record.tenant, record.namespace, record.request_id): record
        for record in reversed_records
    }
    cases = []
    for binding, normal, from_cache in zip(values, direct, cached):
        explicit = explicit_reference(model, binding.composition.resolved, binding.input_vector)
        from_reordered = reordered[(binding.tenant, binding.namespace, binding.request_id)]
        cases.append(
            DifferentialCase(
                request_id=binding.scoped_id,
                direct_vs_explicit=max_abs_difference(normal.output, explicit),
                direct_vs_cached=max_abs_difference(normal.output, from_cache.output),
                direct_vs_reordered=max_abs_difference(normal.output, from_reordered.output),
            )
        )
    return tuple(cases)


def assert_equivalent(
    model: BaseModel,
    bindings: Iterable[RequestBinding],
    *,
    tolerance: float = 1e-12,
) -> tuple[DifferentialCase, ...]:
    cases = compare_paths(model, bindings)
    failures = [case for case in cases if case.maximum_error > tolerance]
    if failures:
        summary = ", ".join(
            f"{case.request_id}={case.maximum_error}" for case in failures
        )
        raise AssertionError(f"differential paths exceed tolerance {tolerance}: {summary}")
    return cases
