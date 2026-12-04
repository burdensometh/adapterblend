"""Low-rank execution and stable batch scattering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from adapterblend.compose.normalize import ResolvedComposition
from adapterblend.model.graph import BaseModel
from adapterblend.model.tensor import Vector, add_vectors, as_vector, matvec, serialize_vector
from adapterblend.routing.binding import RequestBinding
from adapterblend.routing.planner import BatchPlan
from adapterblend.tenancy import DEFAULT_TENANT

from .cache import NumericCache


@dataclass(frozen=True)
class ExecutionRecord:
    request_id: str
    namespace: str
    revision_id: str
    equivalence_key: str
    output: Vector
    cache_hit: bool
    tenant: str = DEFAULT_TENANT

    def as_payload(self) -> dict[str, object]:
        return {
            "request_id": self.request_id,
            "namespace": self.namespace,
            "tenant": self.tenant,
            "revision_id": self.revision_id,
            "equivalence_key": self.equivalence_key,
            "output": serialize_vector(self.output),
            "cache_hit": self.cache_hit,
        }


def _run_layer(
    weight: tuple[tuple[float, ...], ...],
    bias: Vector,
    layer_name: str,
    input_vector: Vector,
    composition: ResolvedComposition,
) -> Vector:
    parts: list[Vector] = [matvec(weight, input_vector), bias]
    for member in composition.members:
        layer = member.version.layer_map.get(layer_name)
        if layer is None:
            continue
        rank_values = matvec(layer.down, input_vector)
        update = matvec(layer.up, rank_values)
        coefficient = layer.scale * member.coefficient
        parts.append(tuple(value * coefficient for value in update))
    return add_vectors(*parts)


def execute_one(
    model: BaseModel,
    binding: RequestBinding,
    cache: NumericCache | None = None,
) -> ExecutionRecord:
    vector = as_vector(binding.input_vector)
    # The tenant is part of the cache identity: numerically identical work from
    # different tenants must never share a cache entry.
    key = (
        binding.tenant,
        model.fingerprint,
        binding.composition.resolved.equivalence_key,
        vector,
        "float64",
    )
    if cache is not None:
        cached = cache.get(key)
        if cached is not None:
            return ExecutionRecord(
                binding.request_id,
                binding.namespace,
                binding.composition.revision_id,
                binding.composition.resolved.equivalence_key,
                cached,
                True,
                binding.tenant,
            )
    for layer in model.layers:
        vector = _run_layer(
            layer.weight,
            layer.bias,
            layer.name,
            vector,
            binding.composition.resolved,
        )
    if cache is not None:
        cache.put(key, vector)
    return ExecutionRecord(
        binding.request_id,
        binding.namespace,
        binding.composition.revision_id,
        binding.composition.resolved.equivalence_key,
        vector,
        False,
        binding.tenant,
    )


def execute_batch(
    model: BaseModel,
    plan: BatchPlan,
    cache: NumericCache | None = None,
) -> tuple[ExecutionRecord, ...]:
    scattered: list[ExecutionRecord | None] = [None] * plan.request_count
    for group in plan.groups:
        for position, binding in zip(group.positions, group.bindings):
            scattered[position] = execute_one(model, binding, cache)
    if any(record is None for record in scattered):
        raise AssertionError("executor left an unfilled batch position")
    return tuple(record for record in scattered if record is not None)
