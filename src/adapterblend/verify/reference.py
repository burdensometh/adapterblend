"""Independent explicit-weight reference path."""

from __future__ import annotations

from adapterblend.compose.materialize import materialize
from adapterblend.compose.normalize import ResolvedComposition
from adapterblend.model.graph import BaseModel
from adapterblend.model.tensor import Vector, as_vector
from adapterblend.routing.binding import RequestBinding
from adapterblend.runtime.executor import execute_one

from .metrics import ErrorMetrics


def explicit_reference(
    model: BaseModel,
    composition: ResolvedComposition,
    input_vector: tuple[float, ...] | list[float],
) -> Vector:
    merged = materialize(model, composition)
    return merged.run(as_vector(input_vector))


def compare_reference(model: BaseModel, binding: RequestBinding) -> ErrorMetrics:
    direct = execute_one(model, binding).output
    expected = explicit_reference(model, binding.composition.resolved, binding.input_vector)
    return ErrorMetrics.compare(direct, expected)
