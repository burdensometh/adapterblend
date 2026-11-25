"""Immutable request-to-composition bindings."""

from __future__ import annotations

from dataclasses import dataclass

from adapterblend.compose.catalog import CompositionRevision
from adapterblend.model.tensor import Vector, as_vector
from adapterblend.runtime.errors import ValidationError


@dataclass(frozen=True)
class RequestBinding:
    request_id: str
    input_vector: Vector
    composition: CompositionRevision
    namespace: str = "default"

    @classmethod
    def create(
        cls,
        request_id: str,
        input_vector: tuple[float, ...] | list[float],
        composition: CompositionRevision,
        *,
        namespace: str = "default",
    ) -> "RequestBinding":
        if not request_id or not namespace:
            raise ValidationError("request_id and namespace are required")
        return cls(request_id, as_vector(input_vector, name="request input"), composition, namespace)

    @property
    def scoped_id(self) -> str:
        return f"{self.namespace}:{self.request_id}"
