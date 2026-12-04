"""Immutable request-to-composition bindings."""

from __future__ import annotations

from dataclasses import dataclass

from adapterblend.compose.catalog import CompositionRevision
from adapterblend.model.tensor import Vector, as_vector
from adapterblend.runtime.errors import ValidationError
from adapterblend.tenancy import DEFAULT_TENANT, normalize_tenant


@dataclass(frozen=True)
class RequestBinding:
    request_id: str
    input_vector: Vector
    composition: CompositionRevision
    namespace: str = "default"
    tenant: str = DEFAULT_TENANT

    @classmethod
    def create(
        cls,
        request_id: str,
        input_vector: tuple[float, ...] | list[float],
        composition: CompositionRevision,
        *,
        namespace: str = "default",
        tenant: str = DEFAULT_TENANT,
    ) -> "RequestBinding":
        if not request_id or not namespace:
            raise ValidationError("request_id and namespace are required")
        scope = normalize_tenant(tenant)
        return cls(
            request_id,
            as_vector(input_vector, name="request input"),
            composition,
            namespace,
            scope,
        )

    @property
    def scoped_id(self) -> str:
        return f"{self.tenant}:{self.namespace}:{self.request_id}"
