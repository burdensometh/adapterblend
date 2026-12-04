"""Generation-aware coordinator for concurrent catalog updates and execution."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Condition, RLock
from typing import Iterable

from adapterblend.compose.catalog import CompositionCatalog, CompositionRevision
from adapterblend.compose.spec import CompositionMember, CompositionSpec
from adapterblend.model.graph import BaseModel
from adapterblend.routing.binding import RequestBinding
from adapterblend.routing.policy import RoutingPolicy
from adapterblend.tenancy import DEFAULT_TENANT, normalize_tenant

from .cache import NumericCache
from .executor import ExecutionRecord
from .session import RuntimeSession


@dataclass(frozen=True)
class CatalogSnapshot:
    generation: int
    revisions: tuple[str, ...]


class RuntimeCoordinator:
    """Publishes catalog changes and lets callers wait for an observed generation.

    A request freezes a concrete CompositionRevision before execution. Publishing a
    newer revision therefore never changes an already bound request, while callers
    that require the update can wait on the monotonic catalog generation. All
    publication and resolution is scoped to a tenant; tenants never observe each
    other's same-name compositions.
    """

    def __init__(
        self,
        model: BaseModel,
        compositions: CompositionCatalog,
        *,
        policy: RoutingPolicy | None = None,
        cache_capacity: int = 512,
    ) -> None:
        self.model = model
        self.compositions = compositions
        self.session = RuntimeSession(
            model=model,
            policy=policy or RoutingPolicy(),
            cache=NumericCache(cache_capacity),
        )
        self._generation = 0
        self._lock = RLock()
        self._changed = Condition(self._lock)

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    def publish(
        self,
        name: str,
        members: Iterable[CompositionMember],
        *,
        tenant: str = DEFAULT_TENANT,
    ) -> tuple[CompositionRevision, int]:
        scope = normalize_tenant(tenant)
        revision = self.compositions.publish(
            name, CompositionSpec.create(members), tenant=scope
        )
        with self._changed:
            self._generation += 1
            generation = self._generation
            self._changed.notify_all()
        return revision, generation

    def snapshot(self) -> CatalogSnapshot:
        with self._lock:
            return CatalogSnapshot(
                generation=self._generation,
                revisions=tuple(item.revision_id for item in self.compositions.revisions()),
            )

    def wait_for_generation(self, generation: int, timeout: float | None = None) -> bool:
        if generation < 0:
            raise ValueError("generation cannot be negative")
        with self._changed:
            return self._changed.wait_for(lambda: self._generation >= generation, timeout=timeout)

    def bind(
        self,
        request_id: str,
        input_vector: tuple[float, ...] | list[float],
        composition: str,
        *,
        namespace: str = "default",
        tenant: str = DEFAULT_TENANT,
        minimum_generation: int | None = None,
        timeout: float | None = None,
    ) -> RequestBinding:
        scope = normalize_tenant(tenant)
        if minimum_generation is not None and not self.wait_for_generation(
            minimum_generation, timeout=timeout
        ):
            raise TimeoutError(
                f"catalog generation {minimum_generation} was not observed before timeout"
            )
        revision = self.compositions.resolve(composition, tenant=scope)
        return RequestBinding.create(
            request_id,
            input_vector,
            revision,
            namespace=namespace,
            tenant=scope,
        )

    def execute(self, bindings: Iterable[RequestBinding]) -> tuple[ExecutionRecord, ...]:
        return self.session.execute(bindings)
