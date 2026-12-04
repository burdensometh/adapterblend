"""Stable grouping that preserves the original scatter positions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from adapterblend.runtime.errors import CapacityExceeded, ValidationError

from .binding import RequestBinding
from .policy import RoutingPolicy


@dataclass(frozen=True)
class PlanGroup:
    equivalence_key: str
    positions: tuple[int, ...]
    bindings: tuple[RequestBinding, ...]
    tenant: str = "default"


@dataclass(frozen=True)
class BatchPlan:
    groups: tuple[PlanGroup, ...]
    request_count: int

    def assert_complete(self) -> None:
        positions = [position for group in self.groups for position in group.positions]
        if sorted(positions) != list(range(self.request_count)):
            raise AssertionError("batch plan does not cover each request exactly once")


def plan_batch(
    bindings: Iterable[RequestBinding],
    policy: RoutingPolicy | None = None,
) -> BatchPlan:
    rules = policy or RoutingPolicy()
    values = tuple(bindings)
    if len(values) > rules.max_requests:
        raise CapacityExceeded(
            f"batch contains {len(values)} requests, limit is {rules.max_requests}"
        )
    if rules.reject_duplicate_scoped_ids:
        ids = [binding.scoped_id for binding in values]
        if len(ids) != len(set(ids)):
            raise ValidationError("duplicate request identity inside a batch")
    buckets: dict[str, list[tuple[int, RequestBinding]]] = {}
    order: list[str] = []
    for position, binding in enumerate(values):
        member_count = len(binding.composition.resolved.members)
        if member_count > rules.max_members_per_composition:
            raise CapacityExceeded(
                f"request {binding.scoped_id} uses {member_count} adapter members, "
                f"limit is {rules.max_members_per_composition}"
            )
        key = (binding.tenant, binding.composition.resolved.equivalence_key)
        if key not in buckets:
            buckets[key] = []
            order.append(key)
        buckets[key].append((position, binding))
    if len(order) > rules.max_groups:
        raise CapacityExceeded(f"batch creates {len(order)} groups, limit is {rules.max_groups}")
    groups = tuple(
        PlanGroup(
            equivalence_key=key[1],
            positions=tuple(position for position, _ in buckets[key]),
            bindings=tuple(binding for _, binding in buckets[key]),
            tenant=key[0],
        )
        for key in order
    )
    plan = BatchPlan(groups=groups, request_count=len(values))
    plan.assert_complete()
    return plan
