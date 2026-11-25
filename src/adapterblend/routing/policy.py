"""Explicit planning limits."""

from __future__ import annotations

from dataclasses import dataclass

from adapterblend.runtime.errors import ValidationError


@dataclass(frozen=True)
class RoutingPolicy:
    max_requests: int = 1024
    max_groups: int = 256
    max_members_per_composition: int = 32
    reject_duplicate_scoped_ids: bool = True

    def __post_init__(self) -> None:
        if self.max_requests <= 0 or self.max_groups <= 0 or self.max_members_per_composition <= 0:
            raise ValidationError("routing limits must be positive")
