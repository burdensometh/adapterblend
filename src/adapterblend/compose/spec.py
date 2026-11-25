"""User-facing composition specification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from adapterblend.model.tensor import ensure_finite
from adapterblend.runtime.errors import ValidationError


@dataclass(frozen=True)
class CompositionMember:
    adapter: str
    coefficient: float = 1.0

    def __post_init__(self) -> None:
        if not self.adapter:
            raise ValidationError("composition member adapter is required")
        ensure_finite(float(self.coefficient), name="composition coefficient")


@dataclass(frozen=True)
class CompositionSpec:
    members: tuple[CompositionMember, ...]

    @classmethod
    def create(cls, members: Iterable[CompositionMember]) -> "CompositionSpec":
        result = tuple(members)
        if not result:
            raise ValidationError("composition must contain at least one member")
        return cls(result)
