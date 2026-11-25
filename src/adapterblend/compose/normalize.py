"""Freeze references and derive a numeric-equivalence key."""

from __future__ import annotations

from dataclasses import dataclass

from adapterblend.importer.loader import AdapterCatalog, AdapterVersion
from adapterblend.model.fingerprint import digest
from adapterblend.runtime.errors import ValidationError

from .spec import CompositionSpec


@dataclass(frozen=True)
class ResolvedMember:
    version: AdapterVersion
    coefficient: float


@dataclass(frozen=True)
class ResolvedComposition:
    members: tuple[ResolvedMember, ...]
    equivalence_key: str


def resolve(spec: CompositionSpec, catalog: AdapterCatalog) -> ResolvedComposition:
    aggregated: dict[str, tuple[AdapterVersion, float]] = {}
    for member in spec.members:
        version = catalog.resolve(member.adapter)
        previous = aggregated.get(version.version_id)
        coefficient = float(member.coefficient) + (previous[1] if previous else 0.0)
        aggregated[version.version_id] = (version, coefficient)
    effective = [
        ResolvedMember(version=version, coefficient=coefficient)
        for version, coefficient in aggregated.values()
        if coefficient != 0.0
    ]
    if not effective:
        raise ValidationError("composition cancels to an empty update")
    effective.sort(key=lambda item: item.version.version_id)
    payload = [
        {"version_id": member.version.version_id, "coefficient": member.coefficient}
        for member in effective
    ]
    return ResolvedComposition(tuple(effective), digest(payload))
