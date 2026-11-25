"""Composition analysis without changing catalog state."""

from __future__ import annotations

from dataclasses import dataclass

from adapterblend.model.graph import BaseModel

from .normalize import ResolvedComposition


@dataclass(frozen=True)
class LayerContribution:
    layer_name: str
    adapter_count: int
    total_rank: int
    absolute_coefficient_sum: float
    materialized_elements: int

    def as_payload(self) -> dict[str, object]:
        return {
            "layer_name": self.layer_name,
            "adapter_count": self.adapter_count,
            "total_rank": self.total_rank,
            "absolute_coefficient_sum": self.absolute_coefficient_sum,
            "materialized_elements": self.materialized_elements,
        }


@dataclass(frozen=True)
class CompositionAnalysis:
    equivalence_key: str
    adapter_versions: tuple[str, ...]
    layers: tuple[LayerContribution, ...]
    low_rank_multiply_adds: int
    materialized_multiply_adds: int

    def preferred_mode(self, expected_reuse: int) -> str:
        if expected_reuse <= 0:
            raise ValueError("expected_reuse must be positive")
        low_rank_cost = self.low_rank_multiply_adds * expected_reuse
        materialized_cost = self.materialized_multiply_adds * expected_reuse
        materialization_overhead = sum(layer.materialized_elements for layer in self.layers)
        return "materialized" if materialized_cost + materialization_overhead < low_rank_cost else "low-rank"

    def as_payload(self) -> dict[str, object]:
        return {
            "equivalence_key": self.equivalence_key,
            "adapter_versions": list(self.adapter_versions),
            "layers": [layer.as_payload() for layer in self.layers],
            "low_rank_multiply_adds": self.low_rank_multiply_adds,
            "materialized_multiply_adds": self.materialized_multiply_adds,
        }


def analyze(model: BaseModel, composition: ResolvedComposition) -> CompositionAnalysis:
    contributions = []
    low_rank_cost = 0
    materialized_cost = 0
    for base_layer in model.layers:
        targeted = []
        for member in composition.members:
            layer = member.version.layer_map.get(base_layer.name)
            if layer is not None:
                targeted.append((layer, member.coefficient))
        total_rank = sum(layer.rank for layer, _ in targeted)
        contributions.append(
            LayerContribution(
                layer_name=base_layer.name,
                adapter_count=len(targeted),
                total_rank=total_rank,
                absolute_coefficient_sum=sum(abs(coefficient) for _, coefficient in targeted),
                materialized_elements=base_layer.input_width * base_layer.output_width,
            )
        )
        low_rank_cost += (
            base_layer.input_width * total_rank
            + total_rank * base_layer.output_width
            + base_layer.input_width * base_layer.output_width
        )
        materialized_cost += base_layer.input_width * base_layer.output_width
    return CompositionAnalysis(
        equivalence_key=composition.equivalence_key,
        adapter_versions=tuple(member.version.version_id for member in composition.members),
        layers=tuple(contributions),
        low_rank_multiply_adds=low_rank_cost,
        materialized_multiply_adds=materialized_cost,
    )
