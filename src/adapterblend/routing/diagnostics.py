"""Explain a batch plan in terms of externally meaningful ownership."""

from __future__ import annotations

from dataclasses import dataclass

from .planner import BatchPlan


@dataclass(frozen=True)
class GroupDiagnostic:
    group_index: int
    equivalence_key: str
    request_ids: tuple[str, ...]
    namespaces: tuple[str, ...]
    positions: tuple[int, ...]
    composition_revisions: tuple[str, ...]
    tenant: str = "default"

    def as_payload(self) -> dict[str, object]:
        return {
            "group_index": self.group_index,
            "equivalence_key": self.equivalence_key,
            "request_ids": list(self.request_ids),
            "namespaces": list(self.namespaces),
            "positions": list(self.positions),
            "composition_revisions": list(self.composition_revisions),
            "tenant": self.tenant,
        }


def explain(plan: BatchPlan) -> tuple[GroupDiagnostic, ...]:
    plan.assert_complete()
    return tuple(
        GroupDiagnostic(
            group_index=index,
            equivalence_key=group.equivalence_key,
            request_ids=tuple(binding.request_id for binding in group.bindings),
            namespaces=tuple(binding.namespace for binding in group.bindings),
            positions=group.positions,
            composition_revisions=tuple(
                binding.composition.revision_id for binding in group.bindings
            ),
            tenant=group.tenant,
        )
        for index, group in enumerate(plan.groups)
    )


def validate_diagnostics(plan: BatchPlan, diagnostics: tuple[GroupDiagnostic, ...]) -> None:
    if len(diagnostics) != len(plan.groups):
        raise ValueError("diagnostic group count differs from plan")
    observed_positions = []
    for expected_index, diagnostic in enumerate(diagnostics):
        if diagnostic.group_index != expected_index:
            raise ValueError("diagnostic group indexes are not contiguous")
        if len(diagnostic.positions) != len(diagnostic.request_ids):
            raise ValueError("diagnostic ownership widths differ")
        observed_positions.extend(diagnostic.positions)
    if sorted(observed_positions) != list(range(plan.request_count)):
        raise ValueError("diagnostics do not account for every request")
