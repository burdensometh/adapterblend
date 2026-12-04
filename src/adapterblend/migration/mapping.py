"""Explicit old-to-new layer mapping for base model revisions.

A model revision may rename layers without changing their numerical contract.
A :class:`LayerMapping` is an explicit, content-addressed statement of which
source (old model) layer corresponds to which target (new model) layer, pinned
to both model fingerprints. A mapping is only accepted when every mapped pair
keeps the exact same shapes and the exact same weight and bias values, so a
renamed layer is provably the same linear operator under a new name.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from adapterblend.model.fingerprint import digest
from adapterblend.model.graph import BaseModel
from adapterblend.runtime.errors import (
    FingerprintMismatch,
    LayerContractMismatch,
    LayerMappingError,
    MappingTargetConflict,
)

MAPPING_SCHEMA = "adapterblend.layer-mapping.v1"


@dataclass(frozen=True)
class LayerMappingEntry:
    source: str
    target: str

    def as_payload(self) -> dict[str, str]:
        return {"source": self.source, "target": self.target}


@dataclass(frozen=True)
class LayerMapping:
    mapping_id: str
    source_fingerprint: str
    target_fingerprint: str
    entries: tuple[LayerMappingEntry, ...]

    @property
    def layer_map(self) -> dict[str, str]:
        return {entry.source: entry.target for entry in self.entries}

    def as_payload(self) -> dict[str, object]:
        return {
            "schema": MAPPING_SCHEMA,
            "mapping_id": self.mapping_id,
            "source_fingerprint": self.source_fingerprint,
            "target_fingerprint": self.target_fingerprint,
            "layers": [entry.as_payload() for entry in self.entries],
        }

    def target_for(self, source_layer: str) -> str | None:
        return self.layer_map.get(source_layer)


def _require_object(value: Any, *, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise LayerMappingError(f"{path} must be an object")
    return value


def parse_layer_mapping(value: Mapping[str, Any]) -> dict[str, object]:
    """Validate the external document shape before model-level verification."""
    raw = _require_object(value, path="$mapping")
    schema = str(raw.get("schema", ""))
    if schema != MAPPING_SCHEMA:
        raise LayerMappingError(f"unsupported layer mapping schema {schema!r}")
    source_fingerprint = str(raw.get("source_fingerprint", ""))
    target_fingerprint = str(raw.get("target_fingerprint", ""))
    if not source_fingerprint or not target_fingerprint:
        raise LayerMappingError("source_fingerprint and target_fingerprint are required")
    layer_values = raw.get("layers")
    if not isinstance(layer_values, list) or not layer_values:
        raise LayerMappingError("mapping layers must be a non-empty array")
    entries: list[LayerMappingEntry] = []
    for index, item in enumerate(layer_values):
        layer = _require_object(item, path=f"layers[{index}]")
        source = str(layer.get("source", ""))
        target = str(layer.get("target", ""))
        if not source or not target:
            raise LayerMappingError(
                f"layers[{index}] must name both a source and a target layer"
            )
        entries.append(LayerMappingEntry(source=source, target=target))
    return {
        "source_fingerprint": source_fingerprint,
        "target_fingerprint": target_fingerprint,
        "entries": tuple(entries),
    }


def create_layer_mapping(
    document: Mapping[str, Any],
    source_model: BaseModel,
    target_model: BaseModel,
) -> LayerMapping:
    """Build and verify a layer mapping against two concrete model revisions.

    Verification is all-or-nothing: fingerprint pins, one-to-one target
    binding, layer existence, shape equality and exact numerical equality are
    checked before any mapping is returned.
    """
    parsed = parse_layer_mapping(document)
    source_fingerprint = str(parsed["source_fingerprint"])
    target_fingerprint = str(parsed["target_fingerprint"])
    entries: tuple[LayerMappingEntry, ...] = parsed["entries"]  # type: ignore[assignment]

    if source_fingerprint != source_model.fingerprint:
        raise FingerprintMismatch(
            f"mapping source {source_fingerprint}, model is {source_model.fingerprint}"
        )
    if target_fingerprint != target_model.fingerprint:
        raise FingerprintMismatch(
            f"mapping target {target_fingerprint}, model is {target_model.fingerprint}"
        )

    sources: set[str] = set()
    targets: set[str] = set()
    source_layers = source_model.layer_map
    target_layers = target_model.layer_map
    for entry in entries:
        if entry.source in sources:
            raise LayerMappingError(f"source layer {entry.source!r} is mapped more than once")
        sources.add(entry.source)
        if entry.target in targets:
            raise MappingTargetConflict(
                f"target layer {entry.target!r} is claimed by more than one source layer"
            )
        targets.add(entry.target)
        if entry.source not in source_layers:
            raise LayerMappingError(
                f"source layer {entry.source!r} does not exist in the source model"
            )
        if entry.target not in target_layers:
            raise LayerMappingError(
                f"target layer {entry.target!r} does not exist in the target model"
            )
        before = source_layers[entry.source]
        after = target_layers[entry.target]
        if before.input_width != after.input_width or before.output_width != after.output_width:
            raise LayerContractMismatch(
                f"layer {entry.source!r} -> {entry.target!r} changed shape: "
                f"{before.output_width}x{before.input_width} versus "
                f"{after.output_width}x{after.input_width}"
            )
        if before.weight != after.weight or before.bias != after.bias:
            raise LayerContractMismatch(
                f"layer {entry.source!r} -> {entry.target!r} numerical values changed; "
                "adapters cannot be migrated onto a different operator"
            )

    identity_payload = {
        "schema": MAPPING_SCHEMA,
        "source_fingerprint": source_fingerprint,
        "target_fingerprint": target_fingerprint,
        "layers": [entry.as_payload() for entry in sorted(entries, key=lambda item: item.source)],
    }
    mapping_id = digest(identity_payload)
    declared = document.get("mapping_id")
    if declared is not None and str(declared) != mapping_id:
        raise LayerMappingError("declared mapping_id does not match the mapping contents")
    return LayerMapping(
        mapping_id=mapping_id,
        source_fingerprint=source_fingerprint,
        target_fingerprint=target_fingerprint,
        entries=tuple(sorted(entries, key=lambda item: item.source)),
    )


def layer_mapping_from_pairs(
    source_model: BaseModel,
    target_model: BaseModel,
    pairs: Mapping[str, str],
) -> LayerMapping:
    """Convenience constructor for in-process callers holding explicit name pairs."""
    document = {
        "schema": MAPPING_SCHEMA,
        "source_fingerprint": source_model.fingerprint,
        "target_fingerprint": target_model.fingerprint,
        "layers": [
            {"source": source, "target": target}
            for source, target in sorted(pairs.items())
        ],
    }
    return create_layer_mapping(document, source_model, target_model)


def mapping_contract_report(mapping: LayerMapping) -> dict[str, object]:
    """Serializable inspection view of the verified one-to-one contract."""
    return {
        "mapping_id": mapping.mapping_id,
        "source_fingerprint": mapping.source_fingerprint,
        "target_fingerprint": mapping.target_fingerprint,
        "pairs": [
            {"source": entry.source, "target": entry.target}
            for entry in mapping.entries
        ],
        "layer_count": len(mapping.entries),
    }
