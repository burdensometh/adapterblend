"""External adapter document parsing."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from adapterblend.runtime.errors import ValidationError


@dataclass(frozen=True)
class LayerDocument:
    name: str
    down: list[list[float]]
    up: list[list[float]]
    alpha: float


@dataclass(frozen=True)
class AdapterDocument:
    schema: str
    name: str
    base_fingerprint: str
    layers: tuple[LayerDocument, ...]
    metadata: dict[str, str]


def _mapping(value: Any, *, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValidationError(f"{path} must be an object")
    return value


def _matrix(value: Any, *, path: str) -> list[list[float]]:
    if not isinstance(value, list) or not value:
        raise ValidationError(f"{path} must be a non-empty array")
    rows: list[list[float]] = []
    for index, row in enumerate(value):
        if not isinstance(row, list) or not row:
            raise ValidationError(f"{path}[{index}] must be a non-empty array")
        try:
            rows.append([float(item) for item in row])
        except (TypeError, ValueError) as error:
            raise ValidationError(f"{path}[{index}] contains a non-number") from error
    return rows


def parse_document(value: Mapping[str, Any]) -> AdapterDocument:
    raw = _mapping(value, path="$document")
    schema = str(raw.get("schema", ""))
    if schema != "adapterblend.adapter.v2":
        raise ValidationError(f"unsupported adapter schema {schema!r}")
    name = str(raw.get("name", ""))
    base_fingerprint = str(raw.get("base_fingerprint", ""))
    if not name or not base_fingerprint:
        raise ValidationError("adapter name and base_fingerprint are required")
    layer_values = raw.get("layers")
    if not isinstance(layer_values, list) or not layer_values:
        raise ValidationError("layers must be a non-empty array")
    layers = []
    for index, item in enumerate(layer_values):
        layer = _mapping(item, path=f"layers[{index}]")
        try:
            alpha = float(layer["alpha"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValidationError(f"layers[{index}].alpha must be numeric") from error
        layers.append(
            LayerDocument(
                name=str(layer.get("name", "")),
                down=_matrix(layer.get("down"), path=f"layers[{index}].down"),
                up=_matrix(layer.get("up"), path=f"layers[{index}].up"),
                alpha=alpha,
            )
        )
    metadata_value = raw.get("metadata", {})
    metadata_mapping = _mapping(metadata_value, path="metadata")
    metadata = {str(key): str(item) for key, item in metadata_mapping.items()}
    return AdapterDocument(
        schema=schema,
        name=name,
        base_fingerprint=base_fingerprint,
        layers=tuple(layers),
        metadata=metadata,
    )


def load_json(path: str | Path) -> AdapterDocument:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValidationError(f"cannot read adapter document: {error}") from error
    return parse_document(_mapping(value, path="$document"))
