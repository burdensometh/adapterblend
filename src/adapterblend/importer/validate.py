"""Cross-check adapter documents against a concrete base model."""

from __future__ import annotations

import math

from adapterblend.model.graph import BaseModel
from adapterblend.model.tensor import as_matrix, shape
from adapterblend.runtime.errors import FingerprintMismatch, ShapeMismatch, ValidationError

from .schema import AdapterDocument


def validate_document(document: AdapterDocument, model: BaseModel) -> None:
    if document.base_fingerprint != model.fingerprint:
        raise FingerprintMismatch(
            f"adapter targets {document.base_fingerprint}, model is {model.fingerprint}"
        )
    if document.name.strip() != document.name or not document.name:
        raise ValidationError("adapter name must be non-empty and trimmed")
    seen: set[str] = set()
    layer_map = model.layer_map
    for layer in document.layers:
        if not layer.name or layer.name in seen:
            raise ValidationError(f"duplicate or empty target layer {layer.name!r}")
        seen.add(layer.name)
        if layer.name not in layer_map:
            raise ValidationError(f"unknown target layer {layer.name!r}")
        if not math.isfinite(layer.alpha) or layer.alpha <= 0.0:
            raise ValidationError(f"layer {layer.name} alpha must be finite and positive")
        down = as_matrix(layer.down, name=f"{layer.name}.down")
        up = as_matrix(layer.up, name=f"{layer.name}.up")
        rank, down_input = shape(down)
        up_output, up_rank = shape(up)
        base = layer_map[layer.name]
        if rank != up_rank:
            raise ShapeMismatch(
                f"layer {layer.name} rank mismatch: down {rank}, up {up_rank}"
            )
        if rank <= 0:
            raise ShapeMismatch(f"layer {layer.name} rank must be positive")
        if down_input != base.input_width or up_output != base.output_width:
            raise ShapeMismatch(
                f"layer {layer.name} adapter is {up_output}x{rank} @ {rank}x{down_input}, "
                f"base is {base.output_width}x{base.input_width}"
            )
