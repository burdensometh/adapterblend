"""Explicitly merge a resolved composition into model weights."""

from __future__ import annotations

from adapterblend.model.graph import BaseModel, LinearLayer
from adapterblend.model.tensor import Matrix, add, matmul, scale

from .normalize import ResolvedComposition


def layer_delta(layer_name: str, composition: ResolvedComposition, template: Matrix) -> Matrix:
    current = tuple(tuple(0.0 for _ in row) for row in template)
    for member in composition.members:
        adapter_layer = member.version.layer_map.get(layer_name)
        if adapter_layer is None:
            continue
        update = matmul(adapter_layer.up, adapter_layer.down)
        current = add(current, scale(update, adapter_layer.scale * member.coefficient))
    return current


def materialize(model: BaseModel, composition: ResolvedComposition) -> BaseModel:
    layers = []
    for layer in model.layers:
        delta = layer_delta(layer.name, composition, layer.weight)
        layers.append(LinearLayer(name=layer.name, weight=add(layer.weight, delta), bias=layer.bias))
    # Keep the original model identity outside this helper; the returned model deliberately has
    # a different fingerprint because its concrete weights differ.
    return BaseModel.create(layers)
