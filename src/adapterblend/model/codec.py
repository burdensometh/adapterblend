"""Portable base-model codec.

The codec is intentionally explicit about ordering and dimensions. It is used
by examples and archive tooling, while the fingerprint remains derived from the
decoded numerical contract rather than from JSON whitespace.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

from adapterblend.runtime.errors import ValidationError

from .graph import BaseModel, LinearLayer
from .tensor import serialize_matrix, serialize_vector


def encode_model(model: BaseModel) -> dict[str, object]:
    return {
        "schema": "adapterblend.base-model.v1",
        "fingerprint": model.fingerprint,
        "layers": [
            {
                "name": layer.name,
                "weight": serialize_matrix(layer.weight),
                "bias": serialize_vector(layer.bias),
            }
            for layer in model.layers
        ],
    }


def decode_model(value: Mapping[str, object]) -> BaseModel:
    if value.get("schema") != "adapterblend.base-model.v1":
        raise ValidationError("unsupported base model schema")
    raw_layers = value.get("layers")
    if not isinstance(raw_layers, list) or not raw_layers:
        raise ValidationError("base model layers must be a non-empty array")
    layers = []
    for index, raw in enumerate(raw_layers):
        if not isinstance(raw, Mapping):
            raise ValidationError(f"base model layer {index} must be an object")
        try:
            layer = LinearLayer.create(
                str(raw["name"]),
                raw["weight"],  # type: ignore[arg-type]
                raw.get("bias"),  # type: ignore[arg-type]
            )
        except KeyError as error:
            raise ValidationError(f"base model layer {index} misses {error.args[0]}") from error
        layers.append(layer)
    model = BaseModel.create(layers)
    declared = value.get("fingerprint")
    if declared is not None and str(declared) != model.fingerprint:
        raise ValidationError("declared base model fingerprint does not match decoded values")
    return model


def save_model(model: BaseModel, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(encode_model(model), sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def load_model(path: str | Path) -> BaseModel:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValidationError(f"cannot load base model: {error}") from error
    if not isinstance(raw, Mapping):
        raise ValidationError("base model root must be an object")
    return decode_model(raw)


def model_contract_diff(left: BaseModel, right: BaseModel) -> list[dict[str, object]]:
    differences: list[dict[str, object]] = []
    left_layers = left.layer_map
    right_layers = right.layer_map
    for name in sorted(left_layers.keys() | right_layers.keys()):
        before = left_layers.get(name)
        after = right_layers.get(name)
        if before is None:
            differences.append({"layer": name, "change": "added"})
            continue
        if after is None:
            differences.append({"layer": name, "change": "removed"})
            continue
        if before.input_width != after.input_width or before.output_width != after.output_width:
            differences.append(
                {
                    "layer": name,
                    "change": "shape",
                    "before": [before.output_width, before.input_width],
                    "after": [after.output_width, after.input_width],
                }
            )
        elif before.weight != after.weight or before.bias != after.bias:
            differences.append({"layer": name, "change": "values"})
    return differences
