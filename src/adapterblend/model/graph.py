"""Sequential linear model used by the runtime."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from adapterblend.runtime.errors import ShapeMismatch, ValidationError

from .fingerprint import model_fingerprint
from .tensor import Matrix, Vector, add_vectors, as_matrix, as_vector, matvec, shape


@dataclass(frozen=True)
class LinearLayer:
    name: str
    weight: Matrix
    bias: Vector

    @classmethod
    def create(
        cls,
        name: str,
        weight: Iterable[Iterable[float]],
        bias: Iterable[float] | None = None,
    ) -> "LinearLayer":
        if not name or name.strip() != name:
            raise ValidationError("layer name must be non-empty and trimmed")
        matrix = as_matrix(weight, name=f"layer {name} weight")
        output_width, _ = shape(matrix)
        bias_vector = as_vector(
            bias if bias is not None else (0.0 for _ in range(output_width)),
            name=f"layer {name} bias",
        )
        if len(bias_vector) != output_width:
            raise ShapeMismatch(
                f"layer {name} bias width {len(bias_vector)} does not match output {output_width}"
            )
        return cls(name=name, weight=matrix, bias=bias_vector)

    @property
    def input_width(self) -> int:
        return shape(self.weight)[1]

    @property
    def output_width(self) -> int:
        return shape(self.weight)[0]

    def run(self, vector: Iterable[float]) -> Vector:
        values = as_vector(vector, name=f"input to {self.name}")
        return add_vectors(matvec(self.weight, values), self.bias)


@dataclass(frozen=True)
class BaseModel:
    layers: tuple[LinearLayer, ...]
    fingerprint: str

    @classmethod
    def create(cls, layers: Iterable[LinearLayer]) -> "BaseModel":
        ordered = tuple(layers)
        if not ordered:
            raise ValidationError("model must contain at least one layer")
        names = [layer.name for layer in ordered]
        if len(names) != len(set(names)):
            raise ValidationError("layer names must be unique")
        for previous, current in zip(ordered, ordered[1:]):
            if previous.output_width != current.input_width:
                raise ShapeMismatch(
                    f"layer {previous.name} output {previous.output_width} does not feed "
                    f"layer {current.name} input {current.input_width}"
                )
        material: Mapping[str, tuple[Matrix, Vector]] = {
            layer.name: (layer.weight, layer.bias) for layer in ordered
        }
        return cls(layers=ordered, fingerprint=model_fingerprint(material))

    @property
    def layer_map(self) -> dict[str, LinearLayer]:
        return {layer.name: layer for layer in self.layers}

    def run(self, vector: Iterable[float]) -> Vector:
        current = as_vector(vector, name="model input")
        for layer in self.layers:
            current = layer.run(current)
        return current

    def describe(self) -> dict[str, object]:
        return {
            "fingerprint": self.fingerprint,
            "layers": [
                {
                    "name": layer.name,
                    "input_width": layer.input_width,
                    "output_width": layer.output_width,
                }
                for layer in self.layers
            ],
        }
