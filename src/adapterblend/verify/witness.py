"""Serializable correctness witness for a request."""

from __future__ import annotations

from dataclasses import dataclass

from adapterblend.model.graph import BaseModel
from adapterblend.model.tensor import serialize_vector
from adapterblend.routing.binding import RequestBinding
from adapterblend.runtime.executor import ExecutionRecord

from .reference import compare_reference, explicit_reference


@dataclass(frozen=True)
class NumericWitness:
    request_id: str
    base_fingerprint: str
    revision_id: str
    effective_key: str
    output: tuple[float, ...]
    explicit_output: tuple[float, ...]
    max_absolute_error: float

    def as_payload(self) -> dict[str, object]:
        return {
            "request_id": self.request_id,
            "base_fingerprint": self.base_fingerprint,
            "revision_id": self.revision_id,
            "effective_key": self.effective_key,
            "output": serialize_vector(self.output),
            "explicit_output": serialize_vector(self.explicit_output),
            "max_absolute_error": self.max_absolute_error,
        }


def create_witness(
    model: BaseModel,
    binding: RequestBinding,
    record: ExecutionRecord,
) -> NumericWitness:
    reference = explicit_reference(model, binding.composition.resolved, binding.input_vector)
    metrics = compare_reference(model, binding)
    return NumericWitness(
        request_id=record.request_id,
        base_fingerprint=model.fingerprint,
        revision_id=binding.composition.revision_id,
        effective_key=binding.composition.resolved.equivalence_key,
        output=record.output,
        explicit_output=reference,
        max_absolute_error=metrics.max_absolute,
    )
