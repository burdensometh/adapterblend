"""Canonical model identity."""

from __future__ import annotations

import hashlib
import json
from typing import Mapping

from .tensor import Matrix, serialize_matrix


def canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value: object) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def model_fingerprint(layers: Mapping[str, tuple[Matrix, tuple[float, ...]]]) -> str:
    payload = {
        "contract": "adapterblend.base-model.v1",
        "layers": [
            {
                "name": name,
                "weight": serialize_matrix(weight),
                "bias": list(bias),
            }
            for name, (weight, bias) in sorted(layers.items())
        ],
    }
    return digest(payload)
