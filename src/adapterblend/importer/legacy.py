"""Real v1 compatibility conversion.

V1 represented a single target layer and stored the effective multiplier directly.
The converter chooses alpha = multiplier * rank so v2 keeps the same mathematics.
"""

from __future__ import annotations

from typing import Mapping

from adapterblend.runtime.errors import ValidationError


def export_v1(
    *,
    name: str,
    base_fingerprint: str,
    target: str,
    a: list[list[float]],
    b: list[list[float]],
    multiplier: float,
) -> dict[str, object]:
    return {
        "format": 1,
        "adapter": name,
        "base": base_fingerprint,
        "target": target,
        "A": a,
        "B": b,
        "multiplier": multiplier,
    }


def import_document(payload: Mapping[str, object]) -> dict[str, object]:
    if payload.get("schema") == "adapterblend.adapter.v2":
        return dict(payload)
    if payload.get("format") != 1:
        raise ValidationError("document is neither AdapterBlend v2 nor legacy v1")
    down = payload.get("A")
    if not isinstance(down, list) or not down:
        raise ValidationError("legacy A must be a non-empty matrix")
    rank = len(down)
    try:
        multiplier = float(payload.get("multiplier", 1.0))
    except (TypeError, ValueError) as error:
        raise ValidationError("legacy multiplier must be numeric") from error
    return {
        "schema": "adapterblend.adapter.v2",
        "name": str(payload.get("adapter", "")),
        "base_fingerprint": str(payload.get("base", "")),
        "layers": [
            {
                "name": str(payload.get("target", "")),
                "down": down,
                "up": payload.get("B"),
                "alpha": multiplier * rank,
            }
        ],
        "metadata": {"migrated_from": "adapterblend.adapter.v1"},
    }
