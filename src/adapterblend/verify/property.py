"""Deterministic property workload over random small adapters and batches."""

from __future__ import annotations

import random
from dataclasses import dataclass

from adapterblend.api import AdapterService, BatchItem
from adapterblend.compose.spec import CompositionMember
from adapterblend.model.graph import BaseModel, LinearLayer

from .differential import assert_equivalent


@dataclass(frozen=True)
class PropertyRun:
    seed: int
    cases: int
    requests: int
    maximum_error: float

    def as_payload(self) -> dict[str, object]:
        return {
            "seed": self.seed,
            "cases": self.cases,
            "requests": self.requests,
            "maximum_error": self.maximum_error,
        }


def _matrix(randomizer: random.Random, rows: int, columns: int, scale: float) -> list[list[float]]:
    return [
        [randomizer.uniform(-scale, scale) for _ in range(columns)]
        for _ in range(rows)
    ]


def run_properties(
    *,
    seed: int = 7419,
    cases: int = 20,
    requests_per_case: int = 12,
) -> PropertyRun:
    if cases <= 0 or requests_per_case <= 0:
        raise ValueError("property case and request counts must be positive")
    randomizer = random.Random(seed)
    maximum = 0.0
    request_count = 0
    for case_index in range(cases):
        width = randomizer.randint(2, 7)
        hidden = randomizer.randint(2, 7)
        output = randomizer.randint(2, 5)
        model = BaseModel.create(
            [
                LinearLayer.create("hidden", _matrix(randomizer, hidden, width, 0.5)),
                LinearLayer.create("output", _matrix(randomizer, output, hidden, 0.5)),
            ]
        )
        service = AdapterService(model)
        versions = []
        for adapter_index in range(3):
            target = "hidden" if adapter_index % 2 == 0 else "output"
            layer = model.layer_map[target]
            rank = randomizer.randint(1, min(3, layer.input_width, layer.output_width))
            versions.append(
                service.import_adapter(
                    {
                        "schema": "adapterblend.adapter.v2",
                        "name": f"a{adapter_index}",
                        "base_fingerprint": model.fingerprint,
                        "layers": [
                            {
                                "name": target,
                                "down": _matrix(randomizer, rank, layer.input_width, 0.2),
                                "up": _matrix(randomizer, layer.output_width, rank, 0.2),
                                "alpha": float(rank),
                            }
                        ],
                        "metadata": {"case": str(case_index)},
                    }
                )
            )
        service.publish_composition(
            "left",
            [CompositionMember(versions[0].version_id, 0.75), CompositionMember(versions[1].version_id, -0.5)],
        )
        service.publish_composition(
            "right",
            [CompositionMember(versions[2].version_id, 1.25), CompositionMember(versions[1].version_id, 0.25)],
        )
        items = [
            BatchItem(
                f"{case_index}-{index}",
                tuple(randomizer.uniform(-1.0, 1.0) for _ in range(width)),
                "left" if index % 2 == 0 else "right",
            )
            for index in range(requests_per_case)
        ]
        bindings = tuple(service.bind(item) for item in items)
        results = assert_equivalent(model, bindings, tolerance=1e-11)
        maximum = max(maximum, *(result.maximum_error for result in results))
        request_count += len(bindings)
    return PropertyRun(seed, cases, request_count, maximum)
