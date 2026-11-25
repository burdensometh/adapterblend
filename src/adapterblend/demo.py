"""Reusable demo fixture."""

from __future__ import annotations

from adapterblend.api import AdapterService, BatchItem
from adapterblend.compose.spec import CompositionMember
from adapterblend.model.graph import BaseModel, LinearLayer


def demo_model() -> BaseModel:
    return BaseModel.create(
        [
            LinearLayer.create(
                "encoder",
                [[0.5, -0.25, 0.75], [1.0, 0.0, -0.5], [0.25, 0.5, 0.5]],
                [0.1, -0.2, 0.0],
            ),
            LinearLayer.create(
                "head",
                [[1.0, 0.25, -0.5], [-0.25, 0.75, 0.5]],
                [0.0, 0.05],
            ),
        ]
    )


def adapter_payload(
    model: BaseModel,
    name: str,
    *,
    factor: float,
    target: str = "encoder",
) -> dict[str, object]:
    layer = model.layer_map[target]
    down = [[factor * (index + 1) / layer.input_width for index in range(layer.input_width)]]
    up = [[factor * (index + 1) / layer.output_width] for index in range(layer.output_width)]
    return {
        "schema": "adapterblend.adapter.v2",
        "name": name,
        "base_fingerprint": model.fingerprint,
        "layers": [{"name": target, "down": down, "up": up, "alpha": 1.0}],
        "metadata": {"fixture": "demo"},
    }


def build_demo_service() -> AdapterService:
    model = demo_model()
    service = AdapterService(model)
    warm = service.import_adapter(adapter_payload(model, "warm", factor=0.20))
    cool = service.import_adapter(adapter_payload(model, "cool", factor=-0.15, target="head"))
    service.publish_composition("warm-only", [CompositionMember(warm.version_id, 1.0)])
    service.publish_composition(
        "mixed",
        [CompositionMember(warm.version_id, 0.75), CompositionMember(cool.version_id, 1.25)],
    )
    return service


def demo_batch() -> tuple[BatchItem, ...]:
    return (
        BatchItem("r1", (1.0, 0.5, -0.5), "warm-only"),
        BatchItem("r2", (1.0, 0.5, -0.5), "mixed"),
        BatchItem("r3", (-0.5, 0.25, 1.0), "warm-only"),
    )
