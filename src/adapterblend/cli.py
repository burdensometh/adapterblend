"""Thin demonstration CLI; product logic remains in the API modules."""

from __future__ import annotations

import argparse
import json
import random
import time

from adapterblend.api import BatchItem
from adapterblend.compose.spec import CompositionMember
from adapterblend.demo import build_demo_service, demo_batch
from adapterblend.model.graph import BaseModel, LinearLayer


def _demo(_: argparse.Namespace) -> int:
    service = build_demo_service()
    pairs = service.execute_with_witness(demo_batch())
    output = {
        "model": service.model.describe(),
        "results": [result.as_payload() for result, _ in pairs],
        "witnesses": [witness.as_payload() for _, witness in pairs],
        "cache": service.session.snapshot()["cache"],
    }
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


def _benchmark(args: argparse.Namespace) -> int:
    randomizer = random.Random(args.seed)
    weight = [
        [randomizer.uniform(-0.1, 0.1) for _ in range(args.width)]
        for _ in range(args.width)
    ]
    model = BaseModel.create([LinearLayer.create("projection", weight)])
    from adapterblend.api import AdapterService

    service = AdapterService(model, cache_capacity=max(16, args.requests // 2))
    payload = {
        "schema": "adapterblend.adapter.v2",
        "name": "benchmark",
        "base_fingerprint": model.fingerprint,
        "layers": [
            {
                "name": "projection",
                "down": [
                    [randomizer.uniform(-0.1, 0.1) for _ in range(args.width)]
                    for _ in range(args.rank)
                ],
                "up": [
                    [randomizer.uniform(-0.1, 0.1) for _ in range(args.rank)]
                    for _ in range(args.width)
                ],
                "alpha": float(args.rank),
            }
        ],
        "metadata": {"fixture": "benchmark"},
    }
    adapter = service.import_adapter(payload)
    service.publish_composition("benchmark", [CompositionMember(adapter.version_id)])
    base_vectors = [
        tuple(randomizer.uniform(-1.0, 1.0) for _ in range(args.width))
        for _ in range(max(1, args.requests // 4))
    ]
    items = [
        BatchItem(str(index), base_vectors[index % len(base_vectors)], "benchmark")
        for index in range(args.requests)
    ]
    started = time.perf_counter()
    results = service.execute(items)
    elapsed = time.perf_counter() - started
    print(
        json.dumps(
            {
                "requests": len(results),
                "width": args.width,
                "rank": args.rank,
                "seconds": elapsed,
                "requests_per_second": len(results) / elapsed,
                "cache": service.session.snapshot()["cache"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(prog="adapterblend")
    commands = result.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="run a routed batch and print numeric witnesses")
    demo.set_defaults(handler=_demo)
    benchmark = commands.add_parser("benchmark", help="run a deterministic CPU workload")
    benchmark.add_argument("--requests", type=int, default=400)
    benchmark.add_argument("--width", type=int, default=32)
    benchmark.add_argument("--rank", type=int, default=4)
    benchmark.add_argument("--seed", type=int, default=7419)
    benchmark.set_defaults(handler=_benchmark)
    return result


def main(argv: list[str] | None = None) -> int:
    arguments = parser().parse_args(argv)
    return int(arguments.handler(arguments))
