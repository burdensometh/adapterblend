"""Deterministic workload generation for performance and correctness comparisons."""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Workload:
    vectors: tuple[tuple[float, ...], ...]
    width: int
    seed: int


def generate_workload(count: int, width: int, *, seed: int = 7419) -> Workload:
    if count <= 0 or width <= 0:
        raise ValueError("workload count and width must be positive")
    randomizer = random.Random(seed)
    vectors = tuple(
        tuple(randomizer.uniform(-1.0, 1.0) for _ in range(width))
        for _ in range(count)
    )
    return Workload(vectors=vectors, width=width, seed=seed)
