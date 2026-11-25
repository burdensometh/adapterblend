"""Numerical error summaries."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from adapterblend.runtime.errors import ShapeMismatch


@dataclass(frozen=True)
class ErrorMetrics:
    max_absolute: float
    mean_absolute: float
    root_mean_square: float

    @classmethod
    def compare(cls, actual: Sequence[float], expected: Sequence[float]) -> "ErrorMetrics":
        if len(actual) != len(expected) or not actual:
            raise ShapeMismatch("metric vectors must have equal non-zero width")
        errors = [abs(a - b) for a, b in zip(actual, expected)]
        return cls(
            max_absolute=max(errors),
            mean_absolute=math.fsum(errors) / len(errors),
            root_mean_square=math.sqrt(math.fsum(error * error for error in errors) / len(errors)),
        )

    def within(self, tolerance: float) -> bool:
        return self.max_absolute <= tolerance
