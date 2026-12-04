"""In-process telemetry with bounded request samples."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from threading import RLock
from typing import Iterable

from .executor import ExecutionRecord


@dataclass(frozen=True)
class TelemetrySnapshot:
    requests: int
    cache_hits: int
    by_namespace: dict[str, int]
    by_tenant: dict[str, int]
    by_revision: dict[str, int]
    recent_request_ids: tuple[str, ...]

    @property
    def cache_hit_ratio(self) -> float:
        return self.cache_hits / self.requests if self.requests else 0.0

    def as_payload(self) -> dict[str, object]:
        return {
            "requests": self.requests,
            "cache_hits": self.cache_hits,
            "cache_hit_ratio": self.cache_hit_ratio,
            "by_namespace": dict(self.by_namespace),
            "by_tenant": dict(self.by_tenant),
            "by_revision": dict(self.by_revision),
            "recent_request_ids": list(self.recent_request_ids),
        }


class RuntimeTelemetry:
    def __init__(self, recent_capacity: int = 64) -> None:
        if recent_capacity <= 0:
            raise ValueError("recent telemetry capacity must be positive")
        self._requests = 0
        self._cache_hits = 0
        self._namespaces: Counter[str] = Counter()
        self._tenants: Counter[str] = Counter()
        self._revisions: Counter[str] = Counter()
        self._recent: deque[str] = deque(maxlen=recent_capacity)
        self._lock = RLock()

    def observe(self, records: Iterable[ExecutionRecord]) -> None:
        with self._lock:
            for record in records:
                self._requests += 1
                self._cache_hits += int(record.cache_hit)
                self._namespaces[record.namespace] += 1
                self._tenants[record.tenant] += 1
                self._revisions[record.revision_id] += 1
                self._recent.append(
                    f"{record.tenant}:{record.namespace}:{record.request_id}"
                )

    def snapshot(self) -> TelemetrySnapshot:
        with self._lock:
            return TelemetrySnapshot(
                requests=self._requests,
                cache_hits=self._cache_hits,
                by_namespace=dict(sorted(self._namespaces.items())),
                by_tenant=dict(sorted(self._tenants.items())),
                by_revision=dict(sorted(self._revisions.items())),
                recent_request_ids=tuple(self._recent),
            )

    def reset(self) -> TelemetrySnapshot:
        with self._lock:
            before = self.snapshot()
            self._requests = 0
            self._cache_hits = 0
            self._namespaces.clear()
            self._tenants.clear()
            self._revisions.clear()
            self._recent.clear()
            return before
