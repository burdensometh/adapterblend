"""A session freezes the base model and provides request-level receipts."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import RLock
from typing import Iterable

from adapterblend.model.graph import BaseModel
from adapterblend.routing.binding import RequestBinding
from adapterblend.routing.planner import plan_batch
from adapterblend.routing.policy import RoutingPolicy

from .cache import NumericCache
from .executor import ExecutionRecord, execute_batch


@dataclass
class RuntimeSession:
    model: BaseModel
    policy: RoutingPolicy = field(default_factory=RoutingPolicy)
    cache: NumericCache = field(default_factory=NumericCache)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    _receipts: list[ExecutionRecord] = field(default_factory=list, init=False, repr=False)
    _lock: RLock = field(default_factory=RLock, init=False, repr=False)

    def execute(self, bindings: Iterable[RequestBinding]) -> tuple[ExecutionRecord, ...]:
        plan = plan_batch(bindings, self.policy)
        results = execute_batch(self.model, plan, self.cache)
        with self._lock:
            self._receipts.extend(results)
        return results

    def receipts(self) -> tuple[ExecutionRecord, ...]:
        with self._lock:
            return tuple(self._receipts)

    def snapshot(self) -> dict[str, object]:
        stats = self.cache.stats()
        return {
            "base_fingerprint": self.model.fingerprint,
            "created_at": self.created_at,
            "receipt_count": len(self.receipts()),
            "cache": {
                "hits": stats.hits,
                "misses": stats.misses,
                "evictions": stats.evictions,
                "size": stats.size,
            },
        }
