"""Plan and apply archive retention without deleting leased snapshots."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from threading import RLock

from adapterblend.runtime.errors import ArchiveError

from .store import ArchiveStore


@dataclass(frozen=True)
class RetentionPlan:
    keep: tuple[str, ...]
    remove: tuple[str, ...]
    leased: tuple[str, ...]

    def as_payload(self) -> dict[str, object]:
        return {
            "keep": list(self.keep),
            "remove": list(self.remove),
            "leased": list(self.leased),
        }


class ArchiveLeases:
    def __init__(self) -> None:
        self._counts: dict[str, int] = {}
        self._lock = RLock()

    def acquire(self, archive_id: str) -> None:
        with self._lock:
            self._counts[archive_id] = self._counts.get(archive_id, 0) + 1

    def release(self, archive_id: str) -> None:
        with self._lock:
            count = self._counts.get(archive_id, 0)
            if count <= 0:
                raise ArchiveError(f"archive {archive_id!r} has no active lease")
            if count == 1:
                del self._counts[archive_id]
            else:
                self._counts[archive_id] = count - 1

    def active(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._counts))


def plan_retention(store: ArchiveStore, leases: ArchiveLeases, *, keep_latest: int) -> RetentionPlan:
    if keep_latest < 0:
        raise ValueError("keep_latest cannot be negative")
    candidates = []
    for manifest in store.list_archives():
        directory = store.root / manifest.archive_id
        candidates.append((directory.stat().st_mtime_ns, manifest.archive_id))
    candidates.sort(reverse=True)
    latest = {archive_id for _, archive_id in candidates[:keep_latest]}
    leased = set(leases.active())
    keep = latest | leased
    remove = {archive_id for _, archive_id in candidates} - keep
    return RetentionPlan(
        keep=tuple(sorted(keep)),
        remove=tuple(sorted(remove)),
        leased=tuple(sorted(leased)),
    )


def apply_retention(store: ArchiveStore, leases: ArchiveLeases, plan: RetentionPlan) -> tuple[str, ...]:
    active = set(leases.active())
    if active.intersection(plan.remove):
        raise ArchiveError("retention plan attempts to remove a leased archive")
    removed = []
    for archive_id in plan.remove:
        target = (store.root / archive_id).resolve()
        root = store.root.resolve()
        if target.parent != root or not target.is_dir():
            raise ArchiveError(f"invalid archive removal target {archive_id!r}")
        shutil.rmtree(target)
        removed.append(archive_id)
    return tuple(removed)
