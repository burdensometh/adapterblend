"""Versioned composition names."""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock

from adapterblend.importer.loader import AdapterCatalog
from adapterblend.model.fingerprint import digest
from adapterblend.runtime.errors import UnknownComposition, ValidationError

from .normalize import ResolvedComposition, resolve
from .spec import CompositionSpec


@dataclass(frozen=True)
class CompositionRevision:
    revision_id: str
    name: str
    generation: int
    resolved: ResolvedComposition

    def as_payload(self) -> dict[str, object]:
        return {
            "revision_id": self.revision_id,
            "name": self.name,
            "generation": self.generation,
            "equivalence_key": self.resolved.equivalence_key,
            "members": [
                {
                    "version_id": member.version.version_id,
                    "coefficient": member.coefficient,
                }
                for member in self.resolved.members
            ],
        }


class CompositionCatalog:
    def __init__(self, adapters: AdapterCatalog) -> None:
        self.adapters = adapters
        self._revisions: dict[str, CompositionRevision] = {}
        self._names: dict[str, list[str]] = {}
        self._lock = RLock()

    def publish(self, name: str, spec: CompositionSpec) -> CompositionRevision:
        if not name or name.strip() != name:
            raise ValidationError("composition name must be non-empty and trimmed")
        resolved = resolve(spec, self.adapters)
        with self._lock:
            generation = len(self._names.get(name, ())) + 1
            revision_id = digest(
                {
                    "name": name,
                    "generation": generation,
                    "equivalence_key": resolved.equivalence_key,
                }
            )
            revision = CompositionRevision(revision_id, name, generation, resolved)
            self._revisions[revision_id] = revision
            self._names.setdefault(name, []).append(revision_id)
            return revision

    def resolve(self, reference: str) -> CompositionRevision:
        with self._lock:
            if reference in self._revisions:
                return self._revisions[reference]
            revisions = self._names.get(reference)
            if revisions:
                return self._revisions[revisions[-1]]
        raise UnknownComposition(f"composition {reference!r} does not exist")

    def install(self, revision: CompositionRevision) -> None:
        with self._lock:
            self._revisions.setdefault(revision.revision_id, revision)
            values = self._names.setdefault(revision.name, [])
            if revision.revision_id not in values:
                values.append(revision.revision_id)

    def revisions(self) -> tuple[CompositionRevision, ...]:
        with self._lock:
            return tuple(self._revisions[key] for key in sorted(self._revisions))
