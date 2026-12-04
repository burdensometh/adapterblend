"""Versioned, tenant-scoped composition names."""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock

from adapterblend.importer.loader import AdapterCatalog
from adapterblend.model.fingerprint import digest
from adapterblend.runtime.errors import UnknownComposition, ValidationError
from adapterblend.tenancy import DEFAULT_TENANT, normalize_tenant

from .normalize import ResolvedComposition, resolve
from .spec import CompositionSpec


@dataclass(frozen=True)
class CompositionRevision:
    revision_id: str
    name: str
    generation: int
    resolved: ResolvedComposition
    tenant: str = DEFAULT_TENANT

    def as_payload(self) -> dict[str, object]:
        return {
            "revision_id": self.revision_id,
            "name": self.name,
            "tenant": self.tenant,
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
    """Publishes and resolves composition revisions inside a tenant scope.

    A composition name is unique per tenant. Two tenants may publish the same
    name without observing each other's revisions, and each tenant's name keeps
    an independent revision history. A revision ID directly resolves regardless
    of tenant so already-bound requests stay executable after catalog updates.
    """

    def __init__(self, adapters: AdapterCatalog) -> None:
        self.adapters = adapters
        self._revisions: dict[str, CompositionRevision] = {}
        self._names: dict[tuple[str, str], list[str]] = {}
        self._lock = RLock()

    def publish(
        self,
        name: str,
        spec: CompositionSpec,
        *,
        tenant: str = DEFAULT_TENANT,
    ) -> CompositionRevision:
        if not name or name.strip() != name:
            raise ValidationError("composition name must be non-empty and trimmed")
        scope = normalize_tenant(tenant)
        resolved = resolve(spec, self.adapters)
        with self._lock:
            key = (scope, name)
            generation = len(self._names.get(key, ())) + 1
            revision_id = digest(
                {
                    "tenant": scope,
                    "name": name,
                    "generation": generation,
                    "equivalence_key": resolved.equivalence_key,
                }
            )
            revision = CompositionRevision(revision_id, name, generation, resolved, scope)
            self._revisions[revision_id] = revision
            self._names.setdefault(key, []).append(revision_id)
            return revision

    def resolve(self, reference: str, *, tenant: str = DEFAULT_TENANT) -> CompositionRevision:
        scope = normalize_tenant(tenant)
        with self._lock:
            # Direct revision references are immutable and remain resolvable
            # across scopes so bindings frozen before an update keep executing.
            revision = self._revisions.get(reference)
            if revision is not None:
                return revision
            revisions = self._names.get((scope, reference))
            if revisions:
                return self._revisions[revisions[-1]]
        raise UnknownComposition(
            f"composition {reference!r} does not exist for tenant {scope!r}"
        )

    def install(
        self,
        revision: CompositionRevision,
        *,
        tenant: str | None = None,
    ) -> None:
        """Reinstall a revision (e.g. rehydrated from an archive).

        The revision's recorded tenant is authoritative; an explicit tenant
        argument must match it.
        """
        scope = normalize_tenant(revision.tenant if tenant is None else tenant)
        if scope != revision.tenant:
            raise ValidationError(
                f"cannot install revision owned by tenant {revision.tenant!r} into {scope!r}"
            )
        with self._lock:
            self._revisions.setdefault(revision.revision_id, revision)
            values = self._names.setdefault((scope, revision.name), [])
            if revision.revision_id not in values:
                values.append(revision.revision_id)

    def rehydrate(
        self,
        *,
        name: str,
        generation: int,
        spec: CompositionSpec,
        tenant: str = DEFAULT_TENANT,
    ) -> CompositionRevision:
        """Rebuild a revision with its archived generation and identity.

        Unlike :meth:`publish`, this does not auto-increment the generation: it
        reconstructs an immutable revision exactly as it was originally recorded,
        which is what archive replay needs to recover scoped revision IDs.
        """
        if generation < 1:
            raise ValidationError("rehydrated generation must be positive")
        scope = normalize_tenant(tenant)
        resolved = resolve(spec, self.adapters)
        revision_id = digest(
            {
                "tenant": scope,
                "name": name,
                "generation": generation,
                "equivalence_key": resolved.equivalence_key,
            }
        )
        revision = CompositionRevision(revision_id, name, generation, resolved, scope)
        with self._lock:
            existing = self._revisions.get(revision_id)
            if existing is not None and existing != revision:
                raise ValidationError(
                    f"revision identity {revision_id!r} is already bound to different content"
                )
            self._revisions[revision_id] = revision
            values = self._names.setdefault((scope, name), [])
            if revision_id not in values:
                values.append(revision_id)
                values.sort(
                    key=lambda rid: self._revisions[rid].generation
                )
        return revision

    def revisions(self, *, tenant: str | None = None) -> tuple[CompositionRevision, ...]:
        with self._lock:
            if tenant is None:
                return tuple(self._revisions[key] for key in sorted(self._revisions))
            scope = normalize_tenant(tenant)
            ids = [
                revision_id
                for (revision_tenant, _), revision_ids in self._names.items()
                if revision_tenant == scope
                for revision_id in revision_ids
            ]
            return tuple(self._revisions[key] for key in sorted(ids))
