"""Rehydrate archived versions and compare replayed numerical output."""

from __future__ import annotations

from typing import Any, Mapping

from adapterblend.compose.catalog import CompositionCatalog
from adapterblend.compose.spec import CompositionMember, CompositionSpec
from adapterblend.importer.loader import AdapterCatalog
from adapterblend.model.graph import BaseModel
from adapterblend.model.tensor import max_abs_difference
from adapterblend.routing.binding import RequestBinding
from adapterblend.runtime.errors import ArchiveError, ReplayMismatch
from adapterblend.runtime.session import RuntimeSession
from adapterblend.tenancy import DEFAULT_TENANT, normalize_tenant

from .store import ArchiveStore


def _array(value: object, *, name: str) -> list[Any]:
    if not isinstance(value, list):
        raise ArchiveError(f"{name} must be an array")
    return value


def _scope_of(raw: Mapping[str, object]) -> str:
    # Archives written before multi-tenancy carry no tenant field and belong to
    # the default scope, preserving their original ownership on replay.
    if "tenant" not in raw:
        return DEFAULT_TENANT
    return normalize_tenant(raw.get("tenant"))


def replay_archive(
    store: ArchiveStore,
    archive_id: str,
    model: BaseModel,
    *,
    tolerance: float = 1e-12,
) -> tuple[dict[str, object], ...]:
    manifest = store.load_manifest(archive_id)
    if manifest.base_fingerprint != model.fingerprint:
        raise ReplayMismatch("archive base fingerprint does not match replay model")
    payload = store.load_payload(archive_id)
    adapters = AdapterCatalog(model)
    archived_to_installed: dict[str, str] = {}
    for raw in _array(payload.get("adapters"), name="adapters"):
        if not isinstance(raw, Mapping):
            raise ArchiveError("adapter entry must be an object")
        archived_id = str(raw.get("version_id", ""))
        imported = adapters.import_payload(raw)
        if imported.version_id != archived_id:
            raise ReplayMismatch("archived adapter identity changed during import")
        archived_to_installed[archived_id] = imported.version_id
    compositions = CompositionCatalog(adapters)
    # Key by (tenant, archived revision id) so same-name revisions owned by
    # different tenants never alias during rehydration.
    revision_map: dict[tuple[str, str], object] = {}
    for raw in _array(payload.get("compositions"), name="compositions"):
        if not isinstance(raw, Mapping):
            raise ArchiveError("composition entry must be an object")
        legacy_scope = "tenant" not in raw
        tenant = _scope_of(raw)
        members = []
        for member in _array(raw.get("members"), name="composition.members"):
            if not isinstance(member, Mapping):
                raise ArchiveError("composition member must be an object")
            members.append(
                CompositionMember(
                    archived_to_installed[str(member.get("version_id", ""))],
                    float(member.get("coefficient", 0.0)),
                )
            )
        try:
            generation = int(raw.get("generation", 1))
        except (TypeError, ValueError) as error:
            raise ArchiveError("composition generation must be an integer") from error
        # Reconstruct with the archived generation and tenant so the scoped
        # revision identity is recovered exactly instead of re-auto-incremented.
        published = compositions.rehydrate(
            name=str(raw.get("name", "")),
            generation=generation,
            spec=CompositionSpec.create(members),
            tenant=tenant,
        )
        archived_revision_id = str(raw.get("revision_id", ""))
        if published.revision_id != archived_revision_id:
            if not legacy_scope or tenant != DEFAULT_TENANT:
                # New archives derive revision identity from the tenant, so a
                # mismatch means the archived scope was not faithfully restored.
                raise ReplayMismatch(
                    "archived composition identity changed during replay"
                )
            # Pre-multi-tenancy archives carry revision IDs minted without a
            # tenant in the digest. Keep their original ID in the request map so
            # tenant-less requests still bind, while execution uses the rebuilt
            # default-scope revision.
        revision_map[(tenant, archived_revision_id)] = published
    requests = _array(payload.get("requests"), name="requests")
    expected = _array(payload.get("results"), name="results")
    bindings = []
    for raw in requests:
        if not isinstance(raw, Mapping):
            raise ArchiveError("request entry must be an object")
        tenant = _scope_of(raw)
        revision_id = str(raw.get("revision_id", ""))
        revision = revision_map.get((tenant, revision_id))
        if revision is None:
            raise ReplayMismatch(
                f"request references missing revision {revision_id!r} for tenant {tenant!r}"
            )
        bindings.append(
            RequestBinding.create(
                str(raw.get("request_id", "")),
                raw.get("input", []),  # type: ignore[arg-type]
                revision,  # type: ignore[arg-type]
                namespace=str(raw.get("namespace", "default")),
                tenant=tenant,
            )
        )
    actual = RuntimeSession(model).execute(bindings)
    if len(actual) != len(expected):
        raise ReplayMismatch("replay output count differs")
    reports = []
    for record, raw in zip(actual, expected):
        if not isinstance(raw, Mapping):
            raise ArchiveError("result entry must be an object")
        expected_output = tuple(float(item) for item in raw.get("output", []))  # type: ignore[arg-type]
        difference = max_abs_difference(record.output, expected_output)
        if difference > tolerance:
            raise ReplayMismatch(
                f"request {record.request_id} differs by {difference}, tolerance {tolerance}"
            )
        reports.append(
            {
                "request_id": record.request_id,
                "tenant": record.tenant,
                "max_abs_difference": difference,
                "within_tolerance": True,
            }
        )
    return tuple(reports)
