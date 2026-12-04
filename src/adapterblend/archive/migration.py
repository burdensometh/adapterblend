"""Archive v1 to v2 migration with stable identities."""

from __future__ import annotations

from typing import Mapping

from adapterblend.runtime.errors import ArchiveError
from adapterblend.tenancy import DEFAULT_TENANT


def migrate_v1(value: Mapping[str, object]) -> dict[str, object]:
    if value.get("schema") != "adapterblend.archive.v1":
        raise ArchiveError("input is not an archive v1 document")
    requests = value.get("items", [])
    if not isinstance(requests, list):
        raise ArchiveError("v1 items must be an array")
    migrated = []
    for index, item in enumerate(requests):
        if not isinstance(item, Mapping):
            raise ArchiveError(f"v1 item {index} must be an object")
        migrated.append(
            {
                "request_id": str(item.get("id", index)),
                "namespace": str(item.get("scope", "default")),
                # Pre-tenancy archives were all owned by the default scope.
                "tenant": DEFAULT_TENANT,
                "input": item.get("input"),
                "revision_id": str(item.get("composition_revision", "")),
            }
        )
    compositions = value.get("compositions", [])
    if isinstance(compositions, list):
        compositions = [
            dict(item, tenant=DEFAULT_TENANT) if isinstance(item, Mapping) else item
            for item in compositions
        ]
    return {
        "schema": "adapterblend.archive.v2-import",
        "base_fingerprint": str(value.get("base", "")),
        "adapters": value.get("adapters", []),
        "compositions": compositions,
        "requests": migrated,
        "results": value.get("outputs", []),
    }
