"""Validate and import an all-or-nothing adapter bundle."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from adapterblend.model.fingerprint import digest
from adapterblend.runtime.errors import ValidationError

from .loader import AdapterCatalog, AdapterVersion, build_version
from .schema import parse_document


@dataclass(frozen=True)
class BundleReceipt:
    bundle_id: str
    version_ids: tuple[str, ...]
    names: tuple[str, ...]

    def as_payload(self) -> dict[str, object]:
        return {
            "bundle_id": self.bundle_id,
            "version_ids": list(self.version_ids),
            "names": list(self.names),
        }


def prepare_bundle(
    catalog: AdapterCatalog,
    payloads: Iterable[Mapping[str, object]],
) -> tuple[AdapterVersion, ...]:
    values = tuple(payloads)
    if not values:
        raise ValidationError("adapter bundle must not be empty")
    prepared = tuple(build_version(parse_document(payload), catalog.model) for payload in values)
    ids = [version.version_id for version in prepared]
    if len(ids) != len(set(ids)):
        raise ValidationError("adapter bundle contains duplicate versions")
    names = [version.name for version in prepared]
    if len(names) != len(set(names)):
        raise ValidationError("adapter bundle contains repeated names")
    return prepared


def import_bundle(
    catalog: AdapterCatalog,
    payloads: Iterable[Mapping[str, object]],
) -> BundleReceipt:
    # Preparing every version before installing any of them prevents a late
    # invalid layer from leaving a partially visible bundle.
    prepared = prepare_bundle(catalog, payloads)
    for version in prepared:
        catalog.install(version)
    version_ids = tuple(version.version_id for version in prepared)
    names = tuple(version.name for version in prepared)
    return BundleReceipt(
        bundle_id=digest({"versions": list(version_ids), "names": list(names)}),
        version_ids=version_ids,
        names=names,
    )


def bundle_inventory(
    receipt: BundleReceipt,
    catalog: AdapterCatalog,
) -> list[dict[str, object]]:
    result = []
    for version_id in receipt.version_ids:
        version = catalog.require_version(version_id)
        result.append(
            {
                "version_id": version.version_id,
                "name": version.name,
                "targets": [layer.name for layer in version.layers],
                "ranks": {layer.name: layer.rank for layer in version.layers},
            }
        )
    return result
