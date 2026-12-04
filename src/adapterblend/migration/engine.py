"""Migrate immutable adapter versions across a renamed base model revision.

Migration is a pure, content-addressed derivation: the source adapter version
is never modified or removed. Its numerical matrices are copied unchanged onto
the target layer names supplied by a verified :class:`LayerMapping`, and the
resulting version is validated against the target model through the same
importer path as every other adapter. The new version therefore receives a new
identity pinned to the target fingerprint, while the old version remains
available for archival replay on the original model.
"""

from __future__ import annotations

from dataclasses import dataclass

from adapterblend.importer.loader import AdapterCatalog, AdapterVersion, build_version
from adapterblend.importer.schema import AdapterDocument, LayerDocument
from adapterblend.model.graph import BaseModel
from adapterblend.runtime.errors import MigrationRejected

from .mapping import LayerMapping

MIGRATION_PROVENANCE_KEY = "migrated_with"
MIGRATION_SOURCE_KEY = "migrated_from_version"
MIGRATION_SOURCE_FINGERPRINT_KEY = "migrated_from_base"


@dataclass(frozen=True)
class MigrationReceipt:
    source_version_id: str
    migrated_version_id: str
    mapping_id: str
    source_fingerprint: str
    target_fingerprint: str
    renamed_layers: tuple[tuple[str, str], ...]

    def as_payload(self) -> dict[str, object]:
        return {
            "source_version_id": self.source_version_id,
            "migrated_version_id": self.migrated_version_id,
            "mapping_id": self.mapping_id,
            "source_fingerprint": self.source_fingerprint,
            "target_fingerprint": self.target_fingerprint,
            "renamed_layers": [
                {"source": source, "target": target}
                for source, target in self.renamed_layers
            ],
        }


def _build_migrated_document(
    version: AdapterVersion,
    mapping: LayerMapping,
    target_model: BaseModel,
) -> tuple[AdapterDocument, tuple[tuple[str, str], ...]]:
    if version.base_fingerprint != mapping.source_fingerprint:
        raise MigrationRejected(
            f"adapter {version.version_id!r} targets {version.base_fingerprint}, "
            f"but mapping source is {mapping.source_fingerprint}"
        )
    target_layers = target_model.layer_map
    renamed: list[tuple[str, str]] = []
    documents: list[LayerDocument] = []
    for layer in version.layers:
        target_name = mapping.target_for(layer.name)
        if target_name is None:
            raise MigrationRejected(
                f"adapter {version.version_id!r} targets layer {layer.name!r} which the "
                "mapping does not cover; partial migration of an adapter is not allowed"
            )
        if target_name not in target_layers:
            raise MigrationRejected(
                f"mapped target layer {target_name!r} does not exist in the target model"
            )
        renamed.append((layer.name, target_name))
        documents.append(
            LayerDocument(
                name=target_name,
                down=[list(row) for row in layer.down],
                up=[list(row) for row in layer.up],
                alpha=layer.alpha,
            )
        )

    metadata = dict(version.metadata)
    metadata[MIGRATION_PROVENANCE_KEY] = mapping.mapping_id
    metadata[MIGRATION_SOURCE_KEY] = version.version_id
    metadata[MIGRATION_SOURCE_FINGERPRINT_KEY] = version.base_fingerprint
    return AdapterDocument(
        schema="adapterblend.adapter.v2",
        name=version.name,
        base_fingerprint=mapping.target_fingerprint,
        layers=tuple(documents),
        metadata=metadata,
    ), tuple(sorted(renamed))


def migrate_version(
    version: AdapterVersion,
    mapping: LayerMapping,
    target_model: BaseModel,
) -> tuple[AdapterVersion, MigrationReceipt]:
    """Derive a target-model adapter version without touching the source version."""
    if mapping.target_fingerprint != target_model.fingerprint:
        raise MigrationRejected(
            f"mapping target {mapping.target_fingerprint} does not match model "
            f"{target_model.fingerprint}"
        )
    document, renamed = _build_migrated_document(version, mapping, target_model)
    # build_version runs the full target-model contract validation (fingerprint,
    # layer existence, rank and width checks) before an identity is issued.
    migrated = build_version(document, target_model)
    receipt = MigrationReceipt(
        source_version_id=version.version_id,
        migrated_version_id=migrated.version_id,
        mapping_id=mapping.mapping_id,
        source_fingerprint=mapping.source_fingerprint,
        target_fingerprint=mapping.target_fingerprint,
        renamed_layers=renamed,
    )
    return migrated, receipt


def migrate_to_catalog(
    version: AdapterVersion,
    mapping: LayerMapping,
    target_catalog: AdapterCatalog,
) -> tuple[AdapterVersion, MigrationReceipt]:
    """Migrate and install the derived version into the target catalog.

    Installation is idempotent: re-migrating the same source under the same
    mapping returns the already-installed content-addressed version.
    """
    migrated, receipt = migrate_version(version, mapping, target_catalog.model)
    return target_catalog.install(migrated), receipt
