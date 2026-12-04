"""Cross-revision adapter migration behind explicit, verified layer mappings."""

from .engine import (
    MigrationReceipt,
    migrate_to_catalog,
    migrate_version,
)
from .mapping import (
    LayerMapping,
    LayerMappingEntry,
    create_layer_mapping,
    layer_mapping_from_pairs,
    mapping_contract_report,
    parse_layer_mapping,
)

__all__ = [
    "LayerMapping",
    "LayerMappingEntry",
    "MigrationReceipt",
    "create_layer_mapping",
    "layer_mapping_from_pairs",
    "mapping_contract_report",
    "parse_layer_mapping",
    "migrate_to_catalog",
    "migrate_version",
]
