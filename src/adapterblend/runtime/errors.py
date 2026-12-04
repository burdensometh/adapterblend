"""Typed failures surfaced by the service boundary."""


class AdapterBlendError(Exception):
    code = "adapterblend_error"

    def as_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": str(self)}


class ValidationError(AdapterBlendError):
    code = "validation_error"


class FingerprintMismatch(ValidationError):
    code = "base_fingerprint_mismatch"


class ShapeMismatch(ValidationError):
    code = "shape_mismatch"


class LayerMappingError(ValidationError):
    """A layer mapping document is malformed or does not bind to the given models."""

    code = "layer_mapping_error"


class MappingTargetConflict(LayerMappingError):
    """Two source layers claim the same target layer."""

    code = "mapping_target_conflict"


class LayerContractMismatch(LayerMappingError):
    """A mapped layer pair differs in shape or in concrete numerical values."""

    code = "layer_contract_mismatch"


class MigrationRejected(ValidationError):
    """An adapter cannot be migrated under the supplied mapping."""

    code = "migration_rejected"


class UnknownAdapter(AdapterBlendError):
    code = "unknown_adapter"


class UnknownComposition(AdapterBlendError):
    code = "unknown_composition"


class CapacityExceeded(AdapterBlendError):
    code = "capacity_exceeded"


class ArchiveError(AdapterBlendError):
    code = "archive_error"


class ReplayMismatch(ArchiveError):
    code = "replay_mismatch"
