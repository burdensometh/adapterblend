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
