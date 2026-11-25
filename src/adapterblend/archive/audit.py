"""Offline archive integrity audit."""

from __future__ import annotations

from dataclasses import dataclass

from adapterblend.runtime.errors import ArchiveError

from .store import ArchiveStore


@dataclass(frozen=True)
class AuditIssue:
    archive_id: str
    code: str
    message: str

    def as_payload(self) -> dict[str, str]:
        return {"archive_id": self.archive_id, "code": self.code, "message": self.message}


@dataclass(frozen=True)
class AuditReport:
    inspected: int
    valid: int
    issues: tuple[AuditIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues and self.inspected == self.valid

    def as_payload(self) -> dict[str, object]:
        return {
            "inspected": self.inspected,
            "valid": self.valid,
            "ok": self.ok,
            "issues": [issue.as_payload() for issue in self.issues],
        }


def audit_store(store: ArchiveStore) -> AuditReport:
    issues = []
    inspected = 0
    valid = 0
    for child in sorted(store.root.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        inspected += 1
        try:
            manifest = store.load_manifest(child.name)
            payload = store.load_payload(child.name)
            requests = payload.get("requests")
            results = payload.get("results")
            adapters = payload.get("adapters")
            compositions = payload.get("compositions")
            if not isinstance(requests, list) or not isinstance(results, list):
                raise ArchiveError("requests and results must be arrays")
            if len(requests) != manifest.request_count or len(results) != manifest.request_count:
                raise ArchiveError("manifest request count differs from payload")
            if not isinstance(adapters, list) or not isinstance(compositions, list):
                raise ArchiveError("adapters and compositions must be arrays")
            adapter_ids = sorted(str(item.get("version_id", "")) for item in adapters if isinstance(item, dict))
            composition_ids = sorted(
                str(item.get("revision_id", ""))
                for item in compositions
                if isinstance(item, dict)
            )
            if adapter_ids != list(manifest.adapter_versions):
                raise ArchiveError("manifest adapter inventory differs from payload")
            if composition_ids != list(manifest.composition_revisions):
                raise ArchiveError("manifest composition inventory differs from payload")
            valid += 1
        except ArchiveError as error:
            issues.append(AuditIssue(child.name, error.code, str(error)))
    return AuditReport(inspected=inspected, valid=valid, issues=tuple(issues))
