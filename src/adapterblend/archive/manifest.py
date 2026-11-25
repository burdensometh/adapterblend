"""Portable archive contract."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from adapterblend.model.fingerprint import digest
from adapterblend.runtime.errors import ArchiveError


@dataclass(frozen=True)
class ArchiveManifest:
    schema: str
    archive_id: str
    base_fingerprint: str
    adapter_versions: tuple[str, ...]
    composition_revisions: tuple[str, ...]
    request_count: int
    payload_digest: str

    @classmethod
    def create(
        cls,
        *,
        base_fingerprint: str,
        adapter_versions: tuple[str, ...],
        composition_revisions: tuple[str, ...],
        request_count: int,
        payload_digest: str,
    ) -> "ArchiveManifest":
        body = {
            "schema": "adapterblend.archive.v2",
            "base_fingerprint": base_fingerprint,
            "adapter_versions": list(adapter_versions),
            "composition_revisions": list(composition_revisions),
            "request_count": request_count,
            "payload_digest": payload_digest,
        }
        return cls(
            schema="adapterblend.archive.v2",
            archive_id=digest(body),
            base_fingerprint=base_fingerprint,
            adapter_versions=tuple(adapter_versions),
            composition_revisions=tuple(composition_revisions),
            request_count=request_count,
            payload_digest=payload_digest,
        )

    def as_payload(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "archive_id": self.archive_id,
            "base_fingerprint": self.base_fingerprint,
            "adapter_versions": list(self.adapter_versions),
            "composition_revisions": list(self.composition_revisions),
            "request_count": self.request_count,
            "payload_digest": self.payload_digest,
        }

    @classmethod
    def parse(cls, value: Mapping[str, object]) -> "ArchiveManifest":
        if value.get("schema") != "adapterblend.archive.v2":
            raise ArchiveError("unsupported archive manifest schema")
        try:
            manifest = cls(
                schema=str(value["schema"]),
                archive_id=str(value["archive_id"]),
                base_fingerprint=str(value["base_fingerprint"]),
                adapter_versions=tuple(str(item) for item in value["adapter_versions"]),  # type: ignore[arg-type]
                composition_revisions=tuple(str(item) for item in value["composition_revisions"]),  # type: ignore[arg-type]
                request_count=int(value["request_count"]),
                payload_digest=str(value["payload_digest"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ArchiveError(f"invalid archive manifest: {error}") from error
        expected = cls.create(
            base_fingerprint=manifest.base_fingerprint,
            adapter_versions=manifest.adapter_versions,
            composition_revisions=manifest.composition_revisions,
            request_count=manifest.request_count,
            payload_digest=manifest.payload_digest,
        )
        if expected.archive_id != manifest.archive_id:
            raise ArchiveError("archive manifest identity does not match its contents")
        return manifest
