"""Filesystem archive with manifest-last publication."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Iterable, Mapping

from adapterblend.compose.catalog import CompositionRevision
from adapterblend.importer.loader import AdapterVersion
from adapterblend.model.fingerprint import canonical_json, digest
from adapterblend.runtime.errors import ArchiveError
from adapterblend.runtime.executor import ExecutionRecord

from .manifest import ArchiveManifest


class ArchiveStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def publish(
        self,
        *,
        base_fingerprint: str,
        adapters: Iterable[AdapterVersion],
        compositions: Iterable[CompositionRevision],
        requests: Iterable[Mapping[str, object]],
        results: Iterable[ExecutionRecord],
    ) -> ArchiveManifest:
        adapter_values = tuple(adapters)
        composition_values = tuple(compositions)
        request_values = tuple(dict(item) for item in requests)
        result_values = []
        for result in results:
            value = result.as_payload()
            # Cache residency is an execution diagnostic, not part of the
            # mathematical replay identity. Archiving it would make the same
            # request set acquire a different archive ID after a warm run.
            value.pop("cache_hit", None)
            result_values.append(value)
        result_values = tuple(result_values)
        if len(request_values) != len(result_values):
            raise ArchiveError("request and result counts differ")
        payload = {
            "adapters": [version.as_payload() | {"version_id": version.version_id} for version in adapter_values],
            "compositions": [revision.as_payload() for revision in composition_values],
            "requests": list(request_values),
            "results": list(result_values),
        }
        payload_digest = digest(payload)
        manifest = ArchiveManifest.create(
            base_fingerprint=base_fingerprint,
            adapter_versions=tuple(sorted(version.version_id for version in adapter_values)),
            composition_revisions=tuple(sorted(item.revision_id for item in composition_values)),
            request_count=len(request_values),
            payload_digest=payload_digest,
        )
        target = self.root / manifest.archive_id
        if target.exists():
            existing = self.load_manifest(manifest.archive_id)
            if existing != manifest:
                raise ArchiveError("archive identity collision")
            return existing
        temporary = Path(tempfile.mkdtemp(prefix=".adapterblend-", dir=self.root))
        try:
            self._write_json(temporary / "payload.json", payload)
            self._write_json(temporary / "manifest.pending.json", manifest.as_payload())
            os.replace(temporary / "manifest.pending.json", temporary / "manifest.json")
            os.replace(temporary, target)
        except Exception as error:
            shutil.rmtree(temporary, ignore_errors=True)
            if isinstance(error, ArchiveError):
                raise
            raise ArchiveError(f"failed to publish archive: {error}") from error
        return manifest

    def _write_json(self, path: Path, value: object) -> None:
        with path.open("wb") as handle:
            handle.write(canonical_json(value))
            handle.write(b"\n")
            handle.flush()
            os.fsync(handle.fileno())

    def load_manifest(self, archive_id: str) -> ArchiveManifest:
        path = self.root / archive_id / "manifest.json"
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ArchiveError(f"cannot load archive manifest: {error}") from error
        if not isinstance(value, Mapping):
            raise ArchiveError("manifest root must be an object")
        manifest = ArchiveManifest.parse(value)
        if manifest.archive_id != archive_id:
            raise ArchiveError("archive directory and manifest identities differ")
        return manifest

    def load_payload(self, archive_id: str) -> dict[str, object]:
        manifest = self.load_manifest(archive_id)
        path = self.root / archive_id / "payload.json"
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ArchiveError(f"cannot load archive payload: {error}") from error
        if not isinstance(value, dict) or digest(value) != manifest.payload_digest:
            raise ArchiveError("archive payload digest mismatch")
        return value

    def list_archives(self) -> tuple[ArchiveManifest, ...]:
        manifests = []
        for child in sorted(self.root.iterdir()):
            if child.is_dir() and not child.name.startswith("."):
                manifests.append(self.load_manifest(child.name))
        return tuple(manifests)
