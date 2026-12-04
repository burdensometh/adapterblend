"""High-level product API joining all production responsibilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

from adapterblend.archive.store import ArchiveStore
from adapterblend.compose.catalog import CompositionCatalog, CompositionRevision
from adapterblend.compose.spec import CompositionMember, CompositionSpec
from adapterblend.importer.legacy import import_document
from adapterblend.importer.loader import AdapterCatalog, AdapterVersion
from adapterblend.migration import (
    LayerMapping,
    MigrationReceipt,
    create_layer_mapping,
    migrate_to_catalog,
)
from adapterblend.model.graph import BaseModel
from adapterblend.model.tensor import Vector, serialize_vector
from adapterblend.routing.binding import RequestBinding
from adapterblend.routing.policy import RoutingPolicy
from adapterblend.runtime.cache import NumericCache
from adapterblend.runtime.errors import AdapterBlendError
from adapterblend.runtime.executor import ExecutionRecord
from adapterblend.runtime.session import RuntimeSession
from adapterblend.verify.witness import NumericWitness, create_witness


@dataclass(frozen=True)
class BatchItem:
    request_id: str
    input: tuple[float, ...]
    composition: str
    namespace: str = "default"


@dataclass(frozen=True)
class BatchResult:
    request_id: str
    namespace: str
    output: Vector | None
    revision_id: str | None
    cache_hit: bool
    error: dict[str, str] | None = None

    def as_payload(self) -> dict[str, object]:
        return {
            "request_id": self.request_id,
            "namespace": self.namespace,
            "output": serialize_vector(self.output) if self.output is not None else None,
            "revision_id": self.revision_id,
            "cache_hit": self.cache_hit,
            "error": self.error,
        }


class AdapterService:
    def __init__(
        self,
        model: BaseModel,
        *,
        policy: RoutingPolicy | None = None,
        cache_capacity: int = 512,
    ) -> None:
        self.model = model
        self.adapters = AdapterCatalog(model)
        self.compositions = CompositionCatalog(self.adapters)
        self.session = RuntimeSession(
            model,
            policy or RoutingPolicy(),
            NumericCache(cache_capacity),
        )

    def import_adapter(self, payload: Mapping[str, object]) -> AdapterVersion:
        return self.adapters.import_payload(import_document(payload))

    def register_layer_mapping(
        self,
        payload: Mapping[str, object],
        source_model: BaseModel,
    ) -> LayerMapping:
        """Verify an explicit old-to-new layer mapping against both revisions.

        The service's own model is the revision target. A mapping is only
        accepted when each mapped layer keeps identical shapes and numerical
        values; target conflicts and changed operators are rejected here.
        """
        return create_layer_mapping(payload, source_model, self.model)

    def migrate_adapter(
        self,
        version: AdapterVersion,
        mapping: LayerMapping,
    ) -> tuple[AdapterVersion, MigrationReceipt]:
        """Migrate one adapter version onto this service's model revision.

        Returns a new content-addressed version installed in this catalog. The
        source version is never mutated and remains replayable on its own
        model; the migrated version carries provenance metadata linking it to
        the source and to the mapping that authorized the rename.
        """
        return migrate_to_catalog(version, mapping, self.adapters)

    def publish_composition(
        self,
        name: str,
        members: Iterable[CompositionMember],
    ) -> CompositionRevision:
        return self.compositions.publish(name, CompositionSpec.create(members))

    def bind(self, item: BatchItem) -> RequestBinding:
        revision = self.compositions.resolve(item.composition)
        return RequestBinding.create(
            item.request_id,
            item.input,
            revision,
            namespace=item.namespace,
        )

    def execute(self, items: Iterable[BatchItem], *, isolate_errors: bool = False) -> tuple[BatchResult, ...]:
        values = tuple(items)
        if not isolate_errors:
            bindings = tuple(self.bind(item) for item in values)
            records = self.session.execute(bindings)
            return tuple(self._result(record) for record in records)
        results: list[BatchResult] = []
        for item in values:
            try:
                record = self.session.execute((self.bind(item),))[0]
                results.append(self._result(record))
            except AdapterBlendError as error:
                results.append(
                    BatchResult(
                        request_id=item.request_id,
                        namespace=item.namespace,
                        output=None,
                        revision_id=None,
                        cache_hit=False,
                        error=error.as_dict(),
                    )
                )
        return tuple(results)

    def execute_with_witness(
        self,
        items: Iterable[BatchItem],
    ) -> tuple[tuple[BatchResult, NumericWitness], ...]:
        bindings = tuple(self.bind(item) for item in items)
        records = self.session.execute(bindings)
        return tuple(
            (self._result(record), create_witness(self.model, binding, record))
            for binding, record in zip(bindings, records)
        )

    def archive_batch(
        self,
        root: str | Path,
        items: Iterable[BatchItem],
    ) -> str:
        values = tuple(items)
        bindings = tuple(self.bind(item) for item in values)
        records = self.session.execute(bindings)
        adapter_ids = {
            member.version.version_id
            for binding in bindings
            for member in binding.composition.resolved.members
        }
        revisions = {binding.composition.revision_id: binding.composition for binding in bindings}
        request_payloads = [
            {
                "request_id": binding.request_id,
                "namespace": binding.namespace,
                "input": serialize_vector(binding.input_vector),
                "revision_id": binding.composition.revision_id,
            }
            for binding in bindings
        ]
        manifest = ArchiveStore(root).publish(
            base_fingerprint=self.model.fingerprint,
            adapters=[self.adapters.require_version(version_id) for version_id in sorted(adapter_ids)],
            compositions=[revisions[key] for key in sorted(revisions)],
            requests=request_payloads,
            results=records,
        )
        return manifest.archive_id

    @staticmethod
    def _result(record: ExecutionRecord) -> BatchResult:
        return BatchResult(
            request_id=record.request_id,
            namespace=record.namespace,
            output=record.output,
            revision_id=record.revision_id,
            cache_hit=record.cache_hit,
        )
