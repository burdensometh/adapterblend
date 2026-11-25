"""Immutable adapter versions and a name-indexed catalog."""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import Iterable, Mapping

from adapterblend.model.fingerprint import digest
from adapterblend.model.graph import BaseModel
from adapterblend.model.tensor import Matrix, as_matrix, serialize_matrix, shape
from adapterblend.runtime.errors import UnknownAdapter, ValidationError

from .schema import AdapterDocument, parse_document
from .validate import validate_document


@dataclass(frozen=True)
class AdapterLayer:
    name: str
    down: Matrix
    up: Matrix
    alpha: float

    @property
    def rank(self) -> int:
        return shape(self.down)[0]

    @property
    def scale(self) -> float:
        return self.alpha / self.rank

    def as_payload(self) -> dict[str, object]:
        return {
            "name": self.name,
            "down": serialize_matrix(self.down),
            "up": serialize_matrix(self.up),
            "alpha": self.alpha,
        }


@dataclass(frozen=True)
class AdapterVersion:
    version_id: str
    name: str
    base_fingerprint: str
    layers: tuple[AdapterLayer, ...]
    metadata: tuple[tuple[str, str], ...]

    @property
    def layer_map(self) -> dict[str, AdapterLayer]:
        return {layer.name: layer for layer in self.layers}

    def as_payload(self) -> dict[str, object]:
        return {
            "schema": "adapterblend.adapter.v2",
            "name": self.name,
            "base_fingerprint": self.base_fingerprint,
            "layers": [layer.as_payload() for layer in self.layers],
            "metadata": dict(self.metadata),
        }


def build_version(document: AdapterDocument, model: BaseModel) -> AdapterVersion:
    validate_document(document, model)
    layers = tuple(
        AdapterLayer(
            name=layer.name,
            down=as_matrix(layer.down, name=f"{layer.name}.down"),
            up=as_matrix(layer.up, name=f"{layer.name}.up"),
            alpha=layer.alpha,
        )
        for layer in sorted(document.layers, key=lambda item: item.name)
    )
    payload = {
        "schema": document.schema,
        "name": document.name,
        "base_fingerprint": document.base_fingerprint,
        "layers": [layer.as_payload() for layer in layers],
        "metadata": dict(sorted(document.metadata.items())),
    }
    return AdapterVersion(
        version_id=digest(payload),
        name=document.name,
        base_fingerprint=document.base_fingerprint,
        layers=layers,
        metadata=tuple(sorted(document.metadata.items())),
    )


class AdapterCatalog:
    """Thread-safe catalog; versions never mutate and names point at a latest version."""

    def __init__(self, model: BaseModel) -> None:
        self.model = model
        self._versions: dict[str, AdapterVersion] = {}
        self._by_name: dict[str, list[str]] = {}
        self._lock = RLock()

    def import_payload(self, payload: Mapping[str, object]) -> AdapterVersion:
        document = parse_document(payload)
        version = build_version(document, self.model)
        with self._lock:
            existing = self._versions.get(version.version_id)
            if existing is not None:
                return existing
            self._versions[version.version_id] = version
            self._by_name.setdefault(version.name, []).append(version.version_id)
            return version

    def install(self, version: AdapterVersion) -> AdapterVersion:
        if version.base_fingerprint != self.model.fingerprint:
            raise ValidationError("cannot install adapter for another base model")
        with self._lock:
            self._versions.setdefault(version.version_id, version)
            versions = self._by_name.setdefault(version.name, [])
            if version.version_id not in versions:
                versions.append(version.version_id)
        return version

    def resolve(self, reference: str) -> AdapterVersion:
        with self._lock:
            if reference in self._versions:
                return self._versions[reference]
            versions = self._by_name.get(reference)
            if versions:
                return self._versions[versions[-1]]
        raise UnknownAdapter(f"adapter {reference!r} does not exist")

    def require_version(self, version_id: str) -> AdapterVersion:
        with self._lock:
            try:
                return self._versions[version_id]
            except KeyError as error:
                raise UnknownAdapter(f"adapter version {version_id!r} does not exist") from error

    def versions(self, name: str | None = None) -> tuple[AdapterVersion, ...]:
        with self._lock:
            if name is None:
                return tuple(self._versions[key] for key in sorted(self._versions))
            return tuple(self._versions[key] for key in self._by_name.get(name, ()))

    def inventory(self) -> list[dict[str, object]]:
        return [
            {
                "version_id": version.version_id,
                "name": version.name,
                "layers": [layer.name for layer in version.layers],
                "ranks": {layer.name: layer.rank for layer in version.layers},
            }
            for version in self.versions()
        ]
