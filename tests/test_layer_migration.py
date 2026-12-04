from __future__ import annotations

import tempfile
import unittest

from adapterblend.api import AdapterService, BatchItem
from adapterblend.archive.replay import replay_archive
from adapterblend.archive.store import ArchiveStore
from adapterblend.compose.spec import CompositionMember
from adapterblend.demo import adapter_payload, demo_model
from adapterblend.importer.loader import build_version
from adapterblend.importer.schema import parse_document
from adapterblend.migration import (
    create_layer_mapping,
    layer_mapping_from_pairs,
    migrate_to_catalog,
    migrate_version,
)
from adapterblend.model.graph import BaseModel, LinearLayer
from adapterblend.runtime.errors import (
    FingerprintMismatch,
    LayerContractMismatch,
    LayerMappingError,
    MappingTargetConflict,
    MigrationRejected,
    ValidationError,
)
from adapterblend.verify.reference import compare_reference


def renamed_model(model: BaseModel, names: dict[str, str]) -> BaseModel:
    """Build a revision whose only change is layer names; weights stay identical."""
    return BaseModel.create(
        [
            LinearLayer.create(
                names.get(layer.name, layer.name),
                layer.weight,
                layer.bias,
            )
            for layer in model.layers
        ]
    )


def renamed_model_with_value_change(
    model: BaseModel,
    names: dict[str, str],
    *,
    changed_layer: str,
) -> BaseModel:
    layers = []
    for layer in model.layers:
        weight = layer.weight
        if layer.name == changed_layer:
            weight = tuple(
                tuple(value + 0.25 for value in row) for row in layer.weight
            )
        layers.append(
            LinearLayer.create(names.get(layer.name, layer.name), weight, layer.bias)
        )
    return BaseModel.create(layers)


def mapping_payload(
    source: BaseModel,
    target: BaseModel,
    pairs: dict[str, str],
) -> dict[str, object]:
    return {
        "schema": "adapterblend.layer-mapping.v1",
        "source_fingerprint": source.fingerprint,
        "target_fingerprint": target.fingerprint,
        "layers": [
            {"source": old, "target": new}
            for old, new in sorted(pairs.items())
        ],
    }


class LayerMappingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.old = demo_model()
        self.names = {"encoder": "model.encoder", "head": "model.head"}
        self.new = renamed_model(self.old, self.names)

    def test_renamed_revision_has_different_fingerprint(self) -> None:
        self.assertNotEqual(self.old.fingerprint, self.new.fingerprint)

    def test_mapping_accepts_identical_contract_under_new_names(self) -> None:
        mapping = layer_mapping_from_pairs(self.old, self.new, self.names)
        self.assertEqual(mapping.source_fingerprint, self.old.fingerprint)
        self.assertEqual(mapping.target_fingerprint, self.new.fingerprint)
        self.assertEqual(
            mapping.layer_map, {"encoder": "model.encoder", "head": "model.head"}
        )
        # Identity is content-addressed and stable across rebuilds.
        again = create_layer_mapping(
            mapping_payload(self.old, self.new, self.names), self.old, self.new
        )
        self.assertEqual(again.mapping_id, mapping.mapping_id)

    def test_mapping_is_rejected_when_source_fingerprint_changes(self) -> None:
        payload = mapping_payload(self.old, self.new, self.names)
        payload["source_fingerprint"] = "0" * 64
        with self.assertRaises(FingerprintMismatch):
            create_layer_mapping(payload, self.old, self.new)

    def test_mapping_is_rejected_when_target_fingerprint_changes(self) -> None:
        payload = mapping_payload(self.old, self.new, self.names)
        payload["target_fingerprint"] = "f" * 64
        with self.assertRaises(FingerprintMismatch):
            create_layer_mapping(payload, self.old, self.new)

    def test_target_conflict_two_sources_one_target_is_rejected(self) -> None:
        payload = {
            "schema": "adapterblend.layer-mapping.v1",
            "source_fingerprint": self.old.fingerprint,
            "target_fingerprint": self.new.fingerprint,
            "layers": [
                {"source": "encoder", "target": "model.encoder"},
                {"source": "head", "target": "model.encoder"},
            ],
        }
        with self.assertRaises(MappingTargetConflict):
            create_layer_mapping(payload, self.old, self.new)

    def test_duplicate_source_is_rejected(self) -> None:
        payload = {
            "schema": "adapterblend.layer-mapping.v1",
            "source_fingerprint": self.old.fingerprint,
            "target_fingerprint": self.new.fingerprint,
            "layers": [
                {"source": "encoder", "target": "model.encoder"},
                {"source": "encoder", "target": "model.head"},
            ],
        }
        with self.assertRaises(LayerMappingError):
            create_layer_mapping(payload, self.old, self.new)

    def test_unknown_source_layer_is_rejected(self) -> None:
        with self.assertRaises(LayerMappingError):
            layer_mapping_from_pairs(
                self.old, self.new, {"missing": "model.encoder"}
            )

    def test_unknown_target_layer_is_rejected(self) -> None:
        with self.assertRaises(LayerMappingError):
            layer_mapping_from_pairs(self.old, self.new, {"encoder": "missing"})

    def test_shape_change_is_rejected(self) -> None:
        # Rebuild the encoder with a genuinely different output width and keep
        # the downstream head compatible by narrowing its input width too.
        new_encoder_weight = (
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
        )
        old_head = self.old.layer_map["head"]
        reshaped = BaseModel.create(
            [
                LinearLayer.create("model.encoder", new_encoder_weight, (0.0, 0.0)),
                LinearLayer.create(
                    "model.head",
                    tuple(row[:2] for row in old_head.weight),
                    old_head.bias,
                ),
            ]
        )
        with self.assertRaises(LayerContractMismatch):
            layer_mapping_from_pairs(
                self.old,
                reshaped,
                {"encoder": "model.encoder", "head": "model.head"},
            )

    def test_numerical_value_change_is_rejected_even_with_matching_shape(self) -> None:
        changed = renamed_model_with_value_change(
            self.old, self.names, changed_layer="encoder"
        )
        with self.assertRaises(LayerContractMismatch):
            layer_mapping_from_pairs(self.old, changed, self.names)

    def test_bias_change_is_rejected(self) -> None:
        biased = BaseModel.create(
            [
                LinearLayer.create(
                    "model.encoder",
                    self.old.layer_map["encoder"].weight,
                    tuple(value + 1.0 for value in self.old.layer_map["encoder"].bias),
                ),
                LinearLayer.create(
                    "model.head",
                    self.old.layer_map["head"].weight,
                    self.old.layer_map["head"].bias,
                ),
            ]
        )
        with self.assertRaises(LayerContractMismatch):
            layer_mapping_from_pairs(self.old, biased, self.names)

    def test_malformed_document_is_rejected(self) -> None:
        with self.assertRaises(LayerMappingError):
            create_layer_mapping({"schema": "nope"}, self.old, self.new)
        with self.assertRaises(LayerMappingError):
            create_layer_mapping(
                {
                    "schema": "adapterblend.layer-mapping.v1",
                    "source_fingerprint": self.old.fingerprint,
                    "target_fingerprint": self.new.fingerprint,
                    "layers": [],
                },
                self.old,
                self.new,
            )
        with self.assertRaises(LayerMappingError):
            create_layer_mapping(
                {
                    "schema": "adapterblend.layer-mapping.v1",
                    "source_fingerprint": self.old.fingerprint,
                    "target_fingerprint": self.new.fingerprint,
                    "layers": [{"source": "encoder"}],
                },
                self.old,
                self.new,
            )

    def test_partial_mapping_is_allowed_but_does_not_cover_unmapped_layers(self) -> None:
        mapping = layer_mapping_from_pairs(
            self.old, self.new, {"encoder": "model.encoder"}
        )
        self.assertEqual(len(mapping.entries), 1)
        self.assertIsNone(mapping.target_for("head"))

    def test_declared_mapping_id_must_match_contents(self) -> None:
        payload = mapping_payload(self.old, self.new, self.names)
        payload["mapping_id"] = "deadbeef"
        with self.assertRaises(LayerMappingError):
            create_layer_mapping(payload, self.old, self.new)
        # The genuine serialized document round-trips with its declared id.
        genuine = layer_mapping_from_pairs(self.old, self.new, self.names).as_payload()
        self.assertEqual(
            create_layer_mapping(genuine, self.old, self.new).mapping_id,
            genuine["mapping_id"],
        )


class AdapterMigrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.old = demo_model()
        self.names = {"encoder": "model.encoder", "head": "model.head"}
        self.new = renamed_model(self.old, self.names)
        self.mapping = layer_mapping_from_pairs(self.old, self.new, self.names)
        self.old_service = AdapterService(self.old)
        self.new_service = AdapterService(self.new)

    def test_migrated_version_takes_new_identity_and_target_fingerprint(self) -> None:
        source = self.old_service.import_adapter(
            adapter_payload(self.old, "warm", factor=0.2)
        )
        migrated, receipt = self.new_service.migrate_adapter(source, self.mapping)
        self.assertNotEqual(migrated.version_id, source.version_id)
        self.assertEqual(receipt.migrated_version_id, migrated.version_id)
        self.assertEqual(receipt.source_version_id, source.version_id)
        self.assertEqual(migrated.base_fingerprint, self.new.fingerprint)
        self.assertEqual([layer.name for layer in migrated.layers], ["model.encoder"])
        # Numerical matrices are carried over unchanged.
        source_layer = source.layer_map["encoder"]
        migrated_layer = migrated.layer_map["model.encoder"]
        self.assertEqual(migrated_layer.down, source_layer.down)
        self.assertEqual(migrated_layer.up, source_layer.up)
        self.assertEqual(migrated_layer.alpha, source_layer.alpha)
        self.assertEqual(migrated_layer.scale, source_layer.scale)

    def test_migration_records_explicit_provenance(self) -> None:
        source = self.old_service.import_adapter(
            adapter_payload(self.old, "warm", factor=0.2)
        )
        migrated, _ = self.new_service.migrate_adapter(source, self.mapping)
        metadata = dict(migrated.metadata)
        self.assertEqual(metadata["migrated_with"], self.mapping.mapping_id)
        self.assertEqual(metadata["migrated_from_version"], source.version_id)
        self.assertEqual(metadata["migrated_from_base"], self.old.fingerprint)

    def test_source_version_remains_unchanged_and_replayable(self) -> None:
        source = self.old_service.import_adapter(
            adapter_payload(self.old, "warm", factor=0.2)
        )
        source_id_before = source.version_id
        self.new_service.migrate_adapter(source, self.mapping)
        # The immutable source version is untouched and still resolves on the old model.
        self.assertEqual(
            self.old_service.adapters.require_version(source_id_before).version_id,
            source_id_before,
        )

    def test_old_version_cannot_be_installed_on_new_model(self) -> None:
        source = self.old_service.import_adapter(
            adapter_payload(self.old, "warm", factor=0.2)
        )
        with self.assertRaises(ValidationError):
            self.new_service.adapters.install(source)

    def test_migration_is_idempotent_and_content_addressed(self) -> None:
        source = self.old_service.import_adapter(
            adapter_payload(self.old, "warm", factor=0.2)
        )
        first, receipt_first = self.new_service.migrate_adapter(source, self.mapping)
        second, receipt_second = self.new_service.migrate_adapter(source, self.mapping)
        self.assertEqual(first.version_id, second.version_id)
        self.assertEqual(receipt_first.migrated_version_id, receipt_second.migrated_version_id)
        self.assertEqual(len(self.new_service.adapters.versions()), 1)

    def test_adapter_targeting_unmapped_layer_is_rejected(self) -> None:
        source = self.old_service.import_adapter(
            adapter_payload(self.old, "cool", factor=-0.15, target="head")
        )
        partial = layer_mapping_from_pairs(
            self.old, self.new, {"encoder": "model.encoder"}
        )
        with self.assertRaises(MigrationRejected):
            self.new_service.migrate_adapter(source, partial)

    def test_adapter_from_another_fingerprint_is_rejected(self) -> None:
        source = self.old_service.import_adapter(
            adapter_payload(self.old, "warm", factor=0.2)
        )
        # A genuinely different model revision: same layer names, changed values.
        other_old = BaseModel.create(
            [
                LinearLayer.create(
                    layer.name,
                    tuple(tuple(v + 0.5 for v in row) for row in layer.weight),
                    layer.bias,
                )
                for layer in self.old.layers
            ]
        )
        other_new = renamed_model(
            other_old, {"encoder": "x.encoder", "head": "x.head"}
        )
        other_mapping = layer_mapping_from_pairs(
            other_old, other_new, {"encoder": "x.encoder", "head": "x.head"}
        )
        with self.assertRaises(MigrationRejected):
            migrate_version(source, other_mapping, other_new)

    def test_mapping_bound_to_other_target_model_is_rejected(self) -> None:
        source = self.old_service.import_adapter(
            adapter_payload(self.old, "warm", factor=0.2)
        )
        with self.assertRaises(MigrationRejected):
            migrate_to_catalog(source, self.mapping, self.old_service.adapters)

    def test_multi_layer_adapter_renames_every_target(self) -> None:
        # Build an adapter touching both layers via a raw document.
        encoder = self.old.layer_map["encoder"]
        head = self.old.layer_map["head"]
        document = parse_document(
            {
                "schema": "adapterblend.adapter.v2",
                "name": "both",
                "base_fingerprint": self.old.fingerprint,
                "layers": [
                    {
                        "name": "encoder",
                        "down": [[0.1] * encoder.input_width],
                        "up": [[0.2] for _ in range(encoder.output_width)],
                        "alpha": 1.0,
                    },
                    {
                        "name": "head",
                        "down": [[0.3] * head.input_width],
                        "up": [[0.4] for _ in range(head.output_width)],
                        "alpha": 2.0,
                    },
                ],
                "metadata": {},
            }
        )
        source = build_version(document, self.old)
        migrated, receipt = migrate_version(source, self.mapping, self.new)
        self.assertEqual(
            sorted(layer.name for layer in migrated.layers),
            ["model.encoder", "model.head"],
        )
        self.assertEqual(
            dict(receipt.renamed_layers),
            {"encoder": "model.encoder", "head": "model.head"},
        )


class MigrationExecutionAndReplayTests(unittest.TestCase):
    def setUp(self) -> None:
        self.old = demo_model()
        self.names = {"encoder": "model.encoder", "head": "model.head"}
        self.new = renamed_model(self.old, self.names)
        self.mapping = layer_mapping_from_pairs(self.old, self.new, self.names)
        self.old_service = AdapterService(self.old)
        self.new_service = AdapterService(self.new)
        self.warm = self.old_service.import_adapter(
            adapter_payload(self.old, "warm", factor=0.2)
        )
        self.cool = self.old_service.import_adapter(
            adapter_payload(self.old, "cool", factor=-0.15, target="head")
        )
        self.warm_new, _ = self.new_service.migrate_adapter(self.warm, self.mapping)
        self.cool_new, _ = self.new_service.migrate_adapter(self.cool, self.mapping)
        self.old_service.publish_composition(
            "mixed",
            [
                CompositionMember(self.warm.version_id, 0.75),
                CompositionMember(self.cool.version_id, 1.25),
            ],
        )
        self.new_service.publish_composition(
            "mixed",
            [
                CompositionMember(self.warm_new.version_id, 0.75),
                CompositionMember(self.cool_new.version_id, 1.25),
            ],
        )

    def test_batch_outputs_are_bit_identical_across_revisions(self) -> None:
        vectors = (
            (1.0, 0.5, -0.5),
            (-0.5, 0.25, 1.0),
            (0.75, -0.25, 1.0),
        )
        old_items = tuple(
            BatchItem(f"r{index}", vector, "mixed")
            for index, vector in enumerate(vectors)
        )
        new_items = tuple(
            BatchItem(f"r{index}", vector, "mixed")
            for index, vector in enumerate(vectors)
        )
        old_results = self.old_service.execute(old_items)
        new_results = self.new_service.execute(new_items)
        self.assertEqual(
            [record.output for record in old_results],
            [record.output for record in new_results],
        )

    def test_migrated_path_matches_explicit_weight_reference(self) -> None:
        binding = self.new_service.bind(
            BatchItem("w", (0.75, -0.25, 1.0), "mixed")
        )
        metrics = compare_reference(self.new_service.model, binding)
        self.assertLessEqual(metrics.max_absolute, 1e-12)

    def test_cache_does_not_collide_across_model_fingerprints(self) -> None:
        item = BatchItem("same", (1.0, 0.5, -0.5), "mixed")
        first = self.new_service.execute((item,))[0]
        second = self.new_service.execute((item,))[0]
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)
        # A structurally identical request on the old model must not hit the
        # new model's cache, because the cache key pins the base fingerprint.
        old_record = self.old_service.execute((item,))[0]
        self.assertFalse(old_record.cache_hit)
        self.assertEqual(old_record.output, first.output)

    def test_migrated_adapter_archives_and_replays_on_new_model(self) -> None:
        items = (
            BatchItem("r1", (1.0, 0.5, -0.5), "mixed"),
            BatchItem("r2", (-0.5, 0.25, 1.0), "mixed"),
        )
        with tempfile.TemporaryDirectory() as directory:
            archive_id = self.new_service.archive_batch(directory, items)
            reports = replay_archive(
                ArchiveStore(directory), archive_id, self.new
            )
            self.assertEqual(len(reports), len(items))
            self.assertTrue(all(report["within_tolerance"] for report in reports))

    def test_archive_from_old_revision_still_replays_on_old_model(self) -> None:
        items = (BatchItem("r1", (1.0, 0.5, -0.5), "mixed"),)
        with tempfile.TemporaryDirectory() as directory:
            archive_id = self.old_service.archive_batch(directory, items)
            reports = replay_archive(
                ArchiveStore(directory), archive_id, self.old
            )
            self.assertTrue(all(report["within_tolerance"] for report in reports))
            # The old archive must not replay against the renamed revision.
            from adapterblend.runtime.errors import ReplayMismatch

            with self.assertRaises(ReplayMismatch):
                replay_archive(ArchiveStore(directory), archive_id, self.new)

    def test_service_register_mapping_round_trip(self) -> None:
        payload = mapping_payload(self.old, self.new, self.names)
        mapping = self.new_service.register_layer_mapping(payload, self.old)
        self.assertEqual(mapping.mapping_id, self.mapping.mapping_id)


if __name__ == "__main__":
    unittest.main()
