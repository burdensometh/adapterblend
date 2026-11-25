from __future__ import annotations

import math
import unittest

from adapterblend.compose.spec import CompositionMember
from adapterblend.demo import adapter_payload, demo_model
from adapterblend.api import AdapterService
from adapterblend.importer.legacy import export_v1
from adapterblend.runtime.errors import FingerprintMismatch, ShapeMismatch, ValidationError


class ImportComposeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = demo_model()
        self.service = AdapterService(self.model)

    def test_import_is_content_addressed_and_idempotent(self) -> None:
        payload = adapter_payload(self.model, "warm", factor=0.2)
        first = self.service.import_adapter(payload)
        second = self.service.import_adapter(payload)
        self.assertEqual(first.version_id, second.version_id)
        self.assertEqual(len(self.service.adapters.versions()), 1)

    def test_metadata_and_values_affect_version_identity(self) -> None:
        first_payload = adapter_payload(self.model, "warm", factor=0.2)
        second_payload = adapter_payload(self.model, "warm", factor=0.2)
        second_payload["metadata"] = {"fixture": "changed"}
        first = self.service.import_adapter(first_payload)
        second = self.service.import_adapter(second_payload)
        self.assertNotEqual(first.version_id, second.version_id)

    def test_wrong_base_fingerprint_is_rejected(self) -> None:
        payload = adapter_payload(self.model, "bad", factor=0.1)
        payload["base_fingerprint"] = "0" * 64
        with self.assertRaises(FingerprintMismatch):
            self.service.import_adapter(payload)

    def test_wrong_rank_is_rejected(self) -> None:
        payload = adapter_payload(self.model, "bad", factor=0.1)
        payload["layers"][0]["up"] = [[1.0, 2.0]] * 3
        with self.assertRaises(ShapeMismatch):
            self.service.import_adapter(payload)

    def test_nonfinite_value_is_rejected(self) -> None:
        payload = adapter_payload(self.model, "bad", factor=0.1)
        payload["layers"][0]["down"][0][0] = math.inf
        with self.assertRaises(ValidationError):
            self.service.import_adapter(payload)

    def test_legacy_multiplier_preserves_effective_scale(self) -> None:
        v1 = export_v1(
            name="legacy",
            base_fingerprint=self.model.fingerprint,
            target="encoder",
            a=[[0.1, 0.2, 0.3], [0.0, 0.2, -0.1]],
            b=[[0.2, 0.1], [0.0, 0.3], [-0.2, 0.1]],
            multiplier=0.75,
        )
        version = self.service.import_adapter(v1)
        self.assertAlmostEqual(version.layers[0].scale, 0.75)

    def test_equivalent_specs_share_equivalence_key(self) -> None:
        adapter = self.service.import_adapter(adapter_payload(self.model, "warm", factor=0.2))
        first = self.service.publish_composition(
            "first",
            [CompositionMember(adapter.version_id, 1.0), CompositionMember(adapter.version_id, 0.5)],
        )
        second = self.service.publish_composition(
            "second",
            [CompositionMember(adapter.version_id, 1.5)],
        )
        self.assertEqual(first.resolved.equivalence_key, second.resolved.equivalence_key)

    def test_zero_total_composition_is_rejected(self) -> None:
        adapter = self.service.import_adapter(adapter_payload(self.model, "warm", factor=0.2))
        with self.assertRaises(ValidationError):
            self.service.publish_composition(
                "empty",
                [CompositionMember(adapter.version_id, 1.0), CompositionMember(adapter.version_id, -1.0)],
            )


if __name__ == "__main__":
    unittest.main()
