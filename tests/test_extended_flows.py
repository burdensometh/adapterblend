from __future__ import annotations

import tempfile
import unittest

from adapterblend.api import BatchItem
from adapterblend.archive.audit import audit_store
from adapterblend.archive.retention import ArchiveLeases, apply_retention, plan_retention
from adapterblend.archive.store import ArchiveStore
from adapterblend.compose.inspect import analyze
from adapterblend.compose.spec import CompositionMember
from adapterblend.demo import adapter_payload, build_demo_service, demo_model
from adapterblend.importer.bundle import import_bundle
from adapterblend.model.codec import decode_model, encode_model, model_contract_diff
from adapterblend.model.graph import BaseModel, LinearLayer
from adapterblend.routing.diagnostics import explain, validate_diagnostics
from adapterblend.routing.planner import plan_batch
from adapterblend.runtime.coordinator import RuntimeCoordinator
from adapterblend.runtime.telemetry import RuntimeTelemetry
from adapterblend.verify.benchmark import benchmark_binding
from adapterblend.verify.differential import assert_equivalent
from adapterblend.verify.property import run_properties


class ExtendedFlowTests(unittest.TestCase):
    def test_model_codec_round_trip_and_diff(self) -> None:
        model = demo_model()
        decoded = decode_model(encode_model(model))
        self.assertEqual(decoded.fingerprint, model.fingerprint)
        self.assertEqual(model_contract_diff(model, decoded), [])
        changed = BaseModel.create(
            [
                LinearLayer.create("encoder", [[1.0, 0.0, 0.0]] * 3),
                LinearLayer.create("head", [[1.0, 0.0, 0.0]] * 2),
            ]
        )
        self.assertTrue(model_contract_diff(model, changed))

    def test_bundle_is_prevalidated_before_visibility(self) -> None:
        model = demo_model()
        service = build_demo_service()
        before = len(service.adapters.versions())
        good = adapter_payload(model, "bundle-good", factor=0.1)
        bad = adapter_payload(model, "bundle-bad", factor=0.1)
        bad["base_fingerprint"] = "wrong"
        with self.assertRaises(Exception):
            import_bundle(service.adapters, (good, bad))
        self.assertEqual(len(service.adapters.versions()), before)

    def test_composition_analysis_has_real_costs(self) -> None:
        service = build_demo_service()
        revision = service.compositions.resolve("mixed")
        report = analyze(service.model, revision.resolved)
        self.assertGreater(report.low_rank_multiply_adds, 0)
        self.assertGreater(report.materialized_multiply_adds, 0)
        self.assertIn(report.preferred_mode(100), {"low-rank", "materialized"})

    def test_routing_diagnostics_preserve_positions(self) -> None:
        service = build_demo_service()
        bindings = tuple(
            service.bind(item)
            for item in (
                BatchItem("a", (1.0, 0.0, 0.0), "mixed"),
                BatchItem("b", (0.0, 1.0, 0.0), "warm-only"),
                BatchItem("c", (0.0, 0.0, 1.0), "mixed"),
            )
        )
        plan = plan_batch(bindings)
        diagnostics = explain(plan)
        validate_diagnostics(plan, diagnostics)
        self.assertEqual(sorted(position for item in diagnostics for position in item.positions), [0, 1, 2])

    def test_coordinator_freezes_old_revision(self) -> None:
        service = build_demo_service()
        coordinator = RuntimeCoordinator(service.model, service.compositions)
        old = coordinator.bind("old", [1.0, 0.0, 0.0], "mixed")
        adapter = service.adapters.resolve("warm")
        new, generation = coordinator.publish("mixed", [CompositionMember(adapter.version_id, 2.0)])
        current = coordinator.bind("new", [1.0, 0.0, 0.0], "mixed", minimum_generation=generation)
        self.assertNotEqual(old.composition.revision_id, current.composition.revision_id)
        self.assertEqual(current.composition.revision_id, new.revision_id)

    def test_telemetry_reports_cache_hits(self) -> None:
        service = build_demo_service()
        items = (
            BatchItem("a", (1.0, 0.0, 0.0), "mixed"),
            BatchItem("b", (1.0, 0.0, 0.0), "mixed"),
        )
        bindings = tuple(service.bind(item) for item in items)
        records = service.session.execute(bindings)
        telemetry = RuntimeTelemetry()
        telemetry.observe(records)
        snapshot = telemetry.snapshot()
        self.assertEqual(snapshot.requests, 2)
        self.assertEqual(snapshot.cache_hits, 1)

    def test_archive_audit_and_leased_retention(self) -> None:
        service = build_demo_service()
        with tempfile.TemporaryDirectory() as directory:
            first = service.archive_batch(directory, (BatchItem("a", (1.0, 0.0, 0.0), "mixed"),))
            second = service.archive_batch(directory, (BatchItem("b", (0.0, 1.0, 0.0), "mixed"),))
            store = ArchiveStore(directory)
            self.assertTrue(audit_store(store).ok)
            leases = ArchiveLeases()
            leases.acquire(first)
            plan = plan_retention(store, leases, keep_latest=0)
            self.assertIn(first, plan.keep)
            removed = apply_retention(store, leases, plan)
            self.assertIn(second, removed)

    def test_differential_and_benchmark_reference(self) -> None:
        service = build_demo_service()
        binding = service.bind(BatchItem("a", (1.0, 0.5, -0.5), "mixed"))
        cases = assert_equivalent(service.model, (binding,))
        self.assertLessEqual(cases[0].maximum_error, 1e-12)
        benchmark = benchmark_binding(service.model, binding, repeats=5)
        self.assertEqual(benchmark.requests, 5)

    def test_fixed_seed_property_workload(self) -> None:
        report = run_properties(cases=3, requests_per_case=5)
        self.assertEqual(report.requests, 15)
        self.assertLessEqual(report.maximum_error, 1e-11)


if __name__ == "__main__":
    unittest.main()
