from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from adapterblend.api import BatchItem
from adapterblend.archive.manifest import ArchiveManifest
from adapterblend.archive.replay import replay_archive
from adapterblend.archive.store import ArchiveStore
from adapterblend.compose.catalog import CompositionCatalog
from adapterblend.compose.spec import CompositionMember, CompositionSpec
from adapterblend.demo import build_demo_service, demo_model
from adapterblend.model.fingerprint import canonical_json, digest
from adapterblend.runtime.coordinator import RuntimeCoordinator
from adapterblend.runtime.errors import UnknownComposition, ValidationError
from adapterblend.routing.planner import plan_batch
from adapterblend.tenancy import DEFAULT_TENANT


class TenantScopingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.service = build_demo_service()
        self.warm = self.service.adapters.resolve("warm")
        self.cool = self.service.adapters.resolve("cool")
        self.vector = (1.0, 0.5, -0.5)

    # -- publishing & resolution ------------------------------------------------

    def test_same_name_is_independent_per_tenant(self) -> None:
        alpha = self.service.publish_composition(
            "blend", [CompositionMember(self.warm.version_id, 1.0)], tenant="alpha"
        )
        beta = self.service.publish_composition(
            "blend", [CompositionMember(self.cool.version_id, 1.0)], tenant="beta"
        )
        self.assertNotEqual(alpha.revision_id, beta.revision_id)
        self.assertEqual(alpha.tenant, "alpha")
        self.assertEqual(beta.tenant, "beta")
        # Each tenant resolves its own same-name composition.
        self.assertIs(self.service.compositions.resolve("blend", tenant="alpha"), alpha)
        self.assertIs(self.service.compositions.resolve("blend", tenant="beta"), beta)

    def test_tenant_cannot_resolve_another_tenants_name(self) -> None:
        self.service.publish_composition(
            "blend", [CompositionMember(self.warm.version_id, 1.0)], tenant="alpha"
        )
        with self.assertRaises(UnknownComposition):
            self.service.compositions.resolve("blend", tenant="beta")
        # And it cannot flow through the service binding boundary either.
        with self.assertRaises(UnknownComposition):
            self.service.bind(BatchItem("r", self.vector, "blend", tenant="beta"))

    def test_generation_history_is_per_tenant(self) -> None:
        first = self.service.publish_composition(
            "blend", [CompositionMember(self.warm.version_id, 1.0)], tenant="alpha"
        )
        second = self.service.publish_composition(
            "blend", [CompositionMember(self.warm.version_id, 2.0)], tenant="alpha"
        )
        other = self.service.publish_composition(
            "blend", [CompositionMember(self.cool.version_id, 1.0)], tenant="beta"
        )
        self.assertEqual((first.generation, second.generation), (1, 2))
        # Beta's independent history starts again at generation 1.
        self.assertEqual(other.generation, 1)
        self.assertIs(self.service.compositions.resolve("blend", tenant="alpha"), second)
        self.assertIs(self.service.compositions.resolve("blend", tenant="beta"), other)

    def test_default_tenant_keeps_legacy_call_compatible(self) -> None:
        legacy = self.service.publish_composition(
            "legacy", [CompositionMember(self.warm.version_id, 1.0)]
        )
        self.assertEqual(legacy.tenant, DEFAULT_TENANT)
        # Bare resolve/bind without a tenant still lands in the default scope.
        self.assertIs(self.service.compositions.resolve("legacy"), legacy)
        binding = self.service.bind(BatchItem("r", self.vector, "legacy"))
        self.assertEqual(binding.tenant, DEFAULT_TENANT)

    def test_invalid_tenant_is_rejected(self) -> None:
        for bad in ("", "  ", " trimmed"):
            with self.assertRaises(ValidationError):
                self.service.publish_composition(
                    "blend",
                    [CompositionMember(self.warm.version_id, 1.0)],
                    tenant=bad,
                )

    # -- binding freeze semantics ----------------------------------------------

    def test_new_requests_see_new_revision_bound_requests_keep_old(self) -> None:
        coordinator = RuntimeCoordinator(self.service.model, self.service.compositions)
        first, generation = coordinator.publish(
            "blend", [CompositionMember(self.warm.version_id, 1.0)], tenant="alpha"
        )
        bound = coordinator.bind("bound", self.vector, "blend", tenant="alpha")
        self.assertEqual(bound.composition.revision_id, first.revision_id)
        # A same-tenant update publishes a newer revision.
        updated, new_generation = coordinator.publish(
            "blend", [CompositionMember(self.warm.version_id, 2.0)], tenant="alpha"
        )
        self.assertNotEqual(first.revision_id, updated.revision_id)
        # The request bound before the update still carries the old revision.
        self.assertEqual(bound.composition.revision_id, first.revision_id)
        # A fresh request observes the new revision.
        fresh = coordinator.bind(
            "fresh",
            self.vector,
            "blend",
            tenant="alpha",
            minimum_generation=new_generation,
        )
        self.assertEqual(fresh.composition.revision_id, updated.revision_id)
        # And the frozen binding is still unchanged.
        self.assertEqual(bound.composition.revision_id, first.revision_id)
        self.assertEqual(generation, 1)

    def test_other_tenants_update_does_not_move_this_tenants_name(self) -> None:
        alpha_rev = self.service.publish_composition(
            "blend", [CompositionMember(self.warm.version_id, 1.0)], tenant="alpha"
        )
        self.service.publish_composition(
            "blend", [CompositionMember(self.cool.version_id, 1.0)], tenant="beta"
        )
        self.service.publish_composition(
            "blend", [CompositionMember(self.cool.version_id, 2.0)], tenant="beta"
        )
        # Alpha's resolution is untouched by beta's publishes.
        self.assertIs(
            self.service.compositions.resolve("blend", tenant="alpha"), alpha_rev
        )
        self.assertEqual(alpha_rev.generation, 1)

    # -- cache isolation --------------------------------------------------------

    def test_cross_tenant_identical_work_does_not_share_cache(self) -> None:
        # Both tenants publish numerically identical compositions under the
        # same name and send the same input vector.
        for tenant in ("alpha", "beta"):
            self.service.publish_composition(
                "shared",
                [CompositionMember(self.warm.version_id, 1.0)],
                tenant=tenant,
            )
        results = self.service.execute(
            (
                BatchItem("r", self.vector, "shared", tenant="alpha"),
                BatchItem("r", self.vector, "shared", tenant="beta"),
            )
        )
        self.assertEqual(results[0].tenant, "alpha")
        self.assertEqual(results[1].tenant, "beta")
        # The second tenant must compute its own value, not hit alpha's entry.
        self.assertFalse(results[0].cache_hit)
        self.assertFalse(results[1].cache_hit)
        # A repeat within the same tenant does hit.
        repeat = self.service.execute(
            (BatchItem("r2", self.vector, "shared", tenant="alpha"),)
        )
        self.assertTrue(repeat[0].cache_hit)

    def test_same_tenant_reuses_cache_across_equivalent_revisions(self) -> None:
        self.service.publish_composition(
            "shared", [CompositionMember(self.warm.version_id, 1.0)], tenant="alpha"
        )
        first = self.service.execute(
            (BatchItem("r", self.vector, "shared", tenant="alpha"),)
        )
        # Republish an algebraically equivalent composition (same total coefficients).
        self.service.publish_composition(
            "shared",
            [
                CompositionMember(self.warm.version_id, 0.5),
                CompositionMember(self.warm.version_id, 0.5),
            ],
            tenant="alpha",
        )
        second = self.service.execute(
            (BatchItem("r2", self.vector, "shared", tenant="alpha"),)
        )
        self.assertTrue(second[0].cache_hit)
        self.assertEqual(first[0].output, second[0].output)

    # -- archive & replay -------------------------------------------------------

    def test_archive_preserves_tenant_scope_and_replay_restores_it(self) -> None:
        for tenant, member in (("alpha", self.warm), ("beta", self.cool)):
            self.service.publish_composition(
                "blend", [CompositionMember(member.version_id, 1.0)], tenant=tenant
            )
        items = (
            BatchItem("r", self.vector, "blend", tenant="alpha"),
            BatchItem("r", self.vector, "blend", tenant="beta"),
        )
        with tempfile.TemporaryDirectory() as directory:
            archive_id = self.service.archive_batch(directory, items)
            store = ArchiveStore(directory)
            payload = store.load_payload(archive_id)
            self.assertEqual(
                {entry["tenant"] for entry in payload["requests"]},
                {"alpha", "beta"},
            )
            self.assertEqual(
                {entry["tenant"] for entry in payload["compositions"]},
                {"alpha", "beta"},
            )
            # Replay rebuilds the scoped catalog and restores ownership.
            reports = replay_archive(store, archive_id, demo_model())
            self.assertEqual(
                {report["tenant"] for report in reports}, {"alpha", "beta"}
            )
            self.assertTrue(all(report["within_tolerance"] for report in reports))

    def test_replay_of_legacy_archive_without_tenant_defaults_scope(self) -> None:
        # Build a current archive, then strip every tenant field and re-seal
        # the manifest digest to emulate a pre-multi-tenancy archive on disk.
        self.service.publish_composition(
            "blend", [CompositionMember(self.warm.version_id, 1.0)]
        )
        items = (BatchItem("r", self.vector, "blend"),)
        with tempfile.TemporaryDirectory() as directory:
            archive_id = self.service.archive_batch(directory, items)
            archive_dir = Path(directory) / archive_id
            payload_path = archive_dir / "payload.json"
            legacy = json.loads(payload_path.read_text(encoding="utf-8"))
            for section in ("requests", "results", "compositions"):
                for entry in legacy[section]:
                    entry.pop("tenant", None)
            payload_path.write_bytes(canonical_json(legacy) + b"\n")
            old_manifest = ArchiveStore(directory).load_manifest(archive_id)
            re_sealed = ArchiveManifest.create(
                base_fingerprint=old_manifest.base_fingerprint,
                adapter_versions=old_manifest.adapter_versions,
                composition_revisions=old_manifest.composition_revisions,
                request_count=old_manifest.request_count,
                payload_digest=digest(legacy),
            )
            # Re-sealing over tenant-less data yields a new content identity;
            # rename the directory so it matches the re-sealed manifest.
            (archive_dir / "manifest.json").write_bytes(
                canonical_json(re_sealed.as_payload()) + b"\n"
            )
            archive_dir.rename(Path(directory) / re_sealed.archive_id)
            reports = replay_archive(
                ArchiveStore(directory), re_sealed.archive_id, demo_model()
            )
            self.assertEqual(len(reports), 1)
            self.assertEqual(reports[0]["tenant"], DEFAULT_TENANT)
            self.assertTrue(reports[0]["within_tolerance"])

    def test_cross_tenant_archives_keep_distinct_revisions(self) -> None:
        revisions = {}
        for tenant in ("alpha", "beta"):
            revisions[tenant] = self.service.publish_composition(
                "same",
                [CompositionMember(self.warm.version_id, 1.0)],
                tenant=tenant,
            )
        # Identical content, but distinct scoped revision identities.
        self.assertNotEqual(
            revisions["alpha"].revision_id, revisions["beta"].revision_id
        )
        items = (
            BatchItem("r", self.vector, "same", tenant="alpha"),
            BatchItem("r", self.vector, "same", tenant="beta"),
        )
        with tempfile.TemporaryDirectory() as directory:
            archive_id = self.service.archive_batch(directory, items)
            payload = ArchiveStore(directory).load_payload(archive_id)
            ids = {entry["revision_id"] for entry in payload["compositions"]}
            self.assertEqual(
                ids,
                {revisions["alpha"].revision_id, revisions["beta"].revision_id},
            )
            reports = replay_archive(ArchiveStore(directory), archive_id, demo_model())
            self.assertTrue(all(report["within_tolerance"] for report in reports))

    # -- catalog listing & install ---------------------------------------------

    def test_revisions_listing_can_be_tenant_filtered(self) -> None:
        alpha = self.service.publish_composition(
            "a", [CompositionMember(self.warm.version_id, 1.0)], tenant="alpha"
        )
        beta = self.service.publish_composition(
            "b", [CompositionMember(self.cool.version_id, 1.0)], tenant="beta"
        )
        self.assertEqual(
            [item.revision_id for item in self.service.compositions.revisions(tenant="alpha")],
            [alpha.revision_id],
        )
        self.assertEqual(
            [item.revision_id for item in self.service.compositions.revisions(tenant="beta")],
            [beta.revision_id],
        )
        # Unfiltered listing still sees every scope, including the two
        # default-scope compositions created by the demo fixture.
        self.assertEqual(
            len(self.service.compositions.revisions()),
            len(self.service.compositions.revisions(tenant=DEFAULT_TENANT)) + 2,
        )

    def test_install_rejects_cross_tenant_relocation(self) -> None:
        revision = self.service.publish_composition(
            "blend", [CompositionMember(self.warm.version_id, 1.0)], tenant="alpha"
        )
        fresh_catalog = CompositionCatalog(self.service.adapters)
        with self.assertRaises(ValidationError):
            fresh_catalog.install(revision, tenant="beta")
        # Installing into the recorded owner scope works.
        fresh_catalog.install(revision)
        self.assertIs(fresh_catalog.resolve("blend", tenant="alpha"), revision)

    def test_direct_revision_reference_remains_resolvable(self) -> None:
        revision = self.service.publish_composition(
            "blend", [CompositionMember(self.warm.version_id, 1.0)], tenant="alpha"
        )
        # An already-bound revision ID resolves even from another tenant view,
        # which is what keeps frozen bindings executable after updates.
        self.assertIs(
            self.service.compositions.resolve(revision.revision_id, tenant="beta"),
            revision,
        )

    def test_rehydrate_recovers_archived_generation_and_identity(self) -> None:
        first = self.service.publish_composition(
            "blend", [CompositionMember(self.warm.version_id, 1.0)], tenant="alpha"
        )
        second = self.service.publish_composition(
            "blend", [CompositionMember(self.warm.version_id, 2.0)], tenant="alpha"
        )
        fresh_catalog = CompositionCatalog(self.service.adapters)
        # Rebuild the generation-2 revision directly (as archive replay does).
        rebuilt = fresh_catalog.rehydrate(
            name="blend",
            generation=second.generation,
            spec=CompositionSpec.create(
                [CompositionMember(self.warm.version_id, 2.0)]
            ),
            tenant="alpha",
        )
        self.assertEqual(rebuilt.revision_id, second.revision_id)
        self.assertEqual(rebuilt.generation, 2)
        self.assertIs(fresh_catalog.resolve("blend", tenant="alpha"), rebuilt)
        # Rebuilding generation 1 then keeps the history ordered correctly.
        rebuilt_first = fresh_catalog.rehydrate(
            name="blend",
            generation=first.generation,
            spec=CompositionSpec.create(
                [CompositionMember(self.warm.version_id, 1.0)]
            ),
            tenant="alpha",
        )
        self.assertEqual(rebuilt_first.revision_id, first.revision_id)
        # Both generations are now present and resolve by name to the latest.
        self.assertEqual(
            sorted(r.generation for r in fresh_catalog.revisions(tenant="alpha")),
            [1, 2],
        )
        self.assertEqual(
            fresh_catalog.resolve("blend", tenant="alpha").revision_id,
            second.revision_id,
        )

    def test_rehydrate_rejects_non_positive_generation(self) -> None:
        with self.assertRaises(ValidationError):
            self.service.compositions.rehydrate(
                name="blend",
                generation=0,
                spec=CompositionSpec.create(
                    [CompositionMember(self.warm.version_id, 1.0)]
                ),
                tenant="alpha",
            )

    def test_v1_migration_stamps_default_scope_ownership(self) -> None:
        from adapterblend.archive.migration import migrate_v1

        v1 = {
            "schema": "adapterblend.archive.v1",
            "base": "0" * 64,
            "items": [
                {"id": "r1", "scope": "team-a", "input": [1.0], "composition_revision": "rev-1"},
            ],
            "adapters": [],
            "compositions": [{"revision_id": "rev-1", "name": "blend"}],
            "outputs": [],
        }
        migrated = migrate_v1(v1)
        self.assertEqual(migrated["requests"][0]["tenant"], DEFAULT_TENANT)
        # The original request namespace is preserved alongside the new scope.
        self.assertEqual(migrated["requests"][0]["namespace"], "team-a")
        self.assertEqual(migrated["compositions"][0]["tenant"], DEFAULT_TENANT)

    def test_planner_separates_equivalent_work_from_different_tenants(self) -> None:
        for tenant in ("alpha", "beta"):
            self.service.publish_composition(
                "shared",
                [CompositionMember(self.warm.version_id, 1.0)],
                tenant=tenant,
            )
        bindings = (
            self.service.bind(
                BatchItem("r", self.vector, "shared", namespace="n", tenant="alpha")
            ),
            self.service.bind(
                BatchItem("r", self.vector, "shared", namespace="n", tenant="beta")
            ),
        )
        # Same request id and namespace, but distinct tenants -> distinct
        # identities and distinct execution groups.
        self.assertNotEqual(bindings[0].scoped_id, bindings[1].scoped_id)
        plan = plan_batch(bindings)
        self.assertEqual(plan.request_count, 2)
        self.assertEqual(len(plan.groups), 2)
        self.assertEqual({group.tenant for group in plan.groups}, {"alpha", "beta"})

    def test_audit_rejects_request_stealing_another_tenants_revision(self) -> None:
        from adapterblend.archive.audit import audit_store

        for tenant in ("alpha", "beta"):
            self.service.publish_composition(
                "blend",
                [CompositionMember(self.warm.version_id, 1.0)],
                tenant=tenant,
            )
        items = (
            BatchItem("r", self.vector, "blend", tenant="alpha"),
            BatchItem("r", self.vector, "blend", tenant="beta"),
        )
        with tempfile.TemporaryDirectory() as directory:
            archive_id = self.service.archive_batch(directory, items)
            store = ArchiveStore(directory)
            self.assertTrue(audit_store(store).ok)
            # Tamper: point alpha's request at beta's revision.
            payload_path = Path(directory) / archive_id / "payload.json"
            tampered = json.loads(payload_path.read_text(encoding="utf-8"))
            beta_revision = next(
                entry["revision_id"]
                for entry in tampered["compositions"]
                if entry["tenant"] == "beta"
            )
            tampered["requests"][0]["revision_id"] = beta_revision
            payload_path.write_bytes(canonical_json(tampered) + b"\n")
            # The digest guard fires first; bypass it by re-sealing, then the
            # ownership audit must catch the cross-tenant reference.
            manifest = store.load_manifest(archive_id)
            re_sealed = ArchiveManifest.create(
                base_fingerprint=manifest.base_fingerprint,
                adapter_versions=manifest.adapter_versions,
                composition_revisions=manifest.composition_revisions,
                request_count=manifest.request_count,
                payload_digest=digest(tampered),
            )
            (Path(directory) / archive_id / "manifest.json").write_bytes(
                canonical_json(re_sealed.as_payload()) + b"\n"
            )
            report = audit_store(store)
            self.assertFalse(report.ok)
            self.assertEqual(report.issues[0].code, "archive_error")


if __name__ == "__main__":
    unittest.main()
