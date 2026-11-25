from __future__ import annotations

import unittest

from adapterblend.api import BatchItem
from adapterblend.demo import build_demo_service
from adapterblend.routing.binding import RequestBinding
from adapterblend.routing.planner import plan_batch
from adapterblend.routing.policy import RoutingPolicy
from adapterblend.runtime.errors import CapacityExceeded, ValidationError
from adapterblend.verify.reference import compare_reference


class RuntimeRoutingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.service = build_demo_service()

    def test_batch_results_preserve_request_order(self) -> None:
        items = (
            BatchItem("a", (1.0, 0.0, 0.0), "warm-only"),
            BatchItem("b", (0.0, 1.0, 0.0), "mixed"),
            BatchItem("c", (0.0, 0.0, 1.0), "warm-only"),
            BatchItem("d", (1.0, 1.0, 1.0), "mixed"),
        )
        result = self.service.execute(items)
        self.assertEqual([item.request_id for item in result], [item.request_id for item in items])

    def test_each_composition_matches_explicit_weight_reference(self) -> None:
        for index, composition in enumerate(("warm-only", "mixed")):
            binding = self.service.bind(
                BatchItem(str(index), (0.75, -0.25, 1.0), composition)
            )
            metrics = compare_reference(self.service.model, binding)
            self.assertLessEqual(metrics.max_absolute, 1e-12)

    def test_cache_shares_only_equivalent_numeric_work(self) -> None:
        first = BatchItem("a", (1.0, 0.5, -0.5), "warm-only")
        second = BatchItem("b", (1.0, 0.5, -0.5), "warm-only")
        third = BatchItem("c", (1.0, 0.5, -0.5), "mixed")
        result = self.service.execute((first, second, third))
        self.assertFalse(result[0].cache_hit)
        self.assertTrue(result[1].cache_hit)
        self.assertFalse(result[2].cache_hit)
        self.assertNotEqual(result[0].output, result[2].output)

    def test_partial_error_isolation_keeps_other_requests(self) -> None:
        result = self.service.execute(
            (
                BatchItem("ok", (1.0, 0.0, 0.0), "warm-only"),
                BatchItem("bad", (1.0, 0.0, 0.0), "missing"),
                BatchItem("ok2", (0.0, 1.0, 0.0), "mixed"),
            ),
            isolate_errors=True,
        )
        self.assertIsNone(result[0].error)
        self.assertEqual(result[1].error["code"], "unknown_composition")
        self.assertIsNone(result[2].error)

    def test_duplicate_identity_is_rejected(self) -> None:
        revision = self.service.compositions.resolve("mixed")
        bindings = (
            RequestBinding.create("same", [1.0, 0.0, 0.0], revision),
            RequestBinding.create("same", [0.0, 1.0, 0.0], revision),
        )
        with self.assertRaises(ValidationError):
            plan_batch(bindings)

    def test_capacity_limits_are_enforced_before_execution(self) -> None:
        revision = self.service.compositions.resolve("mixed")
        bindings = tuple(
            RequestBinding.create(str(index), [1.0, 0.0, 0.0], revision)
            for index in range(3)
        )
        with self.assertRaises(CapacityExceeded):
            plan_batch(bindings, RoutingPolicy(max_requests=2))

    def test_namespaces_make_same_request_id_distinct(self) -> None:
        revision = self.service.compositions.resolve("mixed")
        plan = plan_batch(
            (
                RequestBinding.create("same", [1.0, 0.0, 0.0], revision, namespace="a"),
                RequestBinding.create("same", [1.0, 0.0, 0.0], revision, namespace="b"),
            )
        )
        self.assertEqual(plan.request_count, 2)


if __name__ == "__main__":
    unittest.main()
