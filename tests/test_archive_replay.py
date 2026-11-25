from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from adapterblend.api import BatchItem
from adapterblend.archive.replay import replay_archive
from adapterblend.archive.store import ArchiveStore
from adapterblend.demo import build_demo_service, demo_batch, demo_model
from adapterblend.model.graph import BaseModel, LinearLayer
from adapterblend.runtime.errors import ArchiveError, ReplayMismatch


class ArchiveReplayTests(unittest.TestCase):
    def test_archive_round_trip_replays_exact_values(self) -> None:
        service = build_demo_service()
        with tempfile.TemporaryDirectory() as directory:
            archive_id = service.archive_batch(directory, demo_batch())
            reports = replay_archive(ArchiveStore(directory), archive_id, demo_model())
            self.assertEqual(len(reports), len(demo_batch()))
            self.assertTrue(all(report["within_tolerance"] for report in reports))

    def test_archive_is_idempotent_for_same_payload(self) -> None:
        service = build_demo_service()
        items = (BatchItem("one", (1.0, 0.0, 0.0), "mixed"),)
        with tempfile.TemporaryDirectory() as directory:
            first = service.archive_batch(directory, items)
            second = service.archive_batch(directory, items)
            self.assertEqual(first, second)
            self.assertEqual(len(ArchiveStore(directory).list_archives()), 1)

    def test_tampered_payload_is_rejected(self) -> None:
        service = build_demo_service()
        with tempfile.TemporaryDirectory() as directory:
            archive_id = service.archive_batch(directory, demo_batch())
            path = Path(directory) / archive_id / "payload.json"
            value = json.loads(path.read_text(encoding="utf-8"))
            value["results"][0]["output"][0] += 1.0
            path.write_text(json.dumps(value), encoding="utf-8")
            with self.assertRaises(ArchiveError):
                ArchiveStore(directory).load_payload(archive_id)

    def test_different_base_model_cannot_replay(self) -> None:
        service = build_demo_service()
        changed = BaseModel.create(
            [LinearLayer.create("encoder", [[1.0, 0.0, 0.0]] * 3), LinearLayer.create("head", [[1.0, 0.0, 0.0]] * 2)]
        )
        with tempfile.TemporaryDirectory() as directory:
            archive_id = service.archive_batch(directory, demo_batch())
            with self.assertRaises(ReplayMismatch):
                replay_archive(ArchiveStore(directory), archive_id, changed)


if __name__ == "__main__":
    unittest.main()
