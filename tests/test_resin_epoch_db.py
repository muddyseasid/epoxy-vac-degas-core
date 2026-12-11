"""Unit tests for resin_epoch_db SQLite WAL ledger, OCC, idempotency, and rollback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from epoxy_vac_degas.resin_epoch_db import (
    BatchPayloadConflictError,
    EpochConflictError,
    EpochSnapshot,
    LedgerConfig,
    ResinEpochDbService,
)


def _snapshot(epoch_id: int, form: str = "epx-v1") -> EpochSnapshot:
    return EpochSnapshot(
        epoch_id=epoch_id,
        formulation_rev=form,
        weights_state={"epoch_id": epoch_id, "vacuum_stage": epoch_id, "feature_weights": ["0", "0", "0", "0"], "bias": "0"},
        scale_state={"epoch_id": epoch_id, "count": epoch_id * 4, "valid": epoch_id > 0, "moments": {}},
        aggregate_state={"count": epoch_id * 4, "feature_sums": {}, "void_rate_sum": "0", "bay_summaries": {}, "multiset_checksum": f"{epoch_id:064x}", "tree_depth": 1},
        drift_state={"epoch_id": epoch_id, "formulation_rev": form, "quarantined_chambers": [], "baseline_void_ppm": "20", "chamber_weights": {}},
        status="active",
        created_at_ms=1000 + epoch_id * 100,
    )


class TestResinEpochDb(unittest.TestCase):
    """Tests for SQLite WAL mode, optimistic concurrency, revocation, and rollback."""

    def test_file_backed_sqlite_enables_wal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "ledger.sqlite3")
            db = ResinEpochDbService(LedgerConfig(db_path=db_file))
            try:
                self.assertEqual(db.journal_mode(), "wal")
                db.ensure_genesis_epoch(_snapshot(0))
                self.assertEqual(db.current_active_epoch(), 0)
            finally:
                db.close()

    def test_idempotent_batch_key_replay_and_payload_conflict(self) -> None:
        db = ResinEpochDbService(LedgerConfig(db_path=":memory:"))
        try:
            db.ensure_genesis_epoch(_snapshot(0))
            out1 = db.commit_batch_epoch("k1", 0, "digest-aaa", 8, ["BAY-A"], {"count": 8}, _snapshot(1))
            self.assertEqual(out1.status, "committed")
            self.assertFalse(out1.replayed)

            out2 = db.commit_batch_epoch("k1", 0, "digest-aaa", 8, ["BAY-A"], {"count": 8}, _snapshot(1))
            self.assertEqual(out2.status, "replayed")
            self.assertTrue(out2.replayed)
            self.assertEqual(db.current_active_epoch(), 1)

            with self.assertRaises(BatchPayloadConflictError):
                db.commit_batch_epoch("k1", 1, "digest-DIFFERENT", 8, ["BAY-A"], {"count": 8}, _snapshot(2))
        finally:
            db.close()

    def test_optimistic_epoch_concurrency_rejects_stale_expected_epoch(self) -> None:
        db = ResinEpochDbService(LedgerConfig(db_path=":memory:"))
        try:
            db.ensure_genesis_epoch(_snapshot(0))
            db.commit_batch_epoch("k1", 0, "dig-1", 4, ["BAY-A"], {"count": 4}, _snapshot(1))
            with self.assertRaises(EpochConflictError):
                db.commit_batch_epoch("k2", 0, "dig-2", 4, ["BAY-B"], {"count": 4}, _snapshot(2))
            self.assertEqual(db.current_active_epoch(), 1)
        finally:
            db.close()

    def test_late_chamber_revocation_updates_commit_and_logs_entry(self) -> None:
        db = ResinEpochDbService(LedgerConfig(db_path=":memory:"))
        try:
            db.ensure_genesis_epoch(_snapshot(0))
            db.commit_batch_epoch("k1", 0, "dig-1", 6, ["BAY-A", "BAY-B"], {"count": 6}, _snapshot(1))
            commit_rec, rev = db.revoke_chamber_batch("k1", "BAY-B", "vacuum_seal_leak")
            self.assertEqual(commit_rec.status, "revoked")
            self.assertEqual(rev.chamber_bay, "BAY-B")
            self.assertEqual(len(db.list_revocations()), 1)
            with self.assertRaises(ValueError):
                db.revoke_chamber_batch("k1", "BAY-B", "double_revoke")
        finally:
            db.close()

    def test_rollback_to_earlier_epoch_fences_later_epochs_and_commits(self) -> None:
        db = ResinEpochDbService(LedgerConfig(db_path=":memory:"))
        try:
            db.ensure_genesis_epoch(_snapshot(0))
            db.commit_batch_epoch("k1", 0, "dig-1", 4, ["BAY-A"], {"count": 4}, _snapshot(1))
            db.commit_batch_epoch("k2", 1, "dig-2", 4, ["BAY-B"], {"count": 4}, _snapshot(2))
            rb = db.rollback_to_epoch(1)
            self.assertEqual(rb.from_epoch, 2)
            self.assertEqual(rb.to_epoch, 1)
            self.assertEqual(rb.rolled_back_epochs, 1)
            self.assertEqual(rb.rolled_back_commits, 1)
            self.assertEqual(db.current_active_epoch(), 1)
            commits = {c.batch_key: c.status for c in db.list_commits()}
            self.assertEqual(commits["k2"], "rolled_back")
            self.assertEqual(commits["k1"], "committed")
        finally:
            db.close()

    def test_rollback_rejects_unknown_or_future_epoch(self) -> None:
        db = ResinEpochDbService(LedgerConfig(db_path=":memory:"))
        try:
            db.ensure_genesis_epoch(_snapshot(0))
            with self.assertRaises(KeyError):
                db.rollback_to_epoch(5)
            db.commit_batch_epoch("k1", 0, "dig-1", 4, ["BAY-A"], {"count": 4}, _snapshot(1))
            db.rollback_to_epoch(0)
            with self.assertRaises(ValueError):
                db.rollback_to_epoch(1)
        finally:
            db.close()


if __name__ == "__main__":
    unittest.main()
