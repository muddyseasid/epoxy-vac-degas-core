"""Unit tests for pinhole_drift_fence leak quarantine, safe softmax, and fencing."""

from __future__ import annotations

from decimal import Decimal
import math
import unittest

from epoxy_vac_degas.chamber_vac_intake import ChamberSample, ChamberVacIntakeService
from epoxy_vac_degas.pinhole_drift_fence import (
    DriftFenceState,
    FormulationMismatchError,
    PinholeDriftFenceService,
    compute_safe_chamber_weights,
)
from epoxy_vac_degas.potting_shard_sum import PottingShardSumService


def _agg_from_samples(samples: list[ChamberSample]):
    intake = ChamberVacIntakeService()
    reducer = PottingShardSumService()
    recs = intake.ingest_batch(samples, cutoff_ts_ms=5000).accepted
    return reducer.reduce_records(recs)


class TestPinholeDriftFence(unittest.TestCase):
    """Tests for shifted softmax stability, leak quarantine, and version fencing."""

    def test_extreme_scores_shifted_softmax_no_overflow_or_underflow(self) -> None:
        weights_hi = compute_safe_chamber_weights({"A": 10000.0, "B": 9999.0, "C": -10000.0})
        self.assertTrue(all(math.isfinite(float(v)) for v in weights_hi.values()))
        self.assertAlmostEqual(float(sum(weights_hi.values())), 1.0, places=6)
        self.assertEqual(weights_hi["C"], Decimal("0"))
        self.assertGreater(weights_hi["A"], weights_hi["B"])

        weights_lo = compute_safe_chamber_weights({"A": -9000.0, "B": -9001.0})
        self.assertAlmostEqual(float(sum(weights_lo.values())), 1.0, places=6)

    def test_leaking_chamber_quarantined_by_pressure_and_void_spike(self) -> None:
        samples = [
            ChamberSample("BAY-A", "T1", "S1", 100, 120.0, 4200.0, 0.32, 58.0, 20.0),
            ChamberSample("BAY-B", "T2", "S2", 110, 125.0, 4210.0, 0.32, 58.0, 22.0),
            ChamberSample("BAY-C", "T3", "S3", 120, 118.0, 4190.0, 0.32, 58.0, 21.0),
            ChamberSample("BAY-LEAK", "T4", "S4", 130, 1500.0, 4200.0, 0.32, 58.0, 520.0),
        ]
        svc = PinholeDriftFenceService()
        assess = svc.assess_aggregate(_agg_from_samples(samples), epoch_id=1, formulation_rev="epx-v1")
        self.assertTrue(assess.seal_leak_detected)
        self.assertEqual(assess.quarantined_chambers, ("BAY-LEAK",))
        self.assertEqual(assess.active_weights["BAY-LEAK"], Decimal("0"))
        healthy_sum = (
            assess.active_weights["BAY-A"]
            + assess.active_weights["BAY-B"]
            + assess.active_weights["BAY-C"]
        )
        self.assertAlmostEqual(float(healthy_sum), 1.0, places=6)

    def test_healthy_chambers_have_zero_quarantines(self) -> None:
        samples = [
            ChamberSample("BAY-A", "T1", "S1", 100, 119.0, 4200.0, 0.32, 58.0, 20.0),
            ChamberSample("BAY-B", "T2", "S2", 110, 121.0, 4210.0, 0.32, 58.0, 21.5),
            ChamberSample("BAY-C", "T3", "S3", 120, 122.0, 4195.0, 0.32, 58.0, 19.5),
        ]
        svc = PinholeDriftFenceService()
        assess = svc.assess_aggregate(_agg_from_samples(samples), epoch_id=1, formulation_rev="epx-v1")
        self.assertFalse(assess.seal_leak_detected)
        self.assertEqual(assess.quarantined_chambers, ())

    def test_formulation_version_fencing_blocks_mixed_revisions(self) -> None:
        samples = [ChamberSample("BAY-A", "T1", "S1", 100, 120.0, 4200.0, 0.32, 58.0, 20.0)]
        svc = PinholeDriftFenceService()
        svc.assess_aggregate(_agg_from_samples(samples), epoch_id=1, formulation_rev="epx-v1")
        with self.assertRaises(FormulationMismatchError):
            svc.assess_aggregate(_agg_from_samples(samples), epoch_id=2, formulation_rev="epx-v2")

    def test_reset_for_rollback_clears_quarantines_and_restores_revision(self) -> None:
        samples_ok = [
            ChamberSample("BAY-A", "T1", "S1", 100, 120.0, 4200.0, 0.32, 58.0, 20.0),
            ChamberSample("BAY-B", "T2", "S2", 110, 122.0, 4200.0, 0.32, 58.0, 21.0),
        ]
        samples_bad = samples_ok + [
            ChamberSample("BAY-LEAK", "T3", "S3", 120, 1800.0, 4200.0, 0.32, 58.0, 400.0),
        ]
        svc = PinholeDriftFenceService()
        svc.assess_aggregate(_agg_from_samples(samples_ok), epoch_id=1, formulation_rev="epx-v1")
        snap_v1 = DriftFenceState.from_dict(svc.state.to_dict())
        svc.assess_aggregate(_agg_from_samples(samples_bad), epoch_id=2, formulation_rev="epx-v1")
        self.assertIn("BAY-LEAK", svc.state.quarantined_chambers)

        svc.reset_for_rollback(snap_v1)
        self.assertEqual(svc.state.epoch_id, 1)
        self.assertEqual(svc.state.quarantined_chambers, ())

    def test_empty_aggregate_assessment_safe(self) -> None:
        svc = PinholeDriftFenceService()
        empty = PottingShardSumService().empty_aggregate()
        assess = svc.assess_aggregate(empty, epoch_id=0, formulation_rev="epx-v1")
        self.assertEqual(assess.active_weights, {})
        self.assertFalse(assess.seal_leak_detected)


if __name__ == "__main__":
    unittest.main()
