"""Unit tests for degas_grad_step Huber accumulation, clipping, and rollback wipe."""

from __future__ import annotations

from decimal import Decimal
import unittest

from epoxy_vac_degas.bubble_ratio_norm import BubbleRatioNormService
from epoxy_vac_degas.chamber_vac_intake import ChamberSample, ChamberVacIntakeService
from epoxy_vac_degas.degas_grad_step import (
    DegasGradStepService,
    GradStepConfig,
    StaleEpochGradientError,
    VoidRateWeights,
)
from epoxy_vac_degas.degas_parity_probe import generate_synthetic_degas_samples


class TestDegasGradStep(unittest.TestCase):
    """Tests for Huber micro-batch parity, L2 clipping, decay, and epoch fencing."""

    def _std_records(self, count: int = 12) -> tuple:
        intake = ChamberVacIntakeService()
        norm = BubbleRatioNormService()
        samples = generate_synthetic_degas_samples(count=count, seed=314)
        recs = intake.ingest_batch(samples, cutoff_ts_ms=samples[-1].cycle_ts_ms).accepted
        prof = norm.fit_profile(recs)
        return norm.standardize_records(recs, prof)

    def test_micro_batch_accumulation_matches_full_batch_step(self) -> None:
        std_recs = self._std_records(12)
        svc_full = DegasGradStepService()
        svc_full.stage_micro_batch(std_recs, batch_epoch=0, batch_key="full")
        rep_full = svc_full.apply_staged_step(expected_epoch=0)

        svc_micro = DegasGradStepService()
        for idx in range(0, len(std_recs), 3):
            svc_micro.stage_micro_batch(
                std_recs[idx : idx + 3], batch_epoch=0, batch_key=f"m-{idx}"
            )
        rep_micro = svc_micro.apply_staged_step(expected_epoch=0)

        self.assertEqual(rep_full.mean_gradient, rep_micro.mean_gradient)
        self.assertEqual(rep_full.updated_weights, rep_micro.updated_weights)
        self.assertEqual(rep_full.mean_huber_loss, rep_micro.mean_huber_loss)

    def test_huber_delta_and_l2_norm_clipping(self) -> None:
        intake = ChamberVacIntakeService()
        norm = BubbleRatioNormService()
        samples = [
            ChamberSample("BAY-A", "TRAY-01", "S1", 100, 10.0, 4000.0, 0.30, 50.0, 5000.0),
            ChamberSample("BAY-B", "TRAY-02", "S2", 110, 500.0, 4800.0, 0.36, 65.0, 5000.0),
        ]
        recs = intake.ingest_batch(samples, cutoff_ts_ms=200).accepted
        std_recs = norm.standardize_records(recs, norm.fit_profile(recs))
        cfg = GradStepConfig(huber_delta=Decimal("1.5"), max_grad_norm=Decimal("0.5"))
        svc = DegasGradStepService(config=cfg)
        svc.stage_micro_batch(std_recs, batch_epoch=0, batch_key="extreme")
        rep = svc.apply_staged_step(expected_epoch=0)
        self.assertTrue(rep.was_clipped)
        self.assertLessEqual(rep.clipped_grad_norm, Decimal("0.5"))

    def test_vacuum_stage_learning_rate_decay_monotonic(self) -> None:
        std_recs = self._std_records(8)
        svc = DegasGradStepService()
        lrs = []
        for ep in range(3):
            svc.stage_micro_batch(std_recs, batch_epoch=ep, batch_key=f"ep-{ep}")
            rep = svc.apply_staged_step(expected_epoch=ep)
            lrs.append(rep.effective_lr)
        self.assertGreater(lrs[0], lrs[1])
        self.assertGreater(lrs[1], lrs[2])

    def test_epoch_fencing_rejects_stale_gradient_batch(self) -> None:
        std_recs = self._std_records(6)
        svc = DegasGradStepService()
        svc.stage_micro_batch(std_recs, batch_epoch=0, batch_key="b0")
        svc.apply_staged_step(expected_epoch=0)
        with self.assertRaises(StaleEpochGradientError):
            svc.stage_micro_batch(std_recs, batch_epoch=0, batch_key="stale-b0")

    def test_rollback_atomically_wipes_staged_buffer_and_advances_fence(self) -> None:
        std_recs = self._std_records(8)
        svc = DegasGradStepService()
        checkpoint_w = svc.weights
        svc.stage_micro_batch(std_recs[:4], batch_epoch=0, batch_key="staged-1")
        self.assertEqual(svc.staged_count, 4)
        wiped = svc.rollback_to_epoch(checkpoint_w)
        self.assertEqual(wiped, 4)
        self.assertEqual(svc.staged_count, 0)
        self.assertEqual(svc.fence_generation, 1)

    def test_zero_weight_quarantined_chamber_excluded_from_gradient(self) -> None:
        std_recs = self._std_records(8)
        svc = DegasGradStepService()
        chamber_w = {"BAY-A": Decimal("0"), "BAY-B": Decimal("1"), "BAY-C": Decimal("1"), "BAY-D": Decimal("1")}
        staged = svc.stage_micro_batch(std_recs, batch_epoch=0, batch_key="q", chamber_weights=chamber_w)
        expected_non_a = sum(1 for r in std_recs if r.chamber_bay != "BAY-A")
        self.assertEqual(staged, expected_non_a)
        restored = VoidRateWeights.from_dict(svc.weights.to_dict())
        self.assertEqual(restored, svc.weights)


if __name__ == "__main__":
    unittest.main()
