"""Unit tests for bubble_ratio_norm median-of-three shifted standardization."""

from __future__ import annotations

from decimal import Decimal
import unittest

from epoxy_vac_degas.bubble_ratio_norm import (
    BubbleRatioNormService,
    ChamberScaleProfile,
    select_median_of_three,
)
from epoxy_vac_degas.chamber_vac_intake import ChamberSample, ChamberVacIntakeService


def _build_records(pressures: list[float], offset: float = 0.0) -> tuple:
    intake = ChamberVacIntakeService()
    samples = [
        ChamberSample(
            chamber_bay=f"BAY-{idx % 3}",
            tray_slot=f"TRAY-{idx:02d}",
            sensor_id="SEN-01",
            cycle_ts_ms=1000 + idx * 10,
            pressure_pa=offset + p,
            viscosity_mpas=4200.0 + idx * 12.5,
            hardener_ratio=0.32 + idx * 0.001,
            mold_temp_c=58.0 + idx * 0.4,
            void_rate_ppm=20.0 + idx * 1.1,
        )
        for idx, p in enumerate(pressures)
    ]
    return intake.ingest_batch(samples, cutoff_ts_ms=5000).accepted


class TestBubbleRatioNorm(unittest.TestCase):
    """Tests for shift invariance, zero-variance/empty guards, and moment merging."""

    def test_large_offset_shift_invariance_prevents_cancellation(self) -> None:
        norm = BubbleRatioNormService()
        base_recs = _build_records([1.0, 2.0, 4.0, 7.0, 11.0], offset=0.0)
        shifted_recs = _build_records([1.0, 2.0, 4.0, 7.0, 11.0], offset=1_000_000_000.0)
        p_base = norm.fit_profile(base_recs)
        p_shift = norm.fit_profile(shifted_recs)
        q_base = norm.quantize_profile_summary(p_base)
        q_shift = norm.quantize_profile_summary(p_shift)
        self.assertEqual(q_base["pressure_pa"]["variance"], q_shift["pressure_pa"]["variance"])
        self.assertEqual(q_base["pressure_pa"]["std"], q_shift["pressure_pa"]["std"])
        z_base = [r.features_z[0] for r in norm.standardize_records(base_recs, p_base)]
        z_shift = [r.features_z[0] for r in norm.standardize_records(shifted_recs, p_shift)]
        self.assertEqual(z_base, z_shift)

    def test_zero_variance_guarded_without_division_by_zero(self) -> None:
        norm = BubbleRatioNormService()
        recs = _build_records([120.0, 120.0, 120.0, 120.0])
        prof = norm.fit_profile(recs)
        self.assertTrue(prof.moments["pressure_pa"].zero_variance_guarded)
        self.assertEqual(prof.moments["pressure_pa"].variance, Decimal("0"))
        std_recs = norm.standardize_records(recs, prof)
        self.assertTrue(all(r.features_z[0] == Decimal("0") for r in std_recs))

    def test_empty_chamber_profile_safe_guard(self) -> None:
        norm = BubbleRatioNormService()
        prof = norm.fit_profile([])
        self.assertFalse(prof.valid)
        self.assertEqual(prof.count, 0)
        self.assertEqual(norm.standardize_records([], prof), ())

    def test_merge_profiles_matches_full_batch_fit(self) -> None:
        norm = BubbleRatioNormService()
        recs = _build_records([105.0, 112.5, 118.0, 129.0, 134.5, 141.0], offset=50_000_000.0)
        full_prof = norm.fit_profile(recs, epoch_id=1)
        part_a = norm.fit_profile(recs[:2], epoch_id=1)
        part_b = norm.fit_profile(recs[2:4], epoch_id=1)
        part_c = norm.fit_profile(recs[4:], epoch_id=1)
        merged = norm.merge_profiles(norm.merge_profiles(part_a, part_b, 1), part_c, 1)
        self.assertEqual(
            norm.quantize_profile_summary(full_prof),
            norm.quantize_profile_summary(merged),
        )

    def test_retract_profile_restores_remaining_moments(self) -> None:
        norm = BubbleRatioNormService()
        recs = _build_records([101.0, 108.0, 115.0, 122.0, 139.0])
        full_prof = norm.fit_profile(recs, epoch_id=1)
        drop_prof = norm.fit_profile(recs[3:], epoch_id=1)
        keep_prof = norm.fit_profile(recs[:3], epoch_id=2)
        retracted = norm.retract_profile(full_prof, drop_prof, epoch_id=2)
        self.assertEqual(
            norm.quantize_profile_summary(retracted),
            norm.quantize_profile_summary(keep_prof),
        )

    def test_median_of_three_and_checkpoint_roundtrip(self) -> None:
        self.assertEqual(
            select_median_of_three(Decimal("9"), Decimal("3"), Decimal("5")),
            Decimal("5"),
        )
        norm = BubbleRatioNormService()
        prof = norm.fit_profile(_build_records([10.0, 20.0, 30.0]), epoch_id=4)
        restored = ChamberScaleProfile.from_dict(prof.to_dict())
        self.assertEqual(restored.epoch_id, 4)
        self.assertEqual(
            norm.quantize_profile_summary(prof),
            norm.quantize_profile_summary(restored),
        )


if __name__ == "__main__":
    unittest.main()
