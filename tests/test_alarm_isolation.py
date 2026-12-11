"""Regression tests for alarm-chamber isolation, offset alignment, and release verdicts."""

from __future__ import annotations

from decimal import Decimal
import unittest

from epoxy_vac_degas.chamber_vac_intake import ChamberSample
from epoxy_vac_degas.degas_parity_probe import generate_synthetic_degas_samples
from epoxy_vac_degas.pipeline import PipelineConfig, VacuumDegasPipeline
from epoxy_vac_degas.pinhole_drift_fence import DriftFenceState


def _leak_sample(ts_ms: int) -> ChamberSample:
    """Pinhole leak: pressure far above peers and a void-rate spike."""
    return ChamberSample(
        "BAY-LEAK", "TRAY-99", "SEN-91", ts_ms, 1500.0, 4200.0, 0.32, 58.0, 520.0
    )


def _commit_single(samples: list[ChamberSample], verdict_cfg: int = 8):
    pipeline = VacuumDegasPipeline(
        PipelineConfig(db_path=":memory:", min_release_samples=verdict_cfg)
    )
    try:
        result = pipeline.commit_batch(
            samples,
            batch_key="single",
            expected_epoch=0,
            cutoff_ts_ms=max(s.cycle_ts_ms for s in samples),
        )
        ledger = pipeline.get_ledger_state()
        return result, ledger
    finally:
        pipeline.close()


class TestAlarmChamberIsolation(unittest.TestCase):
    """Alarmed chambers must not perturb the formal model trained on good chambers."""

    def test_alarm_mixed_batch_matches_good_only_model(self) -> None:
        good = generate_synthetic_degas_samples(count=16, seed=1513)
        cutoff = max(s.cycle_ts_ms for s in good)
        good_res, good_led = _commit_single(good)
        mix_res, mix_led = _commit_single(good + [_leak_sample(cutoff - 10)])

        self.assertEqual(good_res["weights"], mix_res["weights"])
        self.assertEqual(good_res["mean_huber_loss"], mix_res["mean_huber_loss"])
        self.assertEqual(good_led["quantized_means"], mix_led["quantized_means"])
        self.assertEqual(good_led["multiset_checksum"], mix_led["multiset_checksum"])
        self.assertEqual(good_led["active_sample_count"], mix_led["active_sample_count"])
        self.assertEqual(mix_res["quarantined_chambers"], ["BAY-LEAK"])
        self.assertEqual(mix_res["excluded_from_model"], [])

    def test_alarm_verdict_is_recorded_and_bay_held(self) -> None:
        good = generate_synthetic_degas_samples(count=16, seed=1513)
        cutoff = max(s.cycle_ts_ms for s in good)
        res, _ = _commit_single(good + [_leak_sample(cutoff - 10)])
        verdict = res["release_verdict"]
        self.assertEqual(verdict["decision"], "release_good_hold_quarantined")
        self.assertEqual(verdict["released_count"], 16)
        self.assertEqual(verdict["submitted_count"], 17)
        self.assertEqual(verdict["quarantined_chambers"], ["BAY-LEAK"])
        self.assertIn("BAY-LEAK", verdict["reason"])

    def test_sparse_good_samples_fail_closed(self) -> None:
        good = generate_synthetic_degas_samples(count=16, seed=1513)[:4]
        cutoff = max(s.cycle_ts_ms for s in good)
        res, _ = _commit_single(good + [_leak_sample(cutoff - 1)], verdict_cfg=8)
        verdict = res["release_verdict"]
        self.assertEqual(verdict["decision"], "hold_all")
        self.assertEqual(verdict["released_count"], 0)
        self.assertIn("below_min_release_samples", verdict["reason"])

    def test_clean_batch_releases_all(self) -> None:
        good = generate_synthetic_degas_samples(count=16, seed=1513)
        res, _ = _commit_single(good)
        self.assertEqual(res["release_verdict"]["decision"], "release_all")


class TestBaselineShiftAlignment(unittest.TestCase):
    """A constant pressure-baseline lift must not change estimates or quarantines."""

    def test_baseline_offset_preserves_batched_estimates_and_quarantine(self) -> None:
        base = generate_synthetic_degas_samples(count=16, seed=1513)
        shifted = generate_synthetic_degas_samples(
            count=16, seed=1513, pressure_offset=1_000_000_000.0
        )

        def run(samples):
            pipeline = VacuumDegasPipeline(PipelineConfig(db_path=":memory:"))
            try:
                c1 = pipeline.commit_batch(
                    samples[:8], "b1", expected_epoch=0,
                    cutoff_ts_ms=samples[7].cycle_ts_ms,
                )
                c2 = pipeline.commit_batch(
                    samples[8:], "b2", expected_epoch=1,
                    cutoff_ts_ms=samples[-1].cycle_ts_ms,
                )
                return c1, c2, pipeline.get_ledger_state()
            finally:
                pipeline.close()

        b1, b2, b_led = run(base)
        s1, s2, s_led = run(shifted)
        self.assertEqual(b1["weights"], s1["weights"])
        self.assertEqual(b2["weights"], s2["weights"])
        self.assertEqual(b1["mean_huber_loss"], s1["mean_huber_loss"])
        self.assertEqual(b2["mean_huber_loss"], s2["mean_huber_loss"])
        self.assertEqual(b2["quarantined_chambers"], s2["quarantined_chambers"])
        # Non-pressure feature means are offset-independent; the pressure mean
        # itself legitimately shifts by the injected baseline.
        for feat in ("viscosity_mpas", "hardener_ratio", "mold_temp_c", "void_rate_ppm"):
            self.assertEqual(
                b_led["quantized_means"][feat], s_led["quantized_means"][feat]
            )

    def test_offset_alone_does_not_quarantine_healthy_bays(self) -> None:
        shifted = generate_synthetic_degas_samples(
            count=16, seed=1513, pressure_offset=1_000_000_000.0
        )
        res, _ = _commit_single(shifted)
        self.assertEqual(res["quarantined_chambers"], [])


class TestRollbackReconciliation(unittest.TestCase):
    """Rollback must restore model weights, aggregation, and the release verdict."""

    def test_rollback_restores_model_and_release_verdict(self) -> None:
        samples = generate_synthetic_degas_samples(count=16, seed=1513)
        pipeline = VacuumDegasPipeline(PipelineConfig(db_path=":memory:"))
        try:
            c1 = pipeline.commit_batch(
                samples[:8], "b1", expected_epoch=0, cutoff_ts_ms=samples[7].cycle_ts_ms
            )
            w1 = c1["weights"]
            means1 = pipeline.get_ledger_state()["quantized_means"]
            verdict1 = c1["release_verdict"]

            leak = _leak_sample(samples[-1].cycle_ts_ms - 10)
            pipeline.commit_batch(
                samples[8:] + [leak], "b2", expected_epoch=1,
                cutoff_ts_ms=samples[-1].cycle_ts_ms,
            )
            self.assertIn("BAY-LEAK", pipeline.drift.state.quarantined_chambers)

            rb = pipeline.rollback_epoch(1)
            ledger = pipeline.get_ledger_state()
            self.assertEqual(ledger["weights"], w1)
            self.assertEqual(ledger["quantized_means"], means1)
            self.assertEqual(rb["release_verdict"], verdict1)
            self.assertEqual(ledger["quarantined_chambers"], [])
        finally:
            pipeline.close()

    def test_release_verdict_survives_checkpoint_roundtrip(self) -> None:
        state = DriftFenceState(
            epoch_id=3,
            formulation_rev="epx-v1",
            quarantined_chambers=("BAY-LEAK",),
            baseline_void_ppm=Decimal("20"),
            chamber_weights={"BAY-LEAK": Decimal("0")},
            release_verdict={"decision": "release_good_hold_quarantined", "released_count": 16},
        )
        restored = DriftFenceState.from_dict(state.to_dict())
        self.assertEqual(restored.release_verdict, state.release_verdict)


if __name__ == "__main__":
    unittest.main()
