"""Unit tests for degas_parity_probe six-mode parity, fault replay, and bench."""

from __future__ import annotations

import unittest

from epoxy_vac_degas.degas_parity_probe import (
    DegasParityProbeService,
    generate_synthetic_degas_samples,
)
from epoxy_vac_degas.pipeline import PipelineConfig, VacuumDegasPipeline


class TestDegasParityProbe(unittest.TestCase):
    """Tests for six-mode execution parity, fault replay, and tracemalloc bench."""

    def test_six_mode_parity_zero_diff(self) -> None:
        probe = DegasParityProbeService(num_shards=4)
        samples = generate_synthetic_degas_samples(count=20, seed=1513)
        report = probe.verify_six_modes(samples, cutoff_ts_ms=samples[-1].cycle_ts_ms)
        self.assertTrue(report.parity_ok, msg=f"Mismatches: {report.mismatches}")
        self.assertEqual(report.max_abs_diff, "0")
        self.assertEqual(
            set(report.modes_checked),
            {"single", "micro", "full", "shuffled", "sharded", "padded"},
        )

    def test_six_mode_parity_holds_under_large_pressure_offset(self) -> None:
        probe = DegasParityProbeService(num_shards=4)
        samples = generate_synthetic_degas_samples(
            count=16, seed=909, pressure_offset=1_000_000_000.0
        )
        report = probe.verify_six_modes(samples, cutoff_ts_ms=samples[-1].cycle_ts_ms)
        self.assertTrue(report.parity_ok, msg=f"Mismatches: {report.mismatches}")
        self.assertEqual(report.max_abs_diff, "0")

    def test_fault_replay_suite_all_checks_pass(self) -> None:
        probe = DegasParityProbeService(num_shards=4)
        rep = probe.run_fault_replay()
        self.assertTrue(rep.all_passed, msg=f"Failed checks: {rep.checks}")
        self.assertGreaterEqual(len(rep.checks), 8)
        self.assertTrue(all(rep.checks.values()))

    def test_bounded_memory_benchmark_reports_metrics(self) -> None:
        probe = DegasParityProbeService(num_shards=4)
        metrics = probe.run_benchmark(num_items=80, num_batches=4)
        self.assertEqual(metrics.num_items, 80)
        self.assertEqual(metrics.num_batches, 4)
        self.assertGreater(metrics.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(metrics.p95_batch_latency_ms, 0.0)
        self.assertGreater(metrics.peak_memory_kib, 0.0)
        self.assertLess(metrics.peak_memory_kib, 16384.0)

    def test_pipeline_end_to_end_rollback_fences_all_downstream_modules(self) -> None:
        pipeline = VacuumDegasPipeline(PipelineConfig(db_path=":memory:"))
        try:
            samples = generate_synthetic_degas_samples(count=16, seed=1513)
            c1 = pipeline.commit_batch(
                samples[:8], batch_key="ep-1", expected_epoch=0, cutoff_ts_ms=samples[7].cycle_ts_ms
            )
            w_ep1 = c1["weights"]
            pipeline.commit_batch(
                samples[8:], batch_key="ep-2", expected_epoch=1, cutoff_ts_ms=samples[-1].cycle_ts_ms
            )
            self.assertEqual(pipeline.active_epoch, 2)
            rb = pipeline.rollback_epoch(target_epoch=1)
            self.assertEqual(rb["to_epoch"], 1)
            self.assertEqual(rb["restored_weights"], w_ep1)
            self.assertEqual(pipeline.active_epoch, 1)
            self.assertEqual(pipeline.norm.active_profile.epoch_id, 1)
            self.assertEqual(pipeline.drift.state.epoch_id, 1)
        finally:
            pipeline.close()

    def test_pipeline_late_retraction_reduces_active_sample_count(self) -> None:
        pipeline = VacuumDegasPipeline(PipelineConfig(db_path=":memory:"))
        try:
            samples = generate_synthetic_degas_samples(count=12, seed=55)
            pipeline.commit_batch(
                samples[:6], batch_key="b-keep", expected_epoch=0, cutoff_ts_ms=samples[5].cycle_ts_ms
            )
            pipeline.commit_batch(
                samples[6:], batch_key="b-drop", expected_epoch=1, cutoff_ts_ms=samples[-1].cycle_ts_ms
            )
            ret = pipeline.retract_chamber_batch("b-drop", "BAY-C", "late_pinhole_qc_fail")
            self.assertEqual(ret["retracted_count"], 6)
            self.assertEqual(ret["remaining_count"], 6)
            ledger = pipeline.get_ledger_state()
            self.assertEqual(ledger["active_sample_count"], 6)
            self.assertEqual(len(ledger["revocations"]), 1)
        finally:
            pipeline.close()


if __name__ == "__main__":
    unittest.main()
