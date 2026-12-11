"""Unit tests for chamber_vac_intake telemetry filtering and deterministic sharding."""

from __future__ import annotations

import unittest

from epoxy_vac_degas.chamber_vac_intake import (
    ChamberSample,
    ChamberVacIntakeService,
    IntakeConfig,
    assign_canonical_shard,
    parse_sample_dict,
)


def _sample(
    bay: str = "BAY-A",
    slot: str = "TRAY-01",
    sensor: str = "SEN-01",
    ts: int = 1000,
    pressure: float = 120.0,
    viscosity: float = 4200.0,
    ratio: float = 0.32,
    temp: float = 58.0,
    void_ppm: float = 22.0,
    dummy: bool = False,
    mask: int = 1,
) -> ChamberSample:
    return ChamberSample(
        chamber_bay=bay,
        tray_slot=slot,
        sensor_id=sensor,
        cycle_ts_ms=ts,
        pressure_pa=pressure,
        viscosity_mpas=viscosity,
        hardener_ratio=ratio,
        mold_temp_c=temp,
        void_rate_ppm=void_ppm,
        is_dummy_tray=dummy,
        tray_mask=mask,
    )


class TestChamberVacIntake(unittest.TestCase):
    """Tests for causal cutoff, dummy/padding mask isolation, and canonical sharding."""

    def test_causal_cutoff_rejects_future_samples(self) -> None:
        svc = ChamberVacIntakeService(IntakeConfig(num_shards=4))
        samples = [
            _sample(ts=900),
            _sample(slot="TRAY-02", ts=1000),
            _sample(slot="TRAY-03", ts=1001),
            _sample(slot="TRAY-04", ts=5000),
        ]
        rep = svc.ingest_batch(samples, cutoff_ts_ms=1000)
        self.assertEqual(len(rep.accepted), 2)
        self.assertEqual(rep.dropped_future_count, 2)
        self.assertTrue(all(r.cycle_ts_ms <= 1000 for r in rep.accepted))

    def test_dummy_tray_and_zero_mask_isolated(self) -> None:
        svc = ChamberVacIntakeService()
        samples = [
            _sample(slot="TRAY-01", dummy=False, mask=1),
            _sample(slot="TRAY-02", dummy=True, mask=1),
            _sample(slot="TRAY-03", dummy=False, mask=0),
            _sample(slot="TRAY-04", dummy=False, mask=-1),
        ]
        rep = svc.ingest_batch(samples, cutoff_ts_ms=2000)
        self.assertEqual(len(rep.accepted), 1)
        self.assertEqual(rep.dropped_dummy_count, 3)

    def test_non_finite_and_sentinel_values_filtered(self) -> None:
        svc = ChamberVacIntakeService()
        samples = [
            _sample(slot="TRAY-01", pressure=115.0),
            _sample(slot="TRAY-02", pressure=float("nan")),
            _sample(slot="TRAY-03", viscosity=float("inf")),
            _sample(slot="TRAY-04", temp=float("-inf")),
            _sample(slot="TRAY-05", void_ppm=-999999.0),
        ]
        rep = svc.ingest_batch(samples, cutoff_ts_ms=2000)
        self.assertEqual(len(rep.accepted), 1)
        self.assertEqual(rep.dropped_non_finite_count, 4)

    def test_canonical_sorting_invariant_to_input_order(self) -> None:
        svc = ChamberVacIntakeService(IntakeConfig(num_shards=4))
        s1 = _sample(bay="BAY-C", slot="TRAY-02", sensor="SEN-01", ts=1100)
        s2 = _sample(bay="BAY-A", slot="TRAY-01", sensor="SEN-02", ts=1000)
        s3 = _sample(bay="BAY-B", slot="TRAY-01", sensor="SEN-01", ts=1050)
        rep_a = svc.ingest_batch([s1, s2, s3], cutoff_ts_ms=2000)
        rep_b = svc.ingest_batch([s3, s2, s1], cutoff_ts_ms=2000)
        self.assertEqual([r.sort_key() for r in rep_a.accepted], [r.sort_key() for r in rep_b.accepted])
        self.assertEqual([r.record_digest for r in rep_a.accepted], [r.record_digest for r in rep_b.accepted])

    def test_canonical_sharding_deterministic_and_partitionable(self) -> None:
        svc = ChamberVacIntakeService(IntakeConfig(num_shards=4))
        shard_a = assign_canonical_shard("BAY-A", "TRAY-01", "SEN-01", 4)
        shard_b = assign_canonical_shard("BAY-A", "TRAY-01", "SEN-01", 4)
        self.assertEqual(shard_a, shard_b)
        samples = [_sample(bay=f"BAY-{i}", slot=f"TRAY-{i:02d}") for i in range(12)]
        rep = svc.ingest_batch(samples, cutoff_ts_ms=2000)
        parts = svc.partition_by_shard(rep.accepted)
        self.assertEqual(sum(len(v) for v in parts.values()), 12)
        for sid, recs in parts.items():
            self.assertTrue(all(r.shard_id == sid for r in recs))

    def test_duplicate_key_deduplicated_and_dict_parser(self) -> None:
        svc = ChamberVacIntakeService()
        raw = {
            "chamber_bay": "BAY-A",
            "tray_slot": "TRAY-01",
            "sensor_id": "SEN-01",
            "cycle_ts_ms": 1000,
            "pressure_pa": 120.5,
            "viscosity_mpas": 4100.0,
            "hardener_ratio": 0.31,
            "mold_temp_c": 57.5,
            "void_rate_ppm": 18.2,
        }
        parsed = parse_sample_dict(raw)
        rep = svc.ingest_batch([parsed, parsed], cutoff_ts_ms=1000)
        self.assertEqual(len(rep.accepted), 1)
        self.assertEqual(rep.dropped_duplicate_count, 1)


if __name__ == "__main__":
    unittest.main()
