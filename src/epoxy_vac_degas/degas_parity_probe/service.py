"""Six-mode parity verifier, fault-replay suite, and tracemalloc benchmark."""

from __future__ import annotations

from decimal import Decimal
import math
import random
import time
import tracemalloc
from typing import Dict, List, Sequence

from epoxy_vac_degas.bubble_ratio_norm.service import BubbleRatioNormService
from epoxy_vac_degas.chamber_vac_intake.contracts import ChamberSample, IntakeConfig
from epoxy_vac_degas.chamber_vac_intake.service import ChamberVacIntakeService
from epoxy_vac_degas.degas_grad_step.contracts import StaleEpochGradientError
from epoxy_vac_degas.degas_grad_step.service import DegasGradStepService
from epoxy_vac_degas.degas_parity_probe.contracts import (
    BenchMetrics,
    FaultReplayReport,
    ModeSnapshot,
    ParityReport,
)
from epoxy_vac_degas.pinhole_drift_fence.service import (
    PinholeDriftFenceService,
    compute_safe_chamber_weights,
)
from epoxy_vac_degas.potting_shard_sum.service import PottingShardSumService
from epoxy_vac_degas.resin_epoch_db.contracts import (
    BatchPayloadConflictError,
    EpochConflictError,
    EpochSnapshot,
    LedgerConfig,
)
from epoxy_vac_degas.resin_epoch_db.service import ResinEpochDbService


def generate_synthetic_degas_samples(
    count: int = 24, seed: int = 1513, base_ts_ms: int = 1_700_000_000_000,
    pressure_offset: float = 0.0, formulation_rev: str = "epx-v1",
) -> List[ChamberSample]:
    """Generate deterministic vacuum potting degassing samples across 4 chamber bays."""
    rng = random.Random(seed)
    bays = ("BAY-A", "BAY-B", "BAY-C", "BAY-D")
    samples: List[ChamberSample] = []
    for idx in range(count):
        pressure = pressure_offset + 120.0 + rng.uniform(-18.5, 22.5)
        viscosity = 4200.0 + rng.uniform(-140.0, 165.0)
        ratio = 0.32 + rng.uniform(-0.012, 0.014)
        temp_c = 58.0 + rng.uniform(-2.5, 2.8)
        void_ppm = max(
            1.5,
            24.0 + 0.08 * (pressure - pressure_offset - 120.0)
            + 0.015 * (viscosity - 4200.0) - 1.2 * (temp_c - 58.0),
        )
        samples.append(
            ChamberSample(
                bays[idx % 4], f"TRAY-{(idx // 4) + 1:02d}", f"SEN-{(idx % 8) + 1:02d}",
                base_ts_ms + idx * 500, round(pressure, 6), round(viscosity, 6),
                round(ratio, 6), round(temp_c, 6), round(void_ppm, 6), False, 1, formulation_rev,
            )
        )
    return samples


class DegasParityProbeService:
    """Verifies six-mode numerical parity, rollback fencing, and bounded memory."""

    def __init__(self, num_shards: int = 4) -> None:
        self._num_shards = num_shards

    def _execute_grouped_mode(
        self, mode: str, sample_groups: Sequence[Sequence[ChamberSample]], cutoff_ts_ms: int
    ) -> ModeSnapshot:
        intake = ChamberVacIntakeService(IntakeConfig(num_shards=self._num_shards))
        norm, reducer, grad_svc = BubbleRatioNormService(), PottingShardSumService(), DegasGradStepService()
        group_records, partial_profiles, partial_aggs = [], [], []
        for grp in sample_groups:
            rep = intake.ingest_batch(grp, cutoff_ts_ms=cutoff_ts_ms)
            if rep.accepted:
                group_records.append(rep.accepted)
                partial_profiles.append(norm.fit_profile(rep.accepted, epoch_id=0))
                partial_aggs.append(reducer.reduce_records(rep.accepted))
        merged_profile = norm.empty_profile(epoch_id=0)
        for prof in partial_profiles:
            merged_profile = norm.merge_profiles(merged_profile, prof, epoch_id=0)
        merged_agg = reducer.merge_aggregates(partial_aggs)
        for idx, recs in enumerate(group_records):
            grad_svc.stage_micro_batch(norm.standardize_records(recs, merged_profile), 0, f"{mode}-{idx}")
        step = grad_svc.apply_staged_step(expected_epoch=0, next_epoch=1)
        summary = norm.quantize_profile_summary(merged_profile)
        return ModeSnapshot(
            mode, merged_agg.count, merged_agg.multiset_checksum,
            {k: v["mean"] for k, v in summary.items()}, {k: v["variance"] for k, v in summary.items()},
            [str(g) for g in step.mean_gradient], [str(w) for w in step.updated_weights.feature_weights],
            str(step.updated_weights.bias),
        )

    def verify_six_modes(
        self, samples: Sequence[ChamberSample], cutoff_ts_ms: int, micro_batch_size: int = 3, shuffle_seed: int = 99
    ) -> ParityReport:
        """Run identical dataset across 6 modes and assert exact numerical parity."""
        clean = list(samples)
        shuffled = list(clean)
        random.Random(shuffle_seed).shuffle(shuffled)
        intake_tmp = ChamberVacIntakeService(IntakeConfig(num_shards=self._num_shards))
        by_shard: Dict[int, List[ChamberSample]] = {i: [] for i in range(self._num_shards)}
        for item in clean:
            rep = intake_tmp.ingest_batch([item], cutoff_ts_ms=cutoff_ts_ms)
            if rep.accepted:
                by_shard[rep.accepted[0].shard_id].append(item)
        padded = list(clean) + [
            ChamberSample("BAY-PAD", "T99", "S99", cutoff_ts_ms - 10, 120.0, 4200.0, 0.32, 58.0, 20.0, True, 1),
            ChamberSample("BAY-PAD", "T98", "S98", cutoff_ts_ms - 10, 120.0, 4200.0, 0.32, 58.0, 20.0, False, 0),
            ChamberSample("BAY-A", "T97", "S97", cutoff_ts_ms - 10, float("nan"), 4200.0, 0.32, 58.0, 20.0),
            ChamberSample("BAY-A", "T96", "S96", cutoff_ts_ms + 5000, 999.0, 4200.0, 0.32, 58.0, 999.0),
        ]
        mode_inputs = {
            "single": [[item] for item in clean],
            "micro": [clean[i : i + micro_batch_size] for i in range(0, len(clean), micro_batch_size)],
            "full": [clean],
            "shuffled": [shuffled[i : i + micro_batch_size] for i in range(0, len(shuffled), micro_batch_size)],
            "sharded": [by_shard[s] for s in sorted(by_shard) if by_shard[s]],
            "padded": [padded[i : i + 4] for i in range(0, len(padded), 4)],
        }
        snapshots = {m: self._execute_grouped_mode(m, g, cutoff_ts_ms) for m, g in mode_inputs.items()}
        base, mismatches, max_diff = snapshots["full"], [], Decimal("0")
        for mode, snap in snapshots.items():
            if snap.accepted_count != base.accepted_count:
                mismatches.append(f"{mode}:count")
            if snap.multiset_checksum != base.multiset_checksum:
                mismatches.append(f"{mode}:checksum")
            pairs = (
                [(f"mean:{k}", snap.feature_means[k], v) for k, v in base.feature_means.items()]
                + [(f"var:{k}", snap.feature_variances[k], v) for k, v in base.feature_variances.items()]
                + [(f"grad:{i}", snap.mean_gradient[i], v) for i, v in enumerate(base.mean_gradient)]
                + [(f"weight:{i}", snap.updated_weights[i], v) for i, v in enumerate(base.updated_weights)]
                + [("bias", snap.updated_bias, base.updated_bias)]
            )
            for tag, got, exp in pairs:
                diff = abs(Decimal(got) - Decimal(exp))
                max_diff = max(max_diff, diff)
                if diff > Decimal("0"):
                    mismatches.append(f"{mode}:{tag}")
        return ParityReport(len(mismatches) == 0, "full", list(mode_inputs), str(max_diff), mismatches, snapshots)

    def run_fault_replay(self) -> FaultReplayReport:
        """Execute end-to-end fault replay for parity, offsets, retraction, and rollback."""
        samples = generate_synthetic_degas_samples(count=24, seed=1513)
        cutoff = samples[-1].cycle_ts_ms
        parity = self.verify_six_modes(samples, cutoff_ts_ms=cutoff)
        intake, norm, reducer = ChamberVacIntakeService(IntakeConfig(num_shards=self._num_shards)), BubbleRatioNormService(), PottingShardSumService()
        shifted = generate_synthetic_degas_samples(count=24, seed=1513, pressure_offset=1_000_000_000.0)
        p_base = norm.fit_profile(intake.ingest_batch(samples, cutoff).accepted)
        p_shift = norm.fit_profile(intake.ingest_batch(shifted, cutoff).accepted)
        shift_ok = norm.quantize_profile_summary(p_base)["pressure_pa"]["variance"] == norm.quantize_profile_summary(p_shift)["pressure_pa"]["variance"]

        ext_w = compute_safe_chamber_weights({"BAY-A": 5000.0, "BAY-B": -5000.0, "BAY-C": 4999.0})
        softmax_ok = all(math.isfinite(float(v)) for v in ext_w.values()) and abs(sum(ext_w.values(), Decimal("0")) - Decimal("1")) < Decimal("0.000001")
        leak_samples = list(samples) + [ChamberSample("BAY-LEAK", "T01", "S91", cutoff - 10, 1450.0, 4200.0, 0.32, 58.0, 480.0)]
        drift = PinholeDriftFenceService()
        leak_assess = drift.assess_aggregate(reducer.reduce_records(intake.ingest_batch(leak_samples, cutoff).accepted), 1, "epx-v1")
        quarantine_ok = "BAY-LEAK" in leak_assess.quarantined_chambers and leak_assess.active_weights["BAY-LEAK"] == Decimal("0")

        recs_all = intake.ingest_batch(samples, cutoff).accepted
        recs_keep = tuple(r for r in recs_all if r.chamber_bay != "BAY-D")
        recs_drop = tuple(r for r in recs_all if r.chamber_bay == "BAY-D")
        retracted = reducer.apply_retraction(reducer.reduce_records(recs_all), reducer.reduce_records(recs_drop))
        fresh_keep = reducer.reduce_records(recs_keep)
        retraction_ok = retracted.updated_aggregate.multiset_checksum == fresh_keep.multiset_checksum and reducer.quantize_means(retracted.updated_aggregate) == reducer.quantize_means(fresh_keep)

        db, grad = ResinEpochDbService(LedgerConfig(":memory:")), DegasGradStepService()
        snap0 = EpochSnapshot(0, "epx-v1", grad.weights.to_dict(), norm.empty_profile(0).to_dict(), reducer.empty_aggregate().to_dict(), drift.state.to_dict(), "active", 1000)
        snap1 = EpochSnapshot(1, "epx-v1", grad.weights.to_dict(), p_base.to_dict(), fresh_keep.to_dict(), drift.state.to_dict(), "active", 2000)
        db.ensure_genesis_epoch(snap0)
        c1 = db.commit_batch_epoch("b1", 0, "dig-1", 10, ["BAY-A"], fresh_keep.to_dict(), snap1)
        c1_rep = db.commit_batch_epoch("b1", 0, "dig-1", 10, ["BAY-A"], fresh_keep.to_dict(), snap1)
        conflict_ok = epoch_occ_ok = stale_fenced = False
        try:
            db.commit_batch_epoch("b1", 1, "dig-DIFF", 10, ["BAY-A"], fresh_keep.to_dict(), snap1)
        except BatchPayloadConflictError:
            conflict_ok = True
        try:
            db.commit_batch_epoch("b2", 0, "dig-2", 5, ["BAY-B"], fresh_keep.to_dict(), snap1)
        except EpochConflictError:
            epoch_occ_ok = True
        std_recs = norm.standardize_records(recs_keep, profile=p_base)
        grad.stage_micro_batch(std_recs, batch_epoch=0, batch_key="pending")
        rb = db.rollback_to_epoch(0)
        wiped = grad.rollback_to_epoch(grad.weights)
        try:
            grad.stage_micro_batch(std_recs, batch_epoch=99, batch_key="stale")
        except StaleEpochGradientError:
            stale_fenced = True
        db.close()

        checks = {
            "six_mode_parity": parity.parity_ok, "large_offset_shift_invariance": shift_ok,
            "extreme_softmax_stability": softmax_ok, "leaking_chamber_quarantine": quarantine_ok,
            "late_retraction_parity": retraction_ok, "idempotent_replay": (not c1.replayed) and c1_rep.replayed,
            "payload_conflict_rejected": conflict_ok, "optimistic_epoch_conflict_rejected": epoch_occ_ok,
            "rollback_and_stale_epoch_fencing": rb.to_epoch == 0 and wiped == len(std_recs) and grad.staged_count == 0 and stale_fenced,
        }
        return FaultReplayReport(all(checks.values()), checks, {"parity_max_abs_diff": parity.max_abs_diff, "quarantined_bays": list(leak_assess.quarantined_chambers), "wiped_staged_samples": wiped})

    def run_benchmark(self, num_items: int = 400, num_batches: int = 10) -> BenchMetrics:
        """Stream synthetic micro-batches under tracemalloc to verify O(N) bounded memory."""
        if num_items <= 0 or num_batches <= 0:
            raise ValueError("num_items and num_batches must be positive integers")
        intake, norm = ChamberVacIntakeService(IntakeConfig(num_shards=self._num_shards)), BubbleRatioNormService()
        reducer, grad = PottingShardSumService(), DegasGradStepService()
        batch_size, latencies_ms = max(1, num_items // num_batches), []
        running_prof, running_agg = norm.empty_profile(0), reducer.empty_aggregate()
        tracemalloc.start()
        t0, emitted, b_idx = time.perf_counter(), 0, 0
        while emitted < num_items:
            take = min(batch_size, num_items - emitted)
            bt0 = time.perf_counter()
            batch = generate_synthetic_degas_samples(take, 1513 + b_idx, 1_700_000_000_000 + emitted * 100)
            rep = intake.ingest_batch(batch, cutoff_ts_ms=batch[-1].cycle_ts_ms)
            running_prof = norm.merge_profiles(running_prof, norm.fit_profile(rep.accepted, 0), 0)
            running_agg = reducer.merge_aggregates([running_agg, reducer.reduce_records(rep.accepted)])
            grad.stage_micro_batch(norm.standardize_records(rep.accepted, running_prof), 0, f"bench-{b_idx}")
            latencies_ms.append((time.perf_counter() - bt0) * 1000.0)
            emitted += take
            b_idx += 1
        grad.apply_staged_step(expected_epoch=0, next_epoch=1)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        sorted_lat = sorted(latencies_ms)
        p95_idx = min(len(sorted_lat) - 1, int(math.ceil(0.95 * len(sorted_lat))) - 1)
        return BenchMetrics(
            num_items, len(latencies_ms), elapsed_ms,
            (num_items / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0,
            sorted_lat[p95_idx], peak_bytes / 1024.0, peak_bytes / float(num_items),
            running_agg.multiset_checksum,
        )
