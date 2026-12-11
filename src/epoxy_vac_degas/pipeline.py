"""End-to-end orchestration pipeline wiring intake, scaling, reduction, and WAL ledger."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence

from epoxy_vac_degas.bubble_ratio_norm.contracts import ChamberScaleProfile, NormConfig
from epoxy_vac_degas.bubble_ratio_norm.service import BubbleRatioNormService
from epoxy_vac_degas.chamber_vac_intake.contracts import ChamberSample, IntakeConfig
from epoxy_vac_degas.chamber_vac_intake.service import ChamberVacIntakeService
from epoxy_vac_degas.degas_grad_step.contracts import GradStepConfig, VoidRateWeights
from epoxy_vac_degas.degas_grad_step.service import DegasGradStepService
from epoxy_vac_degas.degas_parity_probe.contracts import ParityReport
from epoxy_vac_degas.degas_parity_probe.service import DegasParityProbeService
from epoxy_vac_degas.pinhole_drift_fence.contracts import DriftFenceConfig, DriftFenceState
from epoxy_vac_degas.pinhole_drift_fence.service import PinholeDriftFenceService
from epoxy_vac_degas.potting_shard_sum.contracts import ReducerConfig, ShardAggregate
from epoxy_vac_degas.potting_shard_sum.service import PottingShardSumService
from epoxy_vac_degas.resin_epoch_db.contracts import EpochSnapshot, LedgerConfig
from epoxy_vac_degas.resin_epoch_db.service import ResinEpochDbService


@dataclass(frozen=True)
class PipelineConfig:
    """Unified configuration for the epoxy vacuum degassing pipeline."""

    db_path: str = ":memory:"
    num_shards: int = 4
    default_formulation_rev: str = "epx-v1"
    min_release_samples: int = 8

    @classmethod
    def from_defaults_file(cls, path: Path, db_path: str = ":memory:") -> "PipelineConfig":
        """Load pipeline defaults from config/defaults.json."""
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            db_path=db_path,
            num_shards=int(raw.get("num_shards", 4)),
            default_formulation_rev=str(raw.get("default_formulation_rev", "epx-v1")),
            min_release_samples=int(raw.get("min_release_samples", 8)),
        )


class VacuumDegasPipeline:
    """Coordinated multi-module vacuum potting degassing aggregation pipeline."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self._config = config or PipelineConfig()
        self.intake = ChamberVacIntakeService(IntakeConfig(num_shards=self._config.num_shards))
        self.norm = BubbleRatioNormService(NormConfig())
        self.reducer = PottingShardSumService(ReducerConfig())
        self.grad = DegasGradStepService(GradStepConfig())
        self.drift = PinholeDriftFenceService(
            DriftFenceConfig(
                default_formulation_rev=self._config.default_formulation_rev,
                min_release_samples=self._config.min_release_samples,
            )
        )
        self.ledger = ResinEpochDbService(LedgerConfig(db_path=self._config.db_path))
        self.probe = DegasParityProbeService(num_shards=self._config.num_shards)
        self._active_aggregate: ShardAggregate = self.reducer.empty_aggregate()
        self._bootstrap_state()

    def _bootstrap_state(self) -> None:
        genesis = EpochSnapshot(
            epoch_id=0,
            formulation_rev=self._config.default_formulation_rev,
            weights_state=self.grad.weights.to_dict(),
            scale_state=self.norm.empty_profile(epoch_id=0).to_dict(),
            aggregate_state=self.reducer.empty_aggregate().to_dict(),
            drift_state=self.drift.state.to_dict(),
            status="active",
            created_at_ms=int(time.time() * 1000),
        )
        self.ledger.ensure_genesis_epoch(genesis)
        live_epoch = self.ledger.current_active_epoch()
        snap = self.ledger.get_epoch_snapshot(live_epoch)
        if snap is not None:
            self._restore_from_snapshot(snap)

    def _restore_from_snapshot(self, snapshot: EpochSnapshot) -> int:
        restored_profile = ChamberScaleProfile.from_dict(snapshot.scale_state)
        restored_weights = VoidRateWeights.from_dict(snapshot.weights_state)
        restored_agg = ShardAggregate.from_dict(snapshot.aggregate_state)
        restored_drift = DriftFenceState.from_dict(snapshot.drift_state)

        self.norm.set_active_profile(restored_profile)
        wiped_staged = self.grad.rollback_to_epoch(restored_weights)
        self.drift.reset_for_rollback(restored_drift)
        self._active_aggregate = restored_agg
        return wiped_staged

    def close(self) -> None:
        """Close backing SQLite WAL connection cleanly."""
        self.ledger.close()

    @property
    def active_epoch(self) -> int:
        """Return currently active epoch from the WAL ledger."""
        return self.ledger.current_active_epoch()

    def _batch_payload_digest(
        self, batch_agg: ShardAggregate, formulation_rev: str, cutoff_ts_ms: int
    ) -> str:
        token = f"{formulation_rev}|{cutoff_ts_ms}|{batch_agg.count}|{batch_agg.multiset_checksum}"
        return hashlib.sha256(token.encode("utf-8")).hexdigest()[:32]

    def commit_batch(
        self,
        samples: Sequence[ChamberSample],
        batch_key: str,
        expected_epoch: Optional[int] = None,
        cutoff_ts_ms: Optional[int] = None,
        formulation_rev: Optional[str] = None,
    ) -> Dict[str, object]:
        """Ingest, normalize, reduce, drift-fence, step gradients, and persist epoch.

        Alarmed (leaking) bays are detected *before* the fit and excluded from the
        formal model's scaling anchors, aggregate totals, and gradient, so that a
        micro-batch contaminated with an alarm chamber feeds the model exactly the
        same signal it would have if only the good chambers had been submitted.
        The quarantine verdict itself is still persisted for release reconciliation.
        """
        live_epoch = self.ledger.current_active_epoch()
        exp_ep = live_epoch if expected_epoch is None else int(expected_epoch)
        form_rev = formulation_rev or self.drift.state.formulation_rev
        cutoff = (
            max((s.cycle_ts_ms for s in samples), default=0)
            if cutoff_ts_ms is None
            else int(cutoff_ts_ms)
        )

        self.drift.verify_formulation(form_rev)
        intake_rep = self.intake.ingest_batch(samples, cutoff_ts_ms=cutoff)
        batch_agg = self.reducer.reduce_records(intake_rep.accepted)
        payload_digest = self._batch_payload_digest(batch_agg, form_rev, cutoff)

        # Stateless leak screen over this micro-batch on its own; then re-screen on
        # the running merged view so a leak that only surfaces across batches is
        # also excluded from the formal model in the epoch it becomes visible.
        # Common case (no alarm) reuses the single canonical reduction; a targeted
        # re-reduction only happens when a bay is actually excluded.
        batch_leaks = self.drift.detect_leaks(batch_agg, form_rev)
        batch_quarantined = frozenset(
            () if batch_leaks is None else batch_leaks.quarantined_chambers
        )
        screened_agg = (
            self.reducer.reduce_records(
                rec for rec in intake_rep.accepted if rec.chamber_bay not in batch_quarantined
            )
            if batch_quarantined
            else batch_agg
        )
        merged_view = self.reducer.merge_aggregates([self._active_aggregate, screened_agg])
        merged_leaks = self.drift.detect_leaks(merged_view, form_rev)
        merged_quarantined = frozenset(
            () if merged_leaks is None else merged_leaks.quarantined_chambers
        )
        cumulative_quarantined = tuple(
            sorted(
                merged_quarantined
                | batch_quarantined
                | set(self.drift.state.quarantined_chambers)
            )
        )
        excluded_bays = frozenset(cumulative_quarantined)
        if excluded_bays == batch_quarantined:
            formal_accepted = (
                tuple(
                    rec for rec in intake_rep.accepted if rec.chamber_bay not in excluded_bays
                )
                if excluded_bays
                else intake_rep.accepted
            )
            formal_agg = screened_agg
        else:
            formal_accepted = tuple(
                rec for rec in intake_rep.accepted if rec.chamber_bay not in excluded_bays
            )
            formal_agg = self.reducer.reduce_records(formal_accepted)

        prior_snapshot = self.ledger.get_epoch_snapshot(live_epoch)
        next_epoch = live_epoch + 1
        batch_profile = self.norm.fit_profile(formal_accepted, epoch_id=next_epoch)
        merged_profile = self.norm.merge_profiles(
            self.norm.active_profile, batch_profile, epoch_id=next_epoch
        )
        merged_agg = self.reducer.merge_aggregates([self._active_aggregate, formal_agg])
        drift_assess = self.drift.assess_aggregate(
            merged_agg, epoch_id=next_epoch, formulation_rev=form_rev
        )
        self.drift.record_quarantine(next_epoch, cumulative_quarantined)

        std_records = self.norm.standardize_records(
            formal_accepted, profile=merged_profile
        )
        self.grad.stage_micro_batch(
            std_records,
            batch_epoch=self.grad.active_epoch,
            batch_key=batch_key,
            chamber_weights=drift_assess.active_weights,
        )
        step_rep = self.grad.apply_staged_step(
            expected_epoch=self.grad.active_epoch, next_epoch=next_epoch
        )

        release_verdict = self._build_release_verdict(
            epoch_id=next_epoch,
            formulation_rev=form_rev,
            batch_key=batch_key,
            accepted_count=len(formal_accepted),
            submitted_count=len(intake_rep.accepted),
            quarantined_chambers=cumulative_quarantined,
        )
        self.drift.record_release_verdict(release_verdict)
        next_snapshot = EpochSnapshot(
            epoch_id=next_epoch,
            formulation_rev=form_rev,
            weights_state=step_rep.updated_weights.to_dict(),
            scale_state=merged_profile.to_dict(),
            aggregate_state=merged_agg.to_dict(),
            drift_state=self.drift.state.to_dict(),
            status="active",
            created_at_ms=int(time.time() * 1000),
        )
        bays = sorted(batch_agg.bay_summaries.keys())
        try:
            outcome = self.ledger.commit_batch_epoch(
                batch_key=batch_key,
                expected_epoch=exp_ep,
                payload_digest=payload_digest,
                sample_count=batch_agg.count,
                chamber_bays=bays,
                batch_aggregate_state=batch_agg.to_dict(),
                next_snapshot=next_snapshot,
            )
        except Exception:
            if prior_snapshot is not None:
                self._restore_from_snapshot(prior_snapshot)
            raise

        if outcome.replayed:
            if prior_snapshot is not None:
                self._restore_from_snapshot(prior_snapshot)
        else:
            self.norm.set_active_profile(merged_profile)
            self._active_aggregate = merged_agg

        return {
            "status": outcome.status,
            "replayed": outcome.replayed,
            "batch_key": outcome.batch_key,
            "epoch_id": outcome.epoch_id,
            "payload_digest": outcome.payload_digest,
            "accepted_count": len(formal_accepted),
            "rejected_count": len(intake_rep.rejected),
            "quarantined_chambers": list(cumulative_quarantined),
            "excluded_from_model": [
                bay for bay in excluded_bays if bay not in cumulative_quarantined
            ],
            "release_verdict": release_verdict,
            "mean_huber_loss": str(step_rep.mean_huber_loss),
            "weights": step_rep.updated_weights.to_dict(),
        }

    def _build_release_verdict(
        self,
        epoch_id: int,
        formulation_rev: str,
        batch_key: str,
        accepted_count: int,
        submitted_count: int,
        quarantined_chambers: Sequence[str],
    ) -> Dict[str, object]:
        """Decide whether this batch may release, and record the reason.

        A batch holding only a handful of good chambers cannot be trusted for
        release, but silently discarding the whole lot stalls delivery. The
        verdict therefore releases the good chambers, holds the quarantined bays
        for rework, and fails closed (``hold_all``) when the surviving good
        sample count is below the configured minimum.
        """
        threshold = self.drift.config.min_release_samples
        good_count = accepted_count
        if good_count <= 0:
            decision = "hold_all"
            reason = "no_good_chambers_after_quarantine"
        elif good_count < threshold:
            decision = "hold_all"
            reason = f"good_sample_count={good_count} below_min_release_samples={threshold}"
        elif quarantined_chambers:
            decision = "release_good_hold_quarantined"
            reason = (
                f"released {good_count}/{submitted_count} good samples; "
                f"quarantined {list(quarantined_chambers)} held for rework"
            )
        else:
            decision = "release_all"
            reason = f"released all {good_count} submitted samples"
        return {
            "epoch_id": epoch_id,
            "formulation_rev": formulation_rev,
            "batch_key": batch_key,
            "decision": decision,
            "reason": reason,
            "released_count": good_count if decision != "hold_all" else 0,
            "submitted_count": submitted_count,
            "good_sample_count": good_count,
            "min_release_samples": threshold,
            "quarantined_chambers": list(quarantined_chambers),
        }

    def retract_chamber_batch(
        self, batch_key: str, chamber_bay: str, reason: str
    ) -> Dict[str, object]:
        """Revoke a previously committed batch and subtract its aggregate delta."""
        commit_rec, rev_entry = self.ledger.revoke_chamber_batch(
            batch_key=batch_key, chamber_bay=chamber_bay, reason=reason
        )
        retracted_agg = ShardAggregate.from_dict(commit_rec.aggregate_state)
        ret_res = self.reducer.apply_retraction(self._active_aggregate, retracted_agg)
        self._active_aggregate = ret_res.updated_aggregate
        return {
            "revocation_id": rev_entry.revocation_id,
            "batch_key": rev_entry.batch_key,
            "chamber_bay": rev_entry.chamber_bay,
            "retracted_count": ret_res.retracted_count,
            "remaining_count": ret_res.remaining_count,
            "multiset_checksum": self._active_aggregate.multiset_checksum,
        }

    def rollback_epoch(self, target_epoch: int) -> Dict[str, object]:
        """Atomically roll back ledger, scaler, gradient accumulator, and drift gate."""
        outcome = self.ledger.rollback_to_epoch(target_epoch)
        wiped_staged = self._restore_from_snapshot(outcome.restored_snapshot)
        return {
            "from_epoch": outcome.from_epoch,
            "to_epoch": outcome.to_epoch,
            "rolled_back_epochs": outcome.rolled_back_epochs,
            "rolled_back_commits": outcome.rolled_back_commits,
            "wiped_staged_samples": wiped_staged,
            "fence_generation": self.grad.fence_generation,
            "active_formulation_rev": self.drift.state.formulation_rev,
            "quarantined_chambers": list(self.drift.state.quarantined_chambers),
            "release_verdict": dict(self.drift.state.release_verdict),
            "restored_weights": self.grad.weights.to_dict(),
        }

    def get_ledger_state(self) -> Dict[str, object]:
        """Return live WAL ledger state, checkpoints, commits, and revocations."""
        active_ep = self.ledger.current_active_epoch()
        commits = self.ledger.list_commits(limit=50)
        revocations = self.ledger.list_revocations()
        return {
            "active_epoch": active_ep,
            "journal_mode": self.ledger.journal_mode(),
            "formulation_rev": self.drift.state.formulation_rev,
            "active_sample_count": self._active_aggregate.count,
            "multiset_checksum": self._active_aggregate.multiset_checksum,
            "quantized_means": self.reducer.quantize_means(self._active_aggregate),
            "weights": self.grad.weights.to_dict(),
            "quarantined_chambers": list(self.drift.state.quarantined_chambers),
            "release_verdict": dict(self.drift.state.release_verdict),
            "commits": [
                {
                    "batch_key": c.batch_key,
                    "epoch_id": c.epoch_id,
                    "sample_count": c.sample_count,
                    "status": c.status,
                    "payload_digest": c.payload_digest,
                }
                for c in commits
            ],
            "revocations": [
                {
                    "revocation_id": r.revocation_id,
                    "batch_key": r.batch_key,
                    "chamber_bay": r.chamber_bay,
                    "reason": r.reason,
                }
                for r in revocations
            ],
        }

    def run_parity_check(
        self, samples: Sequence[ChamberSample], cutoff_ts_ms: int
    ) -> ParityReport:
        """Run six-mode numerical parity verification on supplied samples."""
        return self.probe.verify_six_modes(samples, cutoff_ts_ms=cutoff_ts_ms)
