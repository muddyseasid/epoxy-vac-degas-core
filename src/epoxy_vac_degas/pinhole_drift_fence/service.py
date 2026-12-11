"""Service for seal-leak quarantine, overflow-safe weighting, and version fencing."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Dict, Mapping, Sequence

from epoxy_vac_degas.pinhole_drift_fence.contracts import (
    ChamberDriftAssessment,
    DriftFenceConfig,
    DriftFenceState,
    FormulationMismatchError,
)
from epoxy_vac_degas.potting_shard_sum.contracts import ShardAggregate

_EXP_UNDERFLOW_FLOOR = -700.0


def _median_decimal(values: Sequence[Decimal], precision: int) -> Decimal:
    """Compute exact median of a non-empty sequence of Decimals."""
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return ordered[mid]
    with localcontext() as ctx:
        ctx.prec = precision
        return (ordered[mid - 1] + ordered[mid]) / Decimal("2")


def compute_safe_chamber_weights(
    scores: Mapping[str, Decimal | float],
    temperature: Decimal = Decimal("1.0"),
    precision: int = 34,
    quantize_scale: Decimal = Decimal("0.000000000001"),
) -> Dict[str, Decimal]:
    """Compute max-shifted normalized exponential weights safe for extreme scores."""
    if not scores:
        return {}
    if temperature <= Decimal("0"):
        raise ValueError("softmax temperature must be strictly positive")

    ordered_keys = sorted(scores.keys())
    with localcontext() as ctx:
        ctx.prec = precision
        scaled: Dict[str, Decimal] = {}
        for key in ordered_keys:
            raw_val = scores[key]
            dec_val = raw_val if isinstance(raw_val, Decimal) else Decimal(repr(float(raw_val)))
            scaled[key] = dec_val / temperature

        max_score = max(scaled.values())
        unnorm: Dict[str, Decimal] = {}
        total = Decimal("0")
        for key in ordered_keys:
            shifted = float(scaled[key] - max_score)
            if shifted < _EXP_UNDERFLOW_FLOOR:
                weight_raw = Decimal("0")
            else:
                weight_raw = Decimal(repr(math.exp(shifted)))
            unnorm[key] = weight_raw
            total += weight_raw

        if total <= Decimal("0"):
            uniform = (Decimal("1") / Decimal(len(ordered_keys))).quantize(quantize_scale)
            return {key: uniform for key in ordered_keys}

        normalized: Dict[str, Decimal] = {}
        for key in ordered_keys:
            normalized[key] = (unnorm[key] / total).quantize(quantize_scale)
        return normalized


class PinholeDriftFenceService:
    """Detects leaking vacuum chambers, quarantines outliers, and fences versions."""

    def __init__(self, config: DriftFenceConfig | None = None) -> None:
        self._config = config or DriftFenceConfig()
        self._state = DriftFenceState(
            epoch_id=0,
            formulation_rev=self._config.default_formulation_rev,
            quarantined_chambers=(),
            baseline_void_ppm=Decimal("0"),
            chamber_weights={},
        )

    @property
    def config(self) -> DriftFenceConfig:
        """Return immutable drift-gate configuration."""
        return self._config

    @property
    def state(self) -> DriftFenceState:
        """Return current checkpointable drift-gate state."""
        return self._state

    def verify_formulation(self, formulation_rev: str) -> None:
        """Enforce single epoxy formulation revision within an active epoch lineage."""
        clean = formulation_rev.strip()
        if not clean:
            raise FormulationMismatchError("formulation_rev must not be empty")
        if self._state.epoch_id == 0 and not self._state.chamber_weights:
            self._state = DriftFenceState(
                epoch_id=self._state.epoch_id,
                formulation_rev=clean,
                quarantined_chambers=self._state.quarantined_chambers,
                baseline_void_ppm=self._state.baseline_void_ppm,
                chamber_weights=self._state.chamber_weights,
            )
            return
        if clean != self._state.formulation_rev:
            raise FormulationMismatchError(
                f"Formulation revision mismatch: expected '{self._state.formulation_rev}', "
                f"received '{clean}'"
            )

    def assess_aggregate(
        self,
        aggregate: ShardAggregate,
        epoch_id: int,
        formulation_rev: str,
        explicit_scores: Mapping[str, Decimal | float] | None = None,
    ) -> ChamberDriftAssessment:
        """Score chambers for pinhole seal leaks, quarantine outliers, and assign weights."""
        self.verify_formulation(formulation_rev)
        bays = sorted(aggregate.bay_summaries.keys())
        if not bays:
            self._state = DriftFenceState(
                epoch_id=epoch_id,
                formulation_rev=self._state.formulation_rev,
                quarantined_chambers=(),
                baseline_void_ppm=self._state.baseline_void_ppm,
                chamber_weights={},
            )
            return ChamberDriftAssessment(
                epoch_id=epoch_id,
                formulation_rev=self._state.formulation_rev,
                active_weights={},
                quarantined_chambers=(),
                bay_drift_scores={},
                seal_leak_detected=False,
            )

        prec = self._config.decimal_precision
        q = self._config.quantize_scale
        with localcontext() as ctx:
            ctx.prec = prec
            bay_void_means: Dict[str, Decimal] = {}
            bay_pressure_means: Dict[str, Decimal] = {}
            for bay in bays:
                summary = aggregate.bay_summaries[bay]
                n_dec = Decimal(summary.count)
                bay_void_means[bay] = summary.void_rate_sum / n_dec
                bay_pressure_means[bay] = summary.pressure_sum / n_dec

            peer_median = _median_decimal(list(bay_void_means.values()), prec)
            abs_devs = [abs(v - peer_median) for v in bay_void_means.values()]
            mad = _median_decimal(abs_devs, prec)
            robust_scale = max(mad * Decimal("1.4826"), self._config.min_robust_scale)

            drift_scores: Dict[str, Decimal] = {}
            quarantined: list[str] = []
            healthy_scores: Dict[str, Decimal] = {}

            for bay in bays:
                z_dev = abs(bay_void_means[bay] - peer_median) / robust_scale
                drift_scores[bay] = z_dev.quantize(q)
                pressure_jump = bay_pressure_means[bay] > self._config.max_pressure_leak_pa
                void_spike = z_dev > self._config.leak_z_threshold
                if pressure_jump or void_spike:
                    quarantined.append(bay)
                else:
                    if explicit_scores is not None and bay in explicit_scores:
                        val = explicit_scores[bay]
                        healthy_scores[bay] = (
                            val if isinstance(val, Decimal) else Decimal(repr(float(val)))
                        )
                    else:
                        healthy_scores[bay] = -z_dev

            active_weights = compute_safe_chamber_weights(
                healthy_scores,
                temperature=self._config.softmax_temperature,
                precision=prec,
                quantize_scale=q,
            )
            full_weights: Dict[str, Decimal] = {}
            zero_q = Decimal("0").quantize(q)
            for bay in bays:
                full_weights[bay] = active_weights.get(bay, zero_q)

            quarantined_tuple = tuple(sorted(quarantined))
            self._state = DriftFenceState(
                epoch_id=epoch_id,
                formulation_rev=self._state.formulation_rev,
                quarantined_chambers=quarantined_tuple,
                baseline_void_ppm=peer_median.quantize(q),
                chamber_weights=full_weights,
            )
            return ChamberDriftAssessment(
                epoch_id=epoch_id,
                formulation_rev=self._state.formulation_rev,
                active_weights=full_weights,
                quarantined_chambers=quarantined_tuple,
                bay_drift_scores=drift_scores,
                seal_leak_detected=len(quarantined_tuple) > 0,
            )

    def reset_for_rollback(self, snapshot: DriftFenceState) -> None:
        """Atomically restore drift-gate baseline and clear post-rollback quarantines."""
        self._state = snapshot
