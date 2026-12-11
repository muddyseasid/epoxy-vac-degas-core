"""Huber-loss micro-batch gradient accumulator with epoch fencing and rollback."""

from __future__ import annotations

from decimal import Decimal, localcontext
from typing import Dict, Iterable, Sequence, Tuple

from epoxy_vac_degas.bubble_ratio_norm.contracts import StandardizedRecord
from epoxy_vac_degas.degas_grad_step.contracts import (
    GradStepConfig,
    GradStepReport,
    StaleEpochGradientError,
    VoidRateWeights,
)

GradVec5 = Tuple[Decimal, Decimal, Decimal, Decimal, Decimal]


def _zero_vec() -> GradVec5:
    z = Decimal("0")
    return (z, z, z, z, z)


def _add_vec(a: GradVec5, b: GradVec5, precision: int) -> GradVec5:
    with localcontext() as ctx:
        ctx.prec = precision
        return (a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3], a[4] + b[4])


def _pairwise_vec_sum(vectors: Sequence[GradVec5], precision: int) -> GradVec5:
    if not vectors:
        return _zero_vec()
    layer = list(vectors)
    while len(layer) > 1:
        layer = [
            _add_vec(layer[i], layer[i + 1], precision) if i + 1 < len(layer) else layer[i]
            for i in range(0, len(layer), 2)
        ]
    return layer[0]


def _pairwise_scalar_sum(values: Sequence[Decimal], precision: int) -> Decimal:
    if not values:
        return Decimal("0")
    with localcontext() as ctx:
        ctx.prec = precision
        layer = list(values)
        while len(layer) > 1:
            layer = [
                layer[i] + layer[i + 1] if i + 1 < len(layer) else layer[i]
                for i in range(0, len(layer), 2)
            ]
        return layer[0]


def compute_huber_sample_grad(
    record: StandardizedRecord,
    weights: VoidRateWeights,
    config: GradStepConfig,
    chamber_weight: Decimal = Decimal("1"),
) -> Tuple[Decimal, GradVec5]:
    """Compute Huber loss and 5-element gradient for one standardized record."""
    with localcontext() as ctx:
        ctx.prec = config.decimal_precision
        fz, fw = record.features_z, weights.feature_weights
        pred = fw[0] * fz[0] + fw[1] * fz[1] + fw[2] * fz[2] + fw[3] * fz[3] + weights.bias
        residual = pred - (record.void_rate_ppm / config.target_scale_ppm)
        abs_res, delta = abs(residual), config.huber_delta
        if abs_res <= delta:
            loss, d_loss = Decimal("0.5") * residual * residual, residual
        else:
            loss = delta * (abs_res - Decimal("0.5") * delta)
            d_loss = delta if residual > Decimal("0") else -delta
        sd = d_loss * chamber_weight
        return (loss * chamber_weight, (sd * fz[0], sd * fz[1], sd * fz[2], sd * fz[3], sd))


class DegasGradStepService:
    """Accumulates micro-batch Huber gradients with strict epoch fencing."""

    def __init__(
        self, config: GradStepConfig | None = None, initial_weights: VoidRateWeights | None = None
    ) -> None:
        self._config = config or GradStepConfig()
        z = Decimal("0")
        self._weights = initial_weights or VoidRateWeights(0, 0, (z, z, z, z), z)
        self._staged_grad: GradVec5 = _zero_vec()
        self._staged_loss: Decimal = z
        self._staged_weight_sum: Decimal = z
        self._staged_count: int = 0
        self._staged_batches: list[str] = []
        self._fence_generation: int = 0

    @property
    def config(self) -> GradStepConfig:
        return self._config

    @property
    def weights(self) -> VoidRateWeights:
        return self._weights

    @property
    def active_epoch(self) -> int:
        return self._weights.epoch_id

    @property
    def staged_count(self) -> int:
        return self._staged_count

    @property
    def fence_generation(self) -> int:
        return self._fence_generation

    def stage_micro_batch(
        self,
        records: Iterable[StandardizedRecord],
        batch_epoch: int,
        batch_key: str = "micro",
        chamber_weights: Dict[str, Decimal] | None = None,
    ) -> int:
        """Accumulate a micro-batch gradient into the staged buffer with epoch check."""
        if batch_epoch != self._weights.epoch_id:
            raise StaleEpochGradientError(
                f"Stale gradient batch '{batch_key}': batch_epoch={batch_epoch} != active={self._weights.epoch_id}"
            )
        ordered = sorted(records, key=lambda r: (r.chamber_bay, r.tray_slot, r.sensor_id, r.cycle_ts_ms))
        losses: list[Decimal] = []
        grads: list[GradVec5] = []
        w_parts: list[Decimal] = []
        for rec in ordered:
            cw = chamber_weights.get(rec.chamber_bay, Decimal("1")) if chamber_weights is not None else Decimal("1")
            if cw <= Decimal("0"):
                continue
            loss_val, grad_vec = compute_huber_sample_grad(rec, self._weights, self._config, cw)
            losses.append(loss_val)
            grads.append(grad_vec)
            w_parts.append(cw)
        if not grads:
            return 0
        prec = self._config.decimal_precision
        with localcontext() as ctx:
            ctx.prec = prec
            self._staged_grad = _add_vec(self._staged_grad, _pairwise_vec_sum(grads, prec), prec)
            self._staged_loss += _pairwise_scalar_sum(losses, prec)
            self._staged_weight_sum += _pairwise_scalar_sum(w_parts, prec)
            self._staged_count += len(grads)
            self._staged_batches.append(batch_key)
        return len(grads)

    def apply_staged_step(self, expected_epoch: int, next_epoch: int | None = None) -> GradStepReport:
        """Clip accumulated gradient by L2 norm, apply stage-decayed step, clear buffer."""
        if expected_epoch != self._weights.epoch_id:
            raise StaleEpochGradientError(
                f"Step epoch mismatch: expected={expected_epoch}, active={self._weights.epoch_id}"
            )
        target_epoch = self._weights.epoch_id + 1 if next_epoch is None else next_epoch
        q = self._config.quantize_scale
        zero = Decimal("0").quantize(q)
        if self._staged_count == 0 or self._staged_weight_sum <= Decimal("0"):
            unchanged = VoidRateWeights(
                target_epoch, self._weights.vacuum_stage, self._weights.feature_weights, self._weights.bias
            )
            self._weights = unchanged
            return GradStepReport(
                expected_epoch, target_epoch, 0, zero, zero, zero, False,
                self._effective_lr(self._weights.vacuum_stage), (zero, zero, zero, zero, zero), unchanged,
            )
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            denom = self._staged_weight_sum
            mean_grad = tuple(g / denom for g in self._staged_grad)
            mean_loss = self._staged_loss / denom
            sq_norm = sum((g * g for g in mean_grad), Decimal("0"))
            raw_norm = sq_norm.sqrt() if sq_norm > Decimal("0") else Decimal("0")
            was_clipped = raw_norm > self._config.max_grad_norm
            if was_clipped and raw_norm > Decimal("0"):
                scale = self._config.max_grad_norm / raw_norm
                clipped_grad = tuple(g * scale for g in mean_grad)
                clipped_norm = self._config.max_grad_norm
            else:
                clipped_grad, clipped_norm = mean_grad, raw_norm
            eff_lr = self._effective_lr(self._weights.vacuum_stage)
            old_fw = self._weights.feature_weights
            new_fw = tuple((old_fw[i] - eff_lr * clipped_grad[i]).quantize(q) for i in range(4))
            new_bias = (self._weights.bias - eff_lr * clipped_grad[4]).quantize(q)
            updated = VoidRateWeights(target_epoch, self._weights.vacuum_stage + 1, new_fw, new_bias)
            count_done = self._staged_count
            self._weights = updated
            self._clear_staged_buffer()
            return GradStepReport(
                expected_epoch, target_epoch, count_done, mean_loss.quantize(q),
                raw_norm.quantize(q), clipped_norm.quantize(q), was_clipped, eff_lr.quantize(q),
                tuple(clipped_grad[i].quantize(q) for i in range(5)), updated,
            )

    def rollback_to_epoch(self, restored_weights: VoidRateWeights) -> int:
        """Atomically wipe all staged micro-batch buffers and restore checkpoint weights."""
        wiped = self._staged_count
        self._clear_staged_buffer()
        self._weights = restored_weights
        self._fence_generation += 1
        return wiped

    def _effective_lr(self, vacuum_stage: int) -> Decimal:
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            return self._config.base_learning_rate / (
                Decimal("1") + self._config.vacuum_stage_decay * Decimal(vacuum_stage)
            )

    def _clear_staged_buffer(self) -> None:
        self._staged_grad = _zero_vec()
        self._staged_loss = Decimal("0")
        self._staged_weight_sum = Decimal("0")
        self._staged_count = 0
        self._staged_batches.clear()
