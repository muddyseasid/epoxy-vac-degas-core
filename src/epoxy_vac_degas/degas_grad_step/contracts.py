"""Data contracts for Huber-loss micro-batch gradient stepping."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Dict, Tuple


class StaleEpochGradientError(RuntimeError):
    """Raised when a micro-batch gradient targets a superseded or rolled-back epoch."""


@dataclass(frozen=True)
class GradStepConfig:
    """Hyperparameters for Huber-loss accumulation, clipping, and decay."""

    decimal_precision: int = 34
    quantize_scale: Decimal = Decimal("0.000000000001")
    huber_delta: Decimal = Decimal("1.5")
    base_learning_rate: Decimal = Decimal("0.05")
    vacuum_stage_decay: Decimal = Decimal("0.15")
    max_grad_norm: Decimal = Decimal("2.0")
    target_scale_ppm: Decimal = Decimal("100.0")


@dataclass(frozen=True)
class VoidRateWeights:
    """Affine model parameters predicting scaled residual micro-bubble void rate."""

    epoch_id: int
    vacuum_stage: int
    feature_weights: Tuple[Decimal, Decimal, Decimal, Decimal]
    bias: Decimal

    def to_dict(self) -> Dict[str, object]:
        """Serialize model parameters to JSON-compatible dictionary."""
        return {
            "epoch_id": self.epoch_id,
            "vacuum_stage": self.vacuum_stage,
            "feature_weights": [str(w) for w in self.feature_weights],
            "bias": str(self.bias),
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, object]) -> "VoidRateWeights":
        """Reconstruct VoidRateWeights from serialized dictionary."""
        fw_raw = raw.get("feature_weights", ["0", "0", "0", "0"])
        if not isinstance(fw_raw, list) or len(fw_raw) != 4:
            raise ValueError("feature_weights must contain exactly 4 elements")
        return cls(
            epoch_id=int(raw["epoch_id"]),
            vacuum_stage=int(raw.get("vacuum_stage", 0)),
            feature_weights=(
                Decimal(str(fw_raw[0])),
                Decimal(str(fw_raw[1])),
                Decimal(str(fw_raw[2])),
                Decimal(str(fw_raw[3])),
            ),
            bias=Decimal(str(raw["bias"])),
        )


@dataclass(frozen=True)
class GradStepReport:
    """Deterministic audit report produced after an optimizer step."""

    from_epoch: int
    to_epoch: int
    sample_count: int
    mean_huber_loss: Decimal
    raw_grad_norm: Decimal
    clipped_grad_norm: Decimal
    was_clipped: bool
    effective_lr: Decimal
    mean_gradient: Tuple[Decimal, Decimal, Decimal, Decimal, Decimal]
    updated_weights: VoidRateWeights
