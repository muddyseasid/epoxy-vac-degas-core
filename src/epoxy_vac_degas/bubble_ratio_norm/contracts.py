"""Data contracts for anchor-shifted feature standardization."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Dict, Tuple


@dataclass(frozen=True)
class NormConfig:
    """Configuration for median-of-three shifted standardization."""

    decimal_precision: int = 34
    quantize_scale: Decimal = Decimal("0.000000000001")
    min_std_epsilon: Decimal = Decimal("0.000000001")


@dataclass(frozen=True)
class FeatureAnchorMoment:
    """Shift-invariant sufficient statistics for one numeric feature."""

    feature_name: str
    count: int
    anchor: Decimal
    sum_shifted: Decimal
    sum_sq_shifted: Decimal
    min_val: Decimal
    max_val: Decimal
    mean: Decimal
    variance: Decimal
    std: Decimal
    zero_variance_guarded: bool

    def to_dict(self) -> Dict[str, str | int | bool]:
        """Serialize moment state cleanly to JSON-compatible primitives."""
        return {
            "feature_name": self.feature_name,
            "count": self.count,
            "anchor": str(self.anchor),
            "sum_shifted": str(self.sum_shifted),
            "sum_sq_shifted": str(self.sum_sq_shifted),
            "min_val": str(self.min_val),
            "max_val": str(self.max_val),
            "mean": str(self.mean),
            "variance": str(self.variance),
            "std": str(self.std),
            "zero_variance_guarded": self.zero_variance_guarded,
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, object]) -> "FeatureAnchorMoment":
        """Reconstruct a FeatureAnchorMoment from serialized dictionary."""
        return cls(
            feature_name=str(raw["feature_name"]),
            count=int(raw["count"]),
            anchor=Decimal(str(raw["anchor"])),
            sum_shifted=Decimal(str(raw["sum_shifted"])),
            sum_sq_shifted=Decimal(str(raw["sum_sq_shifted"])),
            min_val=Decimal(str(raw["min_val"])),
            max_val=Decimal(str(raw["max_val"])),
            mean=Decimal(str(raw["mean"])),
            variance=Decimal(str(raw["variance"])),
            std=Decimal(str(raw["std"])),
            zero_variance_guarded=bool(raw["zero_variance_guarded"]),
        )


@dataclass(frozen=True)
class ChamberScaleProfile:
    """Complete multi-feature scaling profile with epoch ownership."""

    epoch_id: int
    count: int
    valid: bool
    moments: Dict[str, FeatureAnchorMoment]

    def to_dict(self) -> Dict[str, object]:
        """Serialize full scaling profile for checkpoint persistence."""
        return {
            "epoch_id": self.epoch_id,
            "count": self.count,
            "valid": self.valid,
            "moments": {k: v.to_dict() for k, v in sorted(self.moments.items())},
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, object]) -> "ChamberScaleProfile":
        """Restore a ChamberScaleProfile from checkpoint JSON payload."""
        raw_moments = raw.get("moments", {})
        parsed: Dict[str, FeatureAnchorMoment] = {}
        if isinstance(raw_moments, dict):
            for name, payload in raw_moments.items():
                if isinstance(payload, dict):
                    parsed[str(name)] = FeatureAnchorMoment.from_dict(payload)
        return cls(
            epoch_id=int(raw["epoch_id"]),
            count=int(raw["count"]),
            valid=bool(raw["valid"]),
            moments=parsed,
        )


@dataclass(frozen=True)
class StandardizedRecord:
    """Standardized telemetry vector paired with canonical identity metadata."""

    chamber_bay: str
    tray_slot: str
    sensor_id: str
    cycle_ts_ms: int
    shard_id: int
    features_z: Tuple[Decimal, Decimal, Decimal, Decimal]
    void_rate_ppm: Decimal
    record_digest: str
