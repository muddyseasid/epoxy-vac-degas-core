"""Data contracts for seal-leak drift fencing and chamber weighting."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Dict, Tuple


class FormulationMismatchError(ValueError):
    """Raised when telemetry mixes an incompatible epoxy formulation revision."""


@dataclass(frozen=True)
class DriftFenceConfig:
    """Thresholds for pinhole void-rate drift detection and chamber quarantine."""

    decimal_precision: int = 34
    quantize_scale: Decimal = Decimal("0.000000000001")
    leak_z_threshold: Decimal = Decimal("3.0")
    min_robust_scale: Decimal = Decimal("5.0")
    max_pressure_leak_pa: Decimal = Decimal("850.0")
    default_formulation_rev: str = "epx-v1"
    softmax_temperature: Decimal = Decimal("1.0")
    min_release_samples: int = 8


@dataclass(frozen=True)
class DriftFenceState:
    """Checkpointable drift-gate state tied to an epoch and formulation."""

    epoch_id: int
    formulation_rev: str
    quarantined_chambers: Tuple[str, ...]
    baseline_void_ppm: Decimal
    chamber_weights: Dict[str, Decimal]
    release_verdict: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        """Serialize drift-gate state for SQLite persistence."""
        return {
            "epoch_id": self.epoch_id,
            "formulation_rev": self.formulation_rev,
            "quarantined_chambers": list(self.quarantined_chambers),
            "baseline_void_ppm": str(self.baseline_void_ppm),
            "chamber_weights": {
                k: str(v) for k, v in sorted(self.chamber_weights.items())
            },
            "release_verdict": dict(self.release_verdict),
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, object]) -> "DriftFenceState":
        """Restore DriftFenceState from persisted JSON snapshot."""
        q_raw = raw.get("quarantined_chambers", [])
        quarantined = tuple(str(b) for b in q_raw) if isinstance(q_raw, list) else ()
        w_raw = raw.get("chamber_weights", {})
        weights = {
            str(k): Decimal(str(v))
            for k, v in (w_raw.items() if isinstance(w_raw, dict) else [])
        }
        v_raw = raw.get("release_verdict", {})
        verdict = {str(k): v for k, v in v_raw.items()} if isinstance(v_raw, dict) else {}
        return cls(
            epoch_id=int(raw.get("epoch_id", 0)),
            formulation_rev=str(raw.get("formulation_rev", "epx-v1")),
            quarantined_chambers=quarantined,
            baseline_void_ppm=Decimal(str(raw.get("baseline_void_ppm", "0"))),
            chamber_weights=weights,
            release_verdict=verdict,
        )


@dataclass(frozen=True)
class ChamberDriftAssessment:
    """Evaluation output detailing active weights, drift scores, and quarantines."""

    epoch_id: int
    formulation_rev: str
    active_weights: Dict[str, Decimal]
    quarantined_chambers: Tuple[str, ...]
    bay_drift_scores: Dict[str, Decimal]
    seal_leak_detected: bool
