"""Data contracts for vacuum potting chamber telemetry intake."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Tuple

FEATURE_NAMES: Tuple[str, ...] = (
    "pressure_pa",
    "viscosity_mpas",
    "hardener_ratio",
    "mold_temp_c",
)

ALL_NUMERIC_FIELDS: Tuple[str, ...] = FEATURE_NAMES + ("void_rate_ppm",)


@dataclass(frozen=True)
class IntakeConfig:
    """Configuration controlling causal cutoffs, mask checks, and sharding."""

    num_shards: int = 4
    min_cycle_ts_ms: int = 0
    sentinel_missing_value: float = -999999.0
    require_positive_mask: bool = True
    decimal_precision: int = 34


@dataclass(frozen=True)
class ChamberSample:
    """Raw sensor reading emitted by a vacuum potting degassing bay."""

    chamber_bay: str
    tray_slot: str
    sensor_id: str
    cycle_ts_ms: int
    pressure_pa: float
    viscosity_mpas: float
    hardener_ratio: float
    mold_temp_c: float
    void_rate_ppm: float
    is_dummy_tray: bool = False
    tray_mask: int = 1
    formulation_rev: str = "epx-v1"

    def canonical_identity(self) -> Tuple[str, str, str]:
        """Return canonical spatial identity for deterministic sharding."""
        return (self.chamber_bay, self.tray_slot, self.sensor_id)

    def sort_key(self) -> Tuple[str, str, str, int]:
        """Return total ordering key invariant to arrival order."""
        return (self.chamber_bay, self.tray_slot, self.sensor_id, self.cycle_ts_ms)


@dataclass(frozen=True)
class ChamberRecord:
    """Validated, canonically keyed telemetry record in high-precision Decimal."""

    chamber_bay: str
    tray_slot: str
    sensor_id: str
    cycle_ts_ms: int
    shard_id: int
    formulation_rev: str
    pressure_pa: Decimal
    viscosity_mpas: Decimal
    hardener_ratio: Decimal
    mold_temp_c: Decimal
    void_rate_ppm: Decimal
    record_digest: str

    def sort_key(self) -> Tuple[str, str, str, int]:
        """Return canonical deterministic ordering tuple."""
        return (self.chamber_bay, self.tray_slot, self.sensor_id, self.cycle_ts_ms)

    def feature_map(self) -> dict[str, Decimal]:
        """Return mapping of standard numeric features to Decimal values."""
        return {
            "pressure_pa": self.pressure_pa,
            "viscosity_mpas": self.viscosity_mpas,
            "hardener_ratio": self.hardener_ratio,
            "mold_temp_c": self.mold_temp_c,
        }


@dataclass(frozen=True)
class RejectedSample:
    """Audit record explaining why an incoming sample was filtered out."""

    chamber_bay: str
    tray_slot: str
    sensor_id: str
    cycle_ts_ms: int
    reason: str


@dataclass(frozen=True)
class IntakeReport:
    """Deterministic output of vacuum telemetry validation and sharding."""

    accepted: Tuple[ChamberRecord, ...]
    rejected: Tuple[RejectedSample, ...]
    cutoff_ts_ms: int
    shard_counts: dict[int, int] = field(default_factory=dict)
    dropped_dummy_count: int = 0
    dropped_future_count: int = 0
    dropped_non_finite_count: int = 0
    dropped_duplicate_count: int = 0
