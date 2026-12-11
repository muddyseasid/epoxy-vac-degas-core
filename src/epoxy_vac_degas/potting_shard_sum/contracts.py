"""Data contracts for canonical balanced pairwise shard aggregation."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Dict


@dataclass(frozen=True)
class ReducerConfig:
    """Configuration for high-precision balanced binary-tree aggregation."""

    decimal_precision: int = 34
    quantize_scale: Decimal = Decimal("0.000000000001")


@dataclass(frozen=True)
class BaySummary:
    """Exact per-chamber-bay cumulative totals for drift inspection and retraction."""

    chamber_bay: str
    count: int
    pressure_sum: Decimal
    void_rate_sum: Decimal

    def to_dict(self) -> Dict[str, str | int]:
        """Serialize bay summary to JSON-safe fields."""
        return {
            "chamber_bay": self.chamber_bay,
            "count": self.count,
            "pressure_sum": str(self.pressure_sum),
            "void_rate_sum": str(self.void_rate_sum),
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, object]) -> "BaySummary":
        """Restore a BaySummary from serialized payload."""
        return cls(
            chamber_bay=str(raw["chamber_bay"]),
            count=int(raw["count"]),
            pressure_sum=Decimal(str(raw["pressure_sum"])),
            void_rate_sum=Decimal(str(raw["void_rate_sum"])),
        )


@dataclass(frozen=True)
class ShardAggregate:
    """Immutable balanced-tree reduction node invariant to batching and order."""

    count: int
    feature_sums: Dict[str, Decimal]
    void_rate_sum: Decimal
    bay_summaries: Dict[str, BaySummary]
    multiset_checksum: str
    tree_depth: int

    def to_dict(self) -> Dict[str, object]:
        """Serialize aggregate for SQLite checkpoint storage."""
        return {
            "count": self.count,
            "feature_sums": {k: str(v) for k, v in sorted(self.feature_sums.items())},
            "void_rate_sum": str(self.void_rate_sum),
            "bay_summaries": {
                k: v.to_dict() for k, v in sorted(self.bay_summaries.items())
            },
            "multiset_checksum": self.multiset_checksum,
            "tree_depth": self.tree_depth,
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, object]) -> "ShardAggregate":
        """Restore ShardAggregate from checkpoint dictionary."""
        f_sums = raw.get("feature_sums", {})
        parsed_sums = {
            str(k): Decimal(str(v))
            for k, v in (f_sums.items() if isinstance(f_sums, dict) else [])
        }
        b_sums = raw.get("bay_summaries", {})
        parsed_bays = {
            str(k): BaySummary.from_dict(v)
            for k, v in (b_sums.items() if isinstance(b_sums, dict) else [])
            if isinstance(v, dict)
        }
        return cls(
            count=int(raw["count"]),
            feature_sums=parsed_sums,
            void_rate_sum=Decimal(str(raw["void_rate_sum"])),
            bay_summaries=parsed_bays,
            multiset_checksum=str(raw["multiset_checksum"]),
            tree_depth=int(raw.get("tree_depth", 0)),
        )


@dataclass(frozen=True)
class RetractionResult:
    """Result of applying a late-chamber retraction delta."""

    updated_aggregate: ShardAggregate
    retracted_count: int
    remaining_count: int
    delta_void_sum: Decimal
