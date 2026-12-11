"""Data contracts for six-mode parity verification, fault replay, and benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class ModeSnapshot:
    """Quantized numerical output captured for one execution topology."""

    mode: str
    accepted_count: int
    multiset_checksum: str
    feature_means: Dict[str, str]
    feature_variances: Dict[str, str]
    mean_gradient: List[str]
    updated_weights: List[str]
    updated_bias: str

    def to_dict(self) -> Dict[str, object]:
        """Serialize execution mode snapshot to JSON-ready dict."""
        return {
            "mode": self.mode,
            "accepted_count": self.accepted_count,
            "multiset_checksum": self.multiset_checksum,
            "feature_means": dict(self.feature_means),
            "feature_variances": dict(self.feature_variances),
            "mean_gradient": list(self.mean_gradient),
            "updated_weights": list(self.updated_weights),
            "updated_bias": self.updated_bias,
        }


@dataclass(frozen=True)
class ParityReport:
    """Result of comparing all six batching and sharding execution modes."""

    parity_ok: bool
    baseline_mode: str
    modes_checked: List[str]
    max_abs_diff: str
    mismatches: List[str]
    snapshots: Dict[str, ModeSnapshot]

    def to_dict(self) -> Dict[str, object]:
        """Serialize six-mode parity report for CLI and HTTP inspection."""
        return {
            "parity_ok": self.parity_ok,
            "baseline_mode": self.baseline_mode,
            "modes_checked": list(self.modes_checked),
            "max_abs_diff": self.max_abs_diff,
            "mismatches": list(self.mismatches),
            "snapshots": {k: v.to_dict() for k, v in sorted(self.snapshots.items())},
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """Comprehensive verification report across parity, fencing, and rollback."""

    all_passed: bool
    checks: Dict[str, bool]
    details: Dict[str, object]

    def to_dict(self) -> Dict[str, object]:
        """Serialize fault-replay verification output."""
        return {
            "all_passed": self.all_passed,
            "checks": dict(self.checks),
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class BenchMetrics:
    """Throughput, latency, and bounded memory metrics from tracemalloc benchmark."""

    num_items: int
    num_batches: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_latency_ms: float
    peak_memory_kib: float
    bytes_per_item: float
    multiset_checksum: str

    def to_dict(self) -> Dict[str, object]:
        """Serialize benchmark performance metrics."""
        return {
            "num_items": self.num_items,
            "num_batches": self.num_batches,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p95_batch_latency_ms": round(self.p95_batch_latency_ms, 3),
            "peak_memory_kib": round(self.peak_memory_kib, 2),
            "bytes_per_item": round(self.bytes_per_item, 2),
            "multiset_checksum": self.multiset_checksum,
        }
