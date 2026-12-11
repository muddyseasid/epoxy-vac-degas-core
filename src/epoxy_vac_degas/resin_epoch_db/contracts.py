"""Data contracts for SQLite WAL epoch checkpoint and commit ledger."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


class EpochConflictError(RuntimeError):
    """Raised when optimistic epoch check fails inside BEGIN IMMEDIATE."""


class BatchPayloadConflictError(ValueError):
    """Raised when an existing batch_key is re-submitted with a different digest."""


@dataclass(frozen=True)
class LedgerConfig:
    """SQLite WAL storage and concurrency configuration."""

    db_path: str = ":memory:"
    busy_timeout_ms: int = 5000


@dataclass(frozen=True)
class EpochSnapshot:
    """Persisted checkpoint capturing multi-module state for a resin epoch."""

    epoch_id: int
    formulation_rev: str
    weights_state: Dict[str, object]
    scale_state: Dict[str, object]
    aggregate_state: Dict[str, object]
    drift_state: Dict[str, object]
    status: str
    created_at_ms: int


@dataclass(frozen=True)
class CommitRecord:
    """Persisted chamber micro-batch commit entry."""

    batch_key: str
    epoch_id: int
    payload_digest: str
    sample_count: int
    chamber_bays: Tuple[str, ...]
    aggregate_state: Dict[str, object]
    status: str
    created_at_ms: int


@dataclass(frozen=True)
class RevocationEntry:
    """Audit record for a late-revoked chamber batch."""

    revocation_id: int
    batch_key: str
    chamber_bay: str
    epoch_id: int
    reason: str
    revoked_at_ms: int


@dataclass(frozen=True)
class CommitOutcome:
    """Outcome of an idempotent optimistic-concurrency commit operation."""

    status: str
    batch_key: str
    epoch_id: int
    replayed: bool
    payload_digest: str


@dataclass(frozen=True)
class RollbackOutcome:
    """Result of rolling the WAL ledger back to an earlier epoch checkpoint."""

    from_epoch: int
    to_epoch: int
    rolled_back_epochs: int
    rolled_back_commits: int
    restored_snapshot: EpochSnapshot
