# Design Document — `epoxy_vac_degas`

## 1. Architectural Overview

`epoxy_vac_degas` processes vacuum potting degassing chamber telemetry through seven physically isolated subpackages orchestrated by `pipeline.py`. All cross-module dependencies form a strict DAG:

1. `chamber_vac_intake` (no internal dependencies)
2. `bubble_ratio_norm` -> `chamber_vac_intake`
3. `potting_shard_sum` -> `chamber_vac_intake`
4. `degas_grad_step` -> `bubble_ratio_norm`
5. `pinhole_drift_fence` -> `potting_shard_sum`
6. `resin_epoch_db` (SQLite WAL persistence, stdlib only)
7. `degas_parity_probe` -> all six operational subpackages

## 2. Numerical Alignment Strategy

### 2.1 Causal Windowing and Mask Isolation
Incoming chamber telemetry is filtered strictly by `cycle_ts_ms <= cutoff_ts_ms` so post-venting readings cannot contaminate earlier vacuum-hold statistics. Dummy calibration trays (`is_dummy_tray=True` or `tray_mask <= 0`), non-finite floats (`NaN`, `+/-Inf`), and sentinel missing markers are discarded before numerical reduction. Remaining rows are canonically ordered by `(chamber_bay, tray_slot, sensor_id, cycle_ts_ms)` and assigned deterministic shards via SHA-256 hashing of `(chamber_bay, tray_slot, sensor_id)`.

### 2.2 Median-of-Three Shifted Standardization
Raw chamber pressure and viscosity readings frequently exhibit large baseline offsets relative to intra-batch variation. Each feature moment is computed in a 34-digit `Decimal` context by selecting a deterministic median-of-three anchor `(min, mid, max)` and accumulating shifted first and second moments via balanced pairwise summation. Merging two partial profiles re-projects both sets of shifted moments onto a unified median-of-three anchor using exact shift-recentering algebra, preserving variance under arbitrarily large offsets while guaranteeing invariance across single-item, micro-batch, and full-batch splits. Zero-variance and empty-chamber inputs yield guarded zero z-scores without division errors.

### 2.3 Balanced Pairwise Binary-Tree Reduction and Retraction
`potting_shard_sum` converts each record into a `Decimal(prec=34)` leaf node and merges nodes in a balanced pairwise binary tree. A commutative 256-bit modular checksum (`mod 2^256`) accompanies the sums so multiset identity is invariant to arrival order and tree shape, while remaining exactly invertible when late chamber telemetry is retracted.

### 2.4 Huber Micro-Batch Stepping and Seal-Leak Fencing
`degas_grad_step` accumulates Huber-loss gradients across micro-batches in `Decimal(prec=34)` before dividing by total effective chamber weight, applying L2 norm clipping and vacuum-stage learning-rate decay. `pinhole_drift_fence` scores chamber bays via peer median/MAD deviation and peer-relative pressure-leak thresholds (a bay's pressure mean above the peer median by more than `max_pressure_leak_pa`), computes normalized chamber weights via max-shifted exponentials clamped against underflow, and quarantines leaking bays with weight `0.0`. Judging leaks relative to the peer median keeps a uniform pressure-baseline lift from quarantining every healthy chamber.

### 2.5 Pre-Fit Alarm Isolation
`pipeline.commit_batch` screens a micro-batch with the stateless `detect_leaks` before any statistical fit. Leaking bays are removed from the formal model's scaling anchors, aggregate totals, and Huber gradient; the quarantine verdict is persisted through `record_quarantine`, but the barycentric statistics see only good chambers. A batch containing an alarm chamber therefore yields exactly the model that the good chambers alone would produce. The commit returns a `release_verdict` (`release_all`, `release_good_hold_quarantined`, or `hold_all`) with its reason so sparse good samples fail closed instead of silently stalling delivery.

## 3. Transactional Persistence and Coordinated Rollback

`resin_epoch_db` uses SQLite in WAL mode (`PRAGMA journal_mode=WAL`) with explicit `BEGIN IMMEDIATE` write transactions across `resin_epochs`, `chamber_commits`, and `revoked_chambers`:

- **Optimistic Epoch Concurrency**: Commits verify `expected_epoch == live_epoch` inside `BEGIN IMMEDIATE`; mismatches raise `EpochConflictError` and roll back.
- **Idempotency & Conflict Detection**: Re-submitting an identical `(batch_key, payload_digest)` returns `status="replayed"` without advancing epochs; reusing a `batch_key` with a different digest raises `BatchPayloadConflictError`.
- **Cross-Module Rollback Fencing**: Rolling back to `target_epoch` marks subsequent epochs and commits as `rolled_back`, restores the checkpointed scaling profile in `bubble_ratio_norm`, wipes staged micro-batch gradient buffers and increments the fence generation in `degas_grad_step`, and resets quarantined chambers and formulation baselines in `pinhole_drift_fence`.

## 4. Phase-2 Extension Hooks

- **Feature Interaction Basis**: `degas_grad_step` contracts expose fixed 4-feature affine weights; Phase-2 can extend `StandardizedRecord` with configurable quadratic/interaction feature maps.
- **External Shard Transport**: `ShardAggregate.to_dict()` / `from_dict()` provide a self-contained JSON wire format for out-of-process distributed shard reducers.
- **Ledger Compaction**: `resin_epoch_db` retains full epoch history in v1.0; Phase-2 can add periodic archival of `rolled_back` rows into cold SQLite partitions.
