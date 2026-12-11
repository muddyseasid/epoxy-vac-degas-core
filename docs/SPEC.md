# Technical Specification — `epoxy_vac_degas`

## 1. Scope and Invariants

This specification defines the functional, numerical, persistence, and interface requirements for the `epoxy_vac_degas` vacuum potting degassing engine.

### 1.1 Numerical Invariants
1. **Six-Mode Parity**: Executing the same telemetry set in `single`, `micro`, `full`, `shuffled`, `sharded`, and `padded` modes must yield `max_abs_diff == 0` across quantized feature means, variances, canonical aggregate means, multiset checksum, Huber mean gradient, and updated model weights.
2. **Large-Offset Shift Invariance**: Shifting `pressure_pa` by `+1e9` must produce identical quantized variance, standard deviation, and standardized z-scores.
3. **Zero-Variance and Empty Guards**: Constant-value features and empty chamber inputs must produce finite `0` z-scores and `valid=False` profiles without raising arithmetic errors.
4. **Extreme Score Stability**: Chamber weighting scores spanning `[-10000, +10000]` must produce finite weights in `[0, 1]` summing to `1.0`.
5. **Causal Window Isolation**: Any sample with `cycle_ts_ms > cutoff_ts_ms` must be rejected prior to statistical fitting and aggregation.
6. **Alarm-Chamber Model Isolation**: A commit that mixes an alarmed (leak-quarantined) chamber with good chambers must produce model weights, mean Huber loss, aggregate means, and multiset checksum identical to a commit of the good chambers alone. The quarantine verdict is still recorded.
7. **Baseline-Shift Alignment**: Under a constant pressure-baseline lift, successive batched estimates (weights, loss, z-scores, non-pressure means) and quarantine verdicts must remain identical; pressure-leak detection is judged relative to the peer-bay median, never against an absolute Pa value.

### 1.2 Persistence and Rollback Invariants
1. **WAL Mode**: File-backed SQLite ledgers must run with `PRAGMA journal_mode=WAL`, `PRAGMA synchronous=NORMAL`, and `PRAGMA busy_timeout=5000`.
2. **Optimistic Concurrency**: Concurrent or stale writes supplying `expected_epoch != live_epoch` must fail atomically with `EpochConflictError` (HTTP `409`).
3. **Idempotent Batch Keys**: Exact `(batch_key, payload_digest)` replay returns `replayed=True`; mismatched digest for an existing `batch_key` fails with `BatchPayloadConflictError` (HTTP `409`).
4. **Atomic Rollback Fencing**: `rollback_epoch(target_epoch)` must atomically mark epochs `> target_epoch` as `rolled_back`, wipe staged micro-batch gradient buffers, restore checkpoint weights, restore scaling anchors, and clear post-rollback drift quarantines.
5. **Rollback Reconciliation**: After rollback, the restored epoch's release verdict and quarantine verdict must equal the target epoch checkpoint, so the production release decision and its justification are reproducible.
6. **Release Verdict**: Every commit reports a `release_verdict` with `decision ∈ {release_all, release_good_hold_quarantined, hold_all}`, a human-readable `reason`, released/submitted/good sample counts, and the quarantined bays. Good sample counts below `min_release_samples` fail closed to `hold_all`.
5. **Late Chamber Retraction**: Revoking a committed batch must subtract its exact aggregate delta such that the remaining checksum and quantized means equal a fresh reduction of the surviving batches.

## 2. Interface Contracts

### 2.1 CLI Subcommands (`python3 -m epoxy_vac_degas`)
- `demo [--db-path PATH] [--samples N]`: Commits two epochs, rolls back to epoch 1, runs six-mode parity, emits JSON report.
- `bench [--items N] [--batches B] [--shards S]`: Streams micro-batches under `tracemalloc`, emitting throughput (`items/sec`), P95 latency (`ms`), and peak memory (`KiB`).
- `fault-replay [--shards S]`: Runs parity, offset-shift, extreme-softmax, leak-quarantine, retraction, idempotency, OCC, and rollback checks; exits `0` iff all pass.
- `serve [--host HOST] [--port PORT] [--db-path PATH]`: Starts `ThreadingHTTPServer`.

### 2.2 HTTP Endpoints
- `GET /healthz` -> `200` `{"status": "ok", "service": "epoxy-vac-degas", "active_epoch": int}`
- `GET /routes` -> `200` `{"routes": [...]}`
- `POST /api/v1/chambers/commit` -> `200` commit summary | `400` validation/formulation error | `409` epoch or payload conflict
- `GET /api/v1/chambers/ledger` -> `200` WAL ledger summary, weights, commits, revocations
- `POST /api/v1/chambers/rollback` -> `200` rollback audit summary | `400` invalid target epoch
- `POST /api/v1/chambers/parity` -> `200` six-mode parity report

## 3. Non-Functional Targets & Phase-2 Boundaries

- Pure Python 3.11 standard library (`dependencies = []`).
- Unit test suite runtime `<= 1.0s` on local workstation.
- Bounded memory overhead verified via `tracemalloc` in `bench`.
- Phase-2 deferred boundaries: quadratic feature crosses, remote worker RPC aggregation, and background WAL ledger compaction.
