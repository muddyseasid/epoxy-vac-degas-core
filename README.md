> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Epoxy Vacuum Potting Degassing Aggregation Engine (`epoxy_vac_degas`)

Deterministic micro-batch sharded aggregation, numerical alignment, and SQLite WAL epoch rollback engine for multi-chamber epoxy resin vacuum potting degassing telemetry. Built purely on the Python 3.11 standard library with zero third-party runtime dependencies.

## Local Quickstart (Pure Python 3.11)

Run the full unit test suite directly with the Python 3.11 standard library:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

If `pytest` is installed in your local environment, you may also run:

```bash
PYTHONPATH=src pytest -q
```

Run the built-in CLI workflows (`demo`, `bench`, `fault-replay`, and `serve`):

```bash
PYTHONPATH=src python3 -m epoxy_vac_degas demo --samples 24
PYTHONPATH=src python3 -m epoxy_vac_degas bench --items 400 --batches 10
PYTHONPATH=src python3 -m epoxy_vac_degas fault-replay
PYTHONPATH=src python3 -m epoxy_vac_degas serve --host 127.0.0.1 --port 8000
```

## Domain Architecture and Modules

During epoxy vacuum potting degassing, multiple vacuum bays emit high-frequency sensor streams covering chamber pressure (Pa), resin viscosity (mPa·s), hardener stoichiometric mix ratio, mold platen temperature (°C), and inspected residual micro-bubble void rate (ppm). The engine isolates seven domain subpackages in a strict directed acyclic graph under `src/epoxy_vac_degas/`:

- `chamber_vac_intake`: Enforces causal degas-cycle timestamp cutoffs, filters dummy calibration trays (`is_dummy_tray=True`, `tray_mask <= 0`), discards non-finite or sentinel readings, deduplicates canonical keys, and assigns deterministic shards via `(chamber_bay, tray_slot, sensor_id)`.
- `bubble_ratio_norm`: Performs median-of-three anchor shifted standardization in 34-digit high-precision `Decimal` arithmetic so large pressure/viscosity offsets preserve exact variance, with guards for zero-variance and empty chambers.
- `potting_shard_sum`: Executes canonical balanced pairwise `Decimal(prec=34)` binary-tree reduction invariant across single-item, micro-batch, full-batch, shuffled, sharded, and padded runs, alongside exact late-chamber retraction deltas.
- `degas_grad_step`: Accumulates Huber-loss micro-batch gradients for residual void-rate regression weights with L2 norm clipping, vacuum-stage learning-rate decay, epoch fencing, and atomic staged-buffer wipe on rollback.
- `pinhole_drift_fence`: Detects cross-batch vacuum seal leaks and pinhole spikes using peer median/MAD deviation and pressure jump thresholds, computes overflow/underflow-safe max-shifted exponential chamber weights, quarantines leaking bays, and enforces epoxy formulation revision fencing.
- `resin_epoch_db`: Persists checkpoints, batch commits, and revocations in SQLite WAL tables (`resin_epochs`, `chamber_commits`, `revoked_chambers`) with `BEGIN IMMEDIATE` optimistic epoch concurrency, idempotent batch-key replay, payload conflict rejection, and transactional epoch rollback.
- `degas_parity_probe`: Verifies six-mode numerical parity (`single`, `micro`, `full`, `shuffled`, `sharded`, `padded`), executes the rollback/retraction fault-replay suite, and runs bounded-memory `tracemalloc` benchmarks.

## HTTP API and Configuration

Default thresholds live in `config/defaults.json` (`num_shards`, `decimal_precision`, `huber_delta`, `max_grad_norm`, `leak_z_threshold`, `max_pressure_leak_pa`, `default_formulation_rev`).

The standard-library `ThreadingHTTPServer` exposes six JSON endpoints:

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/healthz` | Liveness status and active resin epoch |
| `GET` | `/routes` | Machine-readable endpoint directory |
| `POST` | `/api/v1/chambers/commit` | Commit a chamber micro-batch with optimistic epoch check |
| `GET` | `/api/v1/chambers/ledger` | Inspect WAL mode, active weights, commits, and revocations |
| `POST` | `/api/v1/chambers/rollback` | Atomically roll back ledger, scaler, gradient buffer, and drift gate |
| `POST` | `/api/v1/chambers/parity` | Execute six-mode batching and sharding numerical parity check |

## Phase-2 Roadmap

Three planned Phase-2 extensions are intentionally scoped out of v1.0 while keeping clean interfaces:

1. Multi-stage cure-profile interaction terms (pressure-by-temperature cross features) inside `degas_grad_step`.
2. Asynchronous multi-process shard workers streaming pre-reduced `ShardAggregate` payloads over IPC into `potting_shard_sum`.
3. Rolling compaction and snapshot archival for long-running SQLite WAL ledgers in `resin_epoch_db`.

## Optional Container Deployment

To run the HTTP API in an isolated container mapped to host port `18582`:

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18582/healthz
docker compose down
```
