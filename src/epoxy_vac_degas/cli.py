"""Command-line interface for demo, benchmark, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Sequence

from epoxy_vac_degas.degas_parity_probe.service import (
    DegasParityProbeService,
    generate_synthetic_degas_samples,
)
from epoxy_vac_degas.http_api import create_http_server
from epoxy_vac_degas.pipeline import PipelineConfig, VacuumDegasPipeline


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser with demo, bench, fault-replay, and serve commands."""
    parser = argparse.ArgumentParser(
        prog="epoxy_vac_degas",
        description="Epoxy vacuum potting degassing aggregation and numerical alignment CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run multi-batch demo with rollback and parity audit.")
    demo_p.add_argument("--db-path", default=":memory:", help="SQLite ledger path.")
    demo_p.add_argument("--samples", type=int, default=24, help="Synthetic sample count.")

    bench_p = sub.add_parser("bench", help="Run O(N) tracemalloc throughput/latency benchmark.")
    bench_p.add_argument("--items", type=int, default=400, help="Total telemetry items.")
    bench_p.add_argument("--batches", type=int, default=10, help="Number of micro-batches.")
    bench_p.add_argument("--shards", type=int, default=4, help="Canonical shard count.")

    fault_p = sub.add_parser(
        "fault-replay", help="Run 6-mode parity, quarantine, retraction, and rollback suite."
    )
    fault_p.add_argument("--shards", type=int, default=4, help="Canonical shard count.")

    serve_p = sub.add_parser("serve", help="Start pure-stdlib ThreadingHTTPServer API.")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host address.")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port.")
    serve_p.add_argument(
        "--db-path",
        default=os.environ.get("EPOXY_DB_PATH", ":memory:"),
        help="SQLite WAL ledger file path.",
    )
    return parser


def run_demo(db_path: str = ":memory:", sample_count: int = 24) -> Dict[str, object]:
    """Execute a complete multi-epoch commit, rollback, and parity demonstration."""
    pipeline = VacuumDegasPipeline(PipelineConfig(db_path=db_path))
    try:
        all_samples = generate_synthetic_degas_samples(count=max(8, sample_count), seed=1513)
        half = len(all_samples) // 2
        batch_a = all_samples[:half]
        batch_b = all_samples[half:]
        c1 = pipeline.commit_batch(
            batch_a,
            batch_key="demo-cycle-001",
            expected_epoch=0,
            cutoff_ts_ms=batch_a[-1].cycle_ts_ms,
        )
        c2 = pipeline.commit_batch(
            batch_b,
            batch_key="demo-cycle-002",
            expected_epoch=1,
            cutoff_ts_ms=batch_b[-1].cycle_ts_ms,
        )
        rb = pipeline.rollback_epoch(target_epoch=1)
        parity = pipeline.run_parity_check(
            all_samples, cutoff_ts_ms=all_samples[-1].cycle_ts_ms
        )
        ledger = pipeline.get_ledger_state()
        return {
            "command": "demo",
            "commit_epoch_1": c1,
            "commit_epoch_2": c2,
            "rollback_to_epoch_1": rb,
            "six_mode_parity_ok": parity.parity_ok,
            "parity_max_abs_diff": parity.max_abs_diff,
            "active_epoch": ledger["active_epoch"],
            "active_sample_count": ledger["active_sample_count"],
        }
    finally:
        pipeline.close()


def run_bench(items: int = 400, batches: int = 10, shards: int = 4) -> Dict[str, object]:
    """Execute bounded-memory benchmark and return metrics dict."""
    probe = DegasParityProbeService(num_shards=shards)
    metrics = probe.run_benchmark(num_items=items, num_batches=batches)
    return {"command": "bench", **metrics.to_dict()}


def run_fault_replay(shards: int = 4) -> Dict[str, object]:
    """Execute full fault-replay verification suite."""
    probe = DegasParityProbeService(num_shards=shards)
    report = probe.run_fault_replay()
    return {"command": "fault-replay", **report.to_dict()}


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint returning process exit status code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        payload = run_demo(db_path=args.db_path, sample_count=args.samples)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0 if payload.get("six_mode_parity_ok") else 1

    if args.command == "bench":
        payload = run_bench(items=args.items, batches=args.batches, shards=args.shards)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if args.command == "fault-replay":
        payload = run_fault_replay(shards=args.shards)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0 if payload.get("all_passed") else 1

    if args.command == "serve":
        pipeline = VacuumDegasPipeline(PipelineConfig(db_path=args.db_path))
        server = create_http_server(pipeline, host=args.host, port=args.port)
        try:
            print(
                json.dumps(
                    {
                        "event": "server_started",
                        "host": args.host,
                        "port": server.server_address[1],
                        "db_path": args.db_path,
                    }
                ),
                flush=True,
            )
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipeline.close()
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
