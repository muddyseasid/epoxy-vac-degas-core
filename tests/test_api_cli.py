"""Unit tests for HTTP API router dispatch, ephemeral-port server, and CLI commands."""

from __future__ import annotations

import contextlib
import io
import json
import threading
import unittest
from urllib import request

from epoxy_vac_degas.cli import main as cli_main
from epoxy_vac_degas.degas_parity_probe import generate_synthetic_degas_samples
from epoxy_vac_degas.http_api import DegasApiRouter, create_http_server
from epoxy_vac_degas.pipeline import PipelineConfig, VacuumDegasPipeline


def _samples_to_dicts(count: int = 8) -> list[dict]:
    return [
        {
            "chamber_bay": s.chamber_bay,
            "tray_slot": s.tray_slot,
            "sensor_id": s.sensor_id,
            "cycle_ts_ms": s.cycle_ts_ms,
            "pressure_pa": s.pressure_pa,
            "viscosity_mpas": s.viscosity_mpas,
            "hardener_ratio": s.hardener_ratio,
            "mold_temp_c": s.mold_temp_c,
            "void_rate_ppm": s.void_rate_ppm,
            "is_dummy_tray": s.is_dummy_tray,
            "tray_mask": s.tray_mask,
            "formulation_rev": s.formulation_rev,
        }
        for s in generate_synthetic_degas_samples(count=count, seed=1513)
    ]


class TestApiAndCli(unittest.TestCase):
    """Tests for socket-free router, ephemeral HTTP smoke test, and CLI subcommands."""

    def test_router_healthz_and_routes(self) -> None:
        pipeline = VacuumDegasPipeline(PipelineConfig(db_path=":memory:"))
        try:
            router = DegasApiRouter(pipeline)
            status, health = router.dispatch("GET", "/healthz")
            self.assertEqual(status, 200)
            self.assertEqual(health["status"], "ok")
            status_r, routes = router.dispatch("GET", "/routes")
            self.assertEqual(status_r, 200)
            paths = {item["path"] for item in routes["routes"]}
            self.assertIn("/api/v1/chambers/commit", paths)
            self.assertIn("/api/v1/chambers/rollback", paths)
            self.assertIn("/api/v1/chambers/parity", paths)
        finally:
            pipeline.close()

    def test_router_commit_ledger_and_rollback_flow(self) -> None:
        pipeline = VacuumDegasPipeline(PipelineConfig(db_path=":memory:"))
        try:
            router = DegasApiRouter(pipeline)
            samples = _samples_to_dicts(8)
            body = json.dumps({"batch_key": "api-b1", "expected_epoch": 0, "samples": samples}).encode()
            st, res = router.dispatch("POST", "/api/v1/chambers/commit", body)
            self.assertEqual(st, 200)
            self.assertEqual(res["epoch_id"], 1)

            st_led, ledger = router.dispatch("GET", "/api/v1/chambers/ledger")
            self.assertEqual(st_led, 200)
            self.assertEqual(ledger["active_epoch"], 1)

            st_rb, rb = router.dispatch(
                "POST", "/api/v1/chambers/rollback", json.dumps({"target_epoch": 0}).encode()
            )
            self.assertEqual(st_rb, 200)
            self.assertEqual(rb["to_epoch"], 0)
        finally:
            pipeline.close()

    def test_router_parity_and_conflict_error_codes(self) -> None:
        pipeline = VacuumDegasPipeline(PipelineConfig(db_path=":memory:"))
        try:
            router = DegasApiRouter(pipeline)
            st, parity = router.dispatch(
                "POST", "/api/v1/chambers/parity", json.dumps({"sample_count": 12}).encode()
            )
            self.assertEqual(st, 200)
            self.assertTrue(parity["parity_ok"])

            bad_epoch = json.dumps(
                {"batch_key": "bad-ep", "expected_epoch": 9, "samples": _samples_to_dicts(4)}
            ).encode()
            st_c, err = router.dispatch("POST", "/api/v1/chambers/commit", bad_epoch)
            self.assertEqual(st_c, 409)
            self.assertIn("error", err)

            st_nf, _ = router.dispatch("GET", "/nonexistent")
            self.assertEqual(st_nf, 404)
        finally:
            pipeline.close()

    def test_ephemeral_port_http_smoke(self) -> None:
        pipeline = VacuumDegasPipeline(PipelineConfig(db_path=":memory:"))
        server = create_http_server(pipeline, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            pipeline.close()

    def test_cli_demo_exits_zero_with_valid_json(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["demo", "--samples", "12"])
        self.assertEqual(code, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["six_mode_parity_ok"])
        self.assertEqual(parsed["active_epoch"], 1)

    def test_cli_bench_exits_zero_with_tracemalloc_metrics(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["bench", "--items", "60", "--batches", "3"])
        self.assertEqual(code, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["command"], "bench")
        self.assertGreater(parsed["peak_memory_kib"], 0.0)

    def test_cli_fault_replay_exits_zero_and_all_passed(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["fault-replay"])
        self.assertEqual(code, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["all_passed"])


if __name__ == "__main__":
    unittest.main()
