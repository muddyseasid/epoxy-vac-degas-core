"""Pure standard-library HTTP API router and ThreadingHTTPServer wrapper."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any, Dict, List, Tuple

from epoxy_vac_degas.chamber_vac_intake.service import parse_sample_dict
from epoxy_vac_degas.degas_grad_step.contracts import StaleEpochGradientError
from epoxy_vac_degas.degas_parity_probe.service import generate_synthetic_degas_samples
from epoxy_vac_degas.pinhole_drift_fence.contracts import FormulationMismatchError
from epoxy_vac_degas.pipeline import VacuumDegasPipeline
from epoxy_vac_degas.resin_epoch_db.contracts import (
    BatchPayloadConflictError,
    EpochConflictError,
)

ROUTE_TABLE: List[Dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "description": "Service liveness and active epoch check"},
    {"method": "GET", "path": "/routes", "description": "List all available HTTP API endpoints"},
    {"method": "POST", "path": "/api/v1/chambers/commit", "description": "Commit vacuum chamber telemetry micro-batch"},
    {"method": "GET", "path": "/api/v1/chambers/ledger", "description": "Inspect SQLite WAL ledger, weights, and revocations"},
    {"method": "POST", "path": "/api/v1/chambers/rollback", "description": "Atomically roll back to an earlier resin epoch"},
    {"method": "POST", "path": "/api/v1/chambers/parity", "description": "Run six-mode batching and sharding parity verification"},
]


class DegasApiRouter:
    """Socket-free HTTP request dispatcher for unit tests and server handlers."""

    def __init__(self, pipeline: VacuumDegasPipeline) -> None:
        self._pipeline = pipeline

    def _parse_json_body(self, body_bytes: bytes) -> Dict[str, Any]:
        if not body_bytes or not body_bytes.strip():
            return {}
        decoded = json.loads(body_bytes.decode("utf-8"))
        if not isinstance(decoded, dict):
            raise ValueError("Request body must be a JSON object")
        return decoded

    def dispatch(
        self, method: str, path: str, body_bytes: bytes = b""
    ) -> Tuple[int, Dict[str, Any]]:
        """Route an HTTP method and path to the domain pipeline and return (status, json)."""
        clean_path = path.split("?", 1)[0].rstrip("/") or "/"
        verb = method.upper()
        try:
            if verb == "GET" and clean_path == "/healthz":
                return (
                    HTTPStatus.OK.value,
                    {
                        "status": "ok",
                        "service": "epoxy-vac-degas",
                        "active_epoch": self._pipeline.active_epoch,
                    },
                )
            if verb == "GET" and clean_path == "/routes":
                return (HTTPStatus.OK.value, {"routes": ROUTE_TABLE})
            if verb == "GET" and clean_path == "/api/v1/chambers/ledger":
                return (HTTPStatus.OK.value, self._pipeline.get_ledger_state())
            if verb == "POST" and clean_path == "/api/v1/chambers/commit":
                payload = self._parse_json_body(body_bytes)
                batch_key = str(payload.get("batch_key", "")).strip()
                if not batch_key:
                    return (
                        HTTPStatus.BAD_REQUEST.value,
                        {"error": "batch_key is required"},
                    )
                raw_samples = payload.get("samples")
                if not isinstance(raw_samples, list) or not raw_samples:
                    return (
                        HTTPStatus.BAD_REQUEST.value,
                        {"error": "samples must be a non-empty list"},
                    )
                samples = [parse_sample_dict(item) for item in raw_samples]
                expected_epoch = (
                    int(payload["expected_epoch"])
                    if "expected_epoch" in payload and payload["expected_epoch"] is not None
                    else None
                )
                cutoff_ts_ms = (
                    int(payload["cutoff_ts_ms"])
                    if "cutoff_ts_ms" in payload and payload["cutoff_ts_ms"] is not None
                    else None
                )
                form_rev = (
                    str(payload["formulation_rev"])
                    if payload.get("formulation_rev") is not None
                    else None
                )
                result = self._pipeline.commit_batch(
                    samples=samples,
                    batch_key=batch_key,
                    expected_epoch=expected_epoch,
                    cutoff_ts_ms=cutoff_ts_ms,
                    formulation_rev=form_rev,
                )
                return (HTTPStatus.OK.value, result)

            if verb == "POST" and clean_path == "/api/v1/chambers/rollback":
                payload = self._parse_json_body(body_bytes)
                if "target_epoch" not in payload:
                    return (
                        HTTPStatus.BAD_REQUEST.value,
                        {"error": "target_epoch is required"},
                    )
                result = self._pipeline.rollback_epoch(int(payload["target_epoch"]))
                return (HTTPStatus.OK.value, result)

            if verb == "POST" and clean_path == "/api/v1/chambers/parity":
                payload = self._parse_json_body(body_bytes)
                raw_samples = payload.get("samples")
                if isinstance(raw_samples, list) and raw_samples:
                    samples = [parse_sample_dict(item) for item in raw_samples]
                else:
                    count = int(payload.get("sample_count", 16))
                    samples = generate_synthetic_degas_samples(count=max(4, min(count, 200)))
                cutoff = (
                    int(payload["cutoff_ts_ms"])
                    if "cutoff_ts_ms" in payload and payload["cutoff_ts_ms"] is not None
                    else max(s.cycle_ts_ms for s in samples)
                )
                report = self._pipeline.run_parity_check(samples, cutoff_ts_ms=cutoff)
                return (HTTPStatus.OK.value, report.to_dict())

            return (
                HTTPStatus.NOT_FOUND.value,
                {"error": f"Unknown route: {verb} {clean_path}"},
            )
        except (EpochConflictError, BatchPayloadConflictError, StaleEpochGradientError) as exc:
            return (HTTPStatus.CONFLICT.value, {"error": str(exc)})
        except (FormulationMismatchError, ValueError, KeyError, json.JSONDecodeError) as exc:
            return (HTTPStatus.BAD_REQUEST.value, {"error": str(exc)})


def create_http_server(
    pipeline: VacuumDegasPipeline, host: str = "127.0.0.1", port: int = 8000
) -> ThreadingHTTPServer:
    """Build a ThreadingHTTPServer wired to DegasApiRouter."""
    router = DegasApiRouter(pipeline)

    class _Handler(BaseHTTPRequestHandler):
        def _handle(self, verb: str) -> None:
            content_len = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(content_len) if content_len > 0 else b""
            status_code, payload = router.dispatch(verb, self.path, body)
            encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            self._handle("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._handle("POST")

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return None

    return ThreadingHTTPServer((host, port), _Handler)
