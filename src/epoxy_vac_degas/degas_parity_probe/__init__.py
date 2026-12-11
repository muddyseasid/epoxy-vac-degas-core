"""Six-mode parity probe, fault-replay verifier, and bounded-memory benchmark."""

from epoxy_vac_degas.degas_parity_probe.contracts import (
    BenchMetrics,
    FaultReplayReport,
    ModeSnapshot,
    ParityReport,
)
from epoxy_vac_degas.degas_parity_probe.service import (
    DegasParityProbeService,
    generate_synthetic_degas_samples,
)

__all__ = [
    "BenchMetrics",
    "DegasParityProbeService",
    "FaultReplayReport",
    "ModeSnapshot",
    "ParityReport",
    "generate_synthetic_degas_samples",
]
