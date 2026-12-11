"""Vacuum potting chamber telemetry intake and deterministic sharding."""

from epoxy_vac_degas.chamber_vac_intake.contracts import (
    FEATURE_NAMES,
    ChamberRecord,
    ChamberSample,
    IntakeConfig,
    IntakeReport,
    RejectedSample,
)
from epoxy_vac_degas.chamber_vac_intake.service import (
    ChamberVacIntakeService,
    assign_canonical_shard,
    parse_sample_dict,
)

__all__ = [
    "FEATURE_NAMES",
    "ChamberRecord",
    "ChamberSample",
    "ChamberVacIntakeService",
    "IntakeConfig",
    "IntakeReport",
    "RejectedSample",
    "assign_canonical_shard",
    "parse_sample_dict",
]
