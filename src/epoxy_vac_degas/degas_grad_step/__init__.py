"""Huber-loss micro-batch gradient accumulator with epoch fencing and rollback wipe."""

from epoxy_vac_degas.degas_grad_step.contracts import (
    GradStepConfig,
    GradStepReport,
    StaleEpochGradientError,
    VoidRateWeights,
)
from epoxy_vac_degas.degas_grad_step.service import (
    DegasGradStepService,
    compute_huber_sample_grad,
)

__all__ = [
    "DegasGradStepService",
    "GradStepConfig",
    "GradStepReport",
    "StaleEpochGradientError",
    "VoidRateWeights",
    "compute_huber_sample_grad",
]
