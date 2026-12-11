"""Canonical balanced pairwise Decimal binary-tree shard aggregation."""

from epoxy_vac_degas.potting_shard_sum.contracts import (
    BaySummary,
    ReducerConfig,
    RetractionResult,
    ShardAggregate,
)
from epoxy_vac_degas.potting_shard_sum.service import (
    PottingShardSumService,
    balanced_pairwise_merge,
)

__all__ = [
    "BaySummary",
    "PottingShardSumService",
    "ReducerConfig",
    "RetractionResult",
    "ShardAggregate",
    "balanced_pairwise_merge",
]
