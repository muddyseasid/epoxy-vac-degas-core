"""Unit tests for potting_shard_sum balanced pairwise Decimal binary-tree merge."""

from __future__ import annotations

import random
import unittest

from epoxy_vac_degas.chamber_vac_intake import ChamberVacIntakeService
from epoxy_vac_degas.degas_parity_probe import generate_synthetic_degas_samples
from epoxy_vac_degas.potting_shard_sum import (
    PottingShardSumService,
    ShardAggregate,
    balanced_pairwise_merge,
)


class TestPottingShardSum(unittest.TestCase):
    """Tests for tree-merge invariance across splits, shuffles, shards, and retractions."""

    def _records(self, count: int = 18) -> tuple:
        intake = ChamberVacIntakeService()
        samples = generate_synthetic_degas_samples(count=count, seed=42)
        return intake.ingest_batch(samples, cutoff_ts_ms=samples[-1].cycle_ts_ms).accepted

    def test_single_micro_full_merge_identical(self) -> None:
        reducer = PottingShardSumService()
        recs = self._records(17)
        full_agg = reducer.reduce_records(recs)
        singles = [reducer.reduce_records([r]) for r in recs]
        single_merged = reducer.merge_aggregates(singles)
        micros = [reducer.reduce_records(recs[i : i + 3]) for i in range(0, len(recs), 3)]
        micro_merged = reducer.merge_aggregates(micros)

        self.assertEqual(full_agg.multiset_checksum, single_merged.multiset_checksum)
        self.assertEqual(full_agg.multiset_checksum, micro_merged.multiset_checksum)
        self.assertEqual(reducer.quantize_means(full_agg), reducer.quantize_means(single_merged))
        self.assertEqual(reducer.quantize_means(full_agg), reducer.quantize_means(micro_merged))

    def test_permutation_invariance_on_shuffled_records(self) -> None:
        reducer = PottingShardSumService()
        recs = list(self._records(20))
        baseline = reducer.reduce_records(recs)
        shuffled = list(recs)
        random.Random(777).shuffle(shuffled)
        shuf_agg = reducer.reduce_records(shuffled)
        self.assertEqual(baseline.multiset_checksum, shuf_agg.multiset_checksum)
        self.assertEqual(baseline.feature_sums, shuf_agg.feature_sums)
        self.assertEqual(baseline.void_rate_sum, shuf_agg.void_rate_sum)

    def test_sharded_partition_merge_matches_full(self) -> None:
        intake = ChamberVacIntakeService()
        reducer = PottingShardSumService()
        recs = self._records(24)
        parts = intake.partition_by_shard(recs)
        shard_aggs = [reducer.reduce_records(items) for items in parts.values() if items]
        merged = reducer.merge_aggregates(shard_aggs)
        full = reducer.reduce_records(recs)
        self.assertEqual(merged.multiset_checksum, full.multiset_checksum)
        self.assertEqual(reducer.quantize_means(merged), reducer.quantize_means(full))

    def test_late_chamber_retraction_exact_parity(self) -> None:
        reducer = PottingShardSumService()
        recs = self._records(20)
        full = reducer.reduce_records(recs)
        revoked_recs = [r for r in recs if r.chamber_bay == "BAY-C"]
        kept_recs = [r for r in recs if r.chamber_bay != "BAY-C"]
        revoked_agg = reducer.reduce_records(revoked_recs)
        kept_fresh = reducer.reduce_records(kept_recs)

        ret = reducer.apply_retraction(full, revoked_agg)
        self.assertEqual(ret.retracted_count, len(revoked_recs))
        self.assertEqual(ret.remaining_count, len(kept_recs))
        self.assertEqual(ret.updated_aggregate.multiset_checksum, kept_fresh.multiset_checksum)
        self.assertEqual(
            reducer.quantize_means(ret.updated_aggregate),
            reducer.quantize_means(kept_fresh),
        )
        self.assertNotIn("BAY-C", ret.updated_aggregate.bay_summaries)

    def test_retract_all_records_returns_empty_aggregate(self) -> None:
        reducer = PottingShardSumService()
        recs = self._records(6)
        agg = reducer.reduce_records(recs)
        ret = reducer.apply_retraction(agg, agg)
        self.assertEqual(ret.remaining_count, 0)
        self.assertEqual(ret.updated_aggregate.count, 0)
        with self.assertRaises(ValueError):
            reducer.apply_retraction(reducer.empty_aggregate(), agg)

    def test_balanced_tree_depth_and_serialization_roundtrip(self) -> None:
        reducer = PottingShardSumService()
        recs = self._records(16)
        leaves = [reducer.make_leaf(r) for r in recs]
        root = balanced_pairwise_merge(leaves)
        self.assertEqual(root.tree_depth, 4)
        restored = ShardAggregate.from_dict(root.to_dict())
        self.assertEqual(restored.multiset_checksum, root.multiset_checksum)
        self.assertEqual(restored.feature_sums, root.feature_sums)


if __name__ == "__main__":
    unittest.main()
