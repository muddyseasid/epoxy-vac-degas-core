"""Balanced pairwise Decimal(prec=34) binary-tree aggregation and retraction."""

from __future__ import annotations

from decimal import Decimal, localcontext
import hashlib
from typing import Dict, Iterable, Sequence

from epoxy_vac_degas.chamber_vac_intake.contracts import FEATURE_NAMES, ChamberRecord
from epoxy_vac_degas.potting_shard_sum.contracts import (
    BaySummary,
    ReducerConfig,
    RetractionResult,
    ShardAggregate,
)

_MOD_256 = 1 << 256


def _record_checksum_int(record: ChamberRecord) -> int:
    """Return 256-bit integer hash for a single canonical chamber record."""
    token = f"{record.chamber_bay}|{record.tray_slot}|{record.sensor_id}|{record.cycle_ts_ms}|{record.record_digest}"
    return int.from_bytes(hashlib.sha256(token.encode("utf-8")).digest(), "big")


def _hex_to_int(checksum_hex: str) -> int:
    return int(checksum_hex, 16) if checksum_hex else 0


def _int_to_hex(val: int) -> str:
    return f"{val % _MOD_256:064x}"


def _merge_two_aggregates(
    left: ShardAggregate, right: ShardAggregate, precision: int
) -> ShardAggregate:
    """Associatively combine two ShardAggregate nodes in Decimal(prec=34)."""
    if left.count == 0:
        return right
    if right.count == 0:
        return left
    with localcontext() as ctx:
        ctx.prec = precision
        merged_features = {
            feat: left.feature_sums[feat] + right.feature_sums[feat]
            for feat in FEATURE_NAMES
        }
        merged_void = left.void_rate_sum + right.void_rate_sum
        merged_bays: Dict[str, BaySummary] = dict(left.bay_summaries)
        for bay_id, b_right in right.bay_summaries.items():
            if bay_id in merged_bays:
                b_left = merged_bays[bay_id]
                merged_bays[bay_id] = BaySummary(
                    chamber_bay=bay_id,
                    count=b_left.count + b_right.count,
                    pressure_sum=b_left.pressure_sum + b_right.pressure_sum,
                    void_rate_sum=b_left.void_rate_sum + b_right.void_rate_sum,
                )
            else:
                merged_bays[bay_id] = b_right
        checksum = _int_to_hex(
            _hex_to_int(left.multiset_checksum) + _hex_to_int(right.multiset_checksum)
        )
        return ShardAggregate(
            count=left.count + right.count,
            feature_sums=merged_features,
            void_rate_sum=merged_void,
            bay_summaries=dict(sorted(merged_bays.items())),
            multiset_checksum=checksum,
            tree_depth=max(left.tree_depth, right.tree_depth) + 1,
        )


def balanced_pairwise_merge(
    nodes: Sequence[ShardAggregate],
    precision: int = 34,
) -> ShardAggregate:
    """Merge ShardAggregate nodes via a balanced pairwise binary tree."""
    non_empty = [node for node in nodes if node.count > 0]
    if not non_empty:
        return ShardAggregate(
            count=0,
            feature_sums={feat: Decimal("0") for feat in FEATURE_NAMES},
            void_rate_sum=Decimal("0"),
            bay_summaries={},
            multiset_checksum=_int_to_hex(0),
            tree_depth=0,
        )
    layer = list(non_empty)
    while len(layer) > 1:
        next_layer: list[ShardAggregate] = []
        idx = 0
        total = len(layer)
        while idx < total:
            if idx + 1 < total:
                next_layer.append(_merge_two_aggregates(layer[idx], layer[idx + 1], precision))
            else:
                next_layer.append(layer[idx])
            idx += 2
        layer = next_layer
    return layer[0]


class PottingShardSumService:
    """Reduces chamber telemetry and shard partials with exact retraction support."""

    def __init__(self, config: ReducerConfig | None = None) -> None:
        self._config = config or ReducerConfig()

    @property
    def config(self) -> ReducerConfig:
        """Return immutable reducer configuration."""
        return self._config

    def empty_aggregate(self) -> ShardAggregate:
        """Return a zero-count identity aggregate."""
        return ShardAggregate(
            count=0,
            feature_sums={feat: Decimal("0") for feat in FEATURE_NAMES},
            void_rate_sum=Decimal("0"),
            bay_summaries={},
            multiset_checksum=_int_to_hex(0),
            tree_depth=0,
        )

    def make_leaf(self, record: ChamberRecord) -> ShardAggregate:
        """Wrap one validated ChamberRecord as a binary-tree leaf node."""
        bay = BaySummary(
            chamber_bay=record.chamber_bay,
            count=1,
            pressure_sum=record.pressure_pa,
            void_rate_sum=record.void_rate_ppm,
        )
        return ShardAggregate(
            count=1,
            feature_sums={
                "pressure_pa": record.pressure_pa,
                "viscosity_mpas": record.viscosity_mpas,
                "hardener_ratio": record.hardener_ratio,
                "mold_temp_c": record.mold_temp_c,
            },
            void_rate_sum=record.void_rate_ppm,
            bay_summaries={record.chamber_bay: bay},
            multiset_checksum=_int_to_hex(_record_checksum_int(record)),
            tree_depth=0,
        )

    def reduce_records(self, records: Iterable[ChamberRecord]) -> ShardAggregate:
        """Sort records canonically and merge leaves in a balanced binary tree."""
        ordered = sorted(records, key=lambda rec: rec.sort_key())
        leaves = [self.make_leaf(rec) for rec in ordered]
        return balanced_pairwise_merge(leaves, precision=self._config.decimal_precision)

    def merge_aggregates(
        self, aggregates: Sequence[ShardAggregate]
    ) -> ShardAggregate:
        """Merge pre-reduced shard or micro-batch aggregates in canonical order."""
        ordered = sorted(
            (agg for agg in aggregates if agg.count > 0),
            key=lambda agg: (agg.multiset_checksum, agg.count),
        )
        return balanced_pairwise_merge(ordered, precision=self._config.decimal_precision)

    def apply_retraction(
        self,
        current: ShardAggregate,
        retracted: ShardAggregate,
    ) -> RetractionResult:
        """Subtract a late-revoked chamber batch exactly from the global aggregate."""
        if retracted.count <= 0:
            return RetractionResult(
                updated_aggregate=current,
                retracted_count=0,
                remaining_count=current.count,
                delta_void_sum=Decimal("0"),
            )
        if retracted.count > current.count:
            raise ValueError(
                f"Cannot retract {retracted.count} records from aggregate of size {current.count}"
            )
        if retracted.count == current.count:
            return RetractionResult(
                updated_aggregate=self.empty_aggregate(),
                retracted_count=retracted.count,
                remaining_count=0,
                delta_void_sum=-retracted.void_rate_sum,
            )
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            updated_features = {
                feat: current.feature_sums[feat] - retracted.feature_sums[feat]
                for feat in FEATURE_NAMES
            }
            updated_void = current.void_rate_sum - retracted.void_rate_sum
            updated_bays: Dict[str, BaySummary] = dict(current.bay_summaries)
            for bay_id, b_ret in retracted.bay_summaries.items():
                if bay_id in updated_bays:
                    b_cur = updated_bays[bay_id]
                    rem_bay_count = b_cur.count - b_ret.count
                    if rem_bay_count <= 0:
                        del updated_bays[bay_id]
                    else:
                        updated_bays[bay_id] = BaySummary(
                            chamber_bay=bay_id,
                            count=rem_bay_count,
                            pressure_sum=b_cur.pressure_sum - b_ret.pressure_sum,
                            void_rate_sum=b_cur.void_rate_sum - b_ret.void_rate_sum,
                        )
            checksum = _int_to_hex(
                _hex_to_int(current.multiset_checksum)
                - _hex_to_int(retracted.multiset_checksum)
            )
            updated = ShardAggregate(
                count=current.count - retracted.count,
                feature_sums=updated_features,
                void_rate_sum=updated_void,
                bay_summaries=dict(sorted(updated_bays.items())),
                multiset_checksum=checksum,
                tree_depth=current.tree_depth,
            )
            return RetractionResult(
                updated_aggregate=updated,
                retracted_count=retracted.count,
                remaining_count=updated.count,
                delta_void_sum=-retracted.void_rate_sum,
            )

    def quantize_means(self, aggregate: ShardAggregate) -> Dict[str, str]:
        """Return deterministically quantized mean features and void rate."""
        q = self._config.quantize_scale
        zero = Decimal("0").quantize(q)
        if aggregate.count == 0:
            res = {feat: str(zero) for feat in FEATURE_NAMES}
            res["void_rate_ppm"] = str(zero)
            return res
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            n_dec = Decimal(aggregate.count)
            res = {
                feat: str((aggregate.feature_sums[feat] / n_dec).quantize(q))
                for feat in FEATURE_NAMES
            }
            res["void_rate_ppm"] = str((aggregate.void_rate_sum / n_dec).quantize(q))
            return res
