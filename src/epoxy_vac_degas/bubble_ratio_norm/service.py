"""Service for median-of-three shifted standardization and moment composition."""

from __future__ import annotations

from decimal import Decimal, localcontext
from typing import Dict, Iterable, Sequence

from epoxy_vac_degas.bubble_ratio_norm.contracts import (
    ChamberScaleProfile,
    FeatureAnchorMoment,
    NormConfig,
    StandardizedRecord,
)
from epoxy_vac_degas.chamber_vac_intake.contracts import FEATURE_NAMES, ChamberRecord


def select_median_of_three(a: Decimal, b: Decimal, c: Decimal) -> Decimal:
    """Return the median of three Decimal candidates deterministically."""
    if a <= b:
        return b if b <= c else (c if a <= c else a)
    return a if a <= c else (c if b <= c else b)


def _pairwise_decimal_sum(values: Sequence[Decimal], precision: int) -> Decimal:
    if not values:
        return Decimal("0")
    with localcontext() as ctx:
        ctx.prec = precision
        layer = list(values)
        while len(layer) > 1:
            layer = [
                layer[i] + layer[i + 1] if i + 1 < len(layer) else layer[i]
                for i in range(0, len(layer), 2)
            ]
        return layer[0]


def _finalize_moment(
    feature_name: str, count: int, anchor: Decimal, sum_shifted: Decimal,
    sum_sq_shifted: Decimal, min_val: Decimal, max_val: Decimal, config: NormConfig,
) -> FeatureAnchorMoment:
    zero = Decimal("0")
    if count <= 0:
        return FeatureAnchorMoment(
            feature_name, 0, zero, zero, zero, zero, zero, zero, zero, zero, True
        )
    with localcontext() as ctx:
        ctx.prec = config.decimal_precision
        n_dec = Decimal(count)
        mean_val = anchor + (sum_shifted / n_dec)
        raw_var = (sum_sq_shifted - (sum_shifted * sum_shifted) / n_dec) / n_dec
        raw_var = raw_var if raw_var > zero else zero
        std_val = raw_var.sqrt() if raw_var > zero else zero
        return FeatureAnchorMoment(
            feature_name=feature_name, count=count, anchor=anchor,
            sum_shifted=sum_shifted, sum_sq_shifted=sum_sq_shifted,
            min_val=min_val, max_val=max_val, mean=mean_val, variance=raw_var,
            std=std_val, zero_variance_guarded=(std_val < config.min_std_epsilon),
        )


def merge_anchor_moments(
    left: FeatureAnchorMoment, right: FeatureAnchorMoment, config: NormConfig | None = None
) -> FeatureAnchorMoment:
    """Merge two shift-anchored moments into an exact unified anchor moment."""
    cfg = config or NormConfig()
    if left.count == 0:
        return right
    if right.count == 0:
        return left
    if left.feature_name != right.feature_name:
        raise ValueError(f"Mismatched features: {left.feature_name} vs {right.feature_name}")
    with localcontext() as ctx:
        ctx.prec = cfg.decimal_precision
        new_min = left.min_val if left.min_val <= right.min_val else right.min_val
        new_max = left.max_val if left.max_val >= right.max_val else right.max_val
        new_anchor = select_median_of_three(new_min, (left.anchor + right.anchor) / Decimal("2"), new_max)
        d_l, d_r = left.anchor - new_anchor, right.anchor - new_anchor
        n_l, n_r = Decimal(left.count), Decimal(right.count)
        s1 = (left.sum_shifted + n_l * d_l) + (right.sum_shifted + n_r * d_r)
        s2_l = left.sum_sq_shifted + Decimal("2") * d_l * left.sum_shifted + n_l * d_l * d_l
        s2_r = right.sum_sq_shifted + Decimal("2") * d_r * right.sum_shifted + n_r * d_r * d_r
        return _finalize_moment(
            left.feature_name, left.count + right.count, new_anchor, s1, s2_l + s2_r, new_min, new_max, cfg
        )


def subtract_anchor_moments(
    current: FeatureAnchorMoment, retracted: FeatureAnchorMoment, config: NormConfig | None = None
) -> FeatureAnchorMoment:
    """Retract a previously merged moment using exact anchor re-projection."""
    cfg = config or NormConfig()
    if retracted.count == 0:
        return current
    if retracted.count >= current.count:
        z = Decimal("0")
        return _finalize_moment(current.feature_name, 0, z, z, z, z, z, cfg)
    with localcontext() as ctx:
        ctx.prec = cfg.decimal_precision
        delta_r = retracted.anchor - current.anchor
        n_r = Decimal(retracted.count)
        s1_r = retracted.sum_shifted + n_r * delta_r
        s2_r = retracted.sum_sq_shifted + Decimal("2") * delta_r * retracted.sum_shifted + n_r * delta_r * delta_r
        rem_s2 = max(Decimal("0"), current.sum_sq_shifted - s2_r)
        return _finalize_moment(
            current.feature_name, current.count - retracted.count, current.anchor,
            current.sum_shifted - s1_r, rem_s2, current.min_val, current.max_val, cfg,
        )


class BubbleRatioNormService:
    """Computes shift-invariant feature statistics and standardized records."""

    def __init__(self, config: NormConfig | None = None) -> None:
        self._config = config or NormConfig()
        self._active_profile = self.empty_profile(epoch_id=0)

    @property
    def config(self) -> NormConfig:
        return self._config

    @property
    def active_profile(self) -> ChamberScaleProfile:
        return self._active_profile

    def empty_profile(self, epoch_id: int = 0) -> ChamberScaleProfile:
        """Create a safe empty profile guarded against zero-division."""
        z = Decimal("0")
        moments = {name: _finalize_moment(name, 0, z, z, z, z, z, self._config) for name in FEATURE_NAMES}
        return ChamberScaleProfile(epoch_id=epoch_id, count=0, valid=False, moments=moments)

    def fit_profile(self, records: Sequence[ChamberRecord], epoch_id: int = 0) -> ChamberScaleProfile:
        """Compute shift-anchored moments across records using median-of-three anchor."""
        if not records:
            return self.empty_profile(epoch_id=epoch_id)
        canonical = sorted(records, key=lambda rec: rec.sort_key())
        moments: Dict[str, FeatureAnchorMoment] = {}
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            for feat in FEATURE_NAMES:
                vals = sorted(getattr(rec, feat) for rec in canonical)
                anchor = select_median_of_three(vals[0], vals[len(vals) // 2], vals[-1])
                diffs = [v - anchor for v in vals]
                s1 = _pairwise_decimal_sum(diffs, self._config.decimal_precision)
                s2 = _pairwise_decimal_sum([d * d for d in diffs], self._config.decimal_precision)
                moments[feat] = _finalize_moment(
                    feat, len(vals), anchor, s1, s2, vals[0], vals[-1], self._config
                )
        return ChamberScaleProfile(epoch_id=epoch_id, count=len(canonical), valid=True, moments=moments)

    def merge_profiles(
        self, left: ChamberScaleProfile, right: ChamberScaleProfile, epoch_id: int
    ) -> ChamberScaleProfile:
        """Combine two scaling profiles into an exact merged profile."""
        total = left.count + right.count
        if total == 0:
            return self.empty_profile(epoch_id=epoch_id)
        merged = {
            feat: merge_anchor_moments(left.moments[feat], right.moments[feat], self._config)
            for feat in FEATURE_NAMES
        }
        return ChamberScaleProfile(epoch_id=epoch_id, count=total, valid=True, moments=merged)

    def retract_profile(
        self, current: ChamberScaleProfile, retracted: ChamberScaleProfile, epoch_id: int
    ) -> ChamberScaleProfile:
        """Retract a chamber batch's contribution from the active scaling profile."""
        if retracted.count == 0:
            return current
        rem = max(0, current.count - retracted.count)
        if rem == 0:
            return self.empty_profile(epoch_id=epoch_id)
        updated = {
            feat: subtract_anchor_moments(current.moments[feat], retracted.moments[feat], self._config)
            for feat in FEATURE_NAMES
        }
        return ChamberScaleProfile(epoch_id=epoch_id, count=rem, valid=True, moments=updated)

    def set_active_profile(self, profile: ChamberScaleProfile) -> None:
        self._active_profile = profile

    def quantize_profile_summary(self, profile: ChamberScaleProfile) -> Dict[str, Dict[str, str]]:
        """Return canonically quantized mean/variance/std strings for parity checks."""
        q = self._config.quantize_scale
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            return {
                feat: {
                    "mean": str(profile.moments[feat].mean.quantize(q)),
                    "variance": str(profile.moments[feat].variance.quantize(q)),
                    "std": str(profile.moments[feat].std.quantize(q)),
                }
                for feat in FEATURE_NAMES
            }

    def standardize_records(
        self, records: Iterable[ChamberRecord], profile: ChamberScaleProfile | None = None
    ) -> tuple[StandardizedRecord, ...]:
        """Transform records into standardized z-scores with zero-variance protection."""
        prof = profile or self._active_profile
        ordered = sorted(records, key=lambda rec: rec.sort_key())
        output: list[StandardizedRecord] = []
        zero, q = Decimal("0"), self._config.quantize_scale
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            for rec in ordered:
                z_vals = []
                for feat in FEATURE_NAMES:
                    mom = prof.moments[feat]
                    if not prof.valid or mom.zero_variance_guarded or mom.std <= zero:
                        z_vals.append(zero.quantize(q))
                    else:
                        z_vals.append(((getattr(rec, feat) - mom.mean) / mom.std).quantize(q))
                output.append(
                    StandardizedRecord(
                        rec.chamber_bay, rec.tray_slot, rec.sensor_id, rec.cycle_ts_ms,
                        rec.shard_id, (z_vals[0], z_vals[1], z_vals[2], z_vals[3]),
                        rec.void_rate_ppm, rec.record_digest,
                    )
                )
        return tuple(output)
