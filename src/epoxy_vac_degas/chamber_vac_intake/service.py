"""Service implementing causal cutoff filtering, mask isolation, and sharding."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation, localcontext
import hashlib
import math
from typing import Any, Iterable, Sequence

from epoxy_vac_degas.chamber_vac_intake.contracts import (
    ChamberRecord,
    ChamberSample,
    IntakeConfig,
    IntakeReport,
    RejectedSample,
)


def assign_canonical_shard(
    chamber_bay: str, tray_slot: str, sensor_id: str, num_shards: int
) -> int:
    """Map canonical (chamber_bay, tray_slot, sensor_id) deterministically to a shard."""
    if num_shards <= 0:
        raise ValueError("num_shards must be a positive integer")
    raw = f"{chamber_bay.strip()}|{tray_slot.strip()}|{sensor_id.strip()}".encode("utf-8")
    digest = hashlib.sha256(raw).digest()
    return int.from_bytes(digest[:8], "big", signed=False) % num_shards


def _to_decimal_exact(value: float, precision: int) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = precision
        return Decimal(repr(float(value)))


def _compute_record_digest(
    bay: str, slot: str, sensor: str, ts_ms: int, form_rev: str, values: Sequence[Decimal]
) -> str:
    parts = [bay, slot, sensor, str(ts_ms), form_rev, *(format(v.normalize(), "f") for v in values)]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:24]


def parse_sample_dict(payload: dict[str, Any]) -> ChamberSample:
    """Parse an inbound JSON dictionary into a ChamberSample instance."""
    return ChamberSample(
        chamber_bay=str(payload["chamber_bay"]),
        tray_slot=str(payload["tray_slot"]),
        sensor_id=str(payload["sensor_id"]),
        cycle_ts_ms=int(payload["cycle_ts_ms"]),
        pressure_pa=float(payload["pressure_pa"]),
        viscosity_mpas=float(payload["viscosity_mpas"]),
        hardener_ratio=float(payload["hardener_ratio"]),
        mold_temp_c=float(payload["mold_temp_c"]),
        void_rate_ppm=float(payload["void_rate_ppm"]),
        is_dummy_tray=bool(payload.get("is_dummy_tray", False)),
        tray_mask=int(payload.get("tray_mask", 1)),
        formulation_rev=str(payload.get("formulation_rev", "epx-v1")),
    )


class ChamberVacIntakeService:
    """Filters, validates, deduplicates, and canonically shards vacuum telemetry."""

    def __init__(self, config: IntakeConfig | None = None) -> None:
        self._config = config or IntakeConfig()
        if self._config.num_shards <= 0:
            raise ValueError("IntakeConfig.num_shards must be positive")

    @property
    def config(self) -> IntakeConfig:
        return self._config

    def _validate_numeric(self, sample: ChamberSample) -> str | None:
        pairs = (
            ("pressure_pa", sample.pressure_pa),
            ("viscosity_mpas", sample.viscosity_mpas),
            ("hardener_ratio", sample.hardener_ratio),
            ("mold_temp_c", sample.mold_temp_c),
            ("void_rate_ppm", sample.void_rate_ppm),
        )
        for name, val in pairs:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                return f"invalid_type:{name}"
            if not math.isfinite(val):
                return f"non_finite:{name}"
            if val == self._config.sentinel_missing_value:
                return f"sentinel_missing:{name}"
        return None

    def _validate_identity(self, sample: ChamberSample) -> str | None:
        if not sample.chamber_bay or not sample.chamber_bay.strip():
            return "empty_chamber_bay"
        if not sample.tray_slot or not sample.tray_slot.strip():
            return "empty_tray_slot"
        if not sample.sensor_id or not sample.sensor_id.strip():
            return "empty_sensor_id"
        if not sample.formulation_rev or not sample.formulation_rev.strip():
            return "empty_formulation_rev"
        return None

    def ingest_batch(
        self,
        samples: Iterable[ChamberSample],
        cutoff_ts_ms: int,
        window_start_ms: int | None = None,
    ) -> IntakeReport:
        """Filter raw samples with causal cutoff, dummy-tray mask, and canonical ordering."""
        lower = (
            self._config.min_cycle_ts_ms
            if window_start_ms is None
            else max(window_start_ms, self._config.min_cycle_ts_ms)
        )
        accepted_by_key: dict[tuple[str, str, str, int], ChamberRecord] = {}
        rejected: list[RejectedSample] = []
        dropped_dummy = dropped_future = dropped_non_finite = dropped_dup = 0

        def _reject(s: ChamberSample, reason: str) -> None:
            rejected.append(
                RejectedSample(str(s.chamber_bay), str(s.tray_slot), str(s.sensor_id), int(s.cycle_ts_ms), reason)
            )

        for sample in samples:
            id_err = self._validate_identity(sample)
            if id_err is not None:
                _reject(sample, id_err)
                continue
            if sample.is_dummy_tray or (self._config.require_positive_mask and sample.tray_mask <= 0):
                dropped_dummy += 1
                _reject(sample, "dummy_or_masked_tray")
                continue
            if sample.cycle_ts_ms > cutoff_ts_ms:
                dropped_future += 1
                _reject(sample, "future_cycle_cutoff")
                continue
            if sample.cycle_ts_ms < lower:
                _reject(sample, "before_window_start")
                continue
            num_err = self._validate_numeric(sample)
            if num_err is not None:
                dropped_non_finite += 1
                _reject(sample, num_err)
                continue

            bay, slot = sample.chamber_bay.strip(), sample.tray_slot.strip()
            sensor, form_rev = sample.sensor_id.strip(), sample.formulation_rev.strip()
            key = (bay, slot, sensor, sample.cycle_ts_ms)
            if key in accepted_by_key:
                dropped_dup += 1
                _reject(sample, "duplicate_canonical_key")
                continue

            prec = self._config.decimal_precision
            try:
                p_dec = _to_decimal_exact(sample.pressure_pa, prec)
                v_dec = _to_decimal_exact(sample.viscosity_mpas, prec)
                r_dec = _to_decimal_exact(sample.hardener_ratio, prec)
                t_dec = _to_decimal_exact(sample.mold_temp_c, prec)
                void_dec = _to_decimal_exact(sample.void_rate_ppm, prec)
            except (InvalidOperation, ValueError):
                dropped_non_finite += 1
                _reject(sample, "decimal_conversion_error")
                continue

            shard_id = assign_canonical_shard(bay, slot, sensor, self._config.num_shards)
            digest = _compute_record_digest(
                bay, slot, sensor, sample.cycle_ts_ms, form_rev, (p_dec, v_dec, r_dec, t_dec, void_dec)
            )
            accepted_by_key[key] = ChamberRecord(
                chamber_bay=bay, tray_slot=slot, sensor_id=sensor, cycle_ts_ms=sample.cycle_ts_ms,
                shard_id=shard_id, formulation_rev=form_rev, pressure_pa=p_dec,
                viscosity_mpas=v_dec, hardener_ratio=r_dec, mold_temp_c=t_dec,
                void_rate_ppm=void_dec, record_digest=digest,
            )

        sorted_records = tuple(accepted_by_key[k] for k in sorted(accepted_by_key.keys()))
        shard_counts: dict[int, int] = {i: 0 for i in range(self._config.num_shards)}
        for rec in sorted_records:
            shard_counts[rec.shard_id] += 1
        sorted_rejected = tuple(
            sorted(rejected, key=lambda x: (x.chamber_bay, x.tray_slot, x.sensor_id, x.cycle_ts_ms, x.reason))
        )
        return IntakeReport(
            accepted=sorted_records, rejected=sorted_rejected, cutoff_ts_ms=cutoff_ts_ms,
            shard_counts=shard_counts, dropped_dummy_count=dropped_dummy,
            dropped_future_count=dropped_future, dropped_non_finite_count=dropped_non_finite,
            dropped_duplicate_count=dropped_dup,
        )

    def partition_by_shard(
        self, records: Sequence[ChamberRecord]
    ) -> dict[int, tuple[ChamberRecord, ...]]:
        """Group validated records by canonical shard id in deterministic key order."""
        grouped: dict[int, list[ChamberRecord]] = {i: [] for i in range(self._config.num_shards)}
        for rec in sorted(records, key=lambda item: item.sort_key()):
            grouped[rec.shard_id].append(rec)
        return {shard: tuple(items) for shard, items in grouped.items()}
