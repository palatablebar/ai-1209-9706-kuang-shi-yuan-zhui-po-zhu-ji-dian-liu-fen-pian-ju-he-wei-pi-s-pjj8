from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

SHARE_NORMAL = "NORMAL"
SHARE_TRAMP_IRON = "TRAMP_IRON"
SHARE_ZERO_VARIANCE = "ZERO_VARIANCE"
SHARE_CORRUPT = "CORRUPT"
SHARE_NO_ACTIVE = "NO_ACTIVE"

_EXCLUDED_REASONS = frozenset({SHARE_TRAMP_IRON, SHARE_ZERO_VARIANCE, SHARE_CORRUPT, SHARE_NO_ACTIVE})


def reason_excludes_sharing(reason: str) -> bool:
    """Return True when a shard state disqualifies it from pooling its readings."""
    return reason in _EXCLUDED_REASONS


@dataclass(frozen=True)
class ShareEligibility:
    """Decision on whether one shard's readings may join the shared risk pool."""

    shard_id: str
    eligible: bool
    reason: str
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "shard_id": self.shard_id,
            "eligible": self.eligible,
            "reason": self.reason,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ShardRiskUpdate:
    """Overload risk published for one shard at a batch entry.

    ``shared_risk`` is the pooled weighted average of ``overload_label`` over all
    share-eligible shards; ``local_risk`` is the shard's own weighted average.
    ``risk`` is the value the alarm path should consume and never hides a single
    machine: when pooling would pull an elevated local risk below the alarm
    threshold, ``masked`` is set and ``risk`` stays at the local value.

    ``predicted_risk`` mirrors the same aggregation for the model-predicted
    overload probability (sigmoid of the locked linear score) and is diagnostic
    only.
    """

    shard_id: str
    crusher_id: str
    event_ts_ms: int
    risk: float
    shared_risk: float
    local_risk: float | None
    predicted_risk: float | None
    shared_predicted_risk: float | None
    local_predicted_risk: float | None
    active_count: int
    pooled_count: int
    pool_weight: float
    exposure: float | None
    shares_readings: bool
    eligible: bool
    reason: str
    detail: str = ""
    tramp_iron: bool = False
    zero_variance: bool = False
    alarm: bool = False
    masked: bool = False

    @property
    def overload_risk(self) -> float:
        return self.risk

    def to_dict(self) -> dict[str, Any]:
        return {
            "shard_id": self.shard_id,
            "crusher_id": self.crusher_id,
            "event_ts_ms": self.event_ts_ms,
            "risk": self.risk,
            "overload_risk": self.risk,
            "shared_risk": self.shared_risk,
            "local_risk": self.local_risk,
            "predicted_risk": self.predicted_risk,
            "shared_predicted_risk": self.shared_predicted_risk,
            "local_predicted_risk": self.local_predicted_risk,
            "active_count": self.active_count,
            "pooled_count": self.pooled_count,
            "pool_weight": self.pool_weight,
            "exposure": self.exposure,
            "shares_readings": self.shares_readings,
            "eligible": self.eligible,
            "reason": self.reason,
            "detail": self.detail,
            "tramp_iron": self.tramp_iron,
            "zero_variance": self.zero_variance,
            "alarm": self.alarm,
            "masked": self.masked,
        }


@dataclass(frozen=True)
class ShardRiskUpdateResult:
    """Result of a batch-entry risk update over every observed shard."""

    updates: dict[str, ShardRiskUpdate]
    eligibility: dict[str, ShareEligibility]
    pooled_risk: float | None = None
    pooled_predicted_risk: float | None = None
    pooled_count: int = 0
    pooled_weight: float = 0.0
    eligible_shards: tuple[str, ...] = ()
    excluded_shards: tuple[str, ...] = ()
    masked_shards: tuple[str, ...] = ()
    alarm_shards: tuple[str, ...] = ()
    tramp_iron_shards: tuple[str, ...] = ()
    zero_variance_shards: tuple[str, ...] = ()

    def risk_values(self) -> dict[str, float]:
        """Effective per-shard overload risk values in shard-id order."""
        return {sid: item.risk for sid, item in sorted(self.updates.items())}

    def shared_risk_values(self) -> dict[str, float]:
        """Pooled per-shard risk values in shard-id order."""
        return {sid: item.shared_risk for sid, item in sorted(self.updates.items())}

    def local_risk_values(self) -> dict[str, float]:
        """Local per-shard risk values in shard-id order (0.0 when unknown)."""
        return {
            sid: (item.local_risk if item.local_risk is not None else 0.0)
            for sid, item in sorted(self.updates.items())
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "updates": {sid: item.to_dict() for sid, item in sorted(self.updates.items())},
            "shard_risk": self.risk_values(),
            "shard_risks": self.risk_values(),
            "risk": self.risk_values(),
            "shared_risk": self.shared_risk_values(),
            "local_risk": self.local_risk_values(),
            "eligibility": {sid: item.to_dict() for sid, item in sorted(self.eligibility.items())},
            "eligible_shards": list(self.eligible_shards),
            "excluded_shards": list(self.excluded_shards),
            "tramp_iron_shards": list(self.tramp_iron_shards),
            "zero_variance_shards": list(self.zero_variance_shards),
            "pooled_risk": self.pooled_risk,
            "pooled_predicted_risk": self.pooled_predicted_risk,
            "pooled_count": self.pooled_count,
            "pooled_weight": round(self.pooled_weight, 12),
            "masked_shards": list(self.masked_shards),
            "alarm_shards": list(self.alarm_shards),
        }


@dataclass(frozen=True)
class ShardRiskConfig:
    """Knobs for the batch-entry per-shard overload risk update."""

    alarm_threshold: float = 0.72
    min_variance_samples: int = 2
    zero_variance_epsilon: float = 0.0

    def __post_init__(self) -> None:
        if not (0.0 < self.alarm_threshold <= 1.0):
            raise ValueError("alarm_threshold must be in (0.0, 1.0]")
        if self.min_variance_samples < 1:
            raise ValueError("min_variance_samples must be >= 1")
        if self.zero_variance_epsilon < 0.0:
            raise ValueError("zero_variance_epsilon must be non-negative")


# Convenience alias used by callers that prefer the shorter name.
RiskConfig = ShardRiskConfig
