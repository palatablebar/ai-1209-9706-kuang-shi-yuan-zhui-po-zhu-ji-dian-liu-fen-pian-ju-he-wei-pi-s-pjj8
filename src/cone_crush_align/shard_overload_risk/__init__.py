"""Per-shard overload risk updates with gated share eligibility and mask detection."""

from .contracts import (
    SHARE_CORRUPT,
    SHARE_NO_ACTIVE,
    SHARE_NORMAL,
    SHARE_TRAMP_IRON,
    SHARE_ZERO_VARIANCE,
    RiskConfig,
    ShareEligibility,
    ShardRiskConfig,
    ShardRiskUpdate,
    ShardRiskUpdateResult,
    reason_excludes_sharing,
)
from .service import (
    ShardRiskTracker,
    begin_shard_risk,
    compute_shard_risk,
    finalize_shard_risk,
    observe_shard_risk,
    reading_overload_risk,
)

__all__ = [
    "SHARE_CORRUPT",
    "SHARE_NO_ACTIVE",
    "SHARE_NORMAL",
    "SHARE_TRAMP_IRON",
    "SHARE_ZERO_VARIANCE",
    "RiskConfig",
    "ShareEligibility",
    "ShardRiskConfig",
    "ShardRiskTracker",
    "ShardRiskUpdate",
    "ShardRiskUpdateResult",
    "begin_shard_risk",
    "compute_shard_risk",
    "finalize_shard_risk",
    "observe_shard_risk",
    "reading_overload_risk",
    "reason_excludes_sharing",
]
