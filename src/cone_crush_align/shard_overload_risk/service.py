from __future__ import annotations

import math
from array import array
from typing import Mapping, Sequence

from cone_crush_align.crusher_wal_repo.contracts import PolicyState
from cone_crush_align.liner_wear_accum.service import predict_overload_score
from cone_crush_align.ore_pad_filter.contracts import ScaledReading
from cone_crush_align.tramp_iron_gate.contracts import GateThresholds, ShardHealthAssessment

from .contracts import (
    SHARE_CORRUPT,
    SHARE_NO_ACTIVE,
    SHARE_NORMAL,
    SHARE_TRAMP_IRON,
    SHARE_ZERO_VARIANCE,
    ShareEligibility,
    ShardRiskConfig,
    ShardRiskUpdate,
    ShardRiskUpdateResult,
)

FEATURE_COUNT = 4


def _sigmoid(score: float) -> float:
    if score >= 40.0:
        return 1.0
    if score <= -40.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-score))


def reading_overload_risk(scaled_features: Sequence[float], policy: PolicyState) -> float:
    """Predicted overload probability for one locked, scaled reading."""
    return _sigmoid(predict_overload_score(scaled_features, policy.weights, policy.bias))


class _ShardState:
    """Compact per-shard accumulation state."""

    __slots__ = (
        "shard_id", "crusher_id", "event_ts_ms", "latest_key", "non_pad_count",
        "corrupt_count", "active_count", "peak_amps_z", "peak_hydro_z",
        "col_min", "col_max", "weights", "labels", "risks",
    )

    def __init__(self, shard_id: str, crusher_id: str) -> None:
        self.shard_id = shard_id
        self.crusher_id = crusher_id
        self.event_ts_ms = -(2**63)
        self.latest_key: tuple[str, str, int] | None = None
        self.non_pad_count = 0
        self.corrupt_count = 0
        self.active_count = 0
        self.peak_amps_z = 0.0
        self.peak_hydro_z = 0.0
        self.col_min = [math.inf] * FEATURE_COUNT
        self.col_max = [-math.inf] * FEATURE_COUNT
        self.weights = array("d")
        self.labels = array("d")
        self.risks = array("d")

    @property
    def weight_sum(self) -> float:
        return math.fsum(self.weights)

    @property
    def label_sum(self) -> float:
        return math.fsum(self.labels)

    @property
    def predicted_sum(self) -> float:
        return math.fsum(self.risks)

    @property
    def local_risk(self) -> float | None:
        weight = self.weight_sum
        return (self.label_sum / weight) if weight > 0.0 else None

    @property
    def local_predicted_risk(self) -> float | None:
        weight = self.weight_sum
        return (self.predicted_sum / weight) if weight > 0.0 else None

    def is_zero_variance(self, min_samples: int, epsilon: float) -> bool:
        """True when every locked, scaled feature column stays flat across enough shots.

        Scaling is a fixed affine transform under the policy snapshot, so a stuck
        probe with constant raw readings also has constant scaled features.
        """
        if self.active_count < min_samples:
            return False
        return all(self.col_max[i] - self.col_min[i] <= epsilon for i in range(FEATURE_COUNT))

    def gate_state(self, thresholds: GateThresholds) -> tuple[str, str]:
        corrupt_ratio = (self.corrupt_count / self.non_pad_count) if self.non_pad_count > 0 else 1.0
        if self.active_count <= 0 or corrupt_ratio > thresholds.max_corrupt_ratio:
            return SHARE_CORRUPT, "corrupt probe ratio exceeded limit or zero active samples"
        peak_z = max(self.peak_amps_z, self.peak_hydro_z)
        if peak_z > thresholds.spike_z_threshold:
            return SHARE_TRAMP_IRON, f"tramp-iron surge peak_z={peak_z:.3f} exceeds threshold"
        return SHARE_NORMAL, ""

    def observe(self, row: ScaledReading, policy: PolicyState) -> None:
        """Fold one non-padded row into this shard's state."""
        self.non_pad_count += 1
        if not row.is_active or row.effective_weight <= 0.0:
            self.corrupt_count += 1
            return
        features = row.scaled_features
        col_min = self.col_min
        col_max = self.col_max
        for idx in range(FEATURE_COUNT):
            val = features[idx]
            if val < col_min[idx]:
                col_min[idx] = val
            if val > col_max[idx]:
                col_max[idx] = val
        amps_z = features[1] if features[1] >= 0.0 else -features[1]
        hydro_z = features[2] if features[2] >= 0.0 else -features[2]
        if amps_z > self.peak_amps_z:
            self.peak_amps_z = amps_z
        if hydro_z > self.peak_hydro_z:
            self.peak_hydro_z = hydro_z
        weight = float(row.effective_weight)
        self.active_count += 1
        self.weights.append(weight)
        self.labels.append(weight * float(row.overload_label))
        self.risks.append(weight * reading_overload_risk(features, policy))
        order_key = row.raw.canonical_order_key()
        if self.latest_key is None or order_key > self.latest_key:
            self.latest_key = order_key
            self.event_ts_ms = row.raw.event_ts_ms
            self.crusher_id = row.raw.crusher_id


class ShardRiskTracker:
    """Incremental, grouping-invariant per-shard overload risk accumulator.

    Each active reading contributes one ``sample_weight`` and one
    ``sample_weight * overload_label`` value.  Values are kept per shard and
    reduced with :func:`math.fsum`, which is correctly rounded, so the result
    depends only on the multiset of readings, never on micro-batch slicing or
    arrival order.  A whole batch can therefore be pushed in one :meth:`observe`
    call or streamed slice by slice and produce bit-identical risk values.

    Which shards may *share readings* is decided from gate and variance state:

    * ``NORMAL`` shards without zero-variance readings pool their readings and
      publish the pooled weighted risk, which steadies alarms when a remote
      district's readings are sparse;
    * tramp-iron (``TRAMP_IRON``), stuck-probe (``ZERO_VARIANCE``), corrupt
      (``CORRUPT``) and empty (``NO_ACTIVE``) shards never enter the pool, so they
      cannot bias a normal shard's risk update; they still publish their own
      weighted risk;
    * pooling can hide one machine's risk, so every update carries ``local_risk``
      and ``exposure``; a shard whose local risk crosses the alarm threshold while
      the shared risk does not is reported in ``masked_shards`` and has its
      effective ``risk`` kept at the local value.
    """

    def __init__(
        self,
        policy: PolicyState,
        config: ShardRiskConfig | None = None,
        shard_assessments: Mapping[str, ShardHealthAssessment] | None = None,
        thresholds: GateThresholds | None = None,
    ) -> None:
        self._cfg = config or ShardRiskConfig()
        self._thresholds = thresholds or GateThresholds()
        self._assessments = dict(shard_assessments or {})
        self._bound = (policy.policy_version, policy.scale_version, policy.revision)
        self._policy = policy
        self._shards: dict[str, _ShardState] = {}

    @property
    def policy_binding(self) -> tuple[str, int, int]:
        return self._bound

    def _validate(self, policy: PolicyState) -> None:
        if (policy.policy_version, policy.scale_version, policy.revision) != self._bound:
            raise ValueError(
                "risk tracker snapshot mismatch with active policy state: "
                f"{(policy.policy_version, policy.scale_version, policy.revision)} != {self._bound}"
            )

    def observe(
        self,
        scaled_readings: Sequence[ScaledReading],
        policy: PolicyState,
        slice_index: int | None = None,
    ) -> None:
        """Fold one micro-batch, or a whole batch, into the tracker."""
        self._validate(policy)
        shards = self._shards
        for row in scaled_readings:
            if row.raw.is_padded or row.isolation_reason == "padded_slot":
                continue
            state = shards.get(row.raw.shard_id)
            if state is None:
                state = _ShardState(row.raw.shard_id, row.raw.crusher_id)
                shards[state.shard_id] = state
            state.observe(row, policy)

    def _gate_state(self, state: _ShardState) -> tuple[str, str]:
        explicit = self._assessments.get(state.shard_id)
        if explicit is not None:
            if explicit.disposition == "QUARANTINED":
                return SHARE_CORRUPT, explicit.reason or "shard quarantined by gate"
            if explicit.disposition == "DOWNWEIGHTED":
                return SHARE_TRAMP_IRON, explicit.reason or "shard downweighted by tramp-iron gate"
            return SHARE_NORMAL, ""
        return state.gate_state(self._thresholds)

    def _eligibility(self, state: _ShardState) -> ShareEligibility:
        gate_state, gate_detail = self._gate_state(state)
        if gate_state in (SHARE_CORRUPT, SHARE_TRAMP_IRON):
            return ShareEligibility(state.shard_id, False, gate_state, gate_detail)
        if state.active_count <= 0:
            return ShareEligibility(
                state.shard_id, False, SHARE_NO_ACTIVE, "no active readings in batch"
            )
        if state.is_zero_variance(self._cfg.min_variance_samples, self._cfg.zero_variance_epsilon):
            return ShareEligibility(
                state.shard_id,
                False,
                SHARE_ZERO_VARIANCE,
                "all active readings are identical within zero-variance tolerance",
            )
        return ShareEligibility(state.shard_id, True, SHARE_NORMAL)

    def finalize(self) -> ShardRiskUpdateResult:
        cfg = self._cfg
        states = sorted(self._shards.values(), key=lambda item: item.shard_id)
        eligibility = {state.shard_id: self._eligibility(state) for state in states}

        # Every shard reported by the gate must appear in the result, even when it
        # contributed no active readings (fully corrupt shard).
        for shard_id, health in sorted(self._assessments.items()):
            if shard_id in eligibility:
                continue
            if health.disposition == "QUARANTINED":
                eligibility[shard_id] = ShareEligibility(
                    shard_id, False, SHARE_CORRUPT, health.reason or "shard quarantined by gate"
                )
            elif health.disposition == "DOWNWEIGHTED":
                eligibility[shard_id] = ShareEligibility(
                    shard_id, False, SHARE_TRAMP_IRON, health.reason or "shard downweighted by tramp-iron gate"
                )
            else:
                eligibility[shard_id] = ShareEligibility(
                    shard_id, False, SHARE_NO_ACTIVE, "no active readings in batch"
                )

        eligible_states = [state for state in states if eligibility[state.shard_id].eligible]
        pooled_weight = math.fsum(state.weight_sum for state in eligible_states)
        pooled_label_sum = math.fsum(state.label_sum for state in eligible_states)
        pooled_predicted_sum = math.fsum(state.predicted_sum for state in eligible_states)
        pooled_count = sum(state.active_count for state in eligible_states)
        if pooled_weight > 0.0:
            pooled_risk = pooled_label_sum / pooled_weight
            pooled_predicted = pooled_predicted_sum / pooled_weight
        else:
            pooled_risk = None
            pooled_predicted = None

        updates: dict[str, ShardRiskUpdate] = {}
        state_by_id = {state.shard_id: state for state in states}
        for shard_id, decision in sorted(eligibility.items()):
            state = state_by_id.get(shard_id)
            active_count = state.active_count if state is not None else 0
            local_risk = state.local_risk if state is not None else None
            local_predicted = state.local_predicted_risk if state is not None else None
            if decision.eligible and pooled_risk is not None and local_risk is not None:
                shared_risk = pooled_risk
                shared_predicted = pooled_predicted
                shared = True
                pooled_item, pool_weight_item = pooled_count, pooled_weight
                exposure = abs(local_risk - pooled_risk)
                masked = local_risk >= cfg.alarm_threshold and pooled_risk < cfg.alarm_threshold
                risk = local_risk if masked else pooled_risk
                predicted = local_predicted if masked else shared_predicted
            else:
                shared_risk = local_risk if local_risk is not None else 0.0
                shared_predicted = local_predicted
                shared = False
                pooled_item, pool_weight_item = 0, 0.0
                exposure = None
                masked = False
                risk = shared_risk
                predicted = shared_predicted
            updates[shard_id] = ShardRiskUpdate(
                shard_id=shard_id,
                crusher_id=state.crusher_id if state is not None else "",
                event_ts_ms=state.event_ts_ms if state is not None else 0,
                risk=risk,
                shared_risk=shared_risk,
                local_risk=local_risk,
                predicted_risk=predicted,
                shared_predicted_risk=shared_predicted,
                local_predicted_risk=local_predicted,
                active_count=active_count,
                pooled_count=pooled_item,
                pool_weight=pool_weight_item,
                exposure=exposure,
                shares_readings=shared,
                eligible=decision.eligible,
                reason=decision.reason,
                detail=decision.detail,
                tramp_iron=decision.reason == SHARE_TRAMP_IRON,
                zero_variance=decision.reason == SHARE_ZERO_VARIANCE,
                alarm=risk >= cfg.alarm_threshold,
                masked=masked,
            )

        alarm_shards = tuple(sid for sid, item in sorted(updates.items()) if item.alarm)
        masked_shards = tuple(sid for sid, item in sorted(updates.items()) if item.masked)
        eligible_shards = tuple(sid for sid, item in sorted(eligibility.items()) if item.eligible)
        excluded_shards = tuple(sid for sid, item in sorted(eligibility.items()) if not item.eligible)
        return ShardRiskUpdateResult(
            updates=updates,
            eligibility=eligibility,
            pooled_risk=pooled_risk,
            pooled_predicted_risk=pooled_predicted,
            pooled_count=pooled_count,
            pooled_weight=pooled_weight,
            eligible_shards=eligible_shards,
            excluded_shards=excluded_shards,
            masked_shards=masked_shards,
            alarm_shards=alarm_shards,
            tramp_iron_shards=tuple(
                sid for sid, item in sorted(updates.items()) if item.tramp_iron
            ),
            zero_variance_shards=tuple(
                sid for sid, item in sorted(updates.items()) if item.zero_variance
            ),
        )


def begin_shard_risk(
    policy: PolicyState,
    config: ShardRiskConfig | None = None,
    shard_assessments: Mapping[str, ShardHealthAssessment] | None = None,
    thresholds: GateThresholds | None = None,
) -> ShardRiskTracker:
    """Create an empty tracker bound to one immutable policy/scale snapshot."""
    return ShardRiskTracker(policy, config, shard_assessments, thresholds)


def observe_shard_risk(
    tracker: ShardRiskTracker,
    scaled_readings: Sequence[ScaledReading],
    policy: PolicyState,
    slice_index: int | None = None,
) -> ShardRiskTracker:
    """Fold a batch or one micro-batch slice into an existing tracker."""
    tracker.observe(scaled_readings, policy, slice_index)
    return tracker


def finalize_shard_risk(tracker: ShardRiskTracker) -> ShardRiskUpdateResult:
    """Evaluate share eligibility and publish pooled / local risk per shard."""
    return tracker.finalize()


def compute_shard_risk(
    scaled_readings: Sequence[ScaledReading],
    policy: PolicyState,
    shard_assessments: Mapping[str, ShardHealthAssessment] | None = None,
    config: ShardRiskConfig | None = None,
    thresholds: GateThresholds | None = None,
) -> ShardRiskUpdateResult:
    """One-shot per-shard overload risk update for a whole batch."""
    tracker = begin_shard_risk(policy, config, shard_assessments, thresholds)
    tracker.observe(scaled_readings, policy)
    return tracker.finalize()
